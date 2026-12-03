//! Crack-free C2 tricubic B-spline GPU renderer for unbounded `phasis::BrickPyramid` octaves.
//!
//! All GPU buffer layouts use explicit little-endian byte encoding (zero `unsafe`).

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use phasis::{BrickPyramid, ObserverWindow};

use crate::gpu::{read_texture_rgba, GpuContext};

const PYRAMID_RAYMARCH_WGSL: &str = include_str!("shaders/pyramid_raymarch.wgsl");

pub const PADDED_BRICK_DIM: usize = 12;
pub const PADDED_BRICK_VOXELS: usize = PADDED_BRICK_DIM * PADDED_BRICK_DIM * PADDED_BRICK_DIM;
const BRICK_VOXEL_BYTES: usize = 32; // 8 x f32
const BRICK_META_BYTES: usize = 48; // 3 x vec4
const PYRAMID_UNIFORM_BYTES: usize = 112; // 7 x vec4

/// Orbit camera framing the sparse multi-octave brick pyramid in world coordinates.
#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.68,
            pitch: 0.40,
            distance: 56.0,
            fov_y_rad: 0.72,
        }
    }
}

/// CPU-side uploaded brick entry ready for GPU tricubic raymarching.
#[derive(Clone, Debug)]
pub struct BrickUploadEntry {
    pub world_min: [f32; 3],
    pub voxel_size: f32,
    pub octave: u32,
    pub has_wavelet_sigma: bool,
    pub padded_voxels: Vec<[f32; 8]>,
}

/// Visual controls for sparse multi-octave brick-pyramid raymarching.
#[derive(Clone, Copy, Debug)]
pub struct PyramidRenderSettings {
    pub zoom: f32,
    pub iso_threshold: f32,
    pub density_gain: f32,
    /// Brick debug wireframes are OFF by default (toggle via `--wireframe` or `W`).
    pub show_brick_bounds: bool,
    pub box_half_x: f32,
    pub box_half_yz: f32,
}

impl Default for PyramidRenderSettings {
    fn default() -> Self {
        Self {
            zoom: 0.0,
            iso_threshold: 0.42,
            density_gain: 1.45,
            show_brick_bounds: false,
            box_half_x: 68.0,
            box_half_yz: 68.0,
        }
    }
}

/// GPU storage snapshot of active frustum bricks sorted by octave `0, 1, 2, ...`.
pub struct GpuBrickAtlas {
    pub brick_count: u32,
    pub max_octave: u32,
    pub oct_offsets: [u32; 4],
    meta_buf: wgpu::Buffer,
    pool_buf: wgpu::Buffer,
}

impl GpuBrickAtlas {
    /// Returns the GPU storage buffer backing `BrickVoxel` entries for direct GPU-side packing.
    pub fn pool_buffer(&self) -> &wgpu::Buffer {
        &self.pool_buf
    }

    /// Allocates an atlas with populated brick metadata and an empty `pool_buf` to be filled on GPU.
    pub fn allocate_empty(
        gpu: &GpuContext,
        view_origin: [f64; 3],
        entries_meta: &[([f32; 3], f32, u32, bool)],
    ) -> Self {
        let (meta_bytes, max_octave, oct_offsets) = pack_atlas_meta_bytes(view_origin, entries_meta);
        let count = entries_meta.len().max(1);

        let meta_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_pyramid_meta"),
            size: meta_bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&meta_buf, 0, &meta_bytes);

        let pool_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_pyramid_pool"),
            size: (count * PADDED_BRICK_VOXELS * BRICK_VOXEL_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            brick_count: entries_meta.len() as u32,
            max_octave,
            oct_offsets,
            meta_buf,
            pool_buf,
        }
    }

    /// Updates atlas metadata in place with zero GPU buffer allocation whenever existing buffer
    /// capacity suffices; reallocates `meta_buf` and `pool_buf` only if `entries_meta` grows past capacity.
    pub fn update_meta(
        &mut self,
        gpu: &GpuContext,
        view_origin: [f64; 3],
        entries_meta: &[([f32; 3], f32, u32, bool)],
    ) {
        let (meta_bytes, max_octave, oct_offsets) = pack_atlas_meta_bytes(view_origin, entries_meta);
        let needed_meta = meta_bytes.len() as u64;
        let needed_pool = (entries_meta.len().max(1) * PADDED_BRICK_VOXELS * BRICK_VOXEL_BYTES) as u64;

        if needed_meta > self.meta_buf.size() || needed_pool > self.pool_buf.size() {
            self.meta_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("phasis_pyramid_meta"),
                size: needed_meta,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.pool_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("phasis_pyramid_pool"),
                size: needed_pool,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        gpu.queue.write_buffer(&self.meta_buf, 0, &meta_bytes);
        self.brick_count = entries_meta.len() as u32;
        self.max_octave = max_octave;
        self.oct_offsets = oct_offsets;
    }

    /// Packs all frustum bricks from a `BrickPyramid` using `halo = 2` (`12^3`) ghost borders.
    pub fn from_pyramid(
        gpu: &GpuContext,
        pyramid: &BrickPyramid,
        window: &ObserverWindow,
    ) -> Self {
        let mut descs = pyramid.frustum_bricks(window);
        descs.sort_by_key(|d| (d.lod_octave, d.key.brick_xyz));
        let mut entries = Vec::with_capacity(descs.len());
        let mut scratch = Vec::with_capacity(PADDED_BRICK_VOXELS);

        for desc in descs {
            pyramid.pack_padded_brick_f32(desc.key, 2, &mut scratch);
            let has_wavelet_sigma = scratch.iter().any(|v| v[7] > 1e-6);
            entries.push(BrickUploadEntry {
                world_min: [
                    desc.world_min[0] as f32,
                    desc.world_min[1] as f32,
                    desc.world_min[2] as f32,
                ],
                voxel_size: desc.voxel_size as f32,
                octave: u32::from(desc.lod_octave),
                has_wavelet_sigma,
                padded_voxels: scratch.clone(),
            });
        }

        let origin = [
            window.center[0] as f64,
            window.center[1] as f64,
            window.center[2] as f64,
        ];
        Self::upload(gpu, origin, &entries)
    }

    /// Uploads padded `halo = 2` (`12^3`) bricks sorted by octave and shifted relative to `view_origin`.
    pub fn upload(gpu: &GpuContext, view_origin: [f64; 3], entries: &[BrickUploadEntry]) -> Self {
        let mut sorted: Vec<&BrickUploadEntry> = entries.iter().collect();
        sorted.sort_by_key(|e| e.octave);

        let count = sorted.len().max(1);
        let mut meta_bytes = Vec::with_capacity(count * BRICK_META_BYTES);
        let mut pool_bytes = Vec::with_capacity(count * PADDED_BRICK_VOXELS * BRICK_VOXEL_BYTES);
        let mut max_octave = 0u32;
        let mut oct_counts = [0u32; 4];

        if sorted.is_empty() {
            for _ in 0..12 {
                meta_bytes.extend_from_slice(&0.0_f32.to_le_bytes());
            }
            for _ in 0..PADDED_BRICK_VOXELS {
                for v in [0.025_f32, 0.025, 0.025, 0.025, 0.12, 0.0, 0.0, 0.0] {
                    pool_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        } else {
            for (pool_idx, entry) in sorted.iter().enumerate() {
                assert_eq!(
                    entry.padded_voxels.len(),
                    PADDED_BRICK_VOXELS,
                    "padded brick must contain exactly {PADDED_BRICK_VOXELS} (12^3) voxels"
                );
                max_octave = max_octave.max(entry.octave);
                oct_counts[(entry.octave as usize).min(3)] += 1;

                let rel_min = [
                    (f64::from(entry.world_min[0]) - view_origin[0]) as f32,
                    (f64::from(entry.world_min[1]) - view_origin[1]) as f32,
                    (f64::from(entry.world_min[2]) - view_origin[2]) as f32,
                ];
                let span = 8.0 * entry.voxel_size;
                let rel_max = [rel_min[0] + span, rel_min[1] + span, rel_min[2] + span];

                for v in [rel_min[0], rel_min[1], rel_min[2], entry.voxel_size] {
                    meta_bytes.extend_from_slice(&v.to_le_bytes());
                }
                for v in [rel_max[0], rel_max[1], rel_max[2], entry.octave as f32] {
                    meta_bytes.extend_from_slice(&v.to_le_bytes());
                }
                for v in [
                    pool_idx as u32,
                    entry.octave,
                    u32::from(entry.has_wavelet_sigma),
                    0u32,
                ] {
                    meta_bytes.extend_from_slice(&v.to_le_bytes());
                }

                for voxel in &entry.padded_voxels {
                    for f in voxel {
                        pool_bytes.extend_from_slice(&f.to_le_bytes());
                    }
                }
            }
        }

        let end0 = oct_counts[0];
        let end1 = end0 + oct_counts[1];
        let end2 = end1 + oct_counts[2];
        let end3 = end2 + oct_counts[3];

        let meta_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_pyramid_meta"),
            size: meta_bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&meta_buf, 0, &meta_bytes);

        let pool_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_pyramid_pool"),
            size: pool_bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&pool_buf, 0, &pool_bytes);

        Self {
            brick_count: sorted.len() as u32,
            max_octave,
            oct_offsets: [end0, end1, end2, end3],
            meta_buf,
            pool_buf,
        }
    }
}

/// Fullscreen tricubic B-spline renderer for sparse multi-octave brick pyramids.
pub struct PyramidRenderer {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    encode_srgb: u32,
}

impl PyramidRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("phasis_pyramid_raymarch_wgsl"),
            source: wgpu::ShaderSource::Wgsl(PYRAMID_RAYMARCH_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("phasis_pyramid_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("phasis_pyramid_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("phasis_pyramid_pipe"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_pyramid"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_pyramid_uniforms"),
            size: PYRAMID_UNIFORM_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            bgl,
            uniform_buf,
            encode_srgb: u32::from(!target_format.is_srgb()),
        }
    }

    /// Renders `atlas` into `target_view`.
    pub fn render_atlas(
        &self,
        gpu: &GpuContext,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        camera: &OrbitCamera,
        settings: &PyramidRenderSettings,
        atlas: &GpuBrickAtlas,
    ) {
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let cp = camera.pitch.cos();
        let sp = camera.pitch.sin();
        let cy = camera.yaw.cos();
        let sy = camera.yaw.sin();
        let pos = [
            camera.distance * cp * sy,
            camera.distance * sp,
            camera.distance * cp * cy,
        ];
        let fwd = normalize([-pos[0], -pos[1], -pos[2]]);
        let right = normalize(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        let fov_tan = (camera.fov_y_rad * 0.5).tan();

        let mut u = Vec::with_capacity(PYRAMID_UNIFORM_BYTES);
        for v in [pos[0], pos[1], pos[2], fov_tan] {
            u.extend_from_slice(&v.to_le_bytes());
        }
        for v in [right[0], right[1], right[2], aspect] {
            u.extend_from_slice(&v.to_le_bytes());
        }
        for v in [up[0], up[1], up[2], settings.zoom] {
            u.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            fwd[0],
            fwd[1],
            fwd[2],
            settings.box_half_x.max(settings.box_half_yz),
        ] {
            u.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            atlas.brick_count,
            atlas.max_octave.max(1),
            self.encode_srgb,
            u32::from(settings.show_brick_bounds),
        ] {
            u.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            settings.iso_threshold,
            settings.density_gain,
            settings.box_half_x,
            settings.box_half_yz,
        ] {
            u.extend_from_slice(&v.to_le_bytes());
        }
        for v in atlas.oct_offsets {
            u.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(u.len(), PYRAMID_UNIFORM_BYTES);
        gpu.queue.write_buffer(&self.uniform_buf, 0, &u);

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phasis_pyramid_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: atlas.meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: atlas.pool_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phasis_pyramid_enc"),
            });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("phasis_pyramid_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
    }

    /// Renders `atlas` offscreen and returns tightly packed RGBA8 pixels.
    pub fn render_atlas_rgba(
        &self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        camera: &OrbitCamera,
        settings: &PyramidRenderSettings,
        atlas: &GpuBrickAtlas,
    ) -> Vec<u8> {
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("phasis_pyramid_headless_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        self.render_atlas(gpu, &view, width, height, camera, settings, atlas);
        read_texture_rgba(gpu, &tex, width, height)
    }
}

/// Writes an RGBA8 buffer to a PNG file, creating parent directories if needed.
pub fn write_png(out_path: &Path, rgba: &[u8], width: u32, height: u32) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output directory: {e}"))?;
        }
    }
    let file = File::create(out_path).map_err(|e| format!("failed to create PNG file: {e}"))?;
    let mut enc = png::Encoder::new(BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc
        .write_header()
        .map_err(|e| format!("failed to write PNG header: {e}"))?;
    writer
        .write_image_data(rgba)
        .map_err(|e| format!("failed to encode PNG data: {e}"))?;
    Ok(())
}

fn pack_atlas_meta_bytes(
    view_origin: [f64; 3],
    entries_meta: &[([f32; 3], f32, u32, bool)],
) -> (Vec<u8>, u32, [u32; 4]) {
    let count = entries_meta.len().max(1);
    let mut meta_bytes = Vec::with_capacity(count * BRICK_META_BYTES);
    let mut max_octave = 0u32;
    let mut oct_counts = [0u32; 4];

    if entries_meta.is_empty() {
        for _ in 0..12 {
            meta_bytes.extend_from_slice(&0.0_f32.to_le_bytes());
        }
    } else {
        for (pool_idx, &(world_min, voxel_size, octave, has_sigma)) in
            entries_meta.iter().enumerate()
        {
            max_octave = max_octave.max(octave);
            let bucket = (octave as usize).min(3);
            oct_counts[bucket] += 1;

            let rel_min = [
                (f64::from(world_min[0]) - view_origin[0]) as f32,
                (f64::from(world_min[1]) - view_origin[1]) as f32,
                (f64::from(world_min[2]) - view_origin[2]) as f32,
            ];
            let span = 8.0 * voxel_size;
            let rel_max = [rel_min[0] + span, rel_min[1] + span, rel_min[2] + span];

            for v in [rel_min[0], rel_min[1], rel_min[2], voxel_size] {
                meta_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in [rel_max[0], rel_max[1], rel_max[2], octave as f32] {
                meta_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in [pool_idx as u32, octave, u32::from(has_sigma), 0u32] {
                meta_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    let end0 = oct_counts[0];
    let end1 = end0 + oct_counts[1];
    let end2 = end1 + oct_counts[2];
    let end3 = end2 + oct_counts[3];
    (meta_bytes, max_octave, [end0, end1, end2, end3])
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1e-6 {
        [0.0, 0.0, -1.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}
