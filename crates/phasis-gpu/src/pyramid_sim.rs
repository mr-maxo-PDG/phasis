//! GPU-native sparse `8^3` brick-pyramid compute executor matching `phasis::BrickPyramid`.
//!
//! Runs multi-octave bricks directly on GPU via three compute passes (`fill_brick_halos`,
//! `compute_brick_potentials`, `integrate_brick_step`) plus GPU-side atlas packing so
//! interactive viewing requires zero per-frame CPU readback.

use std::collections::HashMap;
use std::f64::consts::TAU;

use phasis::{
    Brick, BrickKey, BrickPyramid, CellQuanta, HarmonicStats, ImpulsePhaseSpec, KernelProgram,
    LocalKernel, ObserverWindow, BRICK_CELLS, BRICK_DIM, HARMONIC_STATS_BYTES, MAX_REACTIONS,
    N_CHANNELS,
};

use crate::gpu::{read_buffer_bytes, GpuContext};
use crate::pyramid_renderer::{BrickUploadEntry, GpuBrickAtlas, PADDED_BRICK_VOXELS};

pub const GPU_CELL_BYTES: usize = 48;
pub const GPU_POTENTIAL_BYTES: usize = 32;
pub const GPU_KERNEL_PROGRAM_BYTES: usize = 688; // 43 x vec4 (GpuKernelProgram)

const PYRAMID_OPS_WGSL: &str = include_str!("shaders/pyramid_ops.wgsl");

/// 48-byte 16-byte-aligned GPU cell layout (`channels`, `energy/charge/phase/sigma`, `momentum/density`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuCell {
    pub channels: [f32; N_CHANNELS],
    pub kinematics: [f32; 4],
    pub momentum_density: [f32; 4],
}

impl GpuCell {
    pub fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for v in self.channels {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.kinematics {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.momentum_density {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn from_le_bytes(chunk: &[u8]) -> Self {
        debug_assert_eq!(chunk.len(), GPU_CELL_BYTES);
        let f = |idx: usize| -> f32 {
            let start = idx * 4;
            f32::from_le_bytes([
                chunk[start],
                chunk[start + 1],
                chunk[start + 2],
                chunk[start + 3],
            ])
        };
        Self {
            channels: [f(0), f(1), f(2), f(3)],
            kinematics: [f(4), f(5), f(6), f(7)],
            momentum_density: [f(8), f(9), f(10), f(11)],
        }
    }
}

const PYRAMID_COMPUTE_WGSL: &str = include_str!("shaders/pyramid_compute.wgsl");
const PACK_ATLAS_WGSL: &str = r#"
struct GpuCell {
    channels: vec4<f32>,
    kinematics: vec4<f32>,
    momentum_density: vec4<f32>,
}

struct BrickVoxel {
    channels: vec4<f32>,
    aux: vec4<f32>,
}

@group(0) @binding(0) var<uniform> pack_info: vec4<u32>;
@group(0) @binding(1) var<storage, read> padded_pool: array<GpuCell>;
@group(0) @binding(2) var<storage, read_write> atlas_pool: array<BrickVoxel>;

@compute @workgroup_size(64, 1, 1)
fn pack_atlas_voxels(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = pack_info.x * 1728u;
    if (gid.x >= total) {
        return;
    }
    let c = padded_pool[gid.x];
    let dst = pack_info.y * 1728u + gid.x;
    atlas_pool[dst] = BrickVoxel(c.channels, c.kinematics);
}
"#;

const BRICK_META_BYTES: usize = 128;
const BRICK_SIM_PARAMS_BYTES: usize = GPU_KERNEL_PROGRAM_BYTES; // 43 x vec4 = 688 B

/// Conserved totals measured directly from a `GpuBrickLayer` (in intensive cell-sum units).
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuBrickTotals {
    pub channels: [f64; N_CHANNELS],
    pub mass: f64,
    pub momentum: [f64; 3],
    pub energy: f64,
    pub charge: f64,
    pub closed_energy: f64,
}

impl GpuBrickTotals {
    /// Maximum absolute difference against `other` over conserved fields (`include_channels`
    /// is false when refractory/stoichiometry interconversion is active).
    pub fn max_abs_diff(&self, other: &Self, include_channels: bool) -> f64 {
        let mut m = (self.mass - other.mass)
            .abs()
            .max((self.closed_energy - other.closed_energy).abs())
            .max((self.charge - other.charge).abs());
        if include_channels {
            for c in 0..N_CHANNELS {
                m = m.max((self.channels[c] - other.channels[c]).abs());
            }
        }
        for a in 0..3 {
            m = m.max((self.momentum[a] - other.momentum[a]).abs());
        }
        m
    }
}

/// Precomputed child->parent brick octant restriction link table between adjacent octaves.
struct GpuRestrictPair {
    child_layer: u8,
    parent_layer: u8,
    num_links: u32,
    info_buf: wgpu::Buffer,
    links_buf: wgpu::Buffer,
}

/// GPU buffers for all active sparse `8^3` bricks at a single scale octave `layer`.
pub struct GpuBrickLayer {
    pub layer: u8,
    pub keys: Vec<BrickKey>,
    pub kernel: LocalKernel,
    pub program: KernelProgram,
    pub tick: u64,
    params_buf: wgpu::Buffer,
    #[allow(dead_code)]
    meta_buf: wgpu::Buffer,
    core_a: wgpu::Buffer,
    core_b: wgpu::Buffer,
    padded_pool: wgpu::Buffer,
    #[allow(dead_code)]
    core_pot: wgpu::Buffer,
    ledger_net: wgpu::Buffer,
    leaf_bits: wgpu::Buffer,
    pack_info_buf: wgpu::Buffer,
    origins_buf: wgpu::Buffer,
    imp_weights_buf: wgpu::Buffer,
    harm_partials_buf: wgpu::Buffer,
    min_cell_origin: [i32; 3],
    span_cells: [f32; 3],
    bg_a_to_b: wgpu::BindGroup,
    bg_b_to_a: wgpu::BindGroup,
    current_is_a: bool,
}

/// Multi-octave GPU sparse `8^3` brick compute runner.
pub struct GpuBrickPyramid {
    pub layers: Vec<GpuBrickLayer>,
    halo_pipe: wgpu::ComputePipeline,
    pot_pipe: wgpu::ComputePipeline,
    int_pipe: wgpu::ComputePipeline,
    pack_pipe: wgpu::ComputePipeline,
    pack_bgl: wgpu::BindGroupLayout,
    restrict_pipe: wgpu::ComputePipeline,
    restrict_bgl: wgpu::BindGroupLayout,
    restrict_pairs: Vec<GpuRestrictPair>,
    imp_weights_pipe: wgpu::ComputePipeline,
    imp_inject_pipe: wgpu::ComputePipeline,
    imp_bgl: wgpu::BindGroupLayout,
    imp_u_buf: wgpu::Buffer,
    harm_reduce_pipe: wgpu::ComputePipeline,
    harm_finalize_pipe: wgpu::ComputePipeline,
    harm_bgl: wgpu::BindGroupLayout,
    harm_u_buf: wgpu::Buffer,
    harm_out_buf: wgpu::Buffer,
}

impl GpuBrickPyramid {
    /// Uploads all loaded octaves from a CPU `BrickPyramid` into sparse GPU brick buffers.
    pub fn from_pyramid(gpu: &GpuContext, pyramid: &BrickPyramid) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("phasis_pyramid_compute_wgsl"),
                source: wgpu::ShaderSource::Wgsl(PYRAMID_COMPUTE_WGSL.into()),
            });

        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("phasis_pyramid_compute_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("phasis_pyramid_compute_layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });

        let halo_pipe = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("phasis_fill_brick_halos"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("fill_brick_halos"),
                compilation_options: Default::default(),
                cache: None,
            });
        let pot_pipe = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("phasis_compute_brick_potentials"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("compute_brick_potentials"),
                compilation_options: Default::default(),
                cache: None,
            });
        let int_pipe = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("phasis_integrate_brick_step"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("integrate_brick_step"),
                compilation_options: Default::default(),
                cache: None,
            });

        let pack_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("phasis_pack_atlas_wgsl"),
                source: wgpu::ShaderSource::Wgsl(PACK_ATLAS_WGSL.into()),
            });
        let pack_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("phasis_pack_atlas_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let pack_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("phasis_pack_atlas_layout"),
                bind_group_layouts: &[Some(&pack_bgl)],
                immediate_size: 0,
            });
        let pack_pipe = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("phasis_pack_atlas_voxels"),
                layout: Some(&pack_layout),
                module: &pack_shader,
                entry_point: Some("pack_atlas_voxels"),
                compilation_options: Default::default(),
                cache: None,
            });

        let ops_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("phasis_pyramid_ops_wgsl"),
                source: wgpu::ShaderSource::Wgsl(PYRAMID_OPS_WGSL.into()),
            });

        let restrict_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("phasis_restrict_bgl"),
                entries: &[
                    bgl_uniform(0),
                    bgl_storage_ro(1),
                    bgl_storage_ro(2),
                    bgl_storage_rw(3),
                ],
            });
        let restrict_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("phasis_restrict_layout"),
                bind_group_layouts: &[Some(&restrict_bgl)],
                immediate_size: 0,
            });
        let restrict_pipe = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("phasis_restrict_child_to_parent"),
                layout: Some(&restrict_layout),
                module: &ops_shader,
                entry_point: Some("restrict_child_to_parent"),
                compilation_options: Default::default(),
                cache: None,
            });

        let imp_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("phasis_impulse_bgl"),
                entries: &[
                    bgl_uniform(0),
                    bgl_storage_ro(1),
                    bgl_storage_ro(2),
                    bgl_storage_rw(3),
                    bgl_storage_rw(4),
                    bgl_storage_rw(5),
                ],
            });
        let imp_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("phasis_impulse_layout"),
                bind_group_layouts: &[Some(&imp_bgl)],
                immediate_size: 0,
            });
        let imp_weights_pipe =
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("phasis_impulse_brick_weights"),
                    layout: Some(&imp_layout),
                    module: &ops_shader,
                    entry_point: Some("impulse_brick_weights"),
                    compilation_options: Default::default(),
                    cache: None,
                });
        let imp_inject_pipe = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("phasis_inject_impulse_phase"),
                layout: Some(&imp_layout),
                module: &ops_shader,
                entry_point: Some("inject_impulse_phase"),
                compilation_options: Default::default(),
                cache: None,
            });
        let imp_u_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_impulse_uniforms"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let harm_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("phasis_harmonic_bgl"),
                entries: &[
                    bgl_uniform(0),
                    bgl_storage_ro(1),
                    bgl_storage_ro(2),
                    bgl_storage_rw(3),
                    bgl_storage_rw(4),
                ],
            });
        let harm_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("phasis_harmonic_layout"),
                bind_group_layouts: &[Some(&harm_bgl)],
                immediate_size: 0,
            });
        let harm_reduce_pipe =
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("phasis_reduce_harmonic_bricks"),
                    layout: Some(&harm_layout),
                    module: &ops_shader,
                    entry_point: Some("reduce_harmonic_bricks"),
                    compilation_options: Default::default(),
                    cache: None,
                });
        let harm_finalize_pipe =
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("phasis_finalize_harmonic_stats"),
                    layout: Some(&harm_layout),
                    module: &ops_shader,
                    entry_point: Some("finalize_harmonic_stats"),
                    compilation_options: Default::default(),
                    cache: None,
                });
        let harm_u_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_harmonic_uniforms"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let harm_out_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_harmonic_stats_out"),
            size: HARMONIC_STATS_BYTES as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Group loaded bricks by octave `layer` using `pyramid.bricks` (pub field).
        let mut by_layer: HashMap<u8, Vec<BrickKey>> = HashMap::new();
        for &key in pyramid.bricks.keys() {
            by_layer.entry(key.layer).or_default().push(key);
        }
        let mut layer_ids: Vec<u8> = by_layer.keys().copied().collect();
        layer_ids.sort_unstable();

        let mut layers = Vec::with_capacity(layer_ids.len());
        for layer in layer_ids {
            let mut keys = by_layer.remove(&layer).unwrap();
            keys.sort_by_key(|k| k.brick_xyz);
            let gpu_layer = build_gpu_layer(gpu, &bgl, pyramid, layer, keys);
            layers.push(gpu_layer);
        }

        // Precompute child -> parent octant restriction links between adjacent loaded octaves.
        let mut restrict_pairs = Vec::new();
        for ci in 0..layers.len() {
            let child_layer = layers[ci].layer;
            let parent_layer = child_layer.saturating_add(1);
            let Some(pi) = layers.iter().position(|l| l.layer == parent_layer) else {
                continue;
            };
            let p_map: HashMap<BrickKey, u32> = layers[pi]
                .keys
                .iter()
                .enumerate()
                .map(|(idx, &k)| (k, idx as u32))
                .collect();
            let mut link_bytes = Vec::new();
            let mut num_links = 0u32;
            for (c_idx, &ckey) in layers[ci].keys.iter().enumerate() {
                let pkey = ckey.parent();
                if let Some(&p_idx) = p_map.get(&pkey) {
                    let oct = ckey.child_octant_in_parent();
                    let oct_yz = (oct[1] as u32) | ((oct[2] as u32) << 8);
                    for v in [c_idx as u32, p_idx, oct[0] as u32, oct_yz] {
                        link_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    num_links += 1;
                }
            }
            if num_links > 0 {
                let info_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("phasis_restrict_info"),
                    size: 16,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut info_b = Vec::with_capacity(16);
                for v in [num_links, 0u32, 0u32, 0u32] {
                    info_b.extend_from_slice(&v.to_le_bytes());
                }
                gpu.queue.write_buffer(&info_buf, 0, &info_b);

                let links_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("phasis_restrict_links"),
                    size: link_bytes.len() as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                gpu.queue.write_buffer(&links_buf, 0, &link_bytes);
                restrict_pairs.push(GpuRestrictPair {
                    child_layer,
                    parent_layer,
                    num_links,
                    info_buf,
                    links_buf,
                });
            }
        }

        Self {
            layers,
            halo_pipe,
            pot_pipe,
            int_pipe,
            pack_pipe,
            pack_bgl,
            restrict_pipe,
            restrict_bgl,
            restrict_pairs,
            imp_weights_pipe,
            imp_inject_pipe,
            imp_bgl,
            imp_u_buf,
            harm_reduce_pipe,
            harm_finalize_pipe,
            harm_bgl,
            harm_u_buf,
            harm_out_buf,
        }
    }

    /// Steps a specific octave `layer` on GPU by `steps` conservative ticks of size `dt`.
    pub fn step_layer_n(&mut self, gpu: &GpuContext, layer: u8, steps: u32, dt: f32) {
        if steps == 0 {
            return;
        }
        let Some(gl) = self.layers.iter_mut().find(|l| l.layer == layer) else {
            return;
        };
        let n = gl.keys.len() as u32;
        if n == 0 {
            return;
        }

        let params_bytes = pack_brick_sim_params(n, gl.layer, gl.tick, dt, &gl.program);
        gpu.queue.write_buffer(&gl.params_buf, 0, &params_bytes);

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phasis_brick_step_n_enc"),
            });

        for _ in 0..steps {
            let bg = if gl.current_is_a {
                &gl.bg_a_to_b
            } else {
                &gl.bg_b_to_a
            };
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phasis_brick_halos_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.halo_pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(3, 3, 3 * n);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phasis_brick_potentials_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pot_pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(2, 2, 2 * n);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phasis_brick_integrate_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.int_pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(2, 2, 2 * n);
            }
            gl.current_is_a = !gl.current_is_a;
            gl.tick += 1;
        }

        gpu.queue.submit([enc.finish()]);
    }

    /// Steps all loaded octaves on GPU with Berger-Oliger `dt_k = dt_base * 2^k` cadence
    /// (finer layers take `2^(max_layer - layer)` substeps per macro step), then runs bottom-up
    /// GPU cross-octave restriction (`k -> k+1`) so parent octants stay synchronized with zero CPU readback.
    pub fn step_all_layers(&mut self, gpu: &GpuContext, dt_base: f32) {
        let max_layer = self.layers.iter().map(|l| l.layer).max().unwrap_or(0);
        let layer_ids: Vec<u8> = self.layers.iter().map(|l| l.layer).collect();
        for layer in layer_ids {
            let substeps = 1u32 << (max_layer.saturating_sub(layer).min(2));
            let dt_k = dt_base * (1u32 << layer.min(4)) as f32;
            self.step_layer_n(gpu, layer, substeps, dt_k);
        }
        self.restrict_all_to_parents(gpu);
    }

    /// Dispatches exact `2x2x2 -> 1` GPU cross-octave restriction bottom-up (`0 -> 1`, `1 -> 2`, ...)
    /// matching CPU `graduate_octant` (channels, energy, charge, momentum, circular phase, and intensive `sigma`)
    /// directly in GPU buffers with zero CPU readback.
    pub fn restrict_all_to_parents(&mut self, gpu: &GpuContext) {
        if self.restrict_pairs.is_empty() {
            return;
        }
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phasis_restrict_all_enc"),
            });

        for pair in &self.restrict_pairs {
            let Some(child) = self.layers.iter().find(|l| l.layer == pair.child_layer) else {
                continue;
            };
            let Some(parent) = self.layers.iter().find(|l| l.layer == pair.parent_layer) else {
                continue;
            };
            let child_buf = if child.current_is_a {
                &child.core_a
            } else {
                &child.core_b
            };
            let parent_buf = if parent.current_is_a {
                &parent.core_a
            } else {
                &parent.core_b
            };
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phasis_restrict_bg"),
                layout: &self.restrict_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: pair.info_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pair.links_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: child_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: parent_buf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("phasis_restrict_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.restrict_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, pair.num_links);
        }

        gpu.queue.submit([enc.finish()]);
    }

    /// Applies an atomics-free exact zero-sum impulse/phase perturbation directly on GPU for `layer`
    /// (zero CPU readback, matching `BrickPyramid::apply_impulse_phase` term-for-term).
    pub fn inject_impulse_phase(
        &mut self,
        gpu: &GpuContext,
        layer: u8,
        spec: &ImpulsePhaseSpec,
    ) {
        let Some(gl) = self.layers.iter().find(|l| l.layer == layer) else {
            return;
        };
        let n = gl.keys.len() as u32;
        if n == 0 {
            return;
        }
        let active_core = if gl.current_is_a {
            &gl.core_a
        } else {
            &gl.core_b
        };

        let mut u_bytes = Vec::with_capacity(64);
        let f_vals: [f32; 12] = [
            spec.world_center[0] as f32,
            spec.world_center[1] as f32,
            spec.world_center[2] as f32,
            spec.radius.max(2.0) as f32,
            spec.momentum_impulse[0] as f32,
            spec.momentum_impulse[1] as f32,
            spec.momentum_impulse[2] as f32,
            spec.charge_dipole as f32,
            spec.phase_target as f32,
            spec.phase_strength.clamp(0.0, 1.0) as f32,
            spec.energy_delta.max(0.0) as f32,
            0.0,
        ];
        for v in f_vals {
            u_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in [n, 0u32, 0u32, 0u32] {
            u_bytes.extend_from_slice(&v.to_le_bytes());
        }
        gpu.queue.write_buffer(&self.imp_u_buf, 0, &u_bytes);

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phasis_impulse_bg"),
            layout: &self.imp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.imp_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gl.origins_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gl.leaf_bits.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: gl.imp_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: active_core.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: gl.ledger_net.as_entire_binding(),
                },
            ],
        });

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phasis_impulse_enc"),
            });
        {
            let mut p1 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("phasis_impulse_weights_pass"),
                timestamp_writes: None,
            });
            p1.set_pipeline(&self.imp_weights_pipe);
            p1.set_bind_group(0, &bg, &[]);
            p1.dispatch_workgroups(n, 1, 1);
        }
        {
            let mut p2 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("phasis_impulse_inject_pass"),
                timestamp_writes: None,
            });
            p2.set_pipeline(&self.imp_inject_pipe);
            p2.set_bind_group(0, &bg, &[]);
            p2.dispatch_workgroups(2, 2, 2 * n);
        }
        gpu.queue.submit([enc.finish()]);
    }

    /// Runs a 2-stage GPU workgroup reduction over `layer` and reads back **only 64 bytes**
    /// (`HarmonicStats`), matching `BrickPyramid::harmonic_stats(layer)`.
    pub fn reduce_harmonic_stats(&self, gpu: &GpuContext, layer: u8) -> HarmonicStats {
        let Some(gl) = self.layers.iter().find(|l| l.layer == layer) else {
            return HarmonicStats {
                channel_shares: [0.25; N_CHANNELS],
                harmonic_bands: [0.25; 4],
                ..Default::default()
            };
        };
        let n = gl.keys.len() as u32;
        if n == 0 {
            return HarmonicStats {
                channel_shares: [0.25; N_CHANNELS],
                harmonic_bands: [0.25; 4],
                ..Default::default()
            };
        }
        let active_core = if gl.current_is_a {
            &gl.core_a
        } else {
            &gl.core_b
        };

        let mut u_bytes = Vec::with_capacity(32);
        for v in [
            gl.min_cell_origin[0],
            gl.min_cell_origin[1],
            gl.min_cell_origin[2],
            n as i32,
        ] {
            u_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in [gl.span_cells[0], gl.span_cells[1], gl.span_cells[2], 0.0_f32] {
            u_bytes.extend_from_slice(&v.to_le_bytes());
        }
        gpu.queue.write_buffer(&self.harm_u_buf, 0, &u_bytes);

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phasis_harmonic_bg"),
            layout: &self.harm_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.harm_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gl.origins_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: active_core.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: gl.harm_partials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.harm_out_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phasis_harmonic_enc"),
            });
        {
            let mut p1 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("phasis_harmonic_reduce_pass"),
                timestamp_writes: None,
            });
            p1.set_pipeline(&self.harm_reduce_pipe);
            p1.set_bind_group(0, &bg, &[]);
            p1.dispatch_workgroups(n, 1, 1);
        }
        {
            let mut p2 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("phasis_harmonic_finalize_pass"),
                timestamp_writes: None,
            });
            p2.set_pipeline(&self.harm_finalize_pipe);
            p2.set_bind_group(0, &bg, &[]);
            p2.dispatch_workgroups(1, 1, 1);
        }
        gpu.queue.submit([enc.finish()]);

        let raw = read_buffer_bytes(gpu, &self.harm_out_buf, HARMONIC_STATS_BYTES as u64);
        let mut arr = [0u8; HARMONIC_STATS_BYTES];
        arr.copy_from_slice(&raw[..HARMONIC_STATS_BYTES]);
        HarmonicStats::from_le_bytes(&arr)
    }

    /// Refreshes halos for every layer and packs all bricks directly into an existing `atlas`
    /// in place (zero per-frame GPU buffer allocation when brick count stays within capacity).
    pub fn pack_into_atlas(
        &self,
        gpu: &GpuContext,
        atlas: &mut GpuBrickAtlas,
        view_origin: [f64; 3],
    ) {
        let mut entries_meta = Vec::new();
        for gl in &self.layers {
            let voxel_size = (1u64 << gl.layer) as f32;
            let span = voxel_size * BRICK_DIM as f32;
            for &key in &gl.keys {
                entries_meta.push((
                    [
                        key.brick_xyz[0] as f32 * span,
                        key.brick_xyz[1] as f32 * span,
                        key.brick_xyz[2] as f32 * span,
                    ],
                    voxel_size,
                    u32::from(gl.layer),
                    gl.layer > 0,
                ));
            }
        }
        atlas.update_meta(gpu, view_origin, &entries_meta);
        if entries_meta.is_empty() {
            return;
        }

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phasis_pack_gpu_atlas_enc"),
            });

        let mut slot_offset = 0u32;
        for gl in &self.layers {
            let n = gl.keys.len() as u32;
            if n == 0 {
                continue;
            }
            let bg = if gl.current_is_a {
                &gl.bg_a_to_b
            } else {
                &gl.bg_b_to_a
            };
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phasis_refresh_halos_for_atlas"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.halo_pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(3, 3, 3 * n);
            }

            let mut info_bytes = Vec::with_capacity(16);
            for v in [n, slot_offset, 0u32, 0u32] {
                info_bytes.extend_from_slice(&v.to_le_bytes());
            }
            gpu.queue.write_buffer(&gl.pack_info_buf, 0, &info_bytes);

            let pack_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phasis_pack_atlas_bg"),
                layout: &self.pack_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: gl.pack_info_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: gl.padded_pool.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: atlas.pool_buffer().as_entire_binding(),
                    },
                ],
            });
            let total_voxels = n * PADDED_BRICK_VOXELS as u32;
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phasis_pack_atlas_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pack_pipe);
                pass.set_bind_group(0, &pack_bg, &[]);
                pass.dispatch_workgroups(total_voxels.div_ceil(64), 1, 1);
            }
            slot_offset += n;
        }
        gpu.queue.submit([enc.finish()]);
    }

    /// Allocates a new `GpuBrickAtlas` and packs all bricks directly on GPU (zero CPU cell readback).
    pub fn build_gpu_atlas(&self, gpu: &GpuContext, view_origin: [f64; 3]) -> GpuBrickAtlas {
        let mut atlas = GpuBrickAtlas::allocate_empty(gpu, view_origin, &[]);
        self.pack_into_atlas(gpu, &mut atlas, view_origin);
        atlas
    }

    /// Reads back conserved totals from GPU for `layer` (including closed energy `energy - ledger_net`).
    pub fn layer_totals(&self, gpu: &GpuContext, layer: u8) -> GpuBrickTotals {
        let Some(gl) = self.layers.iter().find(|l| l.layer == layer) else {
            return GpuBrickTotals::default();
        };
        let total_cells = gl.keys.len() * BRICK_CELLS;
        let active_buf = if gl.current_is_a {
            &gl.core_a
        } else {
            &gl.core_b
        };
        let cell_bytes = read_buffer_bytes(gpu, active_buf, (total_cells * GPU_CELL_BYTES) as u64);
        let ledger_bytes = read_buffer_bytes(gpu, &gl.ledger_net, (total_cells * 4) as u64);

        let mut totals = GpuBrickTotals::default();
        let mut ledger_sum = 0.0_f64;
        for (i, chunk) in cell_bytes.chunks_exact(GPU_CELL_BYTES).enumerate() {
            let gc = GpuCell::from_le_bytes(chunk);
            for c in 0..N_CHANNELS {
                totals.channels[c] += f64::from(gc.channels[c]);
            }
            totals.mass += f64::from(gc.channels[0])
                + f64::from(gc.channels[1])
                + f64::from(gc.channels[2])
                + f64::from(gc.channels[3]);
            for a in 0..3 {
                totals.momentum[a] += f64::from(gc.momentum_density[a]);
            }
            totals.energy += f64::from(gc.kinematics[0]);
            totals.charge += f64::from(gc.kinematics[1]);
            let l_off = i * 4;
            let l_val = f32::from_le_bytes([
                ledger_bytes[l_off],
                ledger_bytes[l_off + 1],
                ledger_bytes[l_off + 2],
                ledger_bytes[l_off + 3],
            ]);
            ledger_sum += f64::from(l_val);
        }
        totals.closed_energy = totals.energy - ledger_sum;
        totals
    }

    /// Reads back raw `GpuCell` values for every loaded brick cell at `layer` (including `sigma`).
    pub fn download_layer_cells(&self, gpu: &GpuContext, layer: u8) -> Vec<GpuCell> {
        let Some(gl) = self.layers.iter().find(|l| l.layer == layer) else {
            return Vec::new();
        };
        let total_cells = gl.keys.len() * BRICK_CELLS;
        if total_cells == 0 {
            return Vec::new();
        }
        let active_buf = if gl.current_is_a {
            &gl.core_a
        } else {
            &gl.core_b
        };
        let bytes = read_buffer_bytes(gpu, active_buf, (total_cells * GPU_CELL_BYTES) as u64);
        bytes
            .chunks_exact(GPU_CELL_BYTES)
            .map(GpuCell::from_le_bytes)
            .collect()
    }

    /// Downloads GPU brick state back into a CPU `BrickPyramid`.
    pub fn download_to_pyramid(&self, gpu: &GpuContext, pyramid: &mut BrickPyramid) {
        let inv_phase_scale = (u32::MAX as f64 + 1.0) / TAU;
        for gl in &self.layers {
            let total_cells = gl.keys.len() * BRICK_CELLS;
            if total_cells == 0 {
                continue;
            }
            let active_buf = if gl.current_is_a {
                &gl.core_a
            } else {
                &gl.core_b
            };
            let cell_bytes =
                read_buffer_bytes(gpu, active_buf, (total_cells * GPU_CELL_BYTES) as u64);
            let quanta_unit = CellQuanta::quanta_unit_f64(gl.layer);

            for (bi, &key) in gl.keys.iter().enumerate() {
                let brick = pyramid.ensure_brick(key);
                let base_off = bi * BRICK_CELLS * GPU_CELL_BYTES;
                for lidx in 0..BRICK_CELLS {
                    let off = base_off + lidx * GPU_CELL_BYTES;
                    let gc = GpuCell::from_le_bytes(&cell_bytes[off..off + GPU_CELL_BYTES]);
                    brick.cells[lidx] = CellQuanta {
                        channels: [
                            (f64::from(gc.channels[0]) * quanta_unit).round().max(0.0) as i64,
                            (f64::from(gc.channels[1]) * quanta_unit).round().max(0.0) as i64,
                            (f64::from(gc.channels[2]) * quanta_unit).round().max(0.0) as i64,
                            (f64::from(gc.channels[3]) * quanta_unit).round().max(0.0) as i64,
                        ],
                        momentum: [
                            (f64::from(gc.momentum_density[0]) * quanta_unit).round() as i64,
                            (f64::from(gc.momentum_density[1]) * quanta_unit).round() as i64,
                            (f64::from(gc.momentum_density[2]) * quanta_unit).round() as i64,
                        ],
                        energy: (f64::from(gc.kinematics[0]) * quanta_unit)
                            .round()
                            .max(0.0) as i64,
                        charge: (f64::from(gc.kinematics[1]) * quanta_unit).round() as i64,
                        phase_q: (f64::from(gc.kinematics[2]).rem_euclid(TAU) * inv_phase_scale)
                            .floor() as u32,
                        flags: 0,
                    };
                }
                brick.dirty = true;
            }
        }
    }

    /// Helper for building a CPU-synced `GpuBrickAtlas` after stepping on GPU.
    pub fn sync_and_upload_atlas(
        &self,
        gpu: &GpuContext,
        pyramid: &mut BrickPyramid,
        window: &ObserverWindow,
    ) -> GpuBrickAtlas {
        self.download_to_pyramid(gpu, pyramid);
        GpuBrickAtlas::from_pyramid(gpu, pyramid, window)
    }
}

fn build_gpu_layer(
    gpu: &GpuContext,
    bgl: &wgpu::BindGroupLayout,
    pyramid: &BrickPyramid,
    layer: u8,
    keys: Vec<BrickKey>,
) -> GpuBrickLayer {
    let n = keys.len();
    let key_to_idx: HashMap<[i64; 3], i32> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| (k.brick_xyz, i as i32))
        .collect();

    let mut meta_bytes = Vec::with_capacity(n * BRICK_META_BYTES);
    let mut core_bytes = Vec::with_capacity(n * BRICK_CELLS * GPU_CELL_BYTES);
    let mut leaf_bytes = Vec::with_capacity(n * 16 * 4);

    let inv_unit = 1.0 / CellQuanta::quanta_unit_f64(layer);
    let phase_scale = TAU / (u32::MAX as f64 + 1.0);

    for &key in &keys {
        let mut nb = [-1_i32; 28];
        for dbz in -1_i64..=1 {
            for dby in -1_i64..=1 {
                for dbx in -1_i64..=1 {
                    let slot = ((dbz + 1) * 9 + (dby + 1) * 3 + (dbx + 1)) as usize;
                    let q = [
                        key.brick_xyz[0] + dbx,
                        key.brick_xyz[1] + dby,
                        key.brick_xyz[2] + dbz,
                    ];
                    if let Some(&idx) = key_to_idx.get(&q) {
                        nb[slot] = idx;
                    }
                }
            }
        }
        let mut face_mask = 0u32;
        if nb[12] >= 0 {
            face_mask |= 1;
        }
        if nb[14] >= 0 {
            face_mask |= 2;
        }
        if nb[10] >= 0 {
            face_mask |= 4;
        }
        if nb[16] >= 0 {
            face_mask |= 8;
        }
        if nb[4] >= 0 {
            face_mask |= 16;
        }
        if nb[22] >= 0 {
            face_mask |= 32;
        }

        for v in nb {
            meta_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let bounded_neumann = u32::from(!pyramid.auto_expand_frontier);
        for v in [face_mask, bounded_neumann, 0u32, 0u32] {
            meta_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let brick = &pyramid.bricks[&key];
        let origin = key.world_cell_origin();
        let mut words = [0u32; 16];
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let lidx = Brick::cell_index(lx, ly, lz);
                    let c = brick.cells[lidx];
                    let sigma = brick.subgrid_wavelets[lidx]
                        .as_ref()
                        .map_or(0.0_f32, |w| (w.l1_norm as f64 * inv_unit) as f32);
                    let u = [
                        (c.channels[0] as f64 * inv_unit) as f32,
                        (c.channels[1] as f64 * inv_unit) as f32,
                        (c.channels[2] as f64 * inv_unit) as f32,
                        (c.channels[3] as f64 * inv_unit) as f32,
                    ];
                    let gc = GpuCell {
                        channels: u,
                        kinematics: [
                            (c.energy as f64 * inv_unit) as f32,
                            (c.charge as f64 * inv_unit) as f32,
                            (c.phase_q as f64 * phase_scale) as f32,
                            sigma,
                        ],
                        momentum_density: [
                            (c.momentum[0] as f64 * inv_unit) as f32,
                            (c.momentum[1] as f64 * inv_unit) as f32,
                            (c.momentum[2] as f64 * inv_unit) as f32,
                            u[0] + u[1] + u[2] + u[3],
                        ],
                    };
                    gc.write_le_bytes(&mut core_bytes);

                    let w_xyz = [
                        origin[0] + lx as i64,
                        origin[1] + ly as i64,
                        origin[2] + lz as i64,
                    ];
                    if layer == 0 || !pyramid.is_cell_refined(layer, w_xyz) {
                        words[lidx >> 5] |= 1u32 << (lidx & 31);
                    }
                }
            }
        }
        for w in words {
            leaf_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    let kernel = pyramid.kernel_for_layer(layer);
    let program = pyramid.program_for_layer(layer);
    let params_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_params"),
        size: BRICK_SIM_PARAMS_BYTES as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(
        &params_buf,
        0,
        &pack_brick_sim_params(n as u32, layer, pyramid.tick, 1.0, &program),
    );

    let meta_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_meta"),
        size: meta_bytes.len().max(BRICK_META_BYTES) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&meta_buf, 0, &meta_bytes);

    let core_len = (n * BRICK_CELLS * GPU_CELL_BYTES).max(GPU_CELL_BYTES) as u64;
    let core_a = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_core_a"),
        size: core_len,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let core_b = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_core_b"),
        size: core_len,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&core_a, 0, &core_bytes);
    gpu.queue.write_buffer(&core_b, 0, &core_bytes);

    let padded_pool = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_padded_pool"),
        size: (n * PADDED_BRICK_VOXELS * GPU_CELL_BYTES).max(GPU_CELL_BYTES) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let core_pot = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_core_pot"),
        size: (n * BRICK_CELLS * GPU_POTENTIAL_BYTES).max(GPU_POTENTIAL_BYTES) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let ledger_net = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_ledger_net"),
        size: (n * BRICK_CELLS * 4).max(4) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let zeros = vec![0u8; n * BRICK_CELLS * 4];
    gpu.queue.write_buffer(&ledger_net, 0, &zeros);

    let leaf_bits = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_leaf_bits"),
        size: leaf_bytes.len().max(4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&leaf_bits, 0, &leaf_bytes);

    let mk_bg = |label: &str, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: padded_pool.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: core_pot.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: ledger_net.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: leaf_bits.as_entire_binding(),
                },
            ],
        })
    };

    let bg_a_to_b = mk_bg("phasis_brick_bg_ab", &core_a, &core_b);
    let bg_b_to_a = mk_bg("phasis_brick_bg_ba", &core_b, &core_a);

    let _ = BrickUploadEntry {
        world_min: [0.0; 3],
        voxel_size: 1.0,
        octave: 0,
        has_wavelet_sigma: false,
        padded_voxels: Vec::new(),
    };

    let pack_info_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_pack_info"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut origins_bytes = Vec::with_capacity(n.max(1) * 16);
    let mut min_c = [i32::MAX; 3];
    let mut max_c = [i32::MIN; 3];
    if keys.is_empty() {
        min_c = [0; 3];
        max_c = [1; 3];
        for _ in 0..4 {
            origins_bytes.extend_from_slice(&0i32.to_le_bytes());
        }
    } else {
        for &key in &keys {
            let o = key.world_cell_origin();
            let ox = o[0] as i32;
            let oy = o[1] as i32;
            let oz = o[2] as i32;
            min_c[0] = min_c[0].min(ox);
            min_c[1] = min_c[1].min(oy);
            min_c[2] = min_c[2].min(oz);
            max_c[0] = max_c[0].max(ox + BRICK_DIM as i32);
            max_c[1] = max_c[1].max(oy + BRICK_DIM as i32);
            max_c[2] = max_c[2].max(oz + BRICK_DIM as i32);
            for v in [ox, oy, oz, 0i32] {
                origins_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let span_cells = [
        (max_c[0] - min_c[0]).max(1) as f32,
        (max_c[1] - min_c[1]).max(1) as f32,
        (max_c[2] - min_c[2]).max(1) as f32,
    ];
    let origins_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_brick_origins"),
        size: origins_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&origins_buf, 0, &origins_bytes);

    let imp_weights_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_impulse_weights"),
        size: (n.max(1) * 8) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let harm_partials_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_harmonic_partials"),
        size: (n.max(1) * 80) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    GpuBrickLayer {
        layer,
        keys,
        kernel,
        program,
        tick: pyramid.tick,
        params_buf,
        meta_buf,
        core_a,
        core_b,
        padded_pool,
        core_pot,
        ledger_net,
        leaf_bits,
        pack_info_buf,
        origins_buf,
        imp_weights_buf,
        harm_partials_buf,
        min_cell_origin: min_c,
        span_cells,
        bg_a_to_b,
        bg_b_to_a,
        current_is_a: true,
    }
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Reusable headless GPU `2x2x2` brick probe runner (`auto_expand_frontier = false`) that
/// evaluates arbitrary [`KernelProgram`] candidates without reallocating GPU pipelines or buffers.
pub struct GpuProbeRunner {
    gpu_pyr: GpuBrickPyramid,
    keys: Vec<BrickKey>,
}

impl GpuProbeRunner {
    /// Allocates persistent `2x2x2` (`[0,0,0]..=[1,1,1]`) sparse brick compute pipelines and buffers once.
    pub fn new(gpu: &GpuContext) -> Self {
        let mut template = BrickPyramid::with_program(
            1,
            KernelProgram::from_kernel(&LocalKernel::coherent_default()),
            false,
        );
        template.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 1, 0.50, 0.15);
        let gpu_pyr = GpuBrickPyramid::from_pyramid(gpu, &template);
        let keys = gpu_pyr
            .layers
            .first()
            .map(|l| l.keys.clone())
            .unwrap_or_default();
        Self { gpu_pyr, keys }
    }

    /// Seeds a deterministic `2x2x2` probe (`16^3` cells), steps `steps` ticks on GPU using
    /// `program` (zero pipeline/buffer reallocation), and downloads the evolved [`BrickPyramid`].
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        gpu: &GpuContext,
        program: &KernelProgram,
        seed: u64,
        mean_density: f64,
        amplitude: f64,
        steps: u32,
        dt: f32,
    ) -> BrickPyramid {
        let mut pyr = BrickPyramid::with_program(seed, *program, false);
        pyr.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], seed, mean_density, amplitude);
        self.evaluate_pyramid(gpu, &pyr, steps, dt)
    }

    /// Uploads cells and `program_for_layer(0)` from `initial` (must contain bricks `[0,0,0]..=[1,1,1]`),
    /// runs `steps` ticks on GPU in-place, and returns the evolved clone.
    pub fn evaluate_pyramid(
        &mut self,
        gpu: &GpuContext,
        initial: &BrickPyramid,
        steps: u32,
        dt: f32,
    ) -> BrickPyramid {
        let mut out = initial.clone();
        let prog = initial.program_for_layer(0);
        let inv_unit = 1.0 / (phasis::QUANTA_SCALE as f64);
        let phase_scale = TAU / (u32::MAX as f64 + 1.0);

        let mut core_bytes = Vec::with_capacity(self.keys.len() * BRICK_CELLS * GPU_CELL_BYTES);
        for &key in &self.keys {
            let brick = &initial.bricks[&key];
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let lidx = Brick::cell_index(lx, ly, lz);
                        let c = brick.cells[lidx];
                        let sigma = brick.subgrid_wavelets[lidx]
                            .as_ref()
                            .map_or(0.0_f32, |w| (w.l1_norm as f64 * inv_unit) as f32);
                        let u = [
                            (c.channels[0] as f64 * inv_unit) as f32,
                            (c.channels[1] as f64 * inv_unit) as f32,
                            (c.channels[2] as f64 * inv_unit) as f32,
                            (c.channels[3] as f64 * inv_unit) as f32,
                        ];
                        let gc = GpuCell {
                            channels: u,
                            kinematics: [
                                (c.energy as f64 * inv_unit) as f32,
                                (c.charge as f64 * inv_unit) as f32,
                                (c.phase_q as f64 * phase_scale) as f32,
                                sigma,
                            ],
                            momentum_density: [
                                (c.momentum[0] as f64 * inv_unit) as f32,
                                (c.momentum[1] as f64 * inv_unit) as f32,
                                (c.momentum[2] as f64 * inv_unit) as f32,
                                u[0] + u[1] + u[2] + u[3],
                            ],
                        };
                        gc.write_le_bytes(&mut core_bytes);
                    }
                }
            }
        }

        if let Some(gl) = self.gpu_pyr.layers.first_mut() {
            gl.program = prog;
            gl.kernel = prog.to_approx_kernel();
            gl.tick = initial.tick;
            gl.current_is_a = true;
            gpu.queue.write_buffer(&gl.core_a, 0, &core_bytes);
            gpu.queue.write_buffer(&gl.core_b, 0, &core_bytes);
            let zeros = vec![0u8; self.keys.len() * BRICK_CELLS * 4];
            gpu.queue.write_buffer(&gl.ledger_net, 0, &zeros);
        }

        self.gpu_pyr.step_layer_n(gpu, 0, steps, dt);
        self.gpu_pyr.download_to_pyramid(gpu, &mut out);
        out
    }
}

pub(crate) fn pack_brick_sim_params(
    num_bricks: u32,
    layer: u8,
    tick: u64,
    dt: f32,
    p: &KernelProgram,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(BRICK_SIM_PARAMS_BYTES);
    // Slot 0: dims_tick (u32 x 4)
    for v in [num_bricks, u32::from(layer), 0u32, tick as u32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let has_shell1 = if p.shell_mid_matrix != [[0.0; N_CHANNELS]; N_CHANNELS] {
        1.0_f32
    } else {
        0.0_f32
    };
    let mut cross_pot = [[0.0_f32; 4]; 4];
    let mut cross_adv = [[0.0_f32; 4]; 4];
    let mut shell_mid = [[0.0_f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            cross_pot[r][c] = p.cross_potential[r][c] as f32;
            cross_adv[r][c] = p.cross_advection[r][c] as f32;
            shell_mid[r][c] = p.shell_mid_matrix[r][c] as f32;
        }
    }
    // Slots 1..27: 26 x vec4<f32>
    let f_vecs: [[f32; 4]; 26] = [
        [
            dt,
            p.propagation_speed as f32,
            p.mobility as f32,
            p.poly_tot[3] as f32,
        ],
        [
            p.stiff_tot as f32,
            p.transport_rate as f32,
            p.phase_coupling as f32,
            p.variance_dissipation as f32,
        ],
        [p.advection_coupling as f32, p.active_stress as f32, 1.0, 0.0],
        [
            p.channel_mobility_scale[0] as f32,
            p.channel_mobility_scale[1] as f32,
            p.channel_mobility_scale[2] as f32,
            p.channel_mobility_scale[3] as f32,
        ],
        [
            p.poly_dev_cub[0] as f32,
            p.poly_dev_cub[1] as f32,
            p.poly_dev_cub[2] as f32,
            p.poly_dev_cub[3] as f32,
        ],
        [
            p.channel_stiffness_scale[0] as f32,
            p.channel_stiffness_scale[1] as f32,
            p.channel_stiffness_scale[2] as f32,
            p.channel_stiffness_scale[3] as f32,
        ],
        cross_pot[0],
        cross_pot[1],
        cross_pot[2],
        cross_pot[3],
        cross_adv[0],
        cross_adv[1],
        cross_adv[2],
        cross_adv[3],
        [
            p.yield_stress_coeff as f32,
            p.viscosity_coeff as f32,
            p.anisotropy_coeff as f32,
            0.0,
        ],
        [
            p.shell_core_repulsion as f32,
            p.shell_outer_ring as f32,
            has_shell1,
            0.0,
        ],
        shell_mid[0],
        shell_mid[1],
        shell_mid[2],
        shell_mid[3],
        [
            0.0,
            p.phi_in_rate as f32,
            p.dissipation_rate as f32,
            p.admittance_coupling as f32,
        ],
        // Slot 22: poly_tot
        [
            p.poly_tot[0] as f32,
            p.poly_tot[1] as f32,
            p.poly_tot[2] as f32,
            p.poly_tot[3] as f32,
        ],
        // Slot 23: poly_dev_lin
        [
            p.poly_dev_lin[0] as f32,
            p.poly_dev_lin[1] as f32,
            p.poly_dev_lin[2] as f32,
            p.poly_dev_lin[3] as f32,
        ],
        // Slot 24: poly_dev_cub
        [
            p.poly_dev_cub[0] as f32,
            p.poly_dev_cub[1] as f32,
            p.poly_dev_cub[2] as f32,
            p.poly_dev_cub[3] as f32,
        ],
        // Slot 25: shell_outer_diag
        [
            p.shell_outer_diag[0] as f32,
            p.shell_outer_diag[1] as f32,
            p.shell_outer_diag[2] as f32,
            p.shell_outer_diag[3] as f32,
        ],
        // Slot 26: extra_scalars (osmotic_threshold, 0, 0, 0)
        [p.osmotic_threshold as f32, 0.0, 0.0, 0.0],
    ];
    for vec4 in f_vecs {
        for v in vec4 {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    // Slots 27..35: rxn_meta_0..7 (u32 x 4)
    for r in 0..MAX_REACTIONS {
        let rxn = p.reactions[r];
        let meta = [
            u32::from(rxn.src_ch),
            u32::from(rxn.dst_ch),
            u32::from(rxn.catalyst_ch),
            u32::from(rxn.inhibitor_ch) | (u32::from(rxn.gate_mode) << 8),
        ];
        for v in meta {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    // Slots 35..43: rxn_vals_0..7 (f32 x 4)
    for r in 0..MAX_REACTIONS {
        let rxn = p.reactions[r];
        let vals = [
            rxn.rate as f32,
            0.0_f32,
            rxn.cat_threshold as f32,
            rxn.inh_threshold as f32,
        ];
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), BRICK_SIM_PARAMS_BYTES);
    out
}
