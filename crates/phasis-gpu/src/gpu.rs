//! Minimal wgpu 30 device bootstrap, window surface wrapper, and headless readback helpers.

use std::sync::Arc;
use winit::window::Window;

/// Initialized GPU device and command queue.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

/// Configured presentation surface bound to a native window.
pub struct WindowSurface {
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
}

fn create_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    // Primary native backends avoid unstable legacy GL enumeration on multi-GPU systems.
    desc.backends = wgpu::Backends::PRIMARY;
    wgpu::Instance::new(desc.with_env())
}

async fn open_adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
) -> Result<(wgpu::Adapter, GpuContext), String> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            ..Default::default()
        })
        .await
        .map_err(|e| format!("failed to acquire GPU adapter: {e}"))?;

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("phasis_gpu_device"),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .map_err(|e| format!("failed to request GPU device: {e}"))?;

    Ok((adapter, GpuContext { device, queue }))
}

/// Initializes a GPU context and presentation surface for an interactive window.
pub async fn init_window(window: Arc<Window>) -> Result<(GpuContext, WindowSurface), String> {
    let instance = create_instance();
    let surface = instance
        .create_surface(window.clone())
        .map_err(|e| format!("failed to create window surface: {e}"))?;
    let (adapter, gpu) = open_adapter(&instance, Some(&surface)).await?;
    let size = window.inner_size();
    let config = surface
        .get_default_config(&adapter, size.width.max(1), size.height.max(1))
        .ok_or_else(|| "window surface format unsupported by adapter".to_string())?;
    surface.configure(&gpu.device, &config);
    Ok((gpu, WindowSurface { surface, config }))
}

/// Initializes a headless GPU context for compute execution and offscreen rendering.
pub async fn init_headless() -> Result<GpuContext, String> {
    open_adapter(&create_instance(), None)
        .await
        .map(|(_, gpu)| gpu)
}

/// Synchronously reads back raw bytes from a GPU storage buffer.
pub fn read_buffer_bytes(gpu: &GpuContext, src: &wgpu::Buffer, byte_len: u64) -> Vec<u8> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_buffer_readback"),
        size: byte_len,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("phasis_buffer_readback_enc"),
        });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
    gpu.queue.submit([enc.finish()]);

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |res| res.expect("buffer map failed"));
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed");

    let bytes = slice
        .get_mapped_range()
        .expect("buffer mapped range")
        .to_vec();
    staging.unmap();
    bytes
}

/// Synchronously reads back an RGBA8 offscreen texture into tightly packed rows.
pub fn read_texture_rgba(
    gpu: &GpuContext,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let padded_row = (width * 4).div_ceil(256) * 256;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phasis_texture_readback"),
        size: u64::from(padded_row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("phasis_texture_readback_enc"),
        });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([enc.finish()]);

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |res| res.expect("texture map failed"));
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed");

    let data = slice
        .get_mapped_range()
        .expect("texture mapped range")
        .to_vec();
    staging.unmap();

    let row_bytes = (width * 4) as usize;
    let mut out = Vec::with_capacity(row_bytes * height as usize);
    for y in 0..height as usize {
        let start = y * padded_row as usize;
        out.extend_from_slice(&data[start..start + row_bytes]);
    }
    out
}

impl WindowSurface {
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(device, &self.config);
    }

    pub fn acquire(&mut self, device: &wgpu::Device) -> Option<wgpu::SurfaceTexture> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => Some(frame),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                self.surface.configure(device, &self.config);
                Some(frame)
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => None,
            _ => {
                self.surface.configure(device, &self.config);
                None
            }
        }
    }
}
