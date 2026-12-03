//! Native WebGPU interactive sparse brick-pyramid viewer and headless PNG capture CLI for Phasis.
//!
//! Usage:
//! - Interactive window: `cargo run --release [-- --cartridge <file.phasis>]`
//!   Controls: LMB drag orbit, Shift+LMB drag or IJKL/ArrowLeft/ArrowRight pan,
//!   Scroll or ArrowUp/ArrowDown/=/- continuous octave zoom, W/B toggle brick wireframe (OFF by default),
//!   1-8 regime select, Space pause/resume, [ / ] iso-threshold, R reseed.
//! - Headless shot:
//!   `cargo run --release -- --shot <out.png> [--cartridge <file.phasis>] [--mode pyramid|corridor] [--preset <name>] [--zoom <f32>] [--steps <u32>] [--pan x,y,z] [--wireframe] [--width <u32>] [--height <u32>] [--yaw <f32>] [--pitch <f32>] [--dist <f32>] [--seed <u64>] [--iso <f32>]`

use std::path::PathBuf;
use std::sync::Arc;

use phasis::{
    graduate_octant, Brick, BrickKey, BrickPyramid, CellQuanta, ImpulsePhaseSpec, KernelProgram,
    LayerIndex, LocalKernel, ObserverWindow, RulesetCartridge,
};
use phasis_gpu::{
    init_headless, init_window, write_png, GpuBrickAtlas, GpuBrickPyramid, GpuContext, OrbitCamera,
    PyramidRenderSettings, PyramidRenderer, WindowSurface,
};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, Modifiers, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewMode {
    Pyramid,
    Corridor,
}

impl ViewMode {
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "pyramid" => Ok(Self::Pyramid),
            "corridor" => Ok(Self::Corridor),
            other => Err(format!(
                "unknown --mode `{other}` (expected pyramid|corridor)"
            )),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Pyramid => "pyramid",
            Self::Corridor => "corridor",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preset {
    ActivatorInhibitor,
    AnisotropicViscoplastic,
    ExcitableWave,
    GliderShell,
    Coherent,
    Oscillating,
    Motile,
    Dividing,
}

impl Preset {
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "activator_inhibitor" | "activator" => Ok(Self::ActivatorInhibitor),
            "anisotropic_viscoplastic" | "viscoplastic" | "corridor" => {
                Ok(Self::AnisotropicViscoplastic)
            }
            "excitable_wave" | "excitable" => Ok(Self::ExcitableWave),
            "glider_shell" | "glider" => Ok(Self::GliderShell),
            "coherent" => Ok(Self::Coherent),
            "oscillating" => Ok(Self::Oscillating),
            "motile" => Ok(Self::Motile),
            "dividing" => Ok(Self::Dividing),
            other => Err(format!(
                "unknown preset `{other}` (expected activator_inhibitor|anisotropic_viscoplastic|excitable_wave|glider_shell|coherent|oscillating|motile|dividing)"
            )),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::ActivatorInhibitor => "activator_inhibitor",
            Self::AnisotropicViscoplastic => "anisotropic_viscoplastic",
            Self::ExcitableWave => "excitable_wave",
            Self::GliderShell => "glider_shell",
            Self::Coherent => "coherent",
            Self::Oscillating => "oscillating",
            Self::Motile => "motile",
            Self::Dividing => "dividing",
        }
    }

    fn kernel(self) -> LocalKernel {
        match self {
            Self::ActivatorInhibitor => LocalKernel::activator_inhibitor_default(),
            Self::AnisotropicViscoplastic => LocalKernel::anisotropic_viscoplastic_default(),
            Self::ExcitableWave => LocalKernel::excitable_wave_default(),
            Self::GliderShell => LocalKernel::glider_shell_default(),
            Self::Coherent => LocalKernel::coherent_default(),
            Self::Oscillating => LocalKernel::oscillating_default(),
            Self::Motile => LocalKernel::motile_default(),
            Self::Dividing => LocalKernel::dividing_default(),
        }
    }
}

struct CliArgs {
    shot: Option<PathBuf>,
    cartridge: Option<PathBuf>,
    mode: ViewMode,
    pan: [i64; 3],
    zoom: f32,
    steps: Option<u32>,
    preset: Option<Preset>,
    width: u32,
    height: u32,
    yaw: f32,
    pitch: f32,
    dist: Option<f32>,
    seed: u64,
    iso: Option<f32>,
    wireframe: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            shot: None,
            cartridge: None,
            mode: ViewMode::Pyramid,
            pan: [0, 0, 0],
            zoom: 0.0,
            steps: None,
            preset: None,
            width: 1440,
            height: 900,
            yaw: 0.62,
            pitch: 0.42,
            dist: None,
            seed: 42,
            iso: None,
            wireframe: false,
        }
    }
}

fn parse_i64_triple(s: &str) -> Result<[i64; 3], String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("expected x,y,z integer triple, got `{s}`"));
    }
    let x = parts[0]
        .trim()
        .parse::<i64>()
        .map_err(|e| format!("invalid pan x: {e}"))?;
    let y = parts[1]
        .trim()
        .parse::<i64>()
        .map_err(|e| format!("invalid pan y: {e}"))?;
    let z = parts[2]
        .trim()
        .parse::<i64>()
        .map_err(|e| format!("invalid pan z: {e}"))?;
    Ok([x, y, z])
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = CliArgs::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize, name: &str| -> Result<&str, String> {
            args.get(idx + 1)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "--shot" => {
                cfg.shot = Some(PathBuf::from(next(i, "--shot")?));
                i += 2;
            }
            "--cartridge" => {
                cfg.cartridge = Some(PathBuf::from(next(i, "--cartridge")?));
                i += 2;
            }
            "--mode" => {
                cfg.mode = ViewMode::from_str(next(i, "--mode")?)?;
                i += 2;
            }
            "--pan" => {
                cfg.pan = parse_i64_triple(next(i, "--pan")?)?;
                i += 2;
            }
            "--zoom" => {
                cfg.zoom = next(i, "--zoom")?
                    .parse()
                    .map_err(|e| format!("invalid --zoom: {e}"))?;
                i += 2;
            }
            "--steps" => {
                cfg.steps = Some(
                    next(i, "--steps")?
                        .parse()
                        .map_err(|e| format!("invalid --steps: {e}"))?,
                );
                i += 2;
            }
            "--preset" => {
                cfg.preset = Some(Preset::from_str(next(i, "--preset")?)?);
                i += 2;
            }
            "--width" => {
                cfg.width = next(i, "--width")?
                    .parse()
                    .map_err(|e| format!("invalid --width: {e}"))?;
                i += 2;
            }
            "--height" => {
                cfg.height = next(i, "--height")?
                    .parse()
                    .map_err(|e| format!("invalid --height: {e}"))?;
                i += 2;
            }
            "--yaw" => {
                cfg.yaw = next(i, "--yaw")?
                    .parse()
                    .map_err(|e| format!("invalid --yaw: {e}"))?;
                i += 2;
            }
            "--pitch" => {
                cfg.pitch = next(i, "--pitch")?
                    .parse()
                    .map_err(|e| format!("invalid --pitch: {e}"))?;
                i += 2;
            }
            "--dist" => {
                cfg.dist = Some(
                    next(i, "--dist")?
                        .parse()
                        .map_err(|e| format!("invalid --dist: {e}"))?,
                );
                i += 2;
            }
            "--seed" => {
                cfg.seed = next(i, "--seed")?
                    .parse()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
                i += 2;
            }
            "--iso" => {
                cfg.iso = Some(
                    next(i, "--iso")?
                        .parse()
                        .map_err(|e| format!("invalid --iso: {e}"))?,
                );
                i += 2;
            }
            "--wireframe" => {
                cfg.wireframe = true;
                i += 1;
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(cfg)
}

/// Synchronizes loaded coarse parent octants bottom-up (`k=0 -> 1 -> 2`) from evolved child
/// bricks via exact integer Haar `graduate_octant`, preserving `WaveletSigma` and eliminating
/// inter-octave seam discontinuities at `|p| = 16` and `|p| = 32`.
fn sync_parent_octants_from_children(pyramid: &mut BrickPyramid) {
    for fine_layer in [0u8, 1u8] {
        let fine_keys: Vec<BrickKey> = pyramid
            .bricks
            .keys()
            .copied()
            .filter(|k| k.layer == fine_layer)
            .collect();
        for fkey in fine_keys {
            let pkey = fkey.parent();
            if !pyramid.bricks.contains_key(&pkey) {
                continue;
            }
            let oct = fkey.child_octant_in_parent();
            let Some(child_cells) = pyramid.bricks.get(&fkey).map(|b| *b.cells) else {
                continue;
            };
            if let Some(parent) = pyramid.bricks.get_mut(&pkey) {
                for pz_off in 0..4 {
                    for py_off in 0..4 {
                        for px_off in 0..4 {
                            let mut kids = [CellQuanta::default(); 8];
                            for m in 0..8 {
                                let lx = px_off * 2 + (m & 1);
                                let ly = py_off * 2 + ((m >> 1) & 1);
                                let lz = pz_off * 2 + ((m >> 2) & 1);
                                kids[m] = child_cells[Brick::cell_index(lx, ly, lz)];
                            }
                            let (pcell, sigma) = graduate_octant(&kids);
                            let pidx = Brick::cell_index(
                                oct[0] * 4 + px_off,
                                oct[1] * 4 + py_off,
                                oct[2] * 4 + pz_off,
                            );
                            parent.cells[pidx] = pcell;
                            parent.subgrid_wavelets[pidx] = Some(sigma);
                        }
                    }
                }
                parent.dirty = true;
            }
        }
    }
}

fn load_cartridge_programs(path: &PathBuf) -> Result<(Vec<KernelProgram>, u64, String), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read cartridge `{}`: {e}", path.display()))?;
    let cart = RulesetCartridge::from_text(&text)
        .map_err(|e| format!("failed to parse cartridge `{}`: {e:?}", path.display()))?;
    let programs = if !cart.layer_programs.is_empty() {
        cart.layer_programs
    } else if !cart.layer_kernels.is_empty() {
        cart.layer_kernels
            .iter()
            .map(KernelProgram::from_kernel)
            .collect()
    } else {
        vec![KernelProgram::from_kernel(&cart.base_kernel)]
    };
    let label = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cartridge")
        .to_string();
    Ok((programs, cart.seed, label))
}

/// Seeds a rich 3-octave (`k = 0, 1, 2`) unbounded `BrickPyramid` via `seed_multiscale`,
/// installs optional per-octave `KernelProgram`s (e.g. from `--cartridge`), evolves on GPU via
/// `GpuBrickPyramid`, and returns synced state ready for tricubic raymarching.
fn build_multiscale_gpu_pyramid(
    gpu: &GpuContext,
    preset: Preset,
    layer_programs: Option<&[KernelProgram]>,
    seed: u64,
    steps: u32,
    pan: [i64; 3],
) -> Result<(BrickPyramid, ObserverWindow, GpuBrickPyramid, GpuBrickAtlas), String> {
    let mut pyramid = if let Some(progs) = layer_programs {
        let base_prog = progs
            .first()
            .copied()
            .unwrap_or_else(|| KernelProgram::from_kernel(&preset.kernel()));
        let mut p = BrickPyramid::with_program(seed, base_prog, true);
        for (idx, &prog) in progs.iter().enumerate() {
            p.set_layer_program(idx as u8, prog);
        }
        p
    } else {
        BrickPyramid::new(seed, preset.kernel())
    };
    pyramid.seed_multiscale([0, 0, 0], seed);

    let mut window = ObserverWindow::new(LayerIndex(2), 3, [0, 0, 0], 16)
        .map_err(|e| format!("invalid observer window: {e:?}"))?;

    let mut gpu_pyr = GpuBrickPyramid::from_pyramid(gpu, &pyramid);
    if steps > 0 {
        let dt_gpu = 0.5_f32;
        gpu_pyr.step_layer_n(gpu, 0, steps, dt_gpu);
        gpu_pyr.step_layer_n(gpu, 1, (steps / 2).max(1), dt_gpu);
        gpu_pyr.step_layer_n(gpu, 2, (steps / 4).max(1), dt_gpu);
        gpu_pyr.download_to_pyramid(gpu, &mut pyramid);
        sync_parent_octants_from_children(&mut pyramid);
    }

    if pan != [0, 0, 0] {
        let anomaly_before = pyramid.world_anomaly();
        let mut pan_win = ObserverWindow::new(LayerIndex(0), 1, [0, 0, 0], 12)
            .map_err(|e| format!("invalid pan window: {e:?}"))?;
        pan_win.pan_by(pan);
        pyramid.pan_frustum(&pan_win);
        let anomaly_after = pyramid.world_anomaly();
        if anomaly_before.mass != anomaly_after.mass
            || anomaly_before.momentum != anomaly_after.momentum
            || anomaly_before.charge != anomaly_after.charge
        {
            return Err(format!(
                "pan conservation drift: before={anomaly_before:?}, after={anomaly_after:?}"
            ));
        }
        window.pan_by(pan);
        gpu_pyr = GpuBrickPyramid::from_pyramid(gpu, &pyramid);
    }

    let atlas = GpuBrickAtlas::from_pyramid(gpu, &pyramid, &window);
    Ok((pyramid, window, gpu_pyr, atlas))
}

fn run_headless_shot(cfg: &CliArgs, out_path: &PathBuf) -> Result<(), String> {
    let gpu = pollster::block_on(init_headless())?;
    let preset = cfg.preset.unwrap_or(match cfg.mode {
        ViewMode::Corridor => Preset::AnisotropicViscoplastic,
        ViewMode::Pyramid => Preset::ActivatorInhibitor,
    });
    let cart_loaded = if let Some(ref cpath) = cfg.cartridge {
        Some(load_cartridge_programs(cpath)?)
    } else {
        None
    };
    let effective_seed = cart_loaded
        .as_ref()
        .map(|(_, s, _)| if cfg.seed == 42 { *s } else { cfg.seed })
        .unwrap_or(cfg.seed);
    let label = cart_loaded
        .as_ref()
        .map(|(_, _, l)| l.as_str())
        .unwrap_or_else(|| preset.label());
    let steps = cfg.steps.unwrap_or(30);
    let (pyramid, window, _gpu_pyr, atlas) = build_multiscale_gpu_pyramid(
        &gpu,
        preset,
        cart_loaded.as_ref().map(|(p, _, _)| p.as_slice()),
        effective_seed,
        steps,
        cfg.pan,
    )?;
    let renderer = PyramidRenderer::new(&gpu.device, wgpu::TextureFormat::Rgba8Unorm);

    let zoom_clamped = cfg.zoom.clamp(0.0, atlas.max_octave.max(1) as f32);
    let default_dist = if zoom_clamped < 0.05 {
        50.0
    } else {
        let t = (zoom_clamped / 0.85).clamp(0.0, 1.0);
        68.0 + t * 97.0
    };
    let cam = OrbitCamera {
        yaw: cfg.yaw,
        pitch: cfg.pitch,
        distance: cfg.dist.unwrap_or(default_dist),
        fov_y_rad: 0.72,
    };
    let settings = PyramidRenderSettings {
        zoom: zoom_clamped,
        iso_threshold: cfg.iso.unwrap_or(0.42),
        density_gain: 1.45,
        show_brick_bounds: cfg.wireframe,
        box_half_x: 68.0,
        box_half_yz: 68.0,
    };

    let rgba = renderer.render_atlas_rgba(&gpu, cfg.width, cfg.height, &cam, &settings, &atlas);
    write_png(out_path, &rgba, cfg.width, cfg.height)?;

    let anomaly = pyramid.world_anomaly();
    let outer_sig = pyramid.outer_wavelet_sigma(&window);
    println!(
        "Wrote {} ({}x{}, mode={}, source={}, bricks={}, oct_offsets={:?}, pan={:?}, zoom={:.2}, wire={}, outer_sigma={:.4}, mass_anomaly={})",
        out_path.display(),
        cfg.width,
        cfg.height,
        cfg.mode.label(),
        label,
        atlas.brick_count,
        atlas.oct_offsets,
        window.center,
        settings.zoom,
        cfg.wireframe,
        outer_sig,
        anomaly.mass
    );
    Ok(())
}

struct InteractiveApp {
    cfg: CliArgs,
    window: Option<Arc<Window>>,
    gpu: Option<GpuContext>,
    surface: Option<WindowSurface>,
    pyramid_renderer: Option<PyramidRenderer>,
    pyramid_state: Option<(BrickPyramid, ObserverWindow, GpuBrickPyramid, GpuBrickAtlas)>,
    camera: OrbitCamera,
    pyr_settings: PyramidRenderSettings,
    preset: Preset,
    seed: u64,
    paused: bool,
    dragging: bool,
    shift_held: bool,
    ctrl_held: bool,
    last_cursor: Option<(f64, f64)>,
}

impl InteractiveApp {
    fn new(cfg: CliArgs) -> Self {
        let camera = OrbitCamera {
            yaw: cfg.yaw,
            pitch: cfg.pitch,
            distance: cfg.dist.unwrap_or(50.0),
            fov_y_rad: 0.72,
        };
        let pyr_settings = PyramidRenderSettings {
            zoom: cfg.zoom,
            iso_threshold: cfg.iso.unwrap_or(0.42),
            show_brick_bounds: cfg.wireframe,
            ..Default::default()
        };
        let preset = cfg.preset.unwrap_or(match cfg.mode {
            ViewMode::Corridor => Preset::AnisotropicViscoplastic,
            ViewMode::Pyramid => Preset::ActivatorInhibitor,
        });
        let seed = cfg.seed;
        Self {
            cfg,
            window: None,
            gpu: None,
            surface: None,
            pyramid_renderer: None,
            pyramid_state: None,
            camera,
            pyr_settings,
            preset,
            seed,
            paused: false,
            dragging: false,
            shift_held: false,
            ctrl_held: false,
            last_cursor: None,
        }
    }

    fn rebuild_scene(&mut self) {
        let Some(gpu) = &self.gpu else { return };
        let steps = self.cfg.steps.unwrap_or(28);
        let cart_progs = self
            .cfg
            .cartridge
            .as_ref()
            .and_then(|p| load_cartridge_programs(p).ok())
            .map(|(progs, _, _)| progs);
        if let Ok(state) = build_multiscale_gpu_pyramid(
            gpu,
            self.preset,
            cart_progs.as_deref(),
            self.seed,
            steps,
            self.cfg.pan,
        ) {
            self.pyramid_state = Some(state);
        }
        self.update_title();
    }

    fn pan_pyramid(&mut self, delta: [i64; 3]) {
        if let (Some(gpu), Some((pyr, win, gpu_pyr, atlas))) =
            (&self.gpu, &mut self.pyramid_state)
        {
            gpu_pyr.download_to_pyramid(gpu, pyr);
            sync_parent_octants_from_children(pyr);
            win.pan_by(delta);
            pyr.pan_frustum(win);
            *gpu_pyr = GpuBrickPyramid::from_pyramid(gpu, pyr);
            *atlas = GpuBrickAtlas::from_pyramid(gpu, pyr, win);
            self.update_title();
        }
    }

    fn update_zoom_framing(&mut self) {
        let scale = 2.0_f32.powf(self.pyr_settings.zoom * 0.85);
        self.camera.distance = 56.0 * scale;
        self.pyr_settings.box_half_x = 68.0;
        self.pyr_settings.box_half_yz = 68.0;
    }

    fn trigger_impulse_phase(&mut self) {
        if let (Some(gpu), Some((_pyr, ow, gpu_pyr, atlas))) = (&self.gpu, &mut self.pyramid_state)
        {
            let spec = ImpulsePhaseSpec {
                world_center: [
                    ow.center[0] as f64 + 0.5,
                    ow.center[1] as f64 + 0.5,
                    ow.center[2] as f64 + 0.5,
                ],
                radius: 7.0,
                momentum_impulse: [0.18, 0.08, -0.10],
                phase_target: 1.57,
                phase_strength: 0.55,
                charge_dipole: 0.14,
                energy_delta: 0.20,
            };
            gpu_pyr.inject_impulse_phase(gpu, 0, &spec);
            gpu_pyr.restrict_all_to_parents(gpu);
            let origin = [ow.center[0] as f64, ow.center[1] as f64, ow.center[2] as f64];
            gpu_pyr.pack_into_atlas(gpu, atlas, origin);
            self.update_title();
        }
    }

    fn update_title(&self) {
        if let (Some(win), Some((_pyr, ow, gpu_pyr, atlas))) = (&self.window, &self.pyramid_state) {
            let tick = gpu_pyr.layers.first().map(|l| l.tick).unwrap_or(0);
            win.set_title(&format!(
                "Phasis v{} GPU Viewer | {} | center={:?} | bricks={} | zoom={:.2} | tick={tick}{}{}",
                env!("CARGO_PKG_VERSION"),
                self.preset.label(),
                ow.center,
                atlas.brick_count,
                self.pyr_settings.zoom,
                if self.pyr_settings.show_brick_bounds { " [WIRE]" } else { "" },
                if self.paused { " [PAUSED]" } else { "" }
            ));
        }
    }

    fn render_frame(&mut self) {
        let (Some(gpu), Some(surface), Some(renderer), Some((_pyr, ow, gpu_pyr, atlas))) = (
            &self.gpu,
            &mut self.surface,
            &self.pyramid_renderer,
            &mut self.pyramid_state,
        ) else {
            return;
        };

        if !self.paused {
            gpu_pyr.step_all_layers(gpu, 0.35);
            let origin = [ow.center[0] as f64, ow.center[1] as f64, ow.center[2] as f64];
            gpu_pyr.pack_into_atlas(gpu, atlas, origin);
        }
        let Some(frame) = surface.acquire(&gpu.device) else {
            return;
        };
        let view = frame.texture.create_view(&Default::default());
        renderer.render_atlas(
            gpu,
            &view,
            surface.config.width,
            surface.config.height,
            &self.camera,
            &self.pyr_settings,
            atlas,
        );
        gpu.queue.present(frame);
        self.update_title();
    }
}

impl ApplicationHandler for InteractiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(concat!("Phasis v", env!("CARGO_PKG_VERSION"), " GPU Viewer"))
            .with_inner_size(LogicalSize::new(self.cfg.width, self.cfg.height));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let (gpu, surface) =
            pollster::block_on(init_window(window.clone())).expect("init wgpu window");
        let pyramid_renderer = PyramidRenderer::new(&gpu.device, surface.config.format);

        self.window = Some(window);
        self.gpu = Some(gpu);
        self.surface = Some(surface);
        self.pyramid_renderer = Some(pyramid_renderer);
        self.rebuild_scene();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let (Some(gpu), Some(surface)) = (&self.gpu, &mut self.surface) {
                    surface.resize(&gpu.device, size.width, size.height);
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.shift_held = mods.state().intersects(Modifiers::default().state())
                    || mods.state().shift_key();
                self.ctrl_held = mods.state().control_key();
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                if state == ElementState::Pressed && self.ctrl_held {
                    self.trigger_impulse_phase();
                    return;
                }
                self.dragging = state == ElementState::Pressed;
                if !self.dragging {
                    self.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging {
                    if let Some((lx, ly)) = self.last_cursor {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        if self.shift_held {
                            if dx.abs() > 14.0 || dy.abs() > 14.0 {
                                let sx = if dx > 14.0 {
                                    -2
                                } else if dx < -14.0 {
                                    2
                                } else {
                                    0
                                };
                                let sz = if dy > 14.0 {
                                    -2
                                } else if dy < -14.0 {
                                    2
                                } else {
                                    0
                                };
                                self.pan_pyramid([sx, 0, sz]);
                                self.last_cursor = Some((position.x, position.y));
                                return;
                            }
                            return;
                        } else {
                            self.camera.yaw -= dx * 0.008;
                            self.camera.pitch = (self.camera.pitch + dy * 0.008).clamp(-1.45, 1.45);
                        }
                    }
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 0.12,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.003,
                };
                self.pyr_settings.zoom = (self.pyr_settings.zoom - scroll).clamp(0.0, 2.0);
                self.update_zoom_framing();
                self.update_title();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                    PhysicalKey::Code(KeyCode::Space) => {
                        self.paused = !self.paused;
                        self.update_title();
                    }
                    PhysicalKey::Code(KeyCode::KeyW | KeyCode::KeyB) => {
                        self.pyr_settings.show_brick_bounds = !self.pyr_settings.show_brick_bounds;
                        self.update_title();
                    }
                    PhysicalKey::Code(KeyCode::KeyP) => {
                        self.trigger_impulse_phase();
                    }
                    PhysicalKey::Code(KeyCode::KeyL | KeyCode::ArrowRight) => {
                        self.pan_pyramid([4, 0, 0]);
                    }
                    PhysicalKey::Code(KeyCode::KeyJ | KeyCode::ArrowLeft) => {
                        self.pan_pyramid([-4, 0, 0]);
                    }
                    PhysicalKey::Code(KeyCode::KeyI) => self.pan_pyramid([0, 0, -4]),
                    PhysicalKey::Code(KeyCode::KeyK) => self.pan_pyramid([0, 0, 4]),
                    PhysicalKey::Code(KeyCode::ArrowUp | KeyCode::Equal) => {
                        self.pyr_settings.zoom = (self.pyr_settings.zoom + 0.10).clamp(0.0, 2.0);
                        self.update_zoom_framing();
                        self.update_title();
                    }
                    PhysicalKey::Code(KeyCode::ArrowDown | KeyCode::Minus) => {
                        self.pyr_settings.zoom = (self.pyr_settings.zoom - 0.10).clamp(0.0, 2.0);
                        self.update_zoom_framing();
                        self.update_title();
                    }
                    PhysicalKey::Code(KeyCode::BracketLeft) => {
                        self.pyr_settings.iso_threshold =
                            (self.pyr_settings.iso_threshold - 0.02).clamp(0.20, 0.85);
                        self.update_title();
                    }
                    PhysicalKey::Code(KeyCode::BracketRight) => {
                        self.pyr_settings.iso_threshold =
                            (self.pyr_settings.iso_threshold + 0.02).clamp(0.20, 0.85);
                        self.update_title();
                    }
                    PhysicalKey::Code(KeyCode::Digit1) => {
                        self.preset = Preset::ActivatorInhibitor;
                        self.rebuild_scene();
                    }
                    PhysicalKey::Code(KeyCode::Digit2) => {
                        self.preset = Preset::AnisotropicViscoplastic;
                        self.rebuild_scene();
                    }
                    PhysicalKey::Code(KeyCode::Digit3) => {
                        self.preset = Preset::ExcitableWave;
                        self.rebuild_scene();
                    }
                    PhysicalKey::Code(KeyCode::Digit4) => {
                        self.preset = Preset::GliderShell;
                        self.rebuild_scene();
                    }
                    PhysicalKey::Code(KeyCode::Digit5) => {
                        self.preset = Preset::Coherent;
                        self.rebuild_scene();
                    }
                    PhysicalKey::Code(KeyCode::Digit6) => {
                        self.preset = Preset::Oscillating;
                        self.rebuild_scene();
                    }
                    PhysicalKey::Code(KeyCode::Digit7) => {
                        self.preset = Preset::Motile;
                        self.rebuild_scene();
                    }
                    PhysicalKey::Code(KeyCode::Digit8) => {
                        self.preset = Preset::Dividing;
                        self.rebuild_scene();
                    }
                    PhysicalKey::Code(KeyCode::KeyR) => {
                        self.seed = self.seed.wrapping_add(17);
                        self.rebuild_scene();
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(win) = &self.window {
            win.request_redraw();
        }
    }
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(2);
        }
    };

    if let Some(ref out_path) = cfg.shot {
        if let Err(err) = run_headless_shot(&cfg, out_path) {
            eprintln!("headless render failed: {err}");
            std::process::exit(1);
        }
        return;
    }

    let event_loop = EventLoop::new().expect("create winit event loop");
    let mut app = InteractiveApp::new(cfg);
    event_loop.run_app(&mut app).expect("run viewer event loop");
}
