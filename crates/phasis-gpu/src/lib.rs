//! Unified GPU sparse `8^3` brick-pyramid compute, batched MAP-Elites search, and C2 tricubic renderer for `phasis`.
//!
//! - [`gpu`]: `wgpu 30` headless and window bootstrap plus synchronous readback helpers.
//! - [`pyramid_sim`]: GPU-native sparse `8^3` brick-pyramid compute runner (`pyramid_compute.wgsl` + `pyramid_ops.wgsl`).
//! - [`pyramid_renderer`]: crack-free C2 tricubic B-spline sparse brick-pyramid raymarcher with zero-alloc atlas reuse.
//! - [`batch_search`]: parallel batched GPU `2x2x2`-brick evaluator for MAP-Elites discovery.

pub mod batch_search;
pub mod gpu;
pub mod pyramid_renderer;
pub mod pyramid_sim;

pub use batch_search::{GpuBatchProbe, GpuCandidateSummary};
pub use gpu::{init_headless, init_window, GpuContext, WindowSurface};
pub use pyramid_renderer::{
    write_png, BrickUploadEntry, GpuBrickAtlas, OrbitCamera, PyramidRenderSettings,
    PyramidRenderer, PADDED_BRICK_DIM, PADDED_BRICK_VOXELS,
};
pub use pyramid_sim::{
    GpuBrickLayer, GpuBrickPyramid, GpuBrickTotals, GpuCell, GpuProbeRunner, GPU_CELL_BYTES,
    GPU_KERNEL_PROGRAM_BYTES, GPU_POTENTIAL_BYTES,
};
