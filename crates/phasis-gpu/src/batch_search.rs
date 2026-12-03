//! Batched parallel GPU `2x2x2`-brick candidate evaluator for MAP-Elites search.
//!
//! Steps `B` (`1..=64`) independent `2x2x2` (`8`-brick, `16^3`-cell) candidate substrates
//! simultaneously in a single GPU compute dispatch with strictly isolated per-candidate
//! `BrickMeta` neighbor tables (zero cross-candidate bleed), plus a fast 32-byte-per-candidate
//! GPU reduction that rejects `StaticFreeze` / `UniformSoup` directly on GPU before CPU certification.

use std::f64::consts::TAU;

use phasis::{
    certify_dynamic_candidate, Brick, BrickKey, BrickPyramid, CellQuanta, ConfigTracker,
    DetectionParams, KernelProgram, LayerIndex, MapElitesArchive, RulesetConstraint, BRICK_CELLS,
    BRICK_DIM, QUANTA_SCALE,
};

use crate::gpu::{read_buffer_bytes, GpuContext};
use crate::pyramid_renderer::PADDED_BRICK_VOXELS;
use crate::pyramid_sim::{
    pack_brick_sim_params, GpuCell, GPU_CELL_BYTES, GPU_KERNEL_PROGRAM_BYTES, GPU_POTENTIAL_BYTES,
};

const BATCH_COMPUTE_WGSL: &str = include_str!("shaders/batch_compute.wgsl");
const BRICKS_PER_CAND: usize = 8;
const CELLS_PER_CAND: usize = BRICKS_PER_CAND * BRICK_CELLS;
const BRICK_META_BYTES: usize = 128;
const SUMMARY_BYTES: usize = 32;

/// Compact 32-byte (`8 x f32`) GPU-reduced per-candidate screening summary.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuCandidateSummary {
    pub activity: f32,
    pub density_variance: f32,
    pub density_contrast: f32,
    pub mean_sigma: f32,
    pub phase_coherence: f32,
    pub mean_excess_energy: f32,
    pub mean_rho: f32,
    pub activity_rms: f32,
}

impl GpuCandidateSummary {
    pub fn from_le_bytes(chunk: &[u8]) -> Self {
        debug_assert_eq!(chunk.len(), SUMMARY_BYTES);
        let f = |i: usize| -> f32 {
            let o = i * 4;
            f32::from_le_bytes([chunk[o], chunk[o + 1], chunk[o + 2], chunk[o + 3]])
        };
        Self {
            activity: f(0),
            density_variance: f(1),
            density_contrast: f(2),
            mean_sigma: f(3),
            phase_coherence: f(4),
            mean_excess_energy: f(5),
            mean_rho: f(6),
            activity_rms: f(7),
        }
    }
}

/// Reusable parallel GPU evaluator stepping `batch_size` (`1..=64`) isolated `2x2x2`-brick
/// candidate substrates simultaneously in one GPU dispatch.
pub struct GpuBatchProbe {
    pub batch_size: usize,
    local_keys: Vec<BrickKey>,
    halo_pipe: wgpu::ComputePipeline,
    pot_pipe: wgpu::ComputePipeline,
    int_pipe: wgpu::ComputePipeline,
    reduce_pipe: wgpu::ComputePipeline,
    programs_buf: wgpu::Buffer,
    #[allow(dead_code)]
    meta_buf: wgpu::Buffer,
    core_a: wgpu::Buffer,
    core_b: wgpu::Buffer,
    #[allow(dead_code)]
    padded_pool: wgpu::Buffer,
    #[allow(dead_code)]
    core_pot: wgpu::Buffer,
    ledger_net: wgpu::Buffer,
    summaries_buf: wgpu::Buffer,
    bg_a_to_b: wgpu::BindGroup,
    bg_b_to_a: wgpu::BindGroup,
    current_is_a: bool,
}

impl GpuBatchProbe {
    /// Allocates persistent GPU buffers and compute pipelines for `batch_size` (`1..=64`)
    /// independent `2x2x2` brick candidates with strictly isolated per-candidate neighbor tables.
    pub fn new(gpu: &GpuContext, batch_size: usize) -> Self {
        let b = batch_size.clamp(1, 64);
        let total_bricks = b * BRICKS_PER_CAND;
        let total_cells = b * CELLS_PER_CAND;

        let mut local_keys = Vec::with_capacity(BRICKS_PER_CAND);
        for bz in 0..=1_i64 {
            for by in 0..=1_i64 {
                for bx in 0..=1_i64 {
                    local_keys.push(BrickKey::new(0, [bx, by, bz]));
                }
            }
        }
        local_keys.sort_by_key(|k| k.brick_xyz);

        // Build strictly isolated per-candidate BrickMeta (candidates NEVER reference another candidate's bricks).
        let mut meta_bytes = Vec::with_capacity(total_bricks * BRICK_META_BYTES);
        for cand in 0..b {
            let base_b = (cand * BRICKS_PER_CAND) as i32;
            for &key in &local_keys {
                let mut nb = [-1i32; 28];
                for dbz in -1_i64..=1 {
                    for dby in -1_i64..=1 {
                        for dbx in -1_i64..=1 {
                            let slot = ((dbz + 1) * 9 + (dby + 1) * 3 + (dbx + 1)) as usize;
                            let nkey = BrickKey::new(
                                0,
                                [
                                    key.brick_xyz[0] + dbx,
                                    key.brick_xyz[1] + dby,
                                    key.brick_xyz[2] + dbz,
                                ],
                            );
                            if let Some(pos) = local_keys.iter().position(|&k| k == nkey) {
                                nb[slot] = base_b + pos as i32;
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
                for v in [face_mask, 1u32, 0u32, 0u32] {
                    meta_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("phasis_batch_compute_wgsl"),
                source: wgpu::ShaderSource::Wgsl(BATCH_COMPUTE_WGSL.into()),
            });

        let ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("phasis_batch_compute_bgl"),
                entries: &[ro(0), ro(1), ro(2), rw(3), rw(4), rw(5), rw(6), rw(7)],
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("phasis_batch_compute_layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let mk_pipe = |label: &str, entry: &str| {
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };

        let halo_pipe = mk_pipe("phasis_batch_halos", "fill_batch_halos");
        let pot_pipe = mk_pipe("phasis_batch_potentials", "compute_batch_potentials");
        let int_pipe = mk_pipe("phasis_batch_integrate", "integrate_batch_step");
        let reduce_pipe = mk_pipe("phasis_batch_reduce", "reduce_batch_candidates");

        let programs_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_batch_programs"),
            size: (b * GPU_KERNEL_PROGRAM_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let meta_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_batch_meta"),
            size: meta_bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&meta_buf, 0, &meta_bytes);

        let core_size = (total_cells * GPU_CELL_BYTES) as u64;
        let core_a = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_batch_core_a"),
            size: core_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let core_b = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_batch_core_b"),
            size: core_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let padded_pool = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_batch_padded"),
            size: (total_bricks * PADDED_BRICK_VOXELS * GPU_CELL_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let core_pot = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_batch_pot"),
            size: (total_cells * GPU_POTENTIAL_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ledger_net = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_batch_ledger"),
            size: (total_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let summaries_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phasis_batch_summaries"),
            size: (b * SUMMARY_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mk_bg = |label: &str, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: programs_buf.as_entire_binding(),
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
                        resource: summaries_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let bg_a_to_b = mk_bg("phasis_batch_bg_ab", &core_a, &core_b);
        let bg_b_to_a = mk_bg("phasis_batch_bg_ba", &core_b, &core_a);

        Self {
            batch_size: b,
            local_keys,
            halo_pipe,
            pot_pipe,
            int_pipe,
            reduce_pipe,
            programs_buf,
            meta_buf,
            core_a,
            core_b,
            padded_pool,
            core_pot,
            ledger_net,
            summaries_buf,
            bg_a_to_b,
            bg_b_to_a,
            current_is_a: true,
        }
    }

    /// Uploads `programs` (up to `batch_size`, padded by repeating the last entry) and `initial_pyramids`.
    pub fn upload_batch(
        &mut self,
        gpu: &GpuContext,
        programs: &[KernelProgram],
        initial_pyramids: &[BrickPyramid],
        dt: f32,
    ) {
        assert!(!programs.is_empty() && programs.len() <= self.batch_size);
        assert_eq!(programs.len(), initial_pyramids.len());

        self.update_programs(gpu, programs, dt);

        let inv_unit = 1.0 / (QUANTA_SCALE as f64);
        let phase_scale = TAU / (u32::MAX as f64 + 1.0);
        let mut core_bytes = Vec::with_capacity(self.batch_size * CELLS_PER_CAND * GPU_CELL_BYTES);

        for slot in 0..self.batch_size {
            let pyr = &initial_pyramids[slot.min(initial_pyramids.len() - 1)];
            for &key in &self.local_keys {
                let brick = &pyr.bricks[&key];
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
        }

        gpu.queue.write_buffer(&self.core_a, 0, &core_bytes);
        gpu.queue.write_buffer(&self.core_b, 0, &core_bytes);
        let zeros = vec![0u8; self.batch_size * CELLS_PER_CAND * 4];
        gpu.queue.write_buffer(&self.ledger_net, 0, &zeros);
        self.current_is_a = true;
    }

    /// Updates only the per-candidate `KernelProgram` storage buffer (preserving live cell state).
    pub fn update_programs(&self, gpu: &GpuContext, programs: &[KernelProgram], dt: f32) {
        let mut prog_bytes = Vec::with_capacity(self.batch_size * GPU_KERNEL_PROGRAM_BYTES);
        for slot in 0..self.batch_size {
            let p = &programs[slot.min(programs.len() - 1)];
            prog_bytes.extend_from_slice(&pack_brick_sim_params(
                BRICKS_PER_CAND as u32,
                0,
                0,
                dt,
                p,
            ));
        }
        gpu.queue.write_buffer(&self.programs_buf, 0, &prog_bytes);
    }

    /// Steps all `batch_size` candidates simultaneously by `steps` conservative ticks in one GPU submit.
    pub fn step_n(&mut self, gpu: &GpuContext, steps: u32) {
        if steps == 0 {
            return;
        }
        let total_bricks = (self.batch_size * BRICKS_PER_CAND) as u32;
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phasis_batch_step_enc"),
            });

        for _ in 0..steps {
            let bg = if self.current_is_a {
                &self.bg_a_to_b
            } else {
                &self.bg_b_to_a
            };
            {
                let mut p1 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phasis_batch_halos_pass"),
                    timestamp_writes: None,
                });
                p1.set_pipeline(&self.halo_pipe);
                p1.set_bind_group(0, bg, &[]);
                p1.dispatch_workgroups(3, 3, 3 * total_bricks);
            }
            {
                let mut p2 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phasis_batch_pot_pass"),
                    timestamp_writes: None,
                });
                p2.set_pipeline(&self.pot_pipe);
                p2.set_bind_group(0, bg, &[]);
                p2.dispatch_workgroups(2, 2, 2 * total_bricks);
            }
            {
                let mut p3 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phasis_batch_int_pass"),
                    timestamp_writes: None,
                });
                p3.set_pipeline(&self.int_pipe);
                p3.set_bind_group(0, bg, &[]);
                p3.dispatch_workgroups(2, 2, 2 * total_bricks);
            }
            self.current_is_a = !self.current_is_a;
        }
        gpu.queue.submit([enc.finish()]);
    }

    /// Reduces all `batch_size` candidates on GPU and reads back ONLY `batch_size * 32` bytes.
    pub fn reduce_summaries(&self, gpu: &GpuContext, count: usize) -> Vec<GpuCandidateSummary> {
        let bg = if self.current_is_a {
            &self.bg_a_to_b
        } else {
            &self.bg_b_to_a
        };
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phasis_batch_reduce_enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("phasis_batch_reduce_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reduce_pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(self.batch_size as u32, 1, 1);
        }
        gpu.queue.submit([enc.finish()]);

        let n = count.min(self.batch_size);
        let bytes = read_buffer_bytes(gpu, &self.summaries_buf, (n * SUMMARY_BYTES) as u64);
        bytes
            .chunks_exact(SUMMARY_BYTES)
            .map(GpuCandidateSummary::from_le_bytes)
            .collect()
    }

    /// Downloads evolved cells for the selected `slots` into `targets` (`targets.len() == slots.len()`).
    pub fn download_slots(
        &self,
        gpu: &GpuContext,
        slots: &[usize],
        targets: &mut [BrickPyramid],
    ) {
        if slots.is_empty() {
            return;
        }
        let max_slot = slots.iter().copied().max().unwrap_or(0) + 1;
        let read_bytes = (max_slot * CELLS_PER_CAND * GPU_CELL_BYTES) as u64;
        let active_buf = if self.current_is_a {
            &self.core_a
        } else {
            &self.core_b
        };
        let bytes = read_buffer_bytes(gpu, active_buf, read_bytes);
        let quanta_unit = CellQuanta::quanta_unit_f64(0);
        let inv_phase_scale = (u32::MAX as f64 + 1.0) / TAU;

        for (&slot, pyr) in slots.iter().zip(targets.iter_mut()) {
            let slot_base = slot * CELLS_PER_CAND * GPU_CELL_BYTES;
            for (bi, &key) in self.local_keys.iter().enumerate() {
                let brick = pyr.ensure_brick(key);
                let b_base = slot_base + bi * BRICK_CELLS * GPU_CELL_BYTES;
                for lidx in 0..BRICK_CELLS {
                    let off = b_base + lidx * GPU_CELL_BYTES;
                    let gc = GpuCell::from_le_bytes(&bytes[off..off + GPU_CELL_BYTES]);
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
                        energy: (f64::from(gc.kinematics[0]) * quanta_unit).round().max(0.0) as i64,
                        charge: (f64::from(gc.kinematics[1]) * quanta_unit).round() as i64,
                        phase_q: ((f64::from(gc.kinematics[2]).rem_euclid(TAU)) * inv_phase_scale)
                            .floor() as u32,
                        flags: 0,
                    };
                }
                brick.dirty = true;
            }
        }
    }

    /// Evaluates a full batch of `programs` in parallel on GPU:
    /// 1. GPU pre-screen (`warmup_steps` + full `observe_steps`, sampling `reduce_summaries` across
    ///    the final quarter to compute conserved L1 `tail_activity`) + `16`-step `phi_in = 0`
    ///    starvation drop check; immediately rejects late-window `StaticFreeze` / flat `UniformSoup`.
    /// 2. For surviving slots, runs strided GPU rollout (`stride = 4` + final `stride = 1` tick)
    ///    feeding `ConfigTracker::observe_strided` -> `certify_dynamic_candidate` ->
    ///    `archive.try_insert_candidate`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_batch_for_archive(
        &mut self,
        gpu: &GpuContext,
        archive: &mut MapElitesArchive,
        generation: usize,
        programs: &[KernelProgram],
        seeds: &[u64],
        constraint: RulesetConstraint,
    ) -> (usize, usize) {
        let count = programs.len().min(self.batch_size);
        if count == 0 {
            return (0, 0);
        }

        let dt = constraint.dt as f32;
        let mut init_pyrs = Vec::with_capacity(count);
        for i in 0..count {
            let mut p = BrickPyramid::with_program(seeds[i], programs[i], false);
            p.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], seeds[i], 0.50, 0.16);
            init_pyrs.push(p);
        }

        // Phase 1: Batched GPU pre-screen across warmup + full observe_steps (reading only B * 32 B
        // per checkpoint) to capture both peak activity and late-window conserved L1 tail_activity.
        self.upload_batch(gpu, &programs[..count], &init_pyrs, dt);
        self.step_n(gpu, constraint.warmup_steps as u32);
        let pre_sum = self.reduce_summaries(gpu, count);

        let mut peak_activity = vec![0.0_f64; count];
        for i in 0..count {
            peak_activity[i] = peak_activity[i].max(f64::from(pre_sum[i].activity));
        }

        let observe_total = constraint.observe_steps.max(8);
        let tail_steps = (observe_total / 4).max(8).min(observe_total);
        let head_steps = observe_total.saturating_sub(tail_steps);

        // Advance head of observe_steps in <=8-step checkpoints.
        let mut rem_head = head_steps;
        while rem_head > 0 {
            let chunk = rem_head.min(8);
            self.step_n(gpu, chunk as u32);
            let s = self.reduce_summaries(gpu, count);
            for i in 0..count {
                peak_activity[i] = peak_activity[i].max(f64::from(s[i].activity));
            }
            rem_head -= chunk;
        }

        // Sample conserved L1 flux across the final quarter (`tail_steps`) of observe_steps.
        let mut tail_accum = vec![0.0_f64; count];
        let mut tail_samples = 0usize;
        let mut post_screen = pre_sum;
        let mut rem_tail = tail_steps;
        while rem_tail > 0 {
            let chunk = rem_tail.min(2);
            self.step_n(gpu, chunk as u32);
            let s = self.reduce_summaries(gpu, count);
            for i in 0..count {
                let act = f64::from(s[i].activity);
                peak_activity[i] = peak_activity[i].max(act);
                tail_accum[i] += act;
            }
            tail_samples += 1;
            post_screen = s;
            rem_tail -= chunk;
        }
        let tail_activity: Vec<f64> = tail_accum
            .into_iter()
            .map(|sum| sum / tail_samples.max(1) as f64)
            .collect();

        // 16-step `phi_in = 0` starvation drop check on GPU (0.7 excess energy + 0.3 conserved flux).
        let starved_progs: Vec<KernelProgram> = programs[..count]
            .iter()
            .map(|p| {
                let mut sp = *p;
                sp.phi_in_rate = 0.0;
                sp
            })
            .collect();
        self.update_programs(gpu, &starved_progs, dt);
        self.step_n(gpu, 16);
        let post_starve = self.reduce_summaries(gpu, count);

        let min_tail_activity = if constraint.min_activity_delta > 0.0 {
            (constraint.min_activity_delta * 5.0).max(5.0e-6)
        } else {
            0.0
        };

        let mut starvation_drop = vec![0.0_f64; count];
        let mut survivors = Vec::new();
        for i in 0..count {
            starvation_drop[i] =
                if programs[i].phi_in_rate > 1e-6 && programs[i].dissipation_rate > 1e-6 {
                    let e0 = f64::from(post_screen[i].mean_excess_energy);
                    let e1 = f64::from(post_starve[i].mean_excess_energy);
                    let e_drop = if e0 > 1e-6 {
                        ((e0 - e1) / e0).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let f0 = f64::from(post_screen[i].activity);
                    let f1 = f64::from(post_starve[i].activity);
                    let f_drop = if f0 > 1e-6 {
                        ((f0 - f1) / f0).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    (0.7 * e_drop + 0.3 * f_drop).clamp(0.0, 1.0)
                } else {
                    0.0
                };

            let frozen = peak_activity[i] < constraint.min_activity_delta * 0.5
                || tail_activity[i] < min_tail_activity * 0.5;
            let flat_mass = f64::from(post_screen[i].density_variance)
                < constraint.min_density_variance * 0.5
                && f64::from(post_screen[i].density_contrast) < 0.05;
            // Allow constant-mass multi-channel waves with strong tail L1 flux through to salience
            // segmentation in Phase 2 while rejecting stagnant flat soup directly on GPU.
            let soup = flat_mass && tail_activity[i] < min_tail_activity * 2.0;
            if frozen || soup {
                archive.record_rejected();
            } else {
                survivors.push(i);
            }
        }

        if survivors.is_empty() {
            return (0, 0);
        }

        // Phase 2: Strided GPU rollout (`stride = 4` + final `stride = 1` tick) for survivors only.
        self.upload_batch(gpu, &programs[..count], &init_pyrs, dt);
        self.step_n(gpu, constraint.warmup_steps as u32);

        let mut trackers: Vec<ConfigTracker> = survivors
            .iter()
            .map(|_| ConfigTracker::new(DetectionParams::default()))
            .collect();
        let mut surv_pyrs: Vec<BrickPyramid> =
            survivors.iter().map(|&idx| init_pyrs[idx].clone()).collect();
        let mut prev_counts = vec![0usize; survivors.len()];
        let mut turnover_accum = vec![0.0_f64; survivors.len()];

        self.download_slots(gpu, &survivors, &mut surv_pyrs);
        for (j, pyr) in surv_pyrs.iter().enumerate() {
            let cfgs = trackers[j].observe_strided(pyr, LayerIndex(0), 1);
            prev_counts[j] = cfgs.len();
        }

        let stride = 4u32;
        let stride_iters = (observe_total.saturating_sub(1)) / stride as usize;
        for _ in 0..stride_iters {
            self.step_n(gpu, stride);
            self.download_slots(gpu, &survivors, &mut surv_pyrs);
            for (j, pyr) in surv_pyrs.iter().enumerate() {
                let cfgs = trackers[j].observe_strided(pyr, LayerIndex(0), u64::from(stride));
                turnover_accum[j] += cfgs.len().abs_diff(prev_counts[j]) as f64;
                prev_counts[j] = cfgs.len();
            }
        }

        // Final `elapsed_ticks = 1` step so harmonic phase velocity & oscillation sample cleanly.
        self.step_n(gpu, 1);
        let final_sum = self.reduce_summaries(gpu, count);
        self.download_slots(gpu, &survivors, &mut surv_pyrs);
        for (j, &idx) in survivors.iter().enumerate() {
            peak_activity[idx] = peak_activity[idx].max(f64::from(final_sum[idx].activity));
            let cfgs = trackers[j].observe_strided(&surv_pyrs[j], LayerIndex(0), 1);
            turnover_accum[j] += cfgs.len().abs_diff(prev_counts[j]) as f64;
        }

        let mut inserted = 0usize;
        for (j, &idx) in survivors.iter().enumerate() {
            let turnover = turnover_accum[j] / (stride_iters.max(1) as f64);
            let (eval, desc, cart) = certify_dynamic_candidate(
                seeds[idx],
                programs[idx],
                &surv_pyrs[j],
                &trackers[j],
                peak_activity[idx],
                tail_activity[idx],
                turnover,
                starvation_drop[idx],
                constraint,
            );
            if archive.try_insert_candidate(generation, &eval, desc, cart) {
                inserted += 1;
            }
        }
        (survivors.len(), inserted)
    }
}
