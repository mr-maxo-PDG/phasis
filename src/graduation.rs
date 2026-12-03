//! Scale graduation (`GraduationMap G_k: StableConfig(k) -> octave k+1`),
//! emergent coarse-field renormalization, and exact `WaveletSigma` downward reification
//! directly on [`BrickPyramid`].

use std::collections::HashSet;

use crate::config::{StableConfig, StableConfigId};
use crate::fitter::fit_coarse_program;
use crate::primitive::{ConservedTotals, LayerIndex, LocalKernel};
use crate::program::KernelProgram;
use crate::pyramid::{
    graduate_octant, Brick, BrickKey, BrickPyramid, CellQuanta, BRICK_DIM,
};

/// Minimum ratio of boundary persistence to internal cycle required to reject transient soup.
pub const MIN_PERSISTENCE_RATIO: f64 = 10.0;

/// Maximum normalized coarse-graining prediction error allowed for a valid `GraduationMap`.
pub const MAX_COARSE_PREDICTION_ERROR: f64 = 0.10;

/// Strict floating-point tolerance for graduation summaries.
pub const CONSERVATION_EPS: f64 = 1e-9;

/// Failure reasons returned loudly when graduation invariants are violated.
#[derive(Clone, Debug, PartialEq)]
pub enum GraduationError {
    EmptyConfiguration,
    InsufficientPersistence {
        config_id: StableConfigId,
        observed: f64,
        required: f64,
    },
    CoarsePredictionErrorTooHigh {
        observed: f64,
        max_allowed: f64,
    },
    EmptySourceLayer {
        layer: LayerIndex,
    },
    ConservationViolation {
        max_abs_diff: f64,
    },
}

/// Effective coarse primitive summary derived by averaging a persistent `StableConfig(k)`.
#[derive(Clone, Debug)]
pub struct EffectivePrimitive {
    pub source_config: StableConfigId,
    pub source_layer: LayerIndex,
    pub target_layer: LayerIndex,
    pub totals: ConservedTotals,
    pub effective_coupling: f64,
    pub effective_speed: f64,
    pub latency_ticks: f64,
    pub decay_rate: f64,
    pub subgrid_sigma: f64,
    pub persistence_ratio: f64,
}

/// Verified coarse-graining map `G_k: octave k -> octave k+1` operating directly on [`BrickPyramid`].
#[derive(Clone, Debug)]
pub struct GraduationMap {
    pub source_layer: LayerIndex,
    pub target_layer: LayerIndex,
    pub coarse_factor: usize,
    pub persistence_ratio: f64,
    pub coarse_prediction_error: f64,
    pub derived_kernel: LocalKernel,
    pub derived_program: KernelProgram,
    pub active_term_count: usize,
    pub operator_divergence: f64,
    pub graduated_primitives: Vec<EffectivePrimitive>,
}

impl GraduationMap {
    /// Builds and empirically verifies `G_k` from `pyramid` at `source_layer` and its detected
    /// `StableConfig`s, rejecting transient soup and excessive coarse prediction error loudly.
    pub fn build_and_verify(
        pyramid: &BrickPyramid,
        source_layer: LayerIndex,
        configs: &[StableConfig],
        verify_steps: usize,
        dt: f64,
    ) -> Result<Self, GraduationError> {
        if configs.is_empty() {
            return Err(GraduationError::EmptyConfiguration);
        }

        let src_u8 = source_layer.0 as u8;
        let fine_keys: Vec<BrickKey> = pyramid
            .bricks
            .keys()
            .copied()
            .filter(|k| k.layer == src_u8)
            .collect();
        if fine_keys.is_empty() {
            return Err(GraduationError::EmptySourceLayer {
                layer: source_layer,
            });
        }

        let fine_program = pyramid.program_for_layer(src_u8);
        let fine_kernel = pyramid.kernel_for_layer(src_u8);
        let target_layer = source_layer.next();
        let target_u8 = target_layer.0 as u8;
        let coarse_factor = 2usize;
        let b = coarse_factor as f64;

        let mut min_persistence = f64::INFINITY;
        let mut graduated = Vec::with_capacity(configs.len());

        for cfg in configs {
            let ratio = cfg.persistence_ratio();
            if ratio < MIN_PERSISTENCE_RATIO {
                return Err(GraduationError::InsufficientPersistence {
                    config_id: cfg.id,
                    observed: ratio,
                    required: MIN_PERSISTENCE_RATIO,
                });
            }
            min_persistence = min_persistence.min(ratio);

            let effective_coupling =
                fine_program.poly_tot[3].max(fine_kernel.cohesion) * (0.5 + 0.5 * cfg.phase_coherence);
            let effective_speed = fine_program.propagation_speed / b;
            graduated.push(EffectivePrimitive {
                source_config: cfg.id,
                source_layer,
                target_layer,
                totals: cfg.totals,
                effective_coupling,
                effective_speed,
                latency_ticks: cfg.internal_cycle_ticks,
                decay_rate: cfg.decay_rate,
                subgrid_sigma: cfg.subgrid_sigma,
                persistence_ratio: ratio,
            });
        }

        // Empirically fit the emergent coarse operator P_{k+1} via SINDy STLSQ directly from
        // exact-coarsened fine-layer trajectories (2 fine steps of `dt` = 1 coarse step at `k+1`).
        let (derived_program, active_term_count, operator_divergence) =
            fit_coarse_program(pyramid, source_layer, configs, verify_steps.max(5), dt);
        let derived_kernel = derived_program.to_approx_kernel();

        // Empirically measure coarse prediction error by cloning `source_layer` bricks into an
        // isolated fine probe and an exact `graduate_octant` coarse probe at `target_layer`.
        let mut fine_probe =
            BrickPyramid::with_program(pyramid.universe_seed, fine_program, false);
        fine_probe.set_layer_program(src_u8, fine_program);
        for &fkey in &fine_keys {
            fine_probe.bricks.insert(fkey, pyramid.bricks[&fkey].clone());
        }
        fine_probe.max_layer = src_u8;

        let (mut coarse_probe, covered_parent_cells) =
            build_graduated_probe_program(&fine_probe, src_u8, derived_program);

        let steps = verify_steps.max(1);
        for _ in 0..steps {
            // Berger-Oliger 2:1 subcycling parity: 2 fine steps of `dt` == 1 coarse step at `k+1`.
            fine_probe.step_layer_isolated(src_u8, dt);
            fine_probe.step_layer_isolated(src_u8, dt);
            coarse_probe.step_layer_isolated(target_u8, dt);
        }

        let (fine_after_coarse, _) =
            build_graduated_probe_program(&fine_probe, src_u8, derived_program);
        let coarse_prediction_error = normalized_covered_density_error(
            &coarse_probe,
            &fine_after_coarse,
            target_u8,
            &covered_parent_cells,
        );

        if coarse_prediction_error > MAX_COARSE_PREDICTION_ERROR {
            return Err(GraduationError::CoarsePredictionErrorTooHigh {
                observed: coarse_prediction_error,
                max_allowed: MAX_COARSE_PREDICTION_ERROR,
            });
        }

        Ok(Self {
            source_layer,
            target_layer,
            coarse_factor,
            persistence_ratio: min_persistence,
            coarse_prediction_error,
            derived_kernel,
            derived_program,
            active_term_count,
            operator_divergence,
            graduated_primitives: graduated,
        })
    }

    /// Installs `derived_program` at `target_layer` and graduates all loaded bricks at
    /// `source_layer` into `target_layer` via `unload_brick_to_parent` (`0_i128` drift, storing
    /// exact Haar `WaveletSigma`), returning the graduated fine `BrickKey` list.
    pub fn apply_to_pyramid(&self, pyramid: &mut BrickPyramid) -> Vec<BrickKey> {
        let src_u8 = self.source_layer.0 as u8;
        let dst_u8 = self.target_layer.0 as u8;
        pyramid.set_layer_program(dst_u8, self.derived_program);

        let mut fine_keys: Vec<BrickKey> = pyramid
            .bricks
            .keys()
            .copied()
            .filter(|k| k.layer == src_u8)
            .collect();
        fine_keys.sort_by_key(|k| k.brick_xyz);

        for &fkey in &fine_keys {
            pyramid.unload_brick_to_parent(fkey);
        }
        fine_keys
    }

    /// Reversibly reifies `fine_keys` from `target_layer` + stored `WaveletSigma` with `0_i128`
    /// conservation drift across every channel, momentum, energy, and charge.
    pub fn reify_downward(&self, pyramid: &mut BrickPyramid, fine_keys: &[BrickKey]) {
        for &fkey in fine_keys {
            let _ = pyramid.ensure_brick(fkey);
        }
    }
}

pub(crate) fn build_graduated_probe_program(
    fine: &BrickPyramid,
    src_layer: u8,
    coarse_program: KernelProgram,
) -> (BrickPyramid, Vec<[i64; 3]>) {
    let dst_layer = src_layer + 1;
    let mut coarse = BrickPyramid::with_program(fine.universe_seed, coarse_program, false);
    coarse.set_layer_program(dst_layer, coarse_program);
    let mut covered_set: HashSet<[i64; 3]> = HashSet::new();

    let fine_keys: Vec<BrickKey> = fine
        .bricks
        .keys()
        .copied()
        .filter(|k| k.layer == src_layer)
        .collect();

    for fkey in fine_keys {
        let fbrick = &fine.bricks[&fkey];
        let pkey = fkey.parent();
        let oct = fkey.child_octant_in_parent();
        let porigin = pkey.world_cell_origin();
        let parent = coarse.ensure_brick(pkey);

        for pz_off in 0..4 {
            for py_off in 0..4 {
                for px_off in 0..4 {
                    let mut kids = [CellQuanta::default(); 8];
                    for m in 0..8 {
                        let lx = px_off * 2 + (m & 1);
                        let ly = py_off * 2 + ((m >> 1) & 1);
                        let lz = pz_off * 2 + ((m >> 2) & 1);
                        kids[m] = fbrick.cells[Brick::cell_index(lx, ly, lz)];
                    }
                    let (pcell, sigma) = graduate_octant(&kids);
                    let plx = oct[0] * 4 + px_off;
                    let ply = oct[1] * 4 + py_off;
                    let plz = oct[2] * 4 + pz_off;
                    let pidx = Brick::cell_index(plx, ply, plz);
                    parent.cells[pidx] = pcell;
                    parent.subgrid_wavelets[pidx] = Some(sigma);
                    covered_set.insert([
                        porigin[0] + plx as i64,
                        porigin[1] + ply as i64,
                        porigin[2] + plz as i64,
                    ]);
                }
            }
        }
        parent.dirty = true;
    }

    let mut covered: Vec<[i64; 3]> = covered_set.into_iter().collect();
    covered.sort_unstable();
    (coarse, covered)
}

fn normalized_covered_density_error(
    predicted: &BrickPyramid,
    reference: &BrickPyramid,
    layer: u8,
    covered_cells: &[[i64; 3]],
) -> f64 {
    let mut err_sum = 0.0_f64;
    let mut ref_sum = 0.0_f64;
    for &xyz in covered_cells {
        let p = predicted.get_cell(layer, xyz).intensive_density(layer);
        let r = reference.get_cell(layer, xyz).intensive_density(layer);
        err_sum += (p - r).abs();
        ref_sum += r.abs();
    }
    if ref_sum <= 1e-12 {
        0.0
    } else {
        err_sum / ref_sum
    }
}

pub(crate) fn spatial_quadrupole_anisotropy(pyramid: &BrickPyramid, layer: u8) -> f64 {
    let inv = 1.0 / CellQuanta::quanta_unit_f64(layer);
    let mut mass = 0.0_f64;
    let mut mean = [0.0_f64; 3];

    for (&key, brick) in &pyramid.bricks {
        if key.layer != layer {
            continue;
        }
        let origin = key.world_cell_origin();
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let w = (brick.cells[Brick::cell_index(lx, ly, lz)].mass() as f64 * inv)
                        .max(0.0);
                    mass += w;
                    mean[0] += w * (origin[0] + lx as i64) as f64;
                    mean[1] += w * (origin[1] + ly as i64) as f64;
                    mean[2] += w * (origin[2] + lz as i64) as f64;
                }
            }
        }
    }
    if mass <= 1e-12 {
        return 0.0;
    }
    for m in &mut mean {
        *m /= mass;
    }

    let mut axis_var = [0.0_f64; 3];
    for (&key, brick) in &pyramid.bricks {
        if key.layer != layer {
            continue;
        }
        let origin = key.world_cell_origin();
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let w = (brick.cells[Brick::cell_index(lx, ly, lz)].mass() as f64 * inv)
                        .max(0.0);
                    let dx = (origin[0] + lx as i64) as f64 - mean[0];
                    let dy = (origin[1] + ly as i64) as f64 - mean[1];
                    let dz = (origin[2] + lz as i64) as f64 - mean[2];
                    axis_var[0] += w * dx * dx;
                    axis_var[1] += w * dy * dy;
                    axis_var[2] += w * dz * dz;
                }
            }
        }
    }
    for v in &mut axis_var {
        *v /= mass;
    }
    let max_v = axis_var[0].max(axis_var[1]).max(axis_var[2]);
    let min_v = axis_var[0].min(axis_var[1]).min(axis_var[2]);
    let sum_v = axis_var[0] + axis_var[1] + axis_var[2];
    ((max_v - min_v) / (sum_v + 1e-6)).clamp(0.0, 1.0)
}
