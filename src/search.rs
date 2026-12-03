//! Local MAP-Elites quality-diversity rule search over composable [`KernelProgram`]s.
//!
//! Evaluates candidate programs directly on [`BrickPyramid`], computes dimensionless dynamical
//! [`BehaviorDescriptors`] (`activity`, `persistence_ratio`, `motility`, `structural_complexity`,
//! `event_rate`, `starvation_drop`), verifies two-layer SINDy graduation (`P_0 -> G_0 -> P_1`),
//! and archives the highest-quality verified `PHASIS_CARTRIDGE_V3` elite in each `(motility,
//! structural_complexity)` niche of a `6 x 6` grid.

use std::fmt::Write as _;

use crate::cartridge::{
    CartridgeRegime, RulesetCartridge, RulesetConstraint, RulesetEvaluation,
};
use crate::config::{ConfigTracker, DetectionParams, StableConfig};
use crate::graduation::{GraduationError, GraduationMap, MIN_PERSISTENCE_RATIO};
use crate::primitive::{LayerIndex, LocalKernel};
use crate::program::KernelProgram;
use crate::pyramid::{
    Brick, BrickKey, BrickPyramid, CellQuanta, BRICK_DIM, QUANTA_SCALE, VAC_ENERGY_QUANTA_K0,
};
use crate::telemetry::{verify_attractor_stability, MIN_ATTRACTOR_RECOVERY};

/// Number of motility bins along axis 0 of [`MapElitesArchive`] (`[0.0, 0.5]`).
pub const ARCHIVE_MOTILITY_BINS: usize = 6;

/// Number of structural complexity bins along axis 1 of [`MapElitesArchive`] (`[0.0, 1.0]`).
pub const ARCHIVE_COMPLEXITY_BINS: usize = 6;

/// Upper motility bound mapped onto the rightmost archive bin.
pub const ARCHIVE_MOTILITY_MAX: f64 = 0.5;

/// Dimensionless dynamical descriptors measured directly from a [`BrickPyramid`] rollout.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct BehaviorDescriptors {
    /// Peak per-tick activity (`max(|delta_mass|, F_cons)`) observed during warmup and observation.
    pub activity: f64,
    /// Mean multi-channel conserved L1 flux (`F_cons`) over the final quarter of observation.
    pub tail_activity: f64,
    /// Minimum verified persistence ratio across persistent `StableConfig(0)` clusters.
    pub persistence_ratio: f64,
    /// Normalized mean cluster translation speed in `[0.0, 1.0]`.
    pub motility: f64,
    /// Multi-scale structural complexity in `[0.0, 1.0]`:
    /// `clamp(H_1 * 4*r_rle*(1 - r_rle) * clamp(C_1 + 0.2, 0, 1) * 1.6, 0, 1)`.
    pub structural_complexity: f64,
    /// Mean internal oscillation & configuration turnover rate across observation steps.
    pub event_rate: f64,
    /// Combined fractional drop in active excess energy and conserved flux under 16-step starvation.
    pub starvation_drop: f64,
    /// Perturbation-recovery attractor stability score in `[0.0, 1.0]`.
    pub recovery_score: f64,
}

/// Verified elite occupying one `(motility, structural_complexity)` niche in [`MapElitesArchive`].
#[derive(Clone, Debug)]
pub struct ArchiveEntry {
    pub cartridge: RulesetCartridge,
    pub descriptors: BehaviorDescriptors,
    pub quality: f64,
    pub generation: usize,
    pub bin: (usize, usize),
}

/// Quality-diversity `6 x 6` MAP-Elites archive over `(motility, structural_complexity)`.
#[derive(Clone, Debug)]
pub struct MapElitesArchive {
    pub cells: [[Option<ArchiveEntry>; ARCHIVE_COMPLEXITY_BINS]; ARCHIVE_MOTILITY_BINS],
    pub evaluations: usize,
    pub graduable_count: usize,
}

impl Default for MapElitesArchive {
    fn default() -> Self {
        Self::new()
    }
}

impl MapElitesArchive {
    pub fn new() -> Self {
        Self {
            cells: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            evaluations: 0,
            graduable_count: 0,
        }
    }

    /// Maps `(motility in [0..0.5], structural_complexity in [0..1.0])` to `(m_bin, c_bin)`.
    pub fn bin_for(desc: &BehaviorDescriptors) -> (usize, usize) {
        let m_norm = (desc.motility / ARCHIVE_MOTILITY_MAX).clamp(0.0, 0.999_999);
        let c_norm = desc.structural_complexity.clamp(0.0, 0.999_999);
        let m_bin = (m_norm * ARCHIVE_MOTILITY_BINS as f64) as usize;
        let c_bin = (c_norm * ARCHIVE_COMPLEXITY_BINS as f64) as usize;
        (
            m_bin.min(ARCHIVE_MOTILITY_BINS - 1),
            c_bin.min(ARCHIVE_COMPLEXITY_BINS - 1),
        )
    }

    /// Objective quality score rewarding sustained dynamic equilibria (`tail_activity >= 5e-6`),
    /// low coarse prediction error, attractor perturbation recovery, operator divergence, and
    /// dissipative energy dependence (zero score on dead freezes).
    pub fn quality_score(cart: &RulesetCartridge, desc: &BehaviorDescriptors) -> f64 {
        if desc.tail_activity < 5.0e-6 {
            return 0.0;
        }
        let accuracy = (1.0 - cart.verified_coarse_error).clamp(0.0, 1.0);
        let flux_drive = (desc.tail_activity / (desc.tail_activity + 2.5e-4)).clamp(0.0, 1.0);
        let turnover_drive = (desc.event_rate / (desc.event_rate + 0.03)).clamp(0.0, 1.0);
        let dynamic_vitality = (0.65 * flux_drive + 0.35 * turnover_drive).max(0.05);
        let bounded_pers = cart.verified_persistence_ratio.clamp(0.0, 40.0);
        let stability_mult = 0.40 + 0.80 * desc.recovery_score.clamp(0.0, 1.0);
        let emergence_bonus = 1.0
            + cart.operator_divergence.max(0.0)
            + 0.65 * desc.starvation_drop.clamp(0.0, 1.0);
        bounded_pers * accuracy * dynamic_vitality * stability_mult * emergence_bonus
    }

    /// Inserts `entry` into its niche if the cell is empty or `entry.quality` strictly beats the
    /// incumbent, returning `true` if inserted.
    pub fn try_insert(&mut self, entry: ArchiveEntry) -> bool {
        let (m, c) = entry.bin;
        let slot = &mut self.cells[m][c];
        let replace = match slot {
            None => true,
            Some(prev) => entry.quality > prev.quality,
        };
        if replace {
            *slot = Some(entry);
            true
        } else {
            false
        }
    }

    /// Accounts for one evaluated candidate (from CPU or batched GPU search), inserting it into
    /// its niche when `eval.regime == CartridgeRegime::Graduable` and `cartridge.is_some()`.
    pub fn try_insert_candidate(
        &mut self,
        generation: usize,
        eval: &RulesetEvaluation,
        desc: BehaviorDescriptors,
        cartridge: Option<RulesetCartridge>,
    ) -> bool {
        self.evaluations += 1;
        if eval.regime == CartridgeRegime::Graduable {
            if let Some(cart) = cartridge {
                self.graduable_count += 1;
                let bin = Self::bin_for(&desc);
                let quality = Self::quality_score(&cart, &desc);
                return self.try_insert(ArchiveEntry {
                    cartridge: cart,
                    descriptors: desc,
                    quality,
                    generation,
                    bin,
                });
            }
        }
        false
    }

    /// Accounts for a candidate pre-screened and rejected on GPU before CPU certification.
    #[inline]
    pub fn record_rejected(&mut self) {
        self.evaluations += 1;
    }

    /// Number of populated niches (`0..=36`).
    pub fn occupied_count(&self) -> usize {
        self.cells
            .iter()
            .flat_map(|row| row.iter())
            .filter(|slot| slot.is_some())
            .count()
    }

    /// Returns references to all occupied elites sorted descending by `quality`.
    pub fn entries_sorted_by_quality(&self) -> Vec<&ArchiveEntry> {
        let mut out: Vec<&ArchiveEntry> = self
            .cells
            .iter()
            .flat_map(|row| row.iter())
            .filter_map(Option::as_ref)
            .collect();
        out.sort_by(|a, b| {
            b.quality
                .partial_cmp(&a.quality)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out
    }

    /// Selects up to `count` high-quality elites maximizing behavioral & operator diversity,
    /// preferring genuinely discovered (`generation > 0`) programs when enough exist.
    pub fn top_distinct_entries(&self, count: usize) -> Vec<&ArchiveEntry> {
        let all_ranked = self.entries_sorted_by_quality();
        if all_ranked.len() <= count || count == 0 {
            return all_ranked.into_iter().take(count).collect();
        }
        let discovered: Vec<&ArchiveEntry> = all_ranked
            .iter()
            .copied()
            .filter(|e| e.generation > 0)
            .collect();
        let ranked = if discovered.len() >= count {
            discovered
        } else {
            all_ranked
        };
        let mut chosen: Vec<&ArchiveEntry> = Vec::with_capacity(count);
        chosen.push(ranked[0]);

        while chosen.len() < count {
            let mut best_cand: Option<&ArchiveEntry> = None;
            let mut best_score = f64::NEG_INFINITY;
            for &cand in &ranked {
                if chosen.iter().any(|c| c.bin == cand.bin) {
                    continue;
                }
                let min_dist = chosen
                    .iter()
                    .map(|prev| {
                        let dm = (cand.bin.0 as f64 - prev.bin.0 as f64) / ARCHIVE_MOTILITY_BINS as f64;
                        let dc = (cand.bin.1 as f64 - prev.bin.1 as f64)
                            / ARCHIVE_COMPLEXITY_BINS as f64;
                        let bin_d = (dm * dm + dc * dc).sqrt();
                        let op_d = match (
                            cand.cartridge.layer_programs.first(),
                            prev.cartridge.layer_programs.first(),
                        ) {
                            (Some(a), Some(b)) => a.operator_divergence(b),
                            _ => 0.0,
                        };
                        bin_d + op_d
                    })
                    .fold(f64::INFINITY, f64::min);
                let combined = (0.15 + min_dist) * cand.quality.sqrt().max(1.0);
                if combined > best_score {
                    best_score = combined;
                    best_cand = Some(cand);
                }
            }
            if let Some(c) = best_cand {
                chosen.push(c);
            } else {
                break;
            }
        }
        chosen
    }

    /// Renders a compact ASCII `6 x 6` grid showing quality scores per `(motility, complexity)` bin.
    pub fn render_ascii(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "MAP-Elites 6x6 Archive (rows = complexity high->low, cols = motility 0.00..0.50)"
        );
        let _ = writeln!(
            out,
            "       m0      m1      m2      m3      m4      m5"
        );
        for c_bin in (0..ARCHIVE_COMPLEXITY_BINS).rev() {
            let _ = write!(out, "c{c_bin} |");
            for m_bin in 0..ARCHIVE_MOTILITY_BINS {
                match &self.cells[m_bin][c_bin] {
                    Some(e) => {
                        let _ = write!(out, " {:6.1} ", e.quality);
                    }
                    None => {
                        let _ = write!(out, "   .    ");
                    }
                }
            }
            let _ = writeln!(out, "|");
        }
        out
    }
}

/// Computes multi-scale structural complexity in `[0.0, 1.0]` on octave `layer`:
/// `clamp(H_1 * 4*r_rle*(1 - r_rle) * clamp(C_1 + 0.2, 0, 1) * 1.6, 0, 1)`.
///
/// Both uniform soup (`H_1 = 0`, `r_rle -> 0`) and uncorrelated noise (`C_1 ~ 0`) score low,
/// while coherent multi-scale structures score `0.55..1.0`.
pub fn measure_structural_complexity(pyramid: &BrickPyramid, layer: u8) -> f64 {
    let mut keys: Vec<BrickKey> = pyramid
        .bricks
        .keys()
        .copied()
        .filter(|k| k.layer == layer)
        .collect();
    if keys.is_empty() {
        return 0.0;
    }
    keys.sort_by_key(|k| k.brick_xyz);

    let inv = 1.0 / CellQuanta::quanta_unit_f64(layer);
    let mut bins = [0usize; 8];
    let mut seq: Vec<u8> = Vec::with_capacity(keys.len() * BRICK_DIM * BRICK_DIM * BRICK_DIM);
    let mut sum_rho = 0.0_f64;
    let mut sum_rho2 = 0.0_f64;

    for &key in &keys {
        let brick = &pyramid.bricks[&key];
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let rho = brick.cells[Brick::cell_index(lx, ly, lz)].mass() as f64 * inv;
                    sum_rho += rho;
                    sum_rho2 += rho * rho;
                    let b = ((rho / 1.2).clamp(0.0, 0.999_999) * 8.0) as usize;
                    bins[b] += 1;
                    seq.push(b as u8);
                }
            }
        }
    }

    let n = seq.len();
    if n < 2 {
        return 0.0;
    }
    let nf = n as f64;
    let mean = sum_rho / nf;
    let var = (sum_rho2 / nf - mean * mean).max(0.0);

    // 8-bin normalized Shannon entropy `H_1 in [0, 1]`.
    let mut h1 = 0.0_f64;
    let ln8 = 8.0_f64.ln();
    for &cnt in &bins {
        if cnt > 0 {
            let p = cnt as f64 / nf;
            h1 -= p * p.ln() / ln8;
        }
    }
    h1 = h1.clamp(0.0, 1.0);

    // Run-length transition ratio `r_rle in (0, 1]`.
    let mut runs = 1usize;
    for i in 1..n {
        if seq[i] != seq[i - 1] {
            runs += 1;
        }
    }
    let r_rle = runs as f64 / nf;

    // Nearest-neighbor spatial autocorrelation `C_1 in [-1, 1]` across `+x, +y, +z` pairs.
    let mut cov_sum = 0.0_f64;
    let mut pair_cnt = 0usize;
    for &key in &keys {
        let origin = key.world_cell_origin();
        let brick = &pyramid.bricks[&key];
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let ra = brick.cells[Brick::cell_index(lx, ly, lz)].mass() as f64 * inv - mean;
                    let aw = [
                        origin[0] + lx as i64,
                        origin[1] + ly as i64,
                        origin[2] + lz as i64,
                    ];
                    for axis in 0..3 {
                        let mut bw = aw;
                        bw[axis] += 1;
                        let (bk, [blx, bly, blz]) = BrickKey::from_cell(layer, bw);
                        if let Some(nb) = pyramid.bricks.get(&bk) {
                            let rb =
                                nb.cells[Brick::cell_index(blx, bly, blz)].mass() as f64 * inv
                                    - mean;
                            cov_sum += ra * rb;
                            pair_cnt += 1;
                        }
                    }
                }
            }
        }
    }
    let c1 = if pair_cnt > 0 && var > 1e-10 {
        (cov_sum / (pair_cnt as f64 * var)).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let score = h1 * (4.0 * r_rle * (1.0 - r_rle)) * (c1 + 0.2).clamp(0.0, 1.0) * 1.6;
    score.clamp(0.0, 1.0)
}

/// Computes dimensionless [`BehaviorDescriptors`] from a finalized layer-`0` [`BrickPyramid`]
/// and its tracked persistent configurations.
pub fn extract_behavior_descriptors(
    pyramid: &BrickPyramid,
    program: &KernelProgram,
    persistent_configs: &[StableConfig],
    peak_activity: f64,
    turnover_rate: f64,
    starvation_drop: f64,
) -> BehaviorDescriptors {
    let structural_complexity = measure_structural_complexity(pyramid, 0);
    let (motility, mean_osc, min_pers) = if persistent_configs.is_empty() {
        (0.0, 0.0, 0.0)
    } else {
        let nf = persistent_configs.len() as f64;
        let speed_sum: f64 = persistent_configs
            .iter()
            .map(|c| {
                let v = c.centroid_velocity;
                (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
            })
            .sum();
        let osc_sum: f64 = persistent_configs
            .iter()
            .map(|c| c.channel_oscillation)
            .sum();
        let min_p = persistent_configs
            .iter()
            .map(|c| c.persistence_ratio())
            .fold(f64::INFINITY, f64::min);
        let norm_speed = (speed_sum / nf) / program.propagation_speed.max(0.10);
        (norm_speed.clamp(0.0, 1.0), osc_sum / nf, min_p)
    };
    BehaviorDescriptors {
        activity: peak_activity,
        tail_activity: peak_activity,
        persistence_ratio: min_pers,
        motility,
        structural_complexity,
        event_rate: mean_osc + turnover_rate.max(0.0),
        starvation_drop: starvation_drop.clamp(0.0, 1.0),
        recovery_score: 0.0,
    }
}

/// Certifies a tracked dynamic-equilibrium candidate (stepped on CPU or batched GPU) via
/// tail-window conserved flux gating, zero-sum perturbation-recovery verification
/// ([`verify_attractor_stability`]), and empirical SINDy [`GraduationMap::build_and_verify`].
#[allow(clippy::too_many_arguments)]
pub fn certify_dynamic_candidate(
    seed: u64,
    program: KernelProgram,
    final_pyramid: &BrickPyramid,
    tracker: &ConfigTracker,
    peak_activity: f64,
    tail_activity: f64,
    turnover_rate: f64,
    starvation_drop: f64,
    constraint: RulesetConstraint,
) -> (RulesetEvaluation, BehaviorDescriptors, Option<RulesetCartridge>) {
    let final_variance = final_pyramid.layer_density_variance(0);
    let min_tail_activity = if constraint.min_activity_delta > 0.0 {
        (constraint.min_activity_delta * 5.0).max(5.0e-6)
    } else {
        0.0
    };

    if peak_activity < constraint.min_activity_delta || tail_activity < min_tail_activity {
        let desc = BehaviorDescriptors {
            activity: peak_activity,
            tail_activity,
            persistence_ratio: 0.0,
            motility: 0.0,
            structural_complexity: measure_structural_complexity(final_pyramid, 0),
            event_rate: 0.0,
            starvation_drop: 0.0,
            recovery_score: 0.0,
        };
        return (
            RulesetEvaluation {
                regime: CartridgeRegime::StaticFreeze,
                peak_activity,
                final_variance,
                stable_config_count: tracker.configs().len(),
                graduation_result: Err(GraduationError::EmptyConfiguration),
            },
            desc,
            None,
        );
    }

    let persistent: Vec<_> = tracker
        .configs()
        .iter()
        .filter(|c| c.persistence_ratio() >= MIN_PERSISTENCE_RATIO)
        .cloned()
        .collect();

    let has_structure = final_variance >= constraint.min_density_variance
        || persistent
            .iter()
            .any(|c| c.boundary_contrast >= tracker.params.min_contrast);
    if !has_structure || persistent.is_empty() {
        let mut desc = extract_behavior_descriptors(
            final_pyramid,
            &program,
            &persistent,
            peak_activity,
            turnover_rate,
            0.0,
        );
        desc.tail_activity = tail_activity;
        desc.recovery_score = 0.0;
        return (
            RulesetEvaluation {
                regime: CartridgeRegime::UniformSoup,
                peak_activity,
                final_variance,
                stable_config_count: persistent.len(),
                graduation_result: Err(GraduationError::EmptyConfiguration),
            },
            desc,
            None,
        );
    }

    // Verify attractor perturbation-recovery before certifying graduation.
    let stability = verify_attractor_stability(final_pyramid, 0, 16, constraint.dt);
    let mut desc = extract_behavior_descriptors(
        final_pyramid,
        &program,
        &persistent,
        peak_activity,
        turnover_rate,
        starvation_drop,
    );
    desc.tail_activity = tail_activity;
    desc.recovery_score = stability.recovery_score;

    if stability.post_relax_flux < min_tail_activity * 0.5 {
        return (
            RulesetEvaluation {
                regime: CartridgeRegime::StaticFreeze,
                peak_activity,
                final_variance,
                stable_config_count: persistent.len(),
                graduation_result: Err(GraduationError::EmptyConfiguration),
            },
            desc,
            None,
        );
    }

    if stability.recovery_score < MIN_ATTRACTOR_RECOVERY {
        return (
            RulesetEvaluation {
                regime: CartridgeRegime::UniformSoup,
                peak_activity,
                final_variance,
                stable_config_count: persistent.len(),
                graduation_result: Err(GraduationError::EmptyConfiguration),
            },
            desc,
            None,
        );
    }

    match GraduationMap::build_and_verify(
        final_pyramid,
        LayerIndex(0),
        &persistent,
        constraint.verify_steps,
        constraint.dt,
    ) {
        Ok(map) => {
            desc.persistence_ratio = map.persistence_ratio;
            let base_kernel = program.to_approx_kernel();
            let cart = RulesetCartridge {
                seed,
                base_kernel,
                layer_kernels: vec![base_kernel, map.derived_kernel],
                layer_programs: vec![program, map.derived_program],
                coarse_factor: map.coarse_factor,
                verified_persistence_ratio: map.persistence_ratio,
                verified_coarse_error: map.coarse_prediction_error,
                operator_divergence: map.operator_divergence,
                active_term_count: map.active_term_count,
            };
            let eval = RulesetEvaluation {
                regime: CartridgeRegime::Graduable,
                peak_activity,
                final_variance,
                stable_config_count: persistent.len(),
                graduation_result: Ok((map.persistence_ratio, map.coarse_prediction_error)),
            };
            (eval, desc, Some(cart))
        }
        Err(err) => (
            RulesetEvaluation {
                regime: CartridgeRegime::UniformSoup,
                peak_activity,
                final_variance,
                stable_config_count: persistent.len(),
                graduation_result: Err(err),
            },
            desc,
            None,
        ),
    }
}

/// Backwards-compatible wrapper measuring a 4-step conserved flux tail on a cloned probe and
/// delegating to [`certify_dynamic_candidate`].
#[allow(clippy::too_many_arguments)]
pub fn certify_tracked_candidate(
    seed: u64,
    program: KernelProgram,
    final_pyramid: &BrickPyramid,
    tracker: &ConfigTracker,
    peak_activity: f64,
    turnover_rate: f64,
    starvation_drop: f64,
    constraint: RulesetConstraint,
) -> (RulesetEvaluation, BehaviorDescriptors, Option<RulesetCartridge>) {
    let mut probe = final_pyramid.clone();
    probe.auto_expand_frontier = false;
    let mut flux_sum = 0.0_f64;
    for _ in 0..4 {
        let prev = probe.clone();
        probe.step_layer_isolated(0, constraint.dt);
        flux_sum += BrickPyramid::layer_conserved_flux_l1(&prev, &probe, 0, 1);
    }
    let tail_activity = flux_sum / 4.0;
    certify_dynamic_candidate(
        seed,
        program,
        final_pyramid,
        tracker,
        peak_activity,
        tail_activity,
        turnover_rate,
        starvation_drop,
        constraint,
    )
}

/// Evaluates a composable [`KernelProgram`] on [`BrickPyramid`], returning its dynamical
/// [`RulesetEvaluation`], [`BehaviorDescriptors`], and verified `PHASIS_CARTRIDGE_V3` cartridge
/// when graduable as a dynamic equilibrium attractor.
pub fn evaluate_program_with_descriptors(
    seed: u64,
    program: KernelProgram,
    constraint: RulesetConstraint,
    detection: DetectionParams,
) -> (RulesetEvaluation, BehaviorDescriptors, Option<RulesetCartridge>) {
    let mut pyramid = BrickPyramid::with_program(seed, program, false);
    let bmax = [
        constraint.probe_brick_extent[0].max(1) - 1,
        constraint.probe_brick_extent[1].max(1) - 1,
        constraint.probe_brick_extent[2].max(1) - 1,
    ];
    pyramid.seed_noisy_bricks(0, [0, 0, 0], bmax, seed, 0.50, 0.16);

    let mut peak_activity = 0.0_f64;
    for _ in 0..constraint.warmup_steps {
        let prev = pyramid.clone();
        let mass_act = pyramid.step_layer_isolated(0, constraint.dt);
        let cons_flux = BrickPyramid::layer_conserved_flux_l1(&prev, &pyramid, 0, 1);
        peak_activity = peak_activity.max(mass_act.max(cons_flux));
    }

    let tail_steps = (constraint.observe_steps / 4)
        .max(8)
        .min(constraint.observe_steps.max(1));
    let mut tail_flux_sum = 0.0_f64;
    let mut tail_flux_cnt = 0usize;

    let mut tracker = ConfigTracker::new(detection);
    let mut prev_cfg_count = 0usize;
    let mut turnover_sum = 0.0_f64;
    for step in 0..constraint.observe_steps {
        let prev = pyramid.clone();
        let mass_act = pyramid.step_layer_isolated(0, constraint.dt);
        let cons_flux = BrickPyramid::layer_conserved_flux_l1(&prev, &pyramid, 0, 1);
        peak_activity = peak_activity.max(mass_act.max(cons_flux));
        if step + tail_steps >= constraint.observe_steps {
            tail_flux_sum += cons_flux;
            tail_flux_cnt += 1;
        }
        tracker.observe(&pyramid, LayerIndex(0));
        let cur_cnt = tracker.configs().len();
        turnover_sum += cur_cnt.abs_diff(prev_cfg_count) as f64;
        prev_cfg_count = cur_cnt;
    }

    let tail_activity = if tail_flux_cnt > 0 {
        tail_flux_sum / tail_flux_cnt as f64
    } else {
        0.0
    };
    let min_tail_activity = if constraint.min_activity_delta > 0.0 {
        (constraint.min_activity_delta * 5.0).max(5.0e-6)
    } else {
        0.0
    };
    let turnover_rate = turnover_sum / constraint.observe_steps.max(1) as f64;
    let starvation_drop = if peak_activity >= constraint.min_activity_delta
        && tail_activity >= min_tail_activity
        && tracker
            .configs()
            .iter()
            .any(|c| c.persistence_ratio() >= MIN_PERSISTENCE_RATIO)
    {
        measure_starvation_drop(&pyramid, &program, constraint.dt)
    } else {
        0.0
    };

    certify_dynamic_candidate(
        seed,
        program,
        &pyramid,
        &tracker,
        peak_activity,
        tail_activity,
        turnover_rate,
        starvation_drop,
        constraint,
    )
}

/// Measures combined fractional decay of active excess energy (`0.7`) and conserved flux (`0.3`)
/// over 16 steps when `phi_in_rate` is cut to `0.0`.
fn measure_starvation_drop(pyramid: &BrickPyramid, program: &KernelProgram, dt: f64) -> f64 {
    if program.phi_in_rate <= 1e-6 || program.dissipation_rate <= 1e-6 {
        return 0.0;
    }
    let excess_energy = |p: &BrickPyramid| -> f64 {
        let inv = 1.0 / QUANTA_SCALE as f64;
        let vac_en = VAC_ENERGY_QUANTA_K0 as f64 * inv;
        let mut sum = 0.0_f64;
        for (&key, brick) in &p.bricks {
            if key.layer != 0 {
                continue;
            }
            for cell in brick.cells.iter() {
                let en = cell.energy as f64 * inv;
                sum += (en - vac_en).max(0.0);
            }
        }
        sum
    };

    let before_e = excess_energy(pyramid);
    if before_e <= 1e-6 {
        return 0.0;
    }
    let mut baseline = pyramid.clone();
    baseline.step_layer_isolated(0, dt);
    let flux_before = BrickPyramid::layer_conserved_flux_l1(pyramid, &baseline, 0, 1);

    let mut starved = pyramid.clone();
    let mut p0 = *program;
    p0.phi_in_rate = 0.0;
    starved.set_layer_program(0, p0);
    let mut flux_after = 0.0_f64;
    for step in 0..16 {
        if step == 15 {
            let prev = starved.clone();
            starved.step_layer_isolated(0, dt);
            flux_after = BrickPyramid::layer_conserved_flux_l1(&prev, &starved, 0, 1);
        } else {
            starved.step_layer_isolated(0, dt);
        }
    }
    let after_e = excess_energy(&starved);
    let energy_drop = ((before_e - after_e) / before_e).clamp(0.0, 1.0);
    let flux_drop = if flux_before > 1e-9 {
        ((flux_before - flux_after) / flux_before).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (0.7 * energy_drop + 0.3 * flux_drop).clamp(0.0, 1.0)
}

/// Returns a diverse starter pool of composable [`KernelProgram`]s spanning stationary cohesion,
/// non-reciprocal oscillation, active-stress cleavage, multi-ring activator-inhibitor,
/// anisotropic viscoplasticity, excitable waves, and chiral glider shells.
pub fn default_seed_programs() -> Vec<KernelProgram> {
    vec![
        KernelProgram::from_kernel(&LocalKernel::coherent_default()),
        KernelProgram::from_kernel(&LocalKernel::oscillating_default()),
        KernelProgram::from_kernel(&LocalKernel::motile_default()),
        KernelProgram::from_kernel(&LocalKernel::dividing_default()),
        KernelProgram::from_kernel(&LocalKernel::activator_inhibitor_default()),
        KernelProgram::from_kernel(&LocalKernel::anisotropic_viscoplastic_default()),
        KernelProgram::from_kernel(&LocalKernel::excitable_wave_default()),
        KernelProgram::from_kernel(&LocalKernel::glider_shell_default()),
    ]
}

/// Runs a deterministic MAP-Elites quality-diversity search over composable
/// [`KernelProgram`]s, returning the populated `6 x 6` [`MapElitesArchive`].
pub fn run_map_elites(
    seed: u64,
    init_count: usize,
    generations: usize,
    constraint: RulesetConstraint,
    detection: DetectionParams,
) -> MapElitesArchive {
    let mut archive = MapElitesArchive::new();
    let base_pool = default_seed_programs();
    let mut rng = splitmix64(seed ^ 0x9E37_79B9_7F4A_7C15);

    // Phase 1: Seed initial population (diverse base programs + mutated variants).
    for i in 0..init_count.max(1) {
        let base = base_pool[i % base_pool.len()];
        let candidate = if i < base_pool.len() {
            base
        } else {
            let mut_seed = next_u64(&mut rng);
            base.mutate(mut_seed, 0.55)
        };
        let eval_seed = seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9));
        let (eval, desc, maybe_cart) =
            evaluate_program_with_descriptors(eval_seed, candidate, constraint, detection);
        archive.try_insert_candidate(0, &eval, desc, maybe_cart);
    }

    // Phase 2: Quality-diversity mutation & crossover loop.
    for generation in 1..=generations {
        let parents: Vec<KernelProgram> = archive
            .entries_sorted_by_quality()
            .into_iter()
            .filter_map(|e| e.cartridge.layer_programs.first().copied())
            .collect();

        let candidate = if parents.is_empty() {
            let idx = (next_u64(&mut rng) as usize) % base_pool.len();
            let s = next_u64(&mut rng);
            base_pool[idx].mutate(s, 0.60)
        } else if parents.len() >= 2 && (next_u64(&mut rng) % 10) < 4 {
            let i_a = (next_u64(&mut rng) as usize) % parents.len();
            let i_b = (next_u64(&mut rng) as usize) % parents.len();
            let x_seed = next_u64(&mut rng);
            let m_seed = next_u64(&mut rng);
            parents[i_a].crossover(&parents[i_b], x_seed).mutate(m_seed, 0.45)
        } else {
            let idx = (next_u64(&mut rng) as usize) % parents.len();
            let m_seed = next_u64(&mut rng);
            let scale = if generation % 3 == 0 { 0.70 } else { 0.35 };
            parents[idx].mutate(m_seed, scale)
        };

        let eval_seed = seed.wrapping_add((init_count + generation) as u64 * 0xBF58_476D);
        let (eval, desc, maybe_cart) =
            evaluate_program_with_descriptors(eval_seed, candidate, constraint, detection);
        archive.try_insert_candidate(generation, &eval, desc, maybe_cart);
    }

    archive
}

#[inline]
const fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    splitmix64(*state)
}
