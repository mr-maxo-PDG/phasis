//! Unsupervised detection, motion-compensated bipartite tracking, and identity lineage of
//! persistent dynamic-equilibrium configurations (`StableConfig(k)`) directly across unbounded
//! `Z^3` sparse `8^3` bricks in [`BrickPyramid`].
//!
//! Configurations are never spawned top-down and never inspect kernel parameters; they are
//! discovered purely from 6-connected multi-channel salience regions (density excess, channel
//! polarization, active energy excess, and coherent phase contrast) using strictly non-periodic
//! Euclidean geometry and velocity-predicted bipartite overlap matching.

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::TAU;

use crate::primitive::{ConservedTotals, LayerIndex, N_CHANNELS};
use crate::pyramid::{
    Brick, BrickKey, BrickPyramid, CellQuanta, BRICK_DIM, QUANTA_SCALE, VAC_ENERGY_QUANTA_K0,
};
use crate::telemetry::{
    verify_attractor_stability, AttractorStabilityReport, MIN_ATTRACTOR_RECOVERY,
};

/// Minimum persistence ticks required before an emerging configuration emits `LineageEvent::Formed`.
const FORMATION_TICKS: u64 = 3;

/// Unique identifier for a tracked dynamical configuration within a layer.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct StableConfigId(pub u64);

/// Neutral identity lifecycle and topological lineage events emitted by [`ConfigTracker`].
#[derive(Clone, Debug, PartialEq)]
pub enum LineageEvent {
    Formed {
        id: StableConfigId,
        octave: u8,
    },
    Dissolved {
        id: StableConfigId,
        octave: u8,
    },
    Split {
        parent: StableConfigId,
        children: Vec<StableConfigId>,
        octave: u8,
    },
    Merged {
        parents: Vec<StableConfigId>,
        child: StableConfigId,
        octave: u8,
    },
    PerturbationResponse {
        id: StableConfigId,
        octave: u8,
        recovered: bool,
        recovery_score: f64,
    },
}

/// Measured dynamical signature of a boundary-maintaining configuration at layer `k`.
#[derive(Clone, Debug)]
pub struct StableConfig {
    pub id: StableConfigId,
    pub layer: LayerIndex,
    /// Unbounded signed `Z^3` lattice coordinates belonging to this configuration (sorted).
    pub sites: Vec<[i64; 3]>,
    /// Volume of each constituent lattice site at `layer` (`8^layer`).
    pub cell_volume: f64,
    /// Euclidean centroid in `layer`-lattice coordinates.
    pub centroid: [f64; 3],
    /// Euclidean centroid displacement per tick since the previous matched step (`[0.0; 3]` on birth).
    pub centroid_velocity: [f64; 3],
    /// Effective bounding radius in `layer`-lattice units.
    pub radius: f64,
    /// Conserved totals integrated over `sites` in scale-invariant units (`quanta / QUANTA_SCALE`).
    pub totals: ConservedTotals,
    /// Mean interior-minus-exterior contrast across density and multi-channel salience.
    pub boundary_contrast: f64,
    /// Measured internal harmonic/dynamical oscillation period in ticks (`>= 1.0`; `1e9` if frozen).
    pub internal_cycle_ticks: f64,
    /// Consecutive ticks during which the configuration preserved its boundary.
    pub persistent_ticks: u64,
    /// Internal spatial density stddev plus mean normalized `WaveletSigma`.
    pub subgrid_sigma: f64,
    /// Fractional boundary turnover per step (measured decay rate).
    pub decay_rate: f64,
    /// Mean phase coherence magnitude in `[0.0, 1.0]`.
    pub phase_coherence: f64,
    /// Mean per-tick L1 change in normalized channel shares across matched single-tick steps.
    pub channel_oscillation: f64,
}

impl StableConfig {
    /// Ratio of observed boundary persistence to internal oscillation cycle.
    #[inline]
    pub fn persistence_ratio(&self) -> f64 {
        self.persistent_ticks as f64 / self.internal_cycle_ticks.max(1.0)
    }

    /// Mean intensive density across constituent sites.
    #[inline]
    pub fn mean_density(&self) -> f64 {
        let vol = self.sites.len() as f64 * self.cell_volume;
        if vol <= 0.0 {
            0.0
        } else {
            self.totals.density / vol
        }
    }
}

/// Parameters governing unsupervised connected-component detection.
#[derive(Clone, Copy, Debug)]
pub struct DetectionParams {
    /// Minimum interior-minus-background contrast required to qualify as a boundary.
    pub min_contrast: f64,
    /// Minimum number of contiguous sites required to form a configuration.
    pub min_sites: usize,
    /// Maximum fraction of loaded layer sites a single bounded configuration may occupy.
    pub max_volume_fraction: f64,
    /// Minimum overlap ratio between consecutive ticks to preserve identity.
    pub min_overlap_jaccard: f64,
}

impl Default for DetectionParams {
    fn default() -> Self {
        Self {
            min_contrast: 0.12,
            min_sites: 4,
            max_volume_fraction: 0.85,
            min_overlap_jaccard: 0.45,
        }
    }
}

#[derive(Clone, Debug)]
struct TrackedState {
    id: StableConfigId,
    sites: Vec<[i64; 3]>,
    persistent_ticks: u64,
    observed_ticks: u64,
    phase_accum: f64,
    last_mean_phase: f64,
    last_centroid: [f64; 3],
    last_velocity: [f64; 3],
    last_radius: f64,
    last_mass: f64,
    last_channel_shares: [f64; N_CHANNELS],
    last_ch_centroids: [[f64; 3]; N_CHANNELS],
    oscillation_accum: f64,
    dyn_flux_accum: f64,
    sample_ticks: u64,
    missed_ticks: u64,
    formed: bool,
}

struct CurrCandidate {
    sites: Vec<[i64; 3]>,
    centroid: [f64; 3],
    ch_centroids: [[f64; 3]; N_CHANNELS],
    radius: f64,
    subgrid_sigma: f64,
    totals: ConservedTotals,
    contrast: f64,
    mean_phase: f64,
    coherence: f64,
    channel_shares: [f64; N_CHANNELS],
}

#[derive(Clone, Copy)]
struct PairScores {
    f_pc: f64,
    b_pc: f64,
    j_eff: f64,
    j_reg: f64,
    m_ratio: f64,
}

/// Tracks emerging, persisting, splitting, and merging `StableConfig`s across ticks of a
/// [`BrickPyramid`].
#[derive(Clone, Debug)]
pub struct ConfigTracker {
    pub params: DetectionParams,
    next_id: u64,
    tracked: Vec<TrackedState>,
    last_configs: Vec<StableConfig>,
    last_lineage: Vec<LineageEvent>,
    pending_lineage: Vec<LineageEvent>,
}

impl ConfigTracker {
    pub fn new(params: DetectionParams) -> Self {
        Self {
            params,
            next_id: 1,
            tracked: Vec::new(),
            last_configs: Vec::new(),
            last_lineage: Vec::new(),
            pending_lineage: Vec::new(),
        }
    }

    pub fn configs(&self) -> &[StableConfig] {
        &self.last_configs
    }

    /// Returns the lineage events emitted during the most recent `observe` / `observe_strided`
    /// pass (plus any `record_perturbation_response` calls appended since).
    pub fn last_lineage_events(&self) -> &[LineageEvent] {
        &self.last_lineage
    }

    /// Drains all accumulated lineage events since the previous drain in deterministic order.
    pub fn drain_lineage_events(&mut self) -> Vec<LineageEvent> {
        std::mem::take(&mut self.pending_lineage)
    }

    /// Records a [`LineageEvent::PerturbationResponse`] from an external or local
    /// [`AttractorStabilityReport`].
    pub fn record_perturbation_response(
        &mut self,
        id: StableConfigId,
        octave: u8,
        report: &AttractorStabilityReport,
    ) {
        let ev = LineageEvent::PerturbationResponse {
            id,
            octave,
            recovered: report.recovery_score >= MIN_ATTRACTOR_RECOVERY,
            recovery_score: report.recovery_score,
        };
        self.last_lineage.push(ev.clone());
        self.pending_lineage.push(ev);
    }

    /// Extracts a localized bounded [`BrickPyramid`] neighborhood around tracked configuration
    /// `id`, executes [`verify_attractor_stability`], records the resulting
    /// [`LineageEvent::PerturbationResponse`], and returns the stability report.
    pub fn probe_config_perturbation(
        &mut self,
        pyramid: &BrickPyramid,
        id: StableConfigId,
        relax_steps: usize,
        dt: f64,
    ) -> Option<AttractorStabilityReport> {
        let cfg = self.lookup(id)?.clone();
        let layer = cfg.layer.0 as u8;
        let reach = cfg.radius + 8.0;

        let prog = pyramid.program_for_layer(layer);
        let mut local_probe = BrickPyramid::with_program(pyramid.universe_seed, prog, false);
        local_probe.set_layer_program(layer, prog);

        for (&key, brick) in &pyramid.bricks {
            if key.layer != layer {
                continue;
            }
            let orig = key.world_cell_origin();
            let b_center = [
                orig[0] as f64 + 0.5 * BRICK_DIM as f64,
                orig[1] as f64 + 0.5 * BRICK_DIM as f64,
                orig[2] as f64 + 0.5 * BRICK_DIM as f64,
            ];
            let half_diag = 0.5 * (3.0_f64).sqrt() * BRICK_DIM as f64;
            if vec3_dist(b_center, cfg.centroid) <= reach + half_diag {
                local_probe.bricks.insert(key, brick.clone());
            }
        }
        // Fallback: include bricks containing at least one site of `cfg` if radius was tiny.
        if local_probe.bricks.is_empty() {
            for &site in &cfg.sites {
                let (bkey, _) = BrickKey::from_cell(layer, site);
                if let Some(brick) = pyramid.bricks.get(&bkey) {
                    local_probe.bricks.insert(bkey, brick.clone());
                }
            }
        }
        local_probe.max_layer = layer;

        let report = verify_attractor_stability(&local_probe, layer, relax_steps, dt);
        self.record_perturbation_response(id, layer, &report);
        Some(report)
    }

    /// Scans all loaded bricks at `layer` in `pyramid` for 6-connected multi-channel salience
    /// clusters (seamlessly crossing `8^3` brick boundaries in unbounded `Z^3`) and updates
    /// persistence and lineage assuming `1` tick elapsed since the previous call.
    pub fn observe(&mut self, pyramid: &BrickPyramid, layer: LayerIndex) -> &[StableConfig] {
        self.observe_strided(pyramid, layer, 1)
    }

    /// Strided observation supporting batched GPU checkpoints (`elapsed_ticks >= 1`):
    /// resolves frame-to-frame identities via a bipartite overlap graph (`Merged`, `Split`,
    /// `1-to-1`, `Formed`, `Dissolved`), derives `internal_cycle_ticks` purely from observed
    /// conserved dynamics (rejecting frozen blobs with `1.0e9`), and accumulates `phase_accum` /
    /// `oscillation_accum` only on `elapsed_ticks == 1` steps so `mean_omega` never aliases.
    pub fn observe_strided(
        &mut self,
        pyramid: &BrickPyramid,
        layer: LayerIndex,
        elapsed_ticks: u64,
    ) -> &[StableConfig] {
        let dt_ticks = elapsed_ticks.max(1);
        let layer_u8 = layer.0 as u8;
        let inv_unit = 1.0 / CellQuanta::quanta_unit_f64(layer_u8);
        let inv_qscale = 1.0 / QUANTA_SCALE as f64;
        let vac_en_norm = VAC_ENERGY_QUANTA_K0 as f64 / QUANTA_SCALE as f64;
        let site_volume = 8.0_f64.powi(layer.0 as i32);

        // Pass 1: Layer-wide mean channels, excess energy, and phase phasor.
        let mut total_sites = 0usize;
        let mut sum_u = [0.0_f64; N_CHANNELS];
        let mut sum_d = 0.0_f64;
        let mut max_d = 0.0_f64;
        let mut min_d = f64::INFINITY;
        let mut sum_ex = 0.0_f64;
        let mut sum_cos = 0.0_f64;
        let mut sum_sin = 0.0_f64;

        for (key, brick) in &pyramid.bricks {
            if key.layer != layer_u8 {
                continue;
            }
            for site in brick.cells.iter() {
                let mut rho = 0.0_f64;
                for c in 0..N_CHANNELS {
                    let uc = site.channels[c] as f64 * inv_unit;
                    sum_u[c] += uc;
                    rho += uc;
                }
                sum_d += rho;
                max_d = max_d.max(rho);
                min_d = min_d.min(rho);
                let ex = (site.energy as f64 * inv_unit - vac_en_norm).max(0.0);
                sum_ex += ex;
                let (sp, cp) = site.phase_rad().sin_cos();
                sum_cos += cp;
                sum_sin += sp;
                total_sites += 1;
            }
        }

        if total_sites == 0 {
            let mut step_lineage = Vec::new();
            for prev in &self.tracked {
                if prev.formed {
                    step_lineage.push(LineageEvent::Dissolved {
                        id: prev.id,
                        octave: layer_u8,
                    });
                }
            }
            sort_lineage_events(&mut step_lineage);
            self.last_lineage = step_lineage.clone();
            self.pending_lineage.extend(step_lineage);
            self.tracked.clear();
            self.last_configs.clear();
            return &self.last_configs;
        }

        let nf = total_sites as f64;
        let mean_d = sum_d / nf;
        let mean_d_safe = mean_d.max(1e-9);
        let bar_w = [
            (sum_u[0] / nf) / mean_d_safe,
            (sum_u[1] / nf) / mean_d_safe,
            (sum_u[2] / nf) / mean_d_safe,
            (sum_u[3] / nf) / mean_d_safe,
        ];
        let bar_ex = sum_ex / nf;
        let bar_zx = sum_cos / nf;
        let bar_zy = sum_sin / nf;
        let bar_z_mag = bar_zx.hypot(bar_zy);
        let (bar_ux, bar_uy) = if bar_z_mag > 1e-9 {
            (bar_zx / bar_z_mag, bar_zy / bar_z_mag)
        } else {
            (0.0, 0.0)
        };

        // Pass 2: Evaluate multi-channel salience per site (`s_rho.max(s_pol + s_ex + s_phi)`).
        let mut sum_sal = 0.0_f64;
        let mut max_sal = 0.0_f64;
        let mut min_sal = f64::INFINITY;

        let site_salience = |site: &CellQuanta| -> (f64, f64) {
            let u = [
                site.channels[0] as f64 * inv_unit,
                site.channels[1] as f64 * inv_unit,
                site.channels[2] as f64 * inv_unit,
                site.channels[3] as f64 * inv_unit,
            ];
            let rho = u[0] + u[1] + u[2] + u[3];
            let s_rho = (rho - mean_d).max(0.0);
            let mut pol_l1 = 0.0_f64;
            for c in 0..N_CHANNELS {
                pol_l1 += (u[c] - rho * bar_w[c]).abs();
            }
            let s_pol = 0.5 * pol_l1;
            let ex = (site.energy as f64 * inv_unit - vac_en_norm).max(0.0);
            let s_ex = 0.35 * (ex - bar_ex).max(0.0);
            let s_phi = if bar_z_mag > 0.35 && rho > 0.15 {
                let (sp, cp) = site.phase_rad().sin_cos();
                0.20 * rho * (bar_z_mag - 0.35) * (cp - bar_ux).hypot(sp - bar_uy)
            } else {
                0.0
            };
            (rho, s_rho.max(s_pol + s_ex + s_phi))
        };

        for (key, brick) in &pyramid.bricks {
            if key.layer != layer_u8 {
                continue;
            }
            for site in brick.cells.iter() {
                let (_, sal) = site_salience(site);
                sum_sal += sal;
                max_sal = max_sal.max(sal);
                min_sal = min_sal.min(sal);
            }
        }

        if (max_sal - min_sal) < self.params.min_contrast * 0.5
            && (max_d - min_d) < self.params.min_contrast
        {
            // Retain established tracks across brief breathing dropouts up to 4 ticks,
            // emitting `Dissolved` when a formed track expires.
            let mut kept_tracks = Vec::new();
            let mut step_lineage = Vec::new();
            for prev in &self.tracked {
                if prev.persistent_ticks >= 6 {
                    let next_missed = prev.missed_ticks + dt_ticks;
                    if next_missed <= 4 {
                        let mut kept = prev.clone();
                        kept.missed_ticks = next_missed;
                        kept_tracks.push(kept);
                        continue;
                    }
                }
                if prev.formed {
                    step_lineage.push(LineageEvent::Dissolved {
                        id: prev.id,
                        octave: layer_u8,
                    });
                }
            }
            sort_lineage_events(&mut step_lineage);
            self.last_lineage = step_lineage.clone();
            self.pending_lineage.extend(step_lineage);
            self.tracked = kept_tracks;
            self.last_configs.clear();
            return &self.last_configs;
        }

        let mean_sal = sum_sal / nf;
        let sal_threshold = (mean_sal + 0.35 * self.params.min_contrast)
            .max(mean_sal + 0.35 * (max_sal - mean_sal));
        let d_threshold = mean_d + 0.35 * self.params.min_contrast;

        struct SiteSample {
            quanta: CellQuanta,
            density: f64,
            salience: f64,
            wavelet_sigma: f64,
        }

        let mut active_map: HashMap<[i64; 3], SiteSample> = HashMap::new();
        let mut all_sum_d_outside = sum_d;
        let mut all_sum_sal_outside = sum_sal;

        for (&key, brick) in &pyramid.bricks {
            if key.layer != layer_u8 {
                continue;
            }
            let origin = key.world_cell_origin();
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let lidx = Brick::cell_index(lx, ly, lz);
                        let quanta = brick.cells[lidx];
                        let (d, sal) = site_salience(&quanta);
                        if sal >= sal_threshold || d >= d_threshold {
                            let xyz = [
                                origin[0] + lx as i64,
                                origin[1] + ly as i64,
                                origin[2] + lz as i64,
                            ];
                            let w_sig = brick.subgrid_wavelets[lidx]
                                .as_ref()
                                .map_or(0.0, |w| w.l1_norm as f64 * inv_unit);
                            active_map.insert(
                                xyz,
                                SiteSample {
                                    quanta,
                                    density: d,
                                    salience: sal,
                                    wavelet_sigma: w_sig,
                                },
                            );
                        }
                    }
                }
            }
        }

        let mut active_coords: Vec<[i64; 3]> = active_map.keys().copied().collect();
        active_coords.sort_unstable();

        let mut visited: HashSet<[i64; 3]> = HashSet::with_capacity(active_coords.len());
        let mut raw_clusters: Vec<Vec<[i64; 3]>> = Vec::new();
        let max_sites = (nf * self.params.max_volume_fraction).floor() as usize;

        const DIRS: [[i64; 3]; 6] = [
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ];

        for start in active_coords {
            if visited.contains(&start) {
                continue;
            }
            let mut queue = VecDeque::new();
            let mut cluster = Vec::new();
            visited.insert(start);
            queue.push_back(start);

            while let Some(cur) = queue.pop_front() {
                cluster.push(cur);
                for d in DIRS {
                    let nb = [cur[0] + d[0], cur[1] + d[1], cur[2] + d[2]];
                    if active_map.contains_key(&nb) && visited.insert(nb) {
                        queue.push_back(nb);
                    }
                }
            }

            if cluster.len() >= self.params.min_sites && cluster.len() <= max_sites {
                cluster.sort_unstable();
                raw_clusters.push(cluster);
            }
        }

        // Compute background density and salience outside all accepted candidate clusters.
        let mut cluster_site_cnt = 0usize;
        for cl in &raw_clusters {
            for xyz in cl {
                let s = &active_map[xyz];
                all_sum_d_outside -= s.density;
                all_sum_sal_outside -= s.salience;
                cluster_site_cnt += 1;
            }
        }
        let bg_cnt = total_sites.saturating_sub(cluster_site_cnt);
        let (bg_mean_d, bg_mean_sal) = if bg_cnt > 0 {
            (
                all_sum_d_outside / bg_cnt as f64,
                all_sum_sal_outside / bg_cnt as f64,
            )
        } else {
            (mean_d, mean_sal)
        };

        // Extract deterministic candidate list sorted by first site coordinate.
        let mut curr: Vec<CurrCandidate> = Vec::with_capacity(raw_clusters.len());
        for sites in raw_clusters {
            let n_sites = sites.len() as f64;
            let mut int_d_sum = 0.0_f64;
            let mut int_sal_sum = 0.0_f64;
            for p in &sites {
                let s = &active_map[p];
                int_d_sum += s.density;
                int_sal_sum += s.salience;
            }
            let interior_mean_d = int_d_sum / n_sites;
            let interior_mean_sal = int_sal_sum / n_sites;
            let contrast = (interior_mean_d - bg_mean_d).max(interior_mean_sal - bg_mean_sal);
            if contrast < self.params.min_contrast {
                continue;
            }

            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut centroid = [0.0_f64; 3];
            let mut ch_w_sum = [0.0_f64; N_CHANNELS];
            let mut ch_pos_sum = [[0.0_f64; 3]; N_CHANNELS];
            let mut totals = ConservedTotals::default();
            let mut sigma_sum = 0.0_f64;

            for &xyz in &sites {
                let s = &active_map[&xyz];
                let p = s.quanta.phase_rad();
                sx += p.cos();
                sy += p.sin();
                let fx = xyz[0] as f64;
                let fy = xyz[1] as f64;
                let fz = xyz[2] as f64;
                centroid[0] += fx;
                centroid[1] += fy;
                centroid[2] += fz;

                totals.density += s.quanta.mass() as f64 * inv_qscale;
                for c in 0..N_CHANNELS {
                    let uc = s.quanta.channels[c] as f64 * inv_qscale;
                    totals.channels[c] += uc;
                    let wc = uc.max(0.0);
                    ch_w_sum[c] += wc;
                    ch_pos_sum[c][0] += wc * fx;
                    ch_pos_sum[c][1] += wc * fy;
                    ch_pos_sum[c][2] += wc * fz;
                }
                totals.energy += s.quanta.energy as f64 * inv_qscale;
                totals.charge += s.quanta.charge as f64 * inv_qscale;
                for a in 0..3 {
                    totals.momentum[a] += s.quanta.momentum[a] as f64 * inv_qscale;
                }
                sigma_sum += s.wavelet_sigma;
            }

            centroid[0] /= n_sites;
            centroid[1] /= n_sites;
            centroid[2] /= n_sites;

            let mut ch_centroids = [centroid; N_CHANNELS];
            for c in 0..N_CHANNELS {
                if ch_w_sum[c] > 1e-12 {
                    ch_centroids[c] = [
                        ch_pos_sum[c][0] / ch_w_sum[c],
                        ch_pos_sum[c][1] / ch_w_sum[c],
                        ch_pos_sum[c][2] / ch_w_sum[c],
                    ];
                }
            }

            let mut max_r2 = 0.0_f64;
            let mut site_var = 0.0_f64;
            for &xyz in &sites {
                let dx = xyz[0] as f64 - centroid[0];
                let dy = xyz[1] as f64 - centroid[1];
                let dz = xyz[2] as f64 - centroid[2];
                max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
                let dd = active_map[&xyz].density - interior_mean_d;
                site_var += dd * dd;
            }
            let radius = max_r2.sqrt();
            let subgrid_sigma = ((site_var / n_sites).sqrt() + sigma_sum / n_sites).max(0.0);
            let mean_phase = sy.atan2(sx).rem_euclid(TAU);
            let coherence = ((sx * sx + sy * sy).sqrt() / n_sites).clamp(0.0, 1.0);

            let tot_ch_sum: f64 = totals.channels.iter().sum();
            let channel_shares = if tot_ch_sum > 1e-12 {
                [
                    totals.channels[0] / tot_ch_sum,
                    totals.channels[1] / tot_ch_sum,
                    totals.channels[2] / tot_ch_sum,
                    totals.channels[3] / tot_ch_sum,
                ]
            } else {
                [0.25; N_CHANNELS]
            };

            curr.push(CurrCandidate {
                sites,
                centroid,
                ch_centroids,
                radius,
                subgrid_sigma,
                totals,
                contrast,
                mean_phase,
                coherence,
                channel_shares,
            });
        }
        curr.sort_by_key(|c| c.sites[0]);

        // Build bipartite overlap score matrix `scores[p][c]`.
        let n_prev = self.tracked.len();
        let n_curr = curr.len();
        let mut scores = vec![
            vec![
                PairScores {
                    f_pc: 0.0,
                    b_pc: 0.0,
                    j_eff: 0.0,
                    j_reg: 0.0,
                    m_ratio: 0.0,
                };
                n_curr
            ];
            n_prev
        ];

        for (p, prev) in self.tracked.iter().enumerate() {
            let eff_dt_f = (dt_ticks + prev.missed_ticks) as f64;
            let dv = [
                (prev.last_velocity[0] * eff_dt_f).round() as i64,
                (prev.last_velocity[1] * eff_dt_f).round() as i64,
                (prev.last_velocity[2] * eff_dt_f).round() as i64,
            ];
            let pred_c = [
                prev.last_centroid[0] + prev.last_velocity[0] * eff_dt_f,
                prev.last_centroid[1] + prev.last_velocity[1] * eff_dt_f,
                prev.last_centroid[2] + prev.last_velocity[2] * eff_dt_f,
            ];

            for (c, cand) in curr.iter().enumerate() {
                let err_c = vec3_dist(cand.centroid, pred_c);
                let max_causal_sm =
                    3.5_f64.max(1.25 * (cand.radius + prev.last_radius) + 0.85 * eff_dt_f);

                let inter_raw = shifted_intersection_count(&prev.sites, [0, 0, 0], &cand.sites);
                let inter_vel = shifted_intersection_count(&prev.sites, dv, &cand.sites);
                let inter = inter_raw.max(inter_vel);

                let (f_pc, b_pc) = if err_c <= max_causal_sm {
                    (
                        inter as f64 / prev.sites.len().max(1) as f64,
                        inter as f64 / cand.sites.len().max(1) as f64,
                    )
                } else {
                    (0.0, 0.0)
                };

                let j_raw = jaccard_from_inter(inter_raw, prev.sites.len(), cand.sites.len());
                let j_vel = jaccard_from_inter(inter_vel, prev.sites.len(), cand.sites.len());
                let max_causal_1to1 =
                    2.5_f64.max(0.85 * cand.radius.max(prev.last_radius) + 0.75 * eff_dt_f);
                let r_ratio =
                    cand.radius.min(prev.last_radius) / cand.radius.max(prev.last_radius).max(0.5);
                let m_ratio = cand.totals.density.min(prev.last_mass)
                    / cand.totals.density.max(prev.last_mass).max(1e-6);

                let j_reg = if err_c <= max_causal_1to1 && r_ratio >= 0.45 && m_ratio >= 0.55 {
                    let dc = [
                        (cand.centroid[0] - prev.last_centroid[0]).round() as i64,
                        (cand.centroid[1] - prev.last_centroid[1]).round() as i64,
                        (cand.centroid[2] - prev.last_centroid[2]).round() as i64,
                    ];
                    0.90 * shifted_jaccard_coords(&prev.sites, dc, &cand.sites)
                } else {
                    0.0
                };

                let j_eff = j_raw.max(j_vel).max(j_reg);
                scores[p][c] = PairScores {
                    f_pc,
                    b_pc,
                    j_eff,
                    j_reg,
                    m_ratio,
                };
            }
        }

        let mut claimed_prev = vec![false; n_prev];
        let mut claimed_curr = vec![false; n_curr];
        let mut next_tracked = Vec::with_capacity(n_curr + n_prev);
        let mut configs = Vec::with_capacity(n_curr);
        let mut step_lineage: Vec<LineageEvent> = Vec::new();

        // Stage 1 — Merged (many-to-1): parents whose best F_pc >= 0.40 maps to the same child `c`.
        let mut best_target_for_p: Vec<Option<usize>> = vec![None; n_prev];
        for (p, row) in scores.iter().enumerate() {
            let mut best: Option<(usize, f64)> = None;
            for (c, sc) in row.iter().enumerate() {
                let f = sc.f_pc;
                if f >= 0.40 && best.is_none_or(|(_, bf)| f > bf) {
                    best = Some((c, f));
                }
            }
            best_target_for_p[p] = best.map(|(c, _)| c);
        }

        for c in 0..n_curr {
            let parents: Vec<usize> = (0..n_prev)
                .filter(|&p| !claimed_prev[p] && best_target_for_p[p] == Some(c))
                .collect();
            if parents.len() < 2 {
                continue;
            }
            claimed_curr[c] = true;
            for &p in &parents {
                claimed_prev[p] = true;
            }

            let cand = &curr[c];
            let child_id = StableConfigId(self.next_id);
            self.next_id += 1;

            let mut parent_ids: Vec<StableConfigId> =
                parents.iter().map(|&p| self.tracked[p].id).collect();
            parent_ids.sort_unstable();

            let mut max_pers = 1_u64;
            let mut any_formed = false;
            let mut w_mass = 0.0_f64;
            let mut vel_sum = [0.0_f64; 3];
            let mut phase_accum_w = 0.0_f64;
            let mut dyn_accum_w = 0.0_f64;
            let mut osc_accum_w = 0.0_f64;
            let mut obs_ticks_max = dt_ticks;
            let mut sample_ticks_max = 1_u64;

            for &p in &parents {
                let prev = &self.tracked[p];
                let eff_dt = dt_ticks + prev.missed_ticks;
                let eff_dt_f = eff_dt as f64;
                max_pers = max_pers.max(prev.persistent_ticks + eff_dt);
                any_formed |= prev.formed;
                let m = prev.last_mass.max(1e-6);
                w_mass += m;
                let v_est = [
                    (cand.centroid[0] - prev.last_centroid[0]) / eff_dt_f,
                    (cand.centroid[1] - prev.last_centroid[1]) / eff_dt_f,
                    (cand.centroid[2] - prev.last_centroid[2]) / eff_dt_f,
                ];
                for a in 0..3 {
                    vel_sum[a] += m * (0.5 * v_est[a] + 0.5 * prev.last_velocity[a]);
                }
                phase_accum_w += m * prev.phase_accum;
                dyn_accum_w += m * (prev.dyn_flux_accum + 0.25 * eff_dt_f);
                osc_accum_w += m * prev.oscillation_accum;
                obs_ticks_max = obs_ticks_max.max(prev.observed_ticks + eff_dt);
                sample_ticks_max = sample_ticks_max.max(prev.sample_ticks);
            }

            let vel = [vel_sum[0] / w_mass, vel_sum[1] / w_mass, vel_sum[2] / w_mass];
            let phase_accum = phase_accum_w / w_mass;
            let dyn_flux_accum = dyn_accum_w / w_mass;
            let oscillation_accum = osc_accum_w / w_mass;
            let mean_osc = if sample_ticks_max > 1 {
                oscillation_accum / (sample_ticks_max - 1) as f64
            } else {
                0.0
            };
            let cycle_ticks = compute_empirical_cycle_ticks(
                dyn_flux_accum,
                obs_ticks_max,
                phase_accum,
                sample_ticks_max,
            );
            let formed = any_formed || max_pers >= FORMATION_TICKS;

            next_tracked.push(TrackedState {
                id: child_id,
                sites: cand.sites.clone(),
                persistent_ticks: max_pers,
                observed_ticks: obs_ticks_max,
                phase_accum,
                last_mean_phase: cand.mean_phase,
                last_centroid: cand.centroid,
                last_velocity: vel,
                last_radius: cand.radius,
                last_mass: cand.totals.density,
                last_channel_shares: cand.channel_shares,
                last_ch_centroids: cand.ch_centroids,
                oscillation_accum,
                dyn_flux_accum,
                sample_ticks: sample_ticks_max,
                missed_ticks: 0,
                formed,
            });
            configs.push(StableConfig {
                id: child_id,
                layer,
                sites: cand.sites.clone(),
                cell_volume: site_volume,
                centroid: cand.centroid,
                centroid_velocity: vel,
                radius: cand.radius,
                totals: cand.totals,
                boundary_contrast: cand.contrast,
                internal_cycle_ticks: cycle_ticks,
                persistent_ticks: max_pers,
                subgrid_sigma: cand.subgrid_sigma,
                decay_rate: 0.0,
                phase_coherence: cand.coherence,
                channel_oscillation: mean_osc,
            });
            step_lineage.push(LineageEvent::Merged {
                parents: parent_ids,
                child: child_id,
                octave: layer_u8,
            });
        }

        // Stage 2 — Split (1-to-many): unclaimed children whose best unclaimed B_pc >= 0.40 maps to parent `p`.
        let mut best_parent_for_c: Vec<Option<usize>> = vec![None; n_curr];
        for c in 0..n_curr {
            if claimed_curr[c] {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for p in 0..n_prev {
                if claimed_prev[p] {
                    continue;
                }
                let b = scores[p][c].b_pc;
                if b >= 0.40 && best.is_none_or(|(_, bb)| b > bb) {
                    best = Some((p, b));
                }
            }
            best_parent_for_c[c] = best.map(|(p, _)| p);
        }

        for p in 0..n_prev {
            if claimed_prev[p] {
                continue;
            }
            let children_idx: Vec<usize> = (0..n_curr)
                .filter(|&c| !claimed_curr[c] && best_parent_for_c[c] == Some(p))
                .collect();
            if children_idx.len() < 2 {
                continue;
            }
            claimed_prev[p] = true;
            for &c in &children_idx {
                claimed_curr[c] = true;
            }

            let prev = &self.tracked[p];
            let eff_dt = dt_ticks + prev.missed_ticks;
            let eff_dt_f = eff_dt as f64;
            let inherited_pers = if prev.persistent_ticks >= 20 {
                (prev.persistent_ticks / 2).max(1)
            } else {
                1
            };
            let mut child_ids = Vec::with_capacity(children_idx.len());

            for &c in &children_idx {
                let cand = &curr[c];
                let child_id = StableConfigId(self.next_id);
                self.next_id += 1;
                child_ids.push(child_id);

                let vel = [
                    (cand.centroid[0] - prev.last_centroid[0]) / eff_dt_f,
                    (cand.centroid[1] - prev.last_centroid[1]) / eff_dt_f,
                    (cand.centroid[2] - prev.last_centroid[2]) / eff_dt_f,
                ];
                let speed = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
                let next_dyn = prev.dyn_flux_accum + (0.5 * speed + 0.25) * eff_dt_f;
                let next_obs = prev.observed_ticks.max(1) + eff_dt;
                let cycle_ticks = compute_empirical_cycle_ticks(
                    next_dyn,
                    next_obs,
                    prev.phase_accum,
                    prev.sample_ticks,
                );
                let mean_osc = if prev.sample_ticks > 1 {
                    prev.oscillation_accum / (prev.sample_ticks - 1) as f64
                } else {
                    0.0
                };

                next_tracked.push(TrackedState {
                    id: child_id,
                    sites: cand.sites.clone(),
                    persistent_ticks: inherited_pers,
                    observed_ticks: next_obs,
                    phase_accum: prev.phase_accum,
                    last_mean_phase: cand.mean_phase,
                    last_centroid: cand.centroid,
                    last_velocity: vel,
                    last_radius: cand.radius,
                    last_mass: cand.totals.density,
                    last_channel_shares: cand.channel_shares,
                    last_ch_centroids: cand.ch_centroids,
                    oscillation_accum: prev.oscillation_accum,
                    dyn_flux_accum: next_dyn,
                    sample_ticks: prev.sample_ticks,
                    missed_ticks: 0,
                    formed: prev.formed,
                });
                configs.push(StableConfig {
                    id: child_id,
                    layer,
                    sites: cand.sites.clone(),
                    cell_volume: site_volume,
                    centroid: cand.centroid,
                    centroid_velocity: vel,
                    radius: cand.radius,
                    totals: cand.totals,
                    boundary_contrast: cand.contrast,
                    internal_cycle_ticks: cycle_ticks,
                    persistent_ticks: inherited_pers,
                    subgrid_sigma: cand.subgrid_sigma,
                    decay_rate: 0.0,
                    phase_coherence: cand.coherence,
                    channel_oscillation: mean_osc,
                });
            }

            child_ids.sort_unstable();
            step_lineage.push(LineageEvent::Split {
                parent: prev.id,
                children: child_ids,
                octave: layer_u8,
            });
        }

        // Stage 3 — 1-to-1 continuity greedy match + `Formed` lifecycle transition.
        let mut match_pairs: Vec<(f64, usize, usize)> = Vec::new();
        for p in 0..n_prev {
            if claimed_prev[p] {
                continue;
            }
            for c in 0..n_curr {
                if claimed_curr[c] {
                    continue;
                }
                let sc = scores[p][c];
                let accepted = sc.j_eff >= self.params.min_overlap_jaccard
                    || (sc.j_reg >= 0.36 && sc.m_ratio >= 0.70);
                if accepted {
                    match_pairs.push((sc.j_eff, p, c));
                }
            }
        }
        match_pairs.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| self.tracked[a.1].id.cmp(&self.tracked[b.1].id))
                .then_with(|| a.2.cmp(&b.2))
        });

        for (jaccard, p, c) in match_pairs {
            if claimed_prev[p] || claimed_curr[c] {
                continue;
            }
            claimed_prev[p] = true;
            claimed_curr[c] = true;

            let prev = &self.tracked[p];
            let cand = &curr[c];
            let eff_dt = dt_ticks + prev.missed_ticks;
            let eff_dt_f = eff_dt as f64;

            let vel = [
                (cand.centroid[0] - prev.last_centroid[0]) / eff_dt_f,
                (cand.centroid[1] - prev.last_centroid[1]) / eff_dt_f,
                (cand.centroid[2] - prev.last_centroid[2]) / eff_dt_f,
            ];
            let smooth_vel = if prev.observed_ticks > 0 {
                [
                    0.6 * vel[0] + 0.4 * prev.last_velocity[0],
                    0.6 * vel[1] + 0.4 * prev.last_velocity[1],
                    0.6 * vel[2] + 0.4 * prev.last_velocity[2],
                ]
            } else {
                vel
            };
            let speed = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();

            let mut share_l1_delta = 0.0_f64;
            let mut ch_shift_sum = 0.0_f64;
            for ch in 0..N_CHANNELS {
                share_l1_delta += (cand.channel_shares[ch] - prev.last_channel_shares[ch]).abs();
                ch_shift_sum += vec3_dist(cand.ch_centroids[ch], prev.last_ch_centroids[ch]);
            }
            let mean_ch_centroid_shift = ch_shift_sum / N_CHANNELS as f64;
            let rad_delta = (cand.radius - prev.last_radius).abs() / cand.radius.max(1.0);
            let step_dyn = (share_l1_delta / eff_dt_f)
                + 0.5 * (mean_ch_centroid_shift / eff_dt_f)
                + 0.5 * speed
                + 0.25 * (((1.0 - jaccard) + rad_delta) / eff_dt_f);

            let next_dyn_accum = prev.dyn_flux_accum + step_dyn * eff_dt_f;
            let next_obs_ticks = prev.observed_ticks + eff_dt;
            let next_pers = prev.persistent_ticks + eff_dt;

            let (next_phase_accum, next_samples, next_osc_accum) = if eff_dt == 1 {
                let dp = shortest_angle_delta(prev.last_mean_phase, cand.mean_phase).abs();
                (
                    prev.phase_accum + dp,
                    prev.sample_ticks + 1,
                    prev.oscillation_accum + share_l1_delta,
                )
            } else {
                (prev.phase_accum, prev.sample_ticks, prev.oscillation_accum)
            };
            let mean_osc = if next_samples > 1 {
                next_osc_accum / (next_samples - 1) as f64
            } else {
                0.0
            };
            let cycle_ticks = compute_empirical_cycle_ticks(
                next_dyn_accum,
                next_obs_ticks,
                next_phase_accum,
                next_samples,
            );

            let mut formed = prev.formed;
            if !formed && next_pers >= FORMATION_TICKS {
                formed = true;
                step_lineage.push(LineageEvent::Formed {
                    id: prev.id,
                    octave: layer_u8,
                });
            }

            next_tracked.push(TrackedState {
                id: prev.id,
                sites: cand.sites.clone(),
                persistent_ticks: next_pers,
                observed_ticks: next_obs_ticks,
                phase_accum: next_phase_accum,
                last_mean_phase: cand.mean_phase,
                last_centroid: cand.centroid,
                last_velocity: smooth_vel,
                last_radius: cand.radius,
                last_mass: cand.totals.density,
                last_channel_shares: cand.channel_shares,
                last_ch_centroids: cand.ch_centroids,
                oscillation_accum: next_osc_accum,
                dyn_flux_accum: next_dyn_accum,
                sample_ticks: next_samples,
                missed_ticks: 0,
                formed,
            });
            configs.push(StableConfig {
                id: prev.id,
                layer,
                sites: cand.sites.clone(),
                cell_volume: site_volume,
                centroid: cand.centroid,
                centroid_velocity: vel,
                radius: cand.radius,
                totals: cand.totals,
                boundary_contrast: cand.contrast,
                internal_cycle_ticks: cycle_ticks,
                persistent_ticks: next_pers,
                subgrid_sigma: cand.subgrid_sigma,
                decay_rate: ((1.0 - jaccard) / eff_dt_f).clamp(0.0, 1.0),
                phase_coherence: cand.coherence,
                channel_oscillation: mean_osc,
            });
        }

        // Unmatched new clusters start at persistent_ticks = 1 (`formed = false`).
        for (c, cand) in curr.into_iter().enumerate() {
            if claimed_curr[c] {
                continue;
            }
            let id = StableConfigId(self.next_id);
            self.next_id += 1;
            next_tracked.push(TrackedState {
                id,
                sites: cand.sites.clone(),
                persistent_ticks: 1,
                observed_ticks: 0,
                phase_accum: 0.0,
                last_mean_phase: cand.mean_phase,
                last_centroid: cand.centroid,
                last_velocity: [0.0; 3],
                last_radius: cand.radius,
                last_mass: cand.totals.density,
                last_channel_shares: cand.channel_shares,
                last_ch_centroids: cand.ch_centroids,
                oscillation_accum: 0.0,
                dyn_flux_accum: 0.0,
                sample_ticks: 1,
                missed_ticks: 0,
                formed: false,
            });
            configs.push(StableConfig {
                id,
                layer,
                sites: cand.sites,
                cell_volume: site_volume,
                centroid: cand.centroid,
                centroid_velocity: [0.0; 3],
                radius: cand.radius,
                totals: cand.totals,
                boundary_contrast: cand.contrast,
                internal_cycle_ticks: 64.0,
                persistent_ticks: 1,
                subgrid_sigma: cand.subgrid_sigma,
                decay_rate: 0.0,
                phase_coherence: cand.coherence,
                channel_oscillation: 0.0,
            });
        }

        // Stage 4 — Breathing hysteresis & `Dissolved` emission on expiry.
        for (p, prev) in self.tracked.iter().enumerate() {
            if claimed_prev[p] {
                continue;
            }
            if prev.persistent_ticks >= 6 {
                let next_missed = prev.missed_ticks + dt_ticks;
                if next_missed <= 4 {
                    let mut kept = prev.clone();
                    kept.missed_ticks = next_missed;
                    next_tracked.push(kept);
                    continue;
                }
            }
            if prev.formed {
                step_lineage.push(LineageEvent::Dissolved {
                    id: prev.id,
                    octave: layer_u8,
                });
            }
        }

        configs.sort_by_key(|c| c.id.0);
        sort_lineage_events(&mut step_lineage);
        self.last_lineage = step_lineage.clone();
        self.pending_lineage.extend(step_lineage);
        self.tracked = next_tracked;
        self.last_configs = configs;
        &self.last_configs
    }

    pub fn lookup(&self, id: StableConfigId) -> Option<&StableConfig> {
        self.last_configs.iter().find(|c| c.id == id)
    }

    pub fn id_map(&self) -> HashMap<StableConfigId, &StableConfig> {
        self.last_configs.iter().map(|c| (c.id, c)).collect()
    }
}

#[inline]
fn compute_empirical_cycle_ticks(
    dyn_flux_accum: f64,
    observed_ticks: u64,
    phase_accum: f64,
    sample_ticks: u64,
) -> f64 {
    let mean_dyn = dyn_flux_accum / observed_ticks.max(1) as f64;
    if mean_dyn < 1.0e-6 {
        return 1.0e9;
    }
    let omega_phase = if sample_ticks > 1 {
        phase_accum / (sample_ticks - 1) as f64
    } else {
        0.0
    };
    let omega_eff = omega_phase.max(TAU * mean_dyn);
    if omega_eff <= 1.0e-6 {
        1.0e9
    } else {
        (TAU / omega_eff).clamp(1.0, 64.0)
    }
}

fn lineage_sort_key(ev: &LineageEvent) -> (u8, u64, u64) {
    match ev {
        LineageEvent::Merged { child, parents, .. } => {
            (0, child.0, parents.first().map_or(0, |p| p.0))
        }
        LineageEvent::Split {
            parent, children, ..
        } => (1, parent.0, children.first().map_or(0, |c| c.0)),
        LineageEvent::Formed { id, octave } => (2, id.0, *octave as u64),
        LineageEvent::Dissolved { id, octave } => (3, id.0, *octave as u64),
        LineageEvent::PerturbationResponse { id, octave, .. } => (4, id.0, *octave as u64),
    }
}

fn sort_lineage_events(events: &mut [LineageEvent]) {
    events.sort_by_key(lineage_sort_key);
}

#[inline]
fn vec3_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// O(|a| + |b|) intersection count between sorted `a + shift` and sorted `b`.
fn shifted_intersection_count(a: &[[i64; 3]], shift: [i64; 3], b: &[[i64; 3]]) -> usize {
    let mut i = 0;
    let mut j = 0;
    let mut inter = 0usize;
    while i < a.len() && j < b.len() {
        let sa = [
            a[i][0].saturating_add(shift[0]),
            a[i][1].saturating_add(shift[1]),
            a[i][2].saturating_add(shift[2]),
        ];
        match sa.cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    inter
}

#[inline]
fn jaccard_from_inter(inter: usize, len_a: usize, len_b: usize) -> f64 {
    let union = len_a + len_b - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

/// O(|a| + |b|) Jaccard overlap between sorted `a + shift` and sorted `b`.
fn shifted_jaccard_coords(a: &[[i64; 3]], shift: [i64; 3], b: &[[i64; 3]]) -> f64 {
    let inter = shifted_intersection_count(a, shift, b);
    jaccard_from_inter(inter, a.len(), b.len())
}

fn shortest_angle_delta(from: f64, to: f64) -> f64 {
    let mut d = (to - from).rem_euclid(TAU);
    if d > std::f64::consts::PI {
        d -= TAU;
    }
    d
}
