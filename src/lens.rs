//! Neutral moving observer window, conservation-safe variance perturbation, and conserved host
//! actuation ports operating directly on [`BrickPyramid`].

use std::collections::HashSet;

use crate::config::{StableConfig, StableConfigId};
use crate::graduation::MIN_PERSISTENCE_RATIO;
use crate::primitive::{ConservedTotals, LayerIndex, N_CHANNELS};
use crate::pyramid::{Brick, BrickKey, BrickPyramid, CellQuanta, BRICK_DIM};

/// Minimum allowed attention span in layers/octaves.
pub const MIN_ATTENTION_SPAN_LAYERS: u16 = 1;

/// Maximum allowed attention span in layers/octaves (forbids omniscient all-scale views).
pub const MAX_ATTENTION_SPAN_LAYERS: u16 = 16;

/// Maximum fractional subgrid variance tilt permitted per perturbation beat.
pub const MAX_VARIANCE_TILT: f64 = 0.15;

/// Minimum phase coherence required for a host `StableConfig` to execute active verbs.
pub const MIN_HOST_COHERENCE: f64 = 0.30;

/// Errors returned loudly by observer, perturbation, and actuation ports.
#[derive(Clone, Debug, PartialEq)]
pub enum LensError {
    InvalidAttentionSpan {
        requested: u16,
    },
    LayerOutOfBounds {
        layer: LayerIndex,
    },
    PerturbationInsideActiveFineWindow {
        target_layer: LayerIndex,
    },
    TiltOutOfBounds {
        requested: f64,
        max_allowed: f64,
    },
    ConservationViolation {
        max_abs_diff: f64,
    },
    MissingHost,
    IncoherentHostActuation {
        host: StableConfigId,
        persistence_ratio: f64,
        phase_coherence: f64,
    },
    InsufficientHostEnergy {
        required: i64,
        available: i64,
    },
}

/// Finite-bandwidth moving refinement frustum tracking a focal layer across `span_layers` (`1..=16`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ObserverWindow {
    pub focal_layer: LayerIndex,
    pub span_layers: u16,
    /// Unbounded signed `Z^3` focal center in focal-layer lattice coordinates.
    pub center: [i64; 3],
    pub horizon_radius: usize,
    pub host: Option<StableConfigId>,
}

impl ObserverWindow {
    pub fn new(
        focal_layer: LayerIndex,
        span_layers: u16,
        center: [i64; 3],
        horizon_radius: usize,
    ) -> Result<Self, LensError> {
        if !(MIN_ATTENTION_SPAN_LAYERS..=MAX_ATTENTION_SPAN_LAYERS).contains(&span_layers) {
            return Err(LensError::InvalidAttentionSpan {
                requested: span_layers,
            });
        }
        Ok(Self {
            focal_layer,
            span_layers,
            center,
            horizon_radius,
            host: None,
        })
    }

    #[inline]
    pub const fn with_host(mut self, host: StableConfigId) -> Self {
        self.host = Some(host);
        self
    }

    /// Translates the moving refinement frustum across unbounded `Z^3` with zero wraparound.
    #[inline]
    pub fn pan_by(&mut self, delta: [i64; 3]) {
        self.center[0] += delta[0];
        self.center[1] += delta[1];
        self.center[2] += delta[2];
    }

    /// Inclusive lowest layer still resolved within the observer's sliding attention window.
    #[inline]
    pub const fn min_resolved_layer(&self) -> LayerIndex {
        LayerIndex(self.focal_layer.0.saturating_sub(self.span_layers - 1))
    }

    /// Returns true if `layer` is currently resolved inside this window.
    #[inline]
    pub const fn resolves_layer(&self, layer: LayerIndex) -> bool {
        layer.0 >= self.min_resolved_layer().0 && layer.0 <= self.focal_layer.0
    }

    /// Shifts the focal layer upward by one step, returning any detached lower-layer fragments
    /// whose persistence falls out of direct fine resolution.
    pub fn ascend_layer(&mut self, detached_configs: &[StableConfig]) -> Vec<ShedFragment> {
        let old_min = self.min_resolved_layer();
        self.focal_layer = self.focal_layer.next();
        let new_min = self.min_resolved_layer();

        if new_min == old_min {
            return Vec::new();
        }

        detached_configs
            .iter()
            .filter(|c| c.layer.0 < new_min.0)
            .map(|c| ShedFragment {
                source_config: c.id,
                origin_layer: c.layer,
                centroid: c.centroid,
                totals: c.totals,
                residual_sigma: c.subgrid_sigma,
            })
            .collect()
    }
}

/// Residual coherent fragment shed when an observer shifts scale or splits a host configuration.
#[derive(Clone, Debug)]
pub struct ShedFragment {
    pub source_config: StableConfigId,
    pub origin_layer: LayerIndex,
    pub centroid: [f64; 3],
    pub totals: ConservedTotals,
    pub residual_sigma: f64,
}

/// Read-only horizon-filtered observation produced for an external interpretive lens.
#[derive(Clone, Debug)]
pub struct WindowObservation {
    pub focal_layer: LayerIndex,
    pub min_resolved_layer: LayerIndex,
    pub visible_configs: Vec<StableConfig>,
    pub mean_density: f64,
    pub mean_sigma: f64,
    pub propagation_speed: f64,
    pub local_grad_phi: [f64; 3],
    pub outer_wavelet_sigma: f64,
    pub graduation_ready: bool,
    pub uniform_vacuum_ready: bool,
}

/// Samples a [`BrickPyramid`] strictly through `window`'s finite bandwidth, Euclidean horizon,
/// and admittance-weighted multiscale potential `Phi_k`.
pub fn observe_window(
    pyramid: &BrickPyramid,
    window: &ObserverWindow,
    configs_at_focal: &[StableConfig],
) -> Result<WindowObservation, LensError> {
    let layer = window.focal_layer.0 as u8;
    let has_focal_bricks = pyramid.bricks.keys().any(|k| k.layer == layer);
    if !has_focal_bricks && window.focal_layer.0 > pyramid.max_layer as u16 {
        return Err(LensError::LayerOutOfBounds {
            layer: window.focal_layer,
        });
    }

    let hr = window.horizon_radius as f64;
    let visible_configs: Vec<StableConfig> = configs_at_focal
        .iter()
        .filter(|c| {
            c.layer == window.focal_layer && euclidean_distance(c.centroid, window.center) <= hr
        })
        .cloned()
        .collect();

    let local_grad_phi = pyramid.grad_phi_at(layer, window.center);
    let outer_wavelet_sigma = pyramid.outer_wavelet_sigma(window);
    let inv = 1.0 / CellQuanta::quanta_unit_f64(layer);

    let (mean_density, mean_sigma) = if has_focal_bricks {
        let mut d_sum = 0.0_f64;
        let mut s_sum = 0.0_f64;
        let mut cnt = 0usize;
        for (key, brick) in &pyramid.bricks {
            if key.layer != layer {
                continue;
            }
            for lidx in 0..brick.cells.len() {
                d_sum += brick.cells[lidx].mass() as f64 * inv;
                if let Some(w) = &brick.subgrid_wavelets[lidx] {
                    s_sum += w.l1_norm as f64 * inv;
                }
                cnt += 1;
            }
        }
        let n = cnt.max(1) as f64;
        (d_sum / n, (s_sum / n).max(outer_wavelet_sigma))
    } else {
        (
            pyramid.get_cell(layer, window.center).mass() as f64 * inv,
            outer_wavelet_sigma,
        )
    };

    let graduation_ready = visible_configs
        .iter()
        .any(|c| c.persistence_ratio() >= MIN_PERSISTENCE_RATIO);
    let uniform_vacuum_ready =
        configs_at_focal.is_empty() && pyramid.layer_max_sigma(layer) <= 1e-4;

    Ok(WindowObservation {
        focal_layer: window.focal_layer,
        min_resolved_layer: window.min_resolved_layer(),
        visible_configs,
        mean_density,
        mean_sigma,
        propagation_speed: pyramid.kernel_for_layer(layer).propagation_speed,
        local_grad_phi,
        outer_wavelet_sigma,
        graduation_ready,
        uniform_vacuum_ready,
    })
}

/// Conservation-safe statistical variance nudge targeting unresolved subgrid state.
#[derive(Clone, Copy, Debug)]
pub struct VariancePerturbation {
    pub target_layer: LayerIndex,
    /// Relative tilt on subgrid variance in `[-MAX_VARIANCE_TILT, +MAX_VARIANCE_TILT]`.
    pub sigma_tilt: f64,
    /// Zero-sum paired channel exchange amplitude (`-0.05..=0.05`).
    pub pair_exchange_amplitude: f64,
}

/// Audit receipt proving exact conservation after a variance perturbation.
#[derive(Clone, Copy, Debug)]
pub struct PerturbationReceipt {
    pub target_layer: LayerIndex,
    pub affected_sites: usize,
    pub max_conservation_delta: f64,
}

/// Neutral port allowing external controllers to bias unresolved subgrid variance outside
/// an active observer's fine window while strictly conserving all moments (`0_i128` drift).
pub trait PerturbationPort {
    fn apply_variance_perturbation(
        &mut self,
        active_window: &ObserverWindow,
        perturbation: VariancePerturbation,
    ) -> Result<PerturbationReceipt, LensError>;
}

impl PerturbationPort for BrickPyramid {
    fn apply_variance_perturbation(
        &mut self,
        active_window: &ObserverWindow,
        perturbation: VariancePerturbation,
    ) -> Result<PerturbationReceipt, LensError> {
        if !perturbation.sigma_tilt.is_finite()
            || perturbation.sigma_tilt.abs() > MAX_VARIANCE_TILT
        {
            return Err(LensError::TiltOutOfBounds {
                requested: perturbation.sigma_tilt,
                max_allowed: MAX_VARIANCE_TILT,
            });
        }
        if active_window.resolves_layer(perturbation.target_layer) {
            return Err(LensError::PerturbationInsideActiveFineWindow {
                target_layer: perturbation.target_layer,
            });
        }

        let target_u8 = perturbation.target_layer.0 as u8;
        let mut target_keys: Vec<BrickKey> = self
            .bricks
            .keys()
            .copied()
            .filter(|k| k.layer == target_u8)
            .collect();
        if target_keys.is_empty() {
            return Err(LensError::LayerOutOfBounds {
                layer: perturbation.target_layer,
            });
        }
        target_keys.sort_by_key(|k| k.brick_xyz);

        let before = self.world_anomaly();
        let before_closed = self.closed_energy_total();

        let tilt = perturbation.sigma_tilt;
        let ex = perturbation.pair_exchange_amplitude.clamp(-0.05, 0.05);
        let quanta_unit = CellQuanta::quanta_unit_f64(target_u8);
        let inv_unit = 1.0 / quanta_unit;

        // Collect all unrefined leaf sites at `target_layer` and tilt their zero-sum `WaveletSigma`.
        let mut leaf_sites: Vec<(BrickKey, usize, f64)> = Vec::new();
        for &key in &target_keys {
            let origin = key.world_cell_origin();
            let mut unrefined_local = Vec::new();
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let w_xyz = [
                            origin[0] + lx as i64,
                            origin[1] + ly as i64,
                            origin[2] + lz as i64,
                        ];
                        if !self.is_cell_refined(target_u8, w_xyz) {
                            unrefined_local.push(Brick::cell_index(lx, ly, lz));
                        }
                    }
                }
            }

            let brick = self.bricks.get_mut(&key).expect("target brick exists");
            for lidx in unrefined_local {
                let mut sig_norm = 0.0_f64;
                if let Some(ref mut ws) = brick.subgrid_wavelets[lidx] {
                    let scale = (1.0 + tilt).max(0.0);
                    let mut l1 = 0_u64;
                    for c in 0..N_CHANNELS {
                        let mut sum7 = 0_i64;
                        for m in 0..7 {
                            ws.ch_detail[c][m] = (ws.ch_detail[c][m] as f64 * scale).round() as i64;
                            sum7 += ws.ch_detail[c][m];
                            l1 = l1.saturating_add(ws.ch_detail[c][m].unsigned_abs());
                        }
                        ws.ch_detail[c][7] = -sum7;
                        l1 = l1.saturating_add(ws.ch_detail[c][7].unsigned_abs());
                    }
                    let mut esum7 = 0_i64;
                    for m in 0..7 {
                        ws.energy_detail[m] = (ws.energy_detail[m] as f64 * scale).round() as i64;
                        esum7 += ws.energy_detail[m];
                        l1 = l1.saturating_add(ws.energy_detail[m].unsigned_abs());
                    }
                    ws.energy_detail[7] = -esum7;
                    l1 = l1.saturating_add(ws.energy_detail[7].unsigned_abs());
                    for a in 0..3 {
                        for m in 0..8 {
                            l1 = l1.saturating_add(ws.mom_detail[a][m].unsigned_abs());
                        }
                    }
                    for m in 0..8 {
                        l1 = l1.saturating_add(ws.charge_detail[m].unsigned_abs());
                    }
                    ws.l1_norm = l1;
                    sig_norm = l1 as f64 * inv_unit;
                }
                leaf_sites.push((key, lidx, sig_norm));
            }
            brick.dirty = true;
        }

        // Exact integer zero-sum paired channel exchanges across adjacent unrefined sites.
        let pairs = leaf_sites.len() / 2;
        for p in 0..pairs {
            let (ka, ia, sa) = leaf_sites[2 * p];
            let (kb, ib, sb) = leaf_sites[2 * p + 1];
            let ca = self.bricks[&ka].cells[ia];
            let cb = self.bricks[&kb].cells[ib];
            let sig_diff = sa - sb;
            let mut delta_q = [0_i64; N_CHANNELS];
            for c in 0..N_CHANNELS {
                let max_shift = ca.channels[c].min(cb.channels[c]) / 20;
                let raw = (ex * sig_diff * quanta_unit).round() as i64;
                delta_q[c] = raw.clamp(-max_shift, max_shift);
            }
            if delta_q != [0; N_CHANNELS] {
                let cell_a = &mut self.bricks.get_mut(&ka).unwrap().cells[ia];
                for c in 0..N_CHANNELS {
                    cell_a.channels[c] -= delta_q[c];
                }
                let cell_b = &mut self.bricks.get_mut(&kb).unwrap().cells[ib];
                for c in 0..N_CHANNELS {
                    cell_b.channels[c] += delta_q[c];
                }
            }
        }

        let after = self.world_anomaly();
        let after_closed = self.closed_energy_total();
        if after != before || after_closed != before_closed {
            return Err(LensError::ConservationViolation {
                max_abs_diff: (after.mass - before.mass).abs() as f64,
            });
        }

        Ok(PerturbationReceipt {
            target_layer: perturbation.target_layer,
            affected_sites: leaf_sites.len(),
            max_conservation_delta: 0.0,
        })
    }
}

/// Local conserved actuation verbs executable solely by a coherent host `StableConfig`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActuationVerb {
    /// Distributes `+impulse` across host cells and `-impulse` across immediate exterior halo cells.
    RecoilSteer {
        impulse: [i64; 3],
        energy_cost: i64,
    },
    /// Pulls neighbor phases within `radius_cells` toward `target_phase_q` with zero-sum charge dipole.
    PhasePulseBond {
        radius_cells: u32,
        target_phase_q: u32,
        energy_cost: i64,
    },
    /// Cleaves a subset of host sites along `axis` with equal-and-opposite recoil into a `ShedFragment`.
    ControlledSplit {
        axis: u8,
        shed_permille: u16,
        energy_cost: i64,
    },
}

/// Audit receipt proving exact conservation after a local host actuation.
#[derive(Clone, Debug)]
pub struct ActuationReceipt {
    pub host: StableConfigId,
    pub energy_spent: i64,
    pub net_mass_delta: i128,
    pub net_momentum_delta: [i128; 3],
    pub net_charge_delta: i128,
    pub shed_fragment: Option<ShedFragment>,
}

/// Conserved actuation port allowing a coherent host `StableConfig` to spend internal energy
/// on recoil steering, phase-pulse bonding, or controlled fission.
pub trait ActuationPort {
    fn apply_local_actuation(
        &mut self,
        window: &ObserverWindow,
        host_config: &StableConfig,
        host_cells: &[[i64; 3]],
        verb: ActuationVerb,
    ) -> Result<ActuationReceipt, LensError>;
}

impl ActuationPort for BrickPyramid {
    fn apply_local_actuation(
        &mut self,
        window: &ObserverWindow,
        host_config: &StableConfig,
        host_cells: &[[i64; 3]],
        verb: ActuationVerb,
    ) -> Result<ActuationReceipt, LensError> {
        let Some(bound_host) = window.host else {
            return Err(LensError::MissingHost);
        };
        if bound_host != host_config.id || host_cells.is_empty() {
            return Err(LensError::MissingHost);
        }

        let ratio = host_config.persistence_ratio();
        if ratio < MIN_PERSISTENCE_RATIO || host_config.phase_coherence < MIN_HOST_COHERENCE {
            return Err(LensError::IncoherentHostActuation {
                host: host_config.id,
                persistence_ratio: ratio,
                phase_coherence: host_config.phase_coherence,
            });
        }

        let layer = host_config.layer.0 as u8;
        let energy_cost = match verb {
            ActuationVerb::RecoilSteer { energy_cost, .. }
            | ActuationVerb::PhasePulseBond { energy_cost, .. }
            | ActuationVerb::ControlledSplit { energy_cost, .. } => energy_cost.max(0),
        };

        let mut available_energy: i64 = 0;
        for &xyz in host_cells {
            available_energy = available_energy.saturating_add(self.get_cell(layer, xyz).energy);
        }
        if available_energy < energy_cost {
            return Err(LensError::InsufficientHostEnergy {
                required: energy_cost,
                available: available_energy,
            });
        }

        let before = self.world_anomaly();

        // Spend `energy_cost` from host cells into `EnergyLedger::radiated` (exact closed energy).
        let mut remaining = energy_cost;
        for &xyz in host_cells {
            if remaining == 0 {
                break;
            }
            let mut cell = self.get_cell(layer, xyz);
            let take = remaining.min(cell.energy);
            cell.energy -= take;
            self.set_cell(layer, xyz, cell);
            remaining -= take;
        }
        self.ledger.radiated += energy_cost as i128;

        let host_set: HashSet<[i64; 3]> = host_cells.iter().copied().collect();
        let mut halo_cells: Vec<[i64; 3]> = Vec::new();
        let mut seen_halo: HashSet<[i64; 3]> = HashSet::new();
        const DIRS: [[i64; 3]; 6] = [
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ];
        for &xyz in host_cells {
            for d in DIRS {
                let nb = [xyz[0] + d[0], xyz[1] + d[1], xyz[2] + d[2]];
                if !host_set.contains(&nb) && seen_halo.insert(nb) {
                    halo_cells.push(nb);
                }
            }
        }
        halo_cells.sort_unstable();

        let mut shed_fragment = None;

        match verb {
            ActuationVerb::RecoilSteer { impulse, .. } => {
                distribute_signed_momentum(self, layer, host_cells, impulse);
                let recoil = [-impulse[0], -impulse[1], -impulse[2]];
                distribute_signed_momentum(self, layer, &halo_cells, recoil);
            }
            ActuationVerb::PhasePulseBond {
                radius_cells,
                target_phase_q,
                ..
            } => {
                let r = radius_cells.min(6) as i64;
                let r2 = r * r;
                let cx = host_cells.iter().map(|p| p[0]).sum::<i64>() / host_cells.len() as i64;
                let cy = host_cells.iter().map(|p| p[1]).sum::<i64>() / host_cells.len() as i64;
                let cz = host_cells.iter().map(|p| p[2]).sum::<i64>() / host_cells.len() as i64;

                for dz in -r..=r {
                    for dy in -r..=r {
                        for dx in -r..=r {
                            if dx * dx + dy * dy + dz * dz > r2 {
                                continue;
                            }
                            let p = [cx + dx, cy + dy, cz + dz];
                            let (bk, _) = BrickKey::from_cell(layer, p);
                            if !self.bricks.contains_key(&bk) {
                                continue;
                            }
                            let mut cell = self.get_cell(layer, p);
                            let diff = target_phase_q.wrapping_sub(cell.phase_q) as i32;
                            cell.phase_q = cell.phase_q.wrapping_add((diff / 2) as u32);
                            self.set_cell(layer, p, cell);
                        }
                    }
                }

                let dipole_q = (energy_cost / 4).max(1);
                distribute_signed_charge(self, layer, host_cells, dipole_q);
                distribute_signed_charge(self, layer, &halo_cells, -dipole_q);
            }
            ActuationVerb::ControlledSplit {
                axis,
                shed_permille,
                ..
            } => {
                let ax = (axis % 3) as usize;
                let frac = (shed_permille.clamp(100, 900) as i64).max(100);
                let mut sorted: Vec<[i64; 3]> = host_cells.to_vec();
                sorted.sort_by_key(|p| p[ax]);
                let split_at = ((sorted.len() as i64 * (1000 - frac)) / 1000)
                    .clamp(1, (sorted.len().saturating_sub(1)).max(1) as i64)
                    as usize;
                let (retained, daughter) = sorted.split_at(split_at);
                let daughter_slice = if daughter.is_empty() { retained } else { daughter };

                let mut recoil_vec = [0_i64; 3];
                recoil_vec[ax] = (energy_cost / 2).max(100);
                distribute_signed_momentum(self, layer, daughter_slice, recoil_vec);
                let opp = [-recoil_vec[0], -recoil_vec[1], -recoil_vec[2]];
                distribute_signed_momentum(self, layer, retained, opp);

                let inv = 1.0 / CellQuanta::quanta_unit_f64(layer);
                let mut totals = ConservedTotals::default();
                let mut centroid = [0.0_f64; 3];
                for &p in daughter_slice {
                    let c = self.get_cell(layer, p);
                    for ch in 0..N_CHANNELS {
                        let v = c.channels[ch] as f64 * inv;
                        totals.channels[ch] += v;
                        totals.density += v;
                    }
                    totals.energy += c.energy as f64 * inv;
                    totals.charge += c.charge as f64 * inv;
                    for a in 0..3 {
                        totals.momentum[a] += c.momentum[a] as f64 * inv;
                        centroid[a] += p[a] as f64;
                    }
                }
                let dn = daughter_slice.len().max(1) as f64;
                for a in 0..3 {
                    centroid[a] /= dn;
                }
                shed_fragment = Some(ShedFragment {
                    source_config: host_config.id,
                    origin_layer: host_config.layer,
                    centroid,
                    totals,
                    residual_sigma: host_config.subgrid_sigma * 0.5,
                });
            }
        }

        let after = self.world_anomaly();
        let receipt = ActuationReceipt {
            host: host_config.id,
            energy_spent: energy_cost,
            net_mass_delta: after.mass - before.mass,
            net_momentum_delta: [
                after.momentum[0] - before.momentum[0],
                after.momentum[1] - before.momentum[1],
                after.momentum[2] - before.momentum[2],
            ],
            net_charge_delta: after.charge - before.charge,
            shed_fragment,
        };
        if receipt.net_mass_delta != 0
            || receipt.net_momentum_delta != [0, 0, 0]
            || receipt.net_charge_delta != 0
        {
            return Err(LensError::ConservationViolation {
                max_abs_diff: receipt.net_mass_delta.abs() as f64,
            });
        }
        Ok(receipt)
    }
}

fn distribute_signed_momentum(
    pyramid: &mut BrickPyramid,
    layer: u8,
    cells: &[[i64; 3]],
    total: [i64; 3],
) {
    if cells.is_empty() {
        return;
    }
    let n = cells.len() as i64;
    for axis in 0..3 {
        let q = total[axis].div_euclid(n);
        let r = total[axis].rem_euclid(n) as usize;
        for (idx, &xyz) in cells.iter().enumerate() {
            let add = q + if idx < r { 1 } else { 0 };
            if add != 0 {
                let mut c = pyramid.get_cell(layer, xyz);
                c.momentum[axis] += add;
                pyramid.set_cell(layer, xyz, c);
            }
        }
    }
}

fn distribute_signed_charge(pyramid: &mut BrickPyramid, layer: u8, cells: &[[i64; 3]], total: i64) {
    if cells.is_empty() || total == 0 {
        return;
    }
    let n = cells.len() as i64;
    let q = total.div_euclid(n);
    let r = total.rem_euclid(n) as usize;
    for (idx, &xyz) in cells.iter().enumerate() {
        let add = q + if idx < r { 1 } else { 0 };
        if add != 0 {
            let mut c = pyramid.get_cell(layer, xyz);
            c.charge += add;
            pyramid.set_cell(layer, xyz, c);
        }
    }
}

fn euclidean_distance(a: [f64; 3], b: [i64; 3]) -> f64 {
    let dx = a[0] - b[0] as f64;
    let dy = a[1] - b[1] as f64;
    let dz = a[2] - b[2] as f64;
    (dx * dx + dy * dy + dz * dz).sqrt()
}
