//! Zero-sum impulse/phase perturbation oracle (`ImpulsePhaseSpec`) and lightweight 64-byte
//! harmonic & activity telemetry (`HarmonicStats`) on [`BrickPyramid`].
//!
//! Both CPU oracles match the corresponding GPU compute passes term-for-term while preserving
//! bit-exact `i64`/`i128` conservation of mass, channels, 3D momentum, charge, and closed
//! `EnergyLedger` energy.

use std::f64::consts::TAU;

use crate::primitive::N_CHANNELS;
use crate::program::KernelProgram;
use crate::pyramid::{
    vacuum_cell, Brick, BrickKey, BrickPyramid, CellQuanta, BRICK_DIM, QUANTA_SCALE,
    VAC_ENERGY_QUANTA_K0,
};

/// Exact byte length of [`HarmonicStats`] (`16 x f32 = 64` bytes).
pub const HARMONIC_STATS_BYTES: usize = 64;

/// Minimum perturbation-recovery score required to certify a dynamic equilibrium attractor.
pub const MIN_ATTRACTOR_RECOVERY: f64 = 0.12;

/// Quantitative perturbation-recovery report produced by [`verify_attractor_stability`].
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct AttractorStabilityReport {
    /// Macroscopic invariant displacement immediately after applying the zero-sum impulse/phase poke.
    pub initial_displacement: f64,
    /// Residual macroscopic invariant displacement after `relax_steps` of autonomous evolution.
    pub residual_displacement: f64,
    /// Mean multi-channel conserved L1 flux over the final 4 relaxation steps.
    pub post_relax_flux: f64,
    /// Combined attractor recovery score in `[0.0, 1.0]` (`r_relax * s_struct * g_live`).
    pub recovery_score: f64,
}

/// Neutral zero-sum momentum/charge dipole and circular phase perturbation specification.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ImpulsePhaseSpec {
    /// Cell-space coordinates at target octave (cell `i` has center `[ix+0.5, iy+0.5, iz+0.5]`).
    pub world_center: [f64; 3],
    /// Outer radius `R` in layer cells (`>= 2.0`).
    pub radius: f64,
    /// Intensive core momentum impulse (`+` inside `u < 0.60`, exact recoil outside `0.60 <= u < 1.0`).
    pub momentum_impulse: [f64; 3],
    /// Target harmonic phase angle in radians.
    pub phase_target: f64,
    /// Circular phase pull strength in `[0.0, 1.0]`.
    pub phase_strength: f64,
    /// Intensive charge dipole (`+` inside `u < 0.60`, exact opposite recoil outside).
    pub charge_dipole: f64,
    /// Non-negative intensive free-energy injection tracked strictly in `EnergyLedger`.
    pub energy_delta: f64,
}

impl Default for ImpulsePhaseSpec {
    fn default() -> Self {
        Self {
            world_center: [0.0; 3],
            radius: 4.0,
            momentum_impulse: [0.0; 3],
            phase_target: 0.0,
            phase_strength: 0.0,
            charge_dipole: 0.0,
            energy_delta: 0.0,
        }
    }
}

/// Compact 64-byte (`16 x f32`) dimensionless layer harmonic and activity telemetry summary.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct HarmonicStats {
    /// Sum of intensive total density `sum_i rho_i` across loaded cells at `layer`.
    pub total_mass: f32,
    /// Sum of intensive energy `sum_i energy_i` across loaded cells at `layer`.
    pub total_energy: f32,
    /// Mass-weighted mean `cos(phase_i)` across loaded cells.
    pub mean_phase_cos: f32,
    /// Mass-weighted mean `sin(phase_i)` across loaded cells.
    pub mean_phase_sin: f32,
    /// Global phase coherence magnitude `sqrt(mean_phase_cos^2 + mean_phase_sin^2)` in `[0, 1]`.
    pub phase_coherence: f32,
    /// Mean normalized subgrid `WaveletSigma` magnitude across loaded cells.
    pub mean_sigma: f32,
    /// RMS kinetic/excess-energy activity `sqrt(mean(|mom_i|^2 + max(energy_i - 0.12, 0)^2))`.
    pub activity_rms: f32,
    /// Maximum intensive total density `max_i rho_i`.
    pub max_density: f32,
    /// Normalized channel density shares summing to `1.0`.
    pub channel_shares: [f32; N_CHANNELS],
    /// Normalized 4-band spatial-phase Fourier mode amplitudes summing to `1.0`.
    pub harmonic_bands: [f32; 4],
}

impl HarmonicStats {
    /// Serializes all 16 `f32` fields to little-endian bytes (`64` bytes, zero `unsafe`).
    pub fn to_le_bytes(&self) -> [u8; HARMONIC_STATS_BYTES] {
        let vals: [f32; 16] = [
            self.total_mass,
            self.total_energy,
            self.mean_phase_cos,
            self.mean_phase_sin,
            self.phase_coherence,
            self.mean_sigma,
            self.activity_rms,
            self.max_density,
            self.channel_shares[0],
            self.channel_shares[1],
            self.channel_shares[2],
            self.channel_shares[3],
            self.harmonic_bands[0],
            self.harmonic_bands[1],
            self.harmonic_bands[2],
            self.harmonic_bands[3],
        ];
        let mut out = [0_u8; HARMONIC_STATS_BYTES];
        for (idx, v) in vals.iter().enumerate() {
            out[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Deserializes all 16 `f32` fields from little-endian bytes (`64` bytes, zero `unsafe`).
    pub fn from_le_bytes(bytes: &[u8; HARMONIC_STATS_BYTES]) -> Self {
        let mut vals = [0.0_f32; 16];
        for (idx, slot) in vals.iter_mut().enumerate() {
            let chunk: [u8; 4] = [
                bytes[idx * 4],
                bytes[idx * 4 + 1],
                bytes[idx * 4 + 2],
                bytes[idx * 4 + 3],
            ];
            *slot = f32::from_le_bytes(chunk);
        }
        Self {
            total_mass: vals[0],
            total_energy: vals[1],
            mean_phase_cos: vals[2],
            mean_phase_sin: vals[3],
            phase_coherence: vals[4],
            mean_sigma: vals[5],
            activity_rms: vals[6],
            max_density: vals[7],
            channel_shares: [vals[8], vals[9], vals[10], vals[11]],
            harmonic_bands: [vals[12], vals[13], vals[14], vals[15]],
        }
    }
}

impl BrickPyramid {
    /// Applies a discrete zero-sum momentum/charge dipole, circular phase pull, and ledger-tracked
    /// free-energy injection strictly to unrefined leaf cells at `layer`.
    ///
    /// Guarantees bit-exact `0_i128` drift in total mass, every density channel, 3D momentum,
    /// charge, and closed `EnergyLedger` energy across arbitrary centers and sparse brick seams.
    pub fn apply_impulse_phase(&mut self, layer: u8, spec: &ImpulsePhaseSpec) {
        let r_outer = spec.radius.max(2.0);
        let quanta_unit = CellQuanta::quanta_unit_f64(layer);
        let inv_phase_scale = (u32::MAX as f64 + 1.0) / TAU;
        let phase_strength = spec.phase_strength.clamp(0.0, 1.0);
        let energy_delta = spec.energy_delta.max(0.0);

        struct LeafEntry {
            key: BrickKey,
            lidx: usize,
            w_xyz: [i64; 3],
            env: f64,
            w_pos: f64,
            w_neg: f64,
        }

        let mut keys: Vec<BrickKey> = self
            .bricks
            .keys()
            .copied()
            .filter(|k| k.layer == layer)
            .collect();
        if keys.is_empty() {
            return;
        }
        keys.sort_by_key(|k| k.brick_xyz);

        let mut active: Vec<LeafEntry> = Vec::new();
        let mut s_pos = 0.0_f64;
        let mut s_neg = 0.0_f64;

        for &key in &keys {
            let origin = key.world_cell_origin();
            for lz in 0..BRICK_DIM {
                let wz = origin[2] + lz as i64;
                let dz = (wz as f64 + 0.5) - spec.world_center[2];
                if dz.abs() >= r_outer {
                    continue;
                }
                for ly in 0..BRICK_DIM {
                    let wy = origin[1] + ly as i64;
                    let dy = (wy as f64 + 0.5) - spec.world_center[1];
                    if dy.abs() >= r_outer {
                        continue;
                    }
                    for lx in 0..BRICK_DIM {
                        let wx = origin[0] + lx as i64;
                        let dx = (wx as f64 + 0.5) - spec.world_center[0];
                        let r = (dx * dx + dy * dy + dz * dz).sqrt();
                        if r >= r_outer {
                            continue;
                        }
                        let w_xyz = [wx, wy, wz];
                        if self.is_cell_refined(layer, w_xyz) {
                            continue;
                        }
                        let u = r / r_outer;
                        let one_m_u2 = 1.0 - u * u;
                        let env = one_m_u2 * one_m_u2;
                        let (w_pos, w_neg) = if u < 0.60 { (env, 0.0) } else { (0.0, env) };
                        s_pos += w_pos;
                        s_neg += w_neg;
                        active.push(LeafEntry {
                            key,
                            lidx: Brick::cell_index(lx, ly, lz),
                            w_xyz,
                            env,
                            w_pos,
                            w_neg,
                        });
                    }
                }
            }
        }

        if active.is_empty() {
            return;
        }

        // Compute integer momentum and charge updates with exact zero-sum remainder cleanup.
        let zero_sum_valid = s_pos > 1e-6 && s_neg > 1e-6;
        let neg_ratio = if zero_sum_valid { s_pos / s_neg } else { 0.0 };

        let mut dmom: Vec<[i64; 3]> = Vec::with_capacity(active.len());
        let mut dq: Vec<i64> = Vec::with_capacity(active.len());
        let mut sum_mom = [0_i128; 3];
        let mut sum_q = 0_i128;

        for e in &active {
            let z = if zero_sum_valid {
                e.w_pos - neg_ratio * e.w_neg
            } else {
                0.0
            };
            let mut m_step = [0_i64; 3];
            for a in 0..3 {
                let dp = (spec.momentum_impulse[a] * z * quanta_unit).round() as i64;
                m_step[a] = dp;
                sum_mom[a] += dp as i128;
            }
            let q_step = (spec.charge_dipole * z * quanta_unit).round() as i64;
            sum_q += q_step as i128;
            dmom.push(m_step);
            dq.push(q_step);
        }

        // Order active indices by descending `env` (tie-broken deterministically by `w_xyz`) for
        // exact +/-1 quantum rounding remainder cleanup.
        let mut order: Vec<usize> = (0..active.len()).collect();
        order.sort_by(|&a, &b| {
            active[b]
                .env
                .partial_cmp(&active[a].env)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| active[a].w_xyz.cmp(&active[b].w_xyz))
        });

        let n_act = order.len();
        for a in 0..3 {
            let rem = sum_mom[a];
            if rem != 0 {
                let sgn: i64 = if rem > 0 { -1 } else { 1 };
                let count = rem.unsigned_abs() as usize;
                for k in 0..count {
                    dmom[order[k % n_act]][a] += sgn;
                }
            }
        }
        if sum_q != 0 {
            let sgn: i64 = if sum_q > 0 { -1 } else { 1 };
            let count = sum_q.unsigned_abs() as usize;
            for k in 0..count {
                dq[order[k % n_act]] += sgn;
            }
        }

        let (sin_t, cos_t) = spec.phase_target.sin_cos();
        for (idx, e) in active.iter().enumerate() {
            let brick = self.bricks.get_mut(&e.key).expect("active leaf brick");
            let cell = &mut brick.cells[e.lidx];
            for a in 0..3 {
                cell.momentum[a] += dmom[idx][a];
            }
            cell.charge += dq[idx];

            if energy_delta > 0.0 && e.env > 0.0 {
                let de_q = (energy_delta * e.env * quanta_unit).round() as i64;
                if de_q > 0 {
                    cell.energy += de_q;
                    self.ledger.injected += de_q as i128;
                }
            }

            if phase_strength > 0.0 && e.env > 0.0 {
                let alpha = phase_strength * e.env;
                let p_i = cell.phase_rad();
                let (sin_p, cos_p) = p_i.sin_cos();
                let sb = (1.0 - alpha) * sin_p + alpha * sin_t;
                let cb = (1.0 - alpha) * cos_p + alpha * cos_t;
                let next_phase = if sb.abs() < 1e-9 && cb.abs() < 1e-9 {
                    spec.phase_target
                } else {
                    sb.atan2(cb)
                }
                .rem_euclid(TAU);
                cell.phase_q = (next_phase * inv_phase_scale).floor() as u32;
            }
            brick.dirty = true;
        }
    }

    /// Computes exact 64-byte [`HarmonicStats`] across all cells of loaded bricks at `layer`,
    /// matching the GPU 2-stage workgroup reduction term-for-term.
    pub fn harmonic_stats(&self, layer: u8) -> HarmonicStats {
        let keys: Vec<BrickKey> = self
            .bricks
            .keys()
            .copied()
            .filter(|k| k.layer == layer)
            .collect();
        if keys.is_empty() {
            return HarmonicStats {
                channel_shares: [0.25; N_CHANNELS],
                harmonic_bands: [0.25; 4],
                ..HarmonicStats::default()
            };
        }

        let mut min_c = [i64::MAX; 3];
        let mut max_c = [i64::MIN; 3];
        for &key in &keys {
            let orig = key.world_cell_origin();
            for a in 0..3 {
                min_c[a] = min_c[a].min(orig[a]);
                max_c[a] = max_c[a].max(orig[a] + BRICK_DIM as i64);
            }
        }
        let span = [
            (max_c[0] - min_c[0]).max(1) as f64,
            (max_c[1] - min_c[1]).max(1) as f64,
            (max_c[2] - min_c[2]).max(1) as f64,
        ];

        let inv_unit = 1.0 / CellQuanta::quanta_unit_f64(layer);
        let vac_en_norm = VAC_ENERGY_QUANTA_K0 as f64 / QUANTA_SCALE as f64;

        let mut total_mass = 0.0_f64;
        let mut total_energy = 0.0_f64;
        let mut ch_sums = [0.0_f64; N_CHANNELS];
        let mut cos_sum = 0.0_f64;
        let mut sin_sum = 0.0_f64;
        let mut sigma_sum = 0.0_f64;
        let mut act_sq_sum = 0.0_f64;
        let mut max_density = 0.0_f64;
        let mut band_re = [0.0_f64; 4];
        let mut band_im = [0.0_f64; 4];
        let mut cell_count = 0usize;

        for &key in &keys {
            let orig = key.world_cell_origin();
            let brick = &self.bricks[&key];
            for lz in 0..BRICK_DIM {
                let nz = (orig[2] + lz as i64 - min_c[2]) as f64 / span[2];
                for ly in 0..BRICK_DIM {
                    let ny = (orig[1] + ly as i64 - min_c[1]) as f64 / span[1];
                    for lx in 0..BRICK_DIM {
                        let nx = (orig[0] + lx as i64 - min_c[0]) as f64 / span[0];
                        let lidx = Brick::cell_index(lx, ly, lz);
                        let cell = brick.cells[lidx];

                        let u0 = cell.channels[0] as f64 * inv_unit;
                        let u1 = cell.channels[1] as f64 * inv_unit;
                        let u2 = cell.channels[2] as f64 * inv_unit;
                        let u3 = cell.channels[3] as f64 * inv_unit;
                        let rho = u0 + u1 + u2 + u3;
                        let en = cell.energy as f64 * inv_unit;
                        let mx = cell.momentum[0] as f64 * inv_unit;
                        let my = cell.momentum[1] as f64 * inv_unit;
                        let mz = cell.momentum[2] as f64 * inv_unit;
                        let phase = cell.phase_rad();
                        let sigma = brick.subgrid_wavelets[lidx]
                            .as_ref()
                            .map_or(0.0, |w| w.l1_norm as f64 * inv_unit);

                        total_mass += rho;
                        total_energy += en;
                        ch_sums[0] += u0;
                        ch_sums[1] += u1;
                        ch_sums[2] += u2;
                        ch_sums[3] += u3;

                        let (sp, cp) = phase.sin_cos();
                        cos_sum += rho * cp;
                        sin_sum += rho * sp;
                        sigma_sum += sigma;
                        max_density = max_density.max(rho);

                        let ex = (en - vac_en_norm).max(0.0);
                        act_sq_sum += mx * mx + my * my + mz * mz + ex * ex;

                        let coord_sum = nx + ny + nz;
                        let amp = rho + 1e-6;
                        for b in 0..4 {
                            let mode = (b + 1) as f64;
                            let theta = TAU * mode * coord_sum + phase;
                            let (st, ct) = theta.sin_cos();
                            band_re[b] += amp * ct;
                            band_im[b] += amp * st;
                        }
                        cell_count += 1;
                    }
                }
            }
        }

        let n_f = (cell_count as f64).max(1.0);
        let mass_denom = total_mass.max(1e-9);
        let mean_cos = cos_sum / mass_denom;
        let mean_sin = sin_sum / mass_denom;
        let coherence = mean_cos.hypot(mean_sin);

        let channel_shares = if total_mass > 1e-9 {
            [
                (ch_sums[0] / mass_denom) as f32,
                (ch_sums[1] / mass_denom) as f32,
                (ch_sums[2] / mass_denom) as f32,
                (ch_sums[3] / mass_denom) as f32,
            ]
        } else {
            [0.25; N_CHANNELS]
        };

        let mut mags = [0.0_f64; 4];
        let mut mag_sum = 0.0_f64;
        for b in 0..4 {
            mags[b] = band_re[b].hypot(band_im[b]) + 1e-9;
            mag_sum += mags[b];
        }
        let harmonic_bands = [
            (mags[0] / mag_sum) as f32,
            (mags[1] / mag_sum) as f32,
            (mags[2] / mag_sum) as f32,
            (mags[3] / mag_sum) as f32,
        ];

        HarmonicStats {
            total_mass: total_mass as f32,
            total_energy: total_energy as f32,
            mean_phase_cos: mean_cos as f32,
            mean_phase_sin: mean_sin as f32,
            phase_coherence: coherence as f32,
            mean_sigma: (sigma_sum / n_f) as f32,
            activity_rms: (act_sq_sum / n_f).sqrt() as f32,
            max_density: max_density as f32,
            channel_shares,
            harmonic_bands,
        }
    }

    /// Computes per-tick multi-channel conserved L1 flux between two layer-`layer` snapshots
    /// (`elapsed_ticks >= 1`):
    /// `(1 / (N * elapsed_ticks)) * sum_i (sum_c |du_c| + 0.5 * sum_a |dmom_a| + 0.5 * |den|)`.
    ///
    /// Detects constant-mass chemical oscillations and reactions (where scalar `|delta_mass|`
    /// cancels to `0`) while remaining strictly `0.0` on frozen structures with spinning `phase_q`.
    pub fn layer_conserved_flux_l1(
        prev: &BrickPyramid,
        curr: &BrickPyramid,
        layer: u8,
        elapsed_ticks: u64,
    ) -> f64 {
        let inv_unit = 1.0 / CellQuanta::quanta_unit_f64(layer);
        let mut total_l1 = 0.0_f64;
        let mut cell_count = 0usize;

        for (&key, c_brick) in &curr.bricks {
            if key.layer != layer {
                continue;
            }
            let p_brick = prev.bricks.get(&key);
            let origin = key.world_cell_origin();

            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let lidx = Brick::cell_index(lx, ly, lz);
                        let cc = c_brick.cells[lidx];
                        let pc = match p_brick {
                            Some(pb) => pb.cells[lidx],
                            None => vacuum_cell(
                                prev.universe_seed,
                                layer,
                                [
                                    origin[0] + lx as i64,
                                    origin[1] + ly as i64,
                                    origin[2] + lz as i64,
                                ],
                            ),
                        };

                        let mut du = 0.0_f64;
                        for c in 0..N_CHANNELS {
                            du += (cc.channels[c] - pc.channels[c]).abs() as f64;
                        }
                        let mut dm = 0.0_f64;
                        for a in 0..3 {
                            dm += (cc.momentum[a] - pc.momentum[a]).abs() as f64;
                        }
                        let de = (cc.energy - pc.energy).abs() as f64;
                        total_l1 += (du + 0.5 * dm + 0.5 * de) * inv_unit;
                        cell_count += 1;
                    }
                }
            }
        }

        if cell_count == 0 {
            0.0
        } else {
            total_l1 / (cell_count as f64 * elapsed_ticks.max(1) as f64)
        }
    }

    /// Evaluates the exact antisymmetric continuous conserved face transfer (`sum_c fd_c + 0.5 * fe`,
    /// in intensive scale-invariant units) from `a_xyz` to 6-connected neighbor `b_xyz` at `layer`.
    ///
    /// Canonicalizes orientation to the `+axis` face `(low -> high)` and multiplies by `±1.0`,
    /// guaranteeing exact machine-precision antisymmetry `J(a, b) == -J(b, a)`.
    pub fn directed_boundary_flux(
        &self,
        layer: u8,
        a_xyz: [i64; 3],
        b_xyz: [i64; 3],
        dt: f64,
    ) -> f64 {
        let dx = b_xyz[0] - a_xyz[0];
        let dy = b_xyz[1] - a_xyz[1];
        let dz = b_xyz[2] - a_xyz[2];
        if dx.abs() + dy.abs() + dz.abs() != 1 {
            return 0.0;
        }
        let axis = if dx != 0 {
            0
        } else if dy != 0 {
            1
        } else {
            2
        };
        let (low_xyz, high_xyz, sign) = if b_xyz[axis] > a_xyz[axis] {
            (a_xyz, b_xyz, 1.0_f64)
        } else {
            (b_xyz, a_xyz, -1.0_f64)
        };

        let p = self.program_for_layer(layer);
        let dt_eff = dt.max(0.0) * p.propagation_speed.max(0.0);
        if dt_eff == 0.0 {
            return 0.0;
        }

        let inv_unit = 1.0 / CellQuanta::quanta_unit_f64(layer);
        let vac_en_norm = VAC_ENERGY_QUANTA_K0 as f64 / QUANTA_SCALE as f64;
        let ca = self.get_cell(layer, low_xyz);
        let cb = self.get_cell(layer, high_xyz);
        let mu_a = eval_site_chemical_potential(self, layer, low_xyz, &p, inv_unit, vac_en_norm);
        let mu_b = eval_site_chemical_potential(self, layer, high_xyz, &p, inv_unit, vac_en_norm);

        let ua = [
            ca.channels[0] as f64 * inv_unit,
            ca.channels[1] as f64 * inv_unit,
            ca.channels[2] as f64 * inv_unit,
            ca.channels[3] as f64 * inv_unit,
        ];
        let ub = [
            cb.channels[0] as f64 * inv_unit,
            cb.channels[1] as f64 * inv_unit,
            cb.channels[2] as f64 * inv_unit,
            cb.channels[3] as f64 * inv_unit,
        ];
        let ea = ca.energy as f64 * inv_unit;
        let eb = cb.energy as f64 * inv_unit;

        let visc_damp = 1.0 / (1.0 + p.viscosity_coeff.max(0.0));
        let a_aniso = p.anisotropy_coeff.clamp(-0.9, 0.9);
        let axis_weights = [
            1.0 + 0.5 * a_aniso,
            1.0 - 0.25 * a_aniso,
            1.0 - 0.25 * a_aniso,
        ];
        let mobility_factor = visc_damp * axis_weights[axis];

        let mut mob_c = [0.0_f64; N_CHANNELS];
        for c in 0..N_CHANNELS {
            mob_c[c] = (dt_eff * p.mobility * p.channel_mobility_scale[c].max(0.0)).min(0.20);
        }
        let adv_k = dt_eff * p.advection_coupling;
        let tr = (dt_eff * p.transport_rate).min(0.12);

        let rho_avg = 0.5 * ((ca.mass() + cb.mass()) as f64 * inv_unit);
        let en_avg = 0.5 * (ea + eb);
        let q_avg = 0.5 * ((ca.charge.abs() + cb.charge.abs()) as f64 * inv_unit);

        let tau_y = if p.yield_stress_coeff > 0.0 {
            let thermal_soften = 1.0 / (1.0 + 4.0 * (en_avg - vac_en_norm).max(0.0));
            p.yield_stress_coeff * (rho_avg - 0.35).max(0.0) * (1.0 + q_avg) * thermal_soften
        } else {
            0.0
        };

        let v_mom = 0.5 * ((ca.momentum[axis] + cb.momentum[axis]) as f64 * inv_unit);
        let mut fd_tot = 0.0_f64;
        for c in 0..N_CHANNELS {
            let mut v_pol = 0.0_f64;
            for d in 0..N_CHANNELS {
                v_pol += p.cross_advection[c][d] * (ua[c] * ub[d] - ub[c] * ua[d]);
            }
            let mut drive = (mu_a[c] - mu_b[c]) * mobility_factor;
            if tau_y > 0.0 {
                let mag = drive.abs();
                drive = if mag <= tau_y {
                    0.0
                } else {
                    drive.signum() * (mag - tau_y)
                };
            }
            let raw_fd = mob_c[c] * drive
                + adv_k * mobility_factor * v_mom * 0.5 * (ua[c] + ub[c])
                + dt_eff * mobility_factor * v_pol;
            let fd_c = raw_fd.clamp(-0.1 * ub[c], 0.1 * ua[c]);
            fd_tot += fd_c;
        }

        let raw_fe = tr * mobility_factor * (ea - eb) + 0.15 * fd_tot;
        let fe = raw_fe.clamp(-0.1 * eb, 0.1 * ea);
        let j_pos = fd_tot + 0.5 * fe;
        sign * j_pos
    }
}

fn sample_site_with_boundary(
    pyramid: &BrickPyramid,
    layer: u8,
    base_xyz: [i64; 3],
    offset: (isize, isize, isize),
) -> CellQuanta {
    let target = [
        base_xyz[0] + offset.0 as i64,
        base_xyz[1] + offset.1 as i64,
        base_xyz[2] + offset.2 as i64,
    ];
    if !pyramid.auto_expand_frontier {
        let (nb_key, [nlx, nly, nlz]) = BrickKey::from_cell(layer, target);
        if let Some(nb_brick) = pyramid.bricks.get(&nb_key) {
            return nb_brick.cells[Brick::cell_index(nlx, nly, nlz)];
        }
        // Bounded zero-Neumann reflection matching `step_single_layer`.
        let (bkey, _) = BrickKey::from_cell(layer, base_xyz);
        if let Some(brick) = pyramid.bricks.get(&bkey) {
            let origin = bkey.world_cell_origin();
            let clx = (target[0] - origin[0]).clamp(0, BRICK_DIM as i64 - 1) as usize;
            let cly = (target[1] - origin[1]).clamp(0, BRICK_DIM as i64 - 1) as usize;
            let clz = (target[2] - origin[2]).clamp(0, BRICK_DIM as i64 - 1) as usize;
            return brick.cells[Brick::cell_index(clx, cly, clz)];
        }
    }
    pyramid.get_cell(layer, target)
}

fn eval_site_chemical_potential(
    pyramid: &BrickPyramid,
    layer: u8,
    xyz: [i64; 3],
    p: &KernelProgram,
    inv_unit: f64,
    vac_en_norm: f64,
) -> [f64; N_CHANNELS] {
    const SHELL0: [(isize, isize, isize); 6] = [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ];
    const SHELL1: [(isize, isize, isize); 12] = [
        (-1, -1, 0),
        (-1, 1, 0),
        (1, -1, 0),
        (1, 1, 0),
        (-1, 0, -1),
        (-1, 0, 1),
        (1, 0, -1),
        (1, 0, 1),
        (0, -1, -1),
        (0, -1, 1),
        (0, 1, -1),
        (0, 1, 1),
    ];
    const SHELL2: [(isize, isize, isize); 6] = [
        (-2, 0, 0),
        (2, 0, 0),
        (0, -2, 0),
        (0, 2, 0),
        (0, 0, -2),
        (0, 0, 2),
    ];

    let c_site = pyramid.get_cell(layer, xyz);
    let u = [
        c_site.channels[0] as f64 * inv_unit,
        c_site.channels[1] as f64 * inv_unit,
        c_site.channels[2] as f64 * inv_unit,
        c_site.channels[3] as f64 * inv_unit,
    ];
    let rho = u[0] + u[1] + u[2] + u[3];
    let q_rho = 0.25 * rho;
    let dev = [u[0] - q_rho, u[1] - q_rho, u[2] - q_rho, u[3] - q_rho];

    let en_norm = c_site.energy as f64 * inv_unit;
    let g_active = if p.phi_in_rate > 0.0 || p.dissipation_rate > 0.0 {
        ((en_norm - vac_en_norm) / 0.25).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let mut nb_rho_sum = 0.0_f64;
    let mut nb_dev_sum = [0.0_f64; N_CHANNELS];
    for &off in &SHELL0 {
        let nc = sample_site_with_boundary(pyramid, layer, xyz, off);
        let n_rho = nc.mass() as f64 * inv_unit;
        let n_q = 0.25 * n_rho;
        nb_rho_sum += n_rho;
        for c in 0..N_CHANNELS {
            nb_dev_sum[c] += nc.channels[c] as f64 * inv_unit - n_q;
        }
    }

    let mut s1_u = [0.0_f64; N_CHANNELS];
    if p.shell_mid_matrix != [[0.0; N_CHANNELS]; N_CHANNELS] {
        for &off in &SHELL1 {
            let nc = sample_site_with_boundary(pyramid, layer, xyz, off);
            for c in 0..N_CHANNELS {
                s1_u[c] += nc.channels[c] as f64 * inv_unit;
            }
        }
        for v in &mut s1_u {
            *v /= 12.0;
        }
    }

    let has_shell2 = p.shell_outer_ring != 0.0 || p.shell_outer_diag != [0.0; N_CHANNELS];
    let mut s2_u = [0.0_f64; N_CHANNELS];
    let mut s2_rho = 0.0_f64;
    if has_shell2 {
        for &off in &SHELL2 {
            let nc = sample_site_with_boundary(pyramid, layer, xyz, off);
            for c in 0..N_CHANNELS {
                s2_u[c] += nc.channels[c] as f64 * inv_unit;
            }
        }
        for v in &mut s2_u {
            *v /= 6.0;
            s2_rho += *v;
        }
    }

    let stiff_tot = p.stiff_tot.clamp(0.0, 0.06);
    let mut stiff_dev = [0.0_f64; N_CHANNELS];
    for c in 0..N_CHANNELS {
        stiff_dev[c] = (stiff_tot * p.channel_stiffness_scale[c].max(0.0)).min(0.025);
    }

    let a_aniso = p.anisotropy_coeff.clamp(-0.9, 0.9);
    let card_w = 1.0 + 0.4 * a_aniso;
    let diag_w = 1.0 - 0.4 * a_aniso;

    let lap_rho = nb_rho_sum - 6.0 * rho;
    let d0 = rho - 0.10;
    let d5 = rho - 0.50;
    let bulk_tot = p.poly_tot[0] * d0
        + p.poly_tot[1] * d5
        + p.poly_tot[2] * d5 * d5
        + p.poly_tot[3] * d0 * (rho - 0.90) * d5;
    let shell_core = p.shell_core_repulsion * card_w * (nb_rho_sum / 6.0);
    let shell_outer = p.shell_outer_ring * card_w * g_active * s2_rho;
    let mu_tot = bulk_tot - stiff_tot * lap_rho + shell_core + shell_outer;
    let pol_rad_sq = (0.15 * rho) * (0.15 * rho);
    let phi_val = if p.admittance_coupling != 0.0 {
        pyramid.multiscale_phi_at(layer, xyz)
    } else {
        0.0
    };

    let mut mu = [0.0_f64; N_CHANNELS];
    for c in 0..N_CHANNELS {
        let lap_dev = nb_dev_sum[c] - 6.0 * dev[c];
        let pol_well =
            p.poly_dev_lin[c] * dev[c] + p.poly_dev_cub[c] * dev[c] * (dev[c] * dev[c] - pol_rad_sq);
        let mut cross = 0.0_f64;
        let mut s1_term = 0.0_f64;
        for d in 0..N_CHANNELS {
            cross += p.cross_potential[c][d] * dev[d];
            s1_term += p.shell_mid_matrix[c][d] * s1_u[d];
        }
        let share = if rho > 1e-6 { u[c] / rho } else { 0.25 };
        mu[c] = share * mu_tot
            + pol_well
            - stiff_dev[c] * lap_dev
            + p.shell_outer_diag[c] * card_w * g_active * s2_u[c]
            + g_active * (cross + diag_w * s1_term)
            + p.admittance_coupling * phi_val;
    }
    mu
}

#[derive(Clone, Copy)]
struct MacroInvariant {
    act: f64,
    coh: f64,
    sig_rho: f64,
    max_d: f64,
    shares_sorted: [f64; N_CHANNELS],
}

fn macro_invariant(pyr: &BrickPyramid, layer: u8) -> (MacroInvariant, HarmonicStats) {
    let s = pyr.harmonic_stats(layer);
    let sig_rho = pyr.layer_density_variance(layer).sqrt();
    let mut sh = [
        s.channel_shares[0] as f64,
        s.channel_shares[1] as f64,
        s.channel_shares[2] as f64,
        s.channel_shares[3] as f64,
    ];
    sh.sort_by(|a, b| a.total_cmp(b));
    (
        MacroInvariant {
            act: s.activity_rms as f64,
            coh: s.phase_coherence as f64,
            sig_rho,
            max_d: s.max_density as f64,
            shares_sorted: sh,
        },
        s,
    )
}

fn macro_distance(a: &MacroInvariant, b: &MacroInvariant) -> f64 {
    let mut sh_l1 = 0.0_f64;
    for c in 0..N_CHANNELS {
        sh_l1 += (a.shares_sorted[c] - b.shares_sorted[c]).abs();
    }
    1.5 * (a.act - b.act).abs()
        + 0.8 * (a.coh - b.coh).abs()
        + 2.5 * (a.sig_rho - b.sig_rho).abs()
        + 0.6 * (a.max_d - b.max_d).abs()
        + 1.2 * sh_l1
}

/// Perturbs a cloned bounded probe with a zero-sum [`ImpulsePhaseSpec`] and measures whether the
/// state relaxes back toward its pre-perturbation translation- and cyclic-channel-invariant
/// macroscopic signature while sustaining non-zero conserved flux.
pub fn verify_attractor_stability(
    pyramid: &BrickPyramid,
    layer: u8,
    relax_steps: usize,
    dt: f64,
) -> AttractorStabilityReport {
    let mut min_c = [i64::MAX; 3];
    let mut max_c = [i64::MIN; 3];
    let mut has_bricks = false;
    for key in pyramid.bricks.keys() {
        if key.layer != layer {
            continue;
        }
        has_bricks = true;
        let orig = key.world_cell_origin();
        for a in 0..3 {
            min_c[a] = min_c[a].min(orig[a]);
            max_c[a] = max_c[a].max(orig[a] + BRICK_DIM as i64);
        }
    }
    if !has_bricks {
        return AttractorStabilityReport::default();
    }

    let bbox_center = [
        0.5 * (min_c[0] + max_c[0]) as f64,
        0.5 * (min_c[1] + max_c[1]) as f64,
        0.5 * (min_c[2] + max_c[2]) as f64,
    ];

    let mut probe = pyramid.clone();
    probe.auto_expand_frontier = false;
    let mut ref_probe = pyramid.clone();
    ref_probe.auto_expand_frontier = false;

    let (m0, s0) = macro_invariant(&probe, layer);
    let mean_ang = (s0.mean_phase_sin as f64).atan2(s0.mean_phase_cos as f64);
    let p_layer = probe.program_for_layer(layer);
    let energy_delta = if p_layer.dissipation_rate > 1e-6 {
        0.05
    } else {
        0.0
    };

    let poke = ImpulsePhaseSpec {
        world_center: bbox_center,
        radius: 6.0,
        momentum_impulse: [0.55, -0.35, 0.22],
        phase_target: mean_ang.rem_euclid(TAU),
        phase_strength: 0.85,
        charge_dipole: 0.15,
        energy_delta,
    };
    probe.apply_impulse_phase(layer, &poke);

    let (m_poke, _) = macro_invariant(&probe, layer);
    let d0 = macro_distance(&m_poke, &m0);

    let total_steps = relax_steps.max(8);
    let tail_k = 4usize;
    let mut flux_sum = 0.0_f64;
    let mut flux_cnt = 0usize;

    for step in 0..total_steps {
        ref_probe.step_layer_isolated(layer, dt);
        let record_tail = step + tail_k >= total_steps;
        if record_tail {
            let prev = probe.clone();
            probe.step_layer_isolated(layer, dt);
            flux_sum += BrickPyramid::layer_conserved_flux_l1(&prev, &probe, layer, 1);
            flux_cnt += 1;
        } else {
            probe.step_layer_isolated(layer, dt);
        }
    }

    let post_relax_flux = if flux_cnt > 0 {
        flux_sum / flux_cnt as f64
    } else {
        0.0
    };
    let (m_relax, _) = macro_invariant(&probe, layer);
    let (m_ref_after, _) = macro_invariant(&ref_probe, layer);
    let d_res = macro_distance(&m_relax, &m_ref_after);

    let r_relax = (1.0 - d_res / d0.max(1e-6)).clamp(0.0, 1.0);
    let s_struct = (1.0
        - (m_relax.sig_rho - m_ref_after.sig_rho).abs() / m_ref_after.sig_rho.max(0.05))
    .clamp(0.0, 1.0);
    let g_live = (post_relax_flux / 2.0e-5).clamp(0.0, 1.0);
    let recovery_score = (r_relax * s_struct * g_live).clamp(0.0, 1.0);

    AttractorStabilityReport {
        initial_displacement: d0,
        residual_displacement: d_res,
        post_relax_flux,
        recovery_score,
    }
}
