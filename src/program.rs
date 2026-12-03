//! Composable conserved operator programs (`KernelProgram`) and mass-exact channel reaction
//! tables (`StoichReaction`) for [`crate::pyramid::BrickPyramid`].
//!
//! Every `KernelProgram` evaluates strictly conserved antisymmetric face fluxes plus synchronous
//! `0_i64` mass-conserving channel reactions, while generalizing [`LocalKernel`] with arbitrary
//! bulk/polarization polynomials, channel-selective outer shells, and up to `MAX_REACTIONS`
//! catalyst/inhibitor-gated stoichiometry channels.

use crate::primitive::{LocalKernel, N_CHANNELS};

/// Maximum number of conserved channel-transfer reactions per `KernelProgram`.
pub const MAX_REACTIONS: usize = 8;

/// Sentinel channel index indicating no catalyst or no inhibitor requirement.
pub const NO_CHANNEL: u8 = 255;

/// Single mass-exact intra-cell channel conversion (`src_ch -> dst_ch`) with optional catalyst,
/// inhibitor, and free-energy gating.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct StoichReaction {
    /// Source density channel (`0..4`; inactive if `src_ch == dst_ch` or `rate <= 0.0`).
    pub src_ch: u8,
    /// Destination density channel (`0..4`).
    pub dst_ch: u8,
    /// Catalyst channel (`0..4` requires `share[cat] > cat_threshold`; `255` = always active).
    pub catalyst_ch: u8,
    /// Inhibitor channel (`0..4` requires `share[inh] < inh_threshold`; `255` = none).
    pub inhibitor_ch: u8,
    /// Free-energy gating mode:
    /// - `0`: ungated (`1.0`)
    /// - `1`: `g_active` (active when open energy exceeds vacuum, `1.0` in closed systems)
    /// - `2`: strict excess energy `clamp((en - vac_en) / 0.25, 0.0, 1.0)`
    pub gate_mode: u8,
    /// Non-negative conversion rate (`>= 0.0`).
    pub rate: f64,
    /// Catalyst share threshold in `[0.0, 1.0]`.
    pub cat_threshold: f64,
    /// Inhibitor share threshold in `[0.0, 1.0]`.
    pub inh_threshold: f64,
}

impl Default for StoichReaction {
    fn default() -> Self {
        Self::inactive()
    }
}

impl StoichReaction {
    /// Returns a disabled reaction slot (`rate == 0.0`).
    pub const fn inactive() -> Self {
        Self {
            src_ch: 0,
            dst_ch: 0,
            catalyst_ch: NO_CHANNEL,
            inhibitor_ch: NO_CHANNEL,
            gate_mode: 0,
            rate: 0.0,
            cat_threshold: 0.0,
            inh_threshold: 1.0,
        }
    }

    /// Returns `true` when this slot transfers non-zero mass between two distinct valid channels.
    #[inline]
    pub fn is_active(&self) -> bool {
        (self.src_ch as usize) < N_CHANNELS
            && (self.dst_ch as usize) < N_CHANNELS
            && self.src_ch != self.dst_ch
            && self.rate > 0.0
    }
}

/// Composable conserved multi-channel local update operator `P_k`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct KernelProgram {
    /// Bulk total-density polynomial potential coefficients `[p0, p1, p2, p3]`:
    /// `p0*(rho - 0.10) + p1*(rho - 0.50) + p2*(rho - 0.50)^2 + p3*(rho - 0.10)*(rho - 0.90)*(rho - 0.50)`.
    pub poly_tot: [f64; 4],
    /// Per-channel linear polarization restoring stiffness (`d_lin[c] * dev_c`).
    pub poly_dev_lin: [f64; N_CHANNELS],
    /// Per-channel cubic polarization well strength (`d_cub[c] * dev_c * (dev_c^2 - (0.15*rho)^2)`).
    pub poly_dev_cub: [f64; N_CHANNELS],
    /// Biharmonic total-density gradient interface stiffness (`0.0..=0.06`).
    pub stiff_tot: f64,
    /// Per-channel gradient stiffness multipliers relative to `stiff_tot`.
    pub channel_stiffness_scale: [f64; N_CHANNELS],
    /// Short-range core repulsion on `Shell 0` (`r^2 == 1`, 6 cardinal neighbors).
    pub shell_core_repulsion: f64,
    /// Local cross-channel chemical potential matrix.
    pub cross_potential: [[f64; N_CHANNELS]; N_CHANNELS],
    /// Non-reciprocal mid-range coupling matrix on `Shell 1` (`r^2 == 2`, 12 edge neighbors).
    pub shell_mid_matrix: [[f64; N_CHANNELS]; N_CHANNELS],
    /// Outer inhibitor / signaling shell total-density coupling on `Shell 2` (`r^2 == 4`, 6 axial-2 neighbors).
    pub shell_outer_ring: f64,
    /// Per-channel diagonal `Shell 2` coupling (`shell_outer_diag[c] * card_w * g_active * s2_u[c]`).
    pub shell_outer_diag: [f64; N_CHANNELS],
    /// Finite signal and flux propagation speed `c_k >= 0`.
    pub propagation_speed: f64,
    /// Conservative face-flux mobility for density redistribution.
    pub mobility: f64,
    /// Per-channel mobility multipliers.
    pub channel_mobility_scale: [f64; N_CHANNELS],
    /// Conservative momentum-driven advection coupling across faces.
    pub advection_coupling: f64,
    /// Antisymmetric/asymmetric cross-channel advective face-flux coupling matrix.
    pub cross_advection: [[f64; N_CHANNELS]; N_CHANNELS],
    /// Osmotic active stress pushing momentum along cross-channel interfaces.
    pub active_stress: f64,
    /// Threshold coefficient in osmotic pressure `max((u0+u2)*(u1+u3) - osmotic_threshold*rho^2, 0)`.
    pub osmotic_threshold: f64,
    /// Bingham visco-elastoplastic yield threshold coefficient (`0.0` = fluid).
    pub yield_stress_coeff: f64,
    /// Shear viscosity damping coefficient (`>= 0.0`).
    pub viscosity_coeff: f64,
    /// Trace-preserving directional rheology anisotropy (`[-0.9, 0.9]`).
    pub anisotropy_coeff: f64,
    /// Admittance-weighted multiscale potential `Phi_k` routing coupling.
    pub admittance_coupling: f64,
    /// Conservative transport rate for energy, charge, and momentum.
    pub transport_rate: f64,
    /// Intrinsic harmonic phase advancement rate per unit energy.
    pub phase_coupling: f64,
    /// Fractional decay rate of subgrid variance per unit step (`0.0..=1.0`).
    pub variance_dissipation: f64,
    /// Open-system free-energy injection rate (`0.0` starves dissipative structures).
    pub phi_in_rate: f64,
    /// Open-system free-energy radiation rate toward vacuum baseline.
    pub dissipation_rate: f64,
    /// Mass-exact intra-cell channel reaction table (`0_i64` drift).
    pub reactions: [StoichReaction; MAX_REACTIONS],
}

impl Default for KernelProgram {
    fn default() -> Self {
        Self::from_kernel(&LocalKernel::coherent_default())
    }
}

impl KernelProgram {
    /// Exact backwards-compatible lift from a [`LocalKernel`] into a [`KernelProgram`].
    pub fn from_kernel(k: &LocalKernel) -> Self {
        let poly_tot = if k.cohesion > 0.0 {
            [0.0, 0.0, 0.0, k.cohesion]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };

        let mut poly_dev_lin = [0.0_f64; N_CHANNELS];
        let mut poly_dev_cub = [0.0_f64; N_CHANNELS];
        for c in 0..N_CHANNELS {
            let sc = k.channel_cohesion[c];
            if sc > 0.0 {
                poly_dev_lin[c] = 0.0;
                poly_dev_cub[c] = sc;
            } else {
                poly_dev_lin[c] = 0.25;
                poly_dev_cub[c] = 0.0;
            }
        }

        let mut reactions = [StoichReaction::inactive(); MAX_REACTIONS];
        if k.stoichiometry_rate > 0.0 {
            for c in 0..N_CHANNELS {
                reactions[c] = StoichReaction {
                    src_ch: c as u8,
                    dst_ch: ((c + 1) & 3) as u8,
                    catalyst_ch: NO_CHANNEL,
                    inhibitor_ch: NO_CHANNEL,
                    gate_mode: 2,
                    rate: k.stoichiometry_rate,
                    cat_threshold: 0.0,
                    inh_threshold: 1.0,
                };
            }
        }
        if k.refractory_rate > 0.0 {
            let r = k.refractory_rate.clamp(0.0, 2.0);
            reactions[4] = StoichReaction {
                src_ch: 2,
                dst_ch: 0,
                catalyst_ch: 0,
                inhibitor_ch: 3,
                gate_mode: 1,
                rate: 0.40 * r,
                cat_threshold: 0.26,
                inh_threshold: 0.24,
            };
            reactions[5] = StoichReaction {
                src_ch: 0,
                dst_ch: 3,
                catalyst_ch: NO_CHANNEL,
                inhibitor_ch: NO_CHANNEL,
                gate_mode: 0,
                rate: 0.22 * r,
                cat_threshold: 0.0,
                inh_threshold: 1.0,
            };
            reactions[6] = StoichReaction {
                src_ch: 3,
                dst_ch: 2,
                catalyst_ch: NO_CHANNEL,
                inhibitor_ch: NO_CHANNEL,
                gate_mode: 0,
                rate: 0.12 * r,
                cat_threshold: 0.0,
                inh_threshold: 1.0,
            };
        }

        Self {
            poly_tot,
            poly_dev_lin,
            poly_dev_cub,
            stiff_tot: k.interface_stiffness.clamp(0.0, 0.06),
            channel_stiffness_scale: k.channel_stiffness_scale,
            shell_core_repulsion: k.shell_core_repulsion,
            cross_potential: k.cross_potential,
            shell_mid_matrix: k.shell_mid_matrix,
            shell_outer_ring: k.shell_outer_ring,
            shell_outer_diag: [0.0; N_CHANNELS],
            propagation_speed: k.propagation_speed,
            mobility: k.mobility,
            channel_mobility_scale: k.channel_mobility_scale,
            advection_coupling: k.advection_coupling,
            cross_advection: k.cross_advection,
            active_stress: k.active_stress,
            osmotic_threshold: 0.045,
            yield_stress_coeff: k.yield_stress_coeff,
            viscosity_coeff: k.viscosity_coeff,
            anisotropy_coeff: k.anisotropy_coeff,
            admittance_coupling: k.admittance_coupling,
            transport_rate: k.transport_rate,
            phase_coupling: k.phase_coupling,
            variance_dissipation: k.variance_dissipation,
            phi_in_rate: k.phi_in_rate,
            dissipation_rate: k.dissipation_rate,
            reactions,
        }
    }

    /// Projects this `KernelProgram` back onto its nearest [`LocalKernel`] approximation for
    /// backwards-compatible legacy summaries and metadata fields.
    pub fn to_approx_kernel(&self) -> LocalKernel {
        let mut stoich_sum = 0.0_f64;
        let mut stoich_cnt = 0usize;
        let mut refract_est = 0.0_f64;
        for rxn in &self.reactions {
            if !rxn.is_active() {
                continue;
            }
            if rxn.gate_mode == 2
                && rxn.catalyst_ch == NO_CHANNEL
                && rxn.inhibitor_ch == NO_CHANNEL
                && ((rxn.src_ch + 1) & 3) == rxn.dst_ch
            {
                stoich_sum += rxn.rate;
                stoich_cnt += 1;
            } else if rxn.catalyst_ch < N_CHANNELS as u8 {
                refract_est = refract_est.max((rxn.rate / 0.40).clamp(0.0, 2.0));
            }
        }
        let stoichiometry_rate = if stoich_cnt > 0 {
            stoich_sum / stoich_cnt as f64
        } else {
            0.0
        };

        let mut channel_cohesion = [0.0_f64; N_CHANNELS];
        for c in 0..N_CHANNELS {
            channel_cohesion[c] = self.poly_dev_cub[c].max(0.0);
        }

        LocalKernel {
            propagation_speed: self.propagation_speed.max(0.0),
            mobility: self.mobility.max(0.0),
            cohesion: self.poly_tot[3].max(0.0),
            interface_stiffness: self.stiff_tot.clamp(0.0, 0.06),
            transport_rate: self.transport_rate.max(0.0),
            phase_coupling: self.phase_coupling.max(0.0),
            variance_dissipation: self.variance_dissipation.clamp(0.0, 1.0),
            advection_coupling: self.advection_coupling,
            active_stress: self.active_stress,
            channel_mobility_scale: self.channel_mobility_scale,
            channel_cohesion,
            channel_stiffness_scale: self.channel_stiffness_scale,
            cross_potential: self.cross_potential,
            cross_advection: self.cross_advection,
            yield_stress_coeff: self.yield_stress_coeff.max(0.0),
            viscosity_coeff: self.viscosity_coeff.max(0.0),
            admittance_coupling: self.admittance_coupling,
            shell_core_repulsion: self.shell_core_repulsion,
            shell_mid_matrix: self.shell_mid_matrix,
            shell_outer_ring: self.shell_outer_ring,
            stoichiometry_rate,
            phi_in_rate: self.phi_in_rate.max(0.0),
            dissipation_rate: self.dissipation_rate.max(0.0),
            refractory_rate: refract_est,
            anisotropy_coeff: self.anisotropy_coeff.clamp(-0.9, 0.9),
        }
    }

    /// Counts distinct non-zero structural terms in this operator (polynomial, multi-shell,
    /// cross-channel, advection, rheology, open energy, and active reaction slots).
    pub fn active_term_count(&self) -> usize {
        const EPS: f64 = 1e-6;
        let mut count = 0usize;
        for &p in &self.poly_tot {
            if p.abs() > EPS {
                count += 1;
            }
        }
        if self.poly_dev_lin.iter().any(|&v| v.abs() > EPS) {
            count += 1;
        }
        if self.poly_dev_cub.iter().any(|&v| v.abs() > EPS) {
            count += 1;
        }
        if self.stiff_tot.abs() > EPS {
            count += 1;
        }
        if self.shell_core_repulsion.abs() > EPS {
            count += 1;
        }
        if matrix_max_abs(&self.cross_potential) > EPS {
            count += 1;
        }
        if matrix_max_abs(&self.shell_mid_matrix) > EPS {
            count += 1;
        }
        if self.shell_outer_ring.abs() > EPS {
            count += 1;
        }
        if self.shell_outer_diag.iter().any(|&v| v.abs() > EPS) {
            count += 1;
        }
        if self.advection_coupling.abs() > EPS {
            count += 1;
        }
        if matrix_max_abs(&self.cross_advection) > EPS {
            count += 1;
        }
        if self.active_stress.abs() > EPS {
            count += 1;
        }
        if self.yield_stress_coeff > EPS {
            count += 1;
        }
        if self.viscosity_coeff > EPS {
            count += 1;
        }
        if self.anisotropy_coeff.abs() > EPS {
            count += 1;
        }
        if self.admittance_coupling.abs() > EPS {
            count += 1;
        }
        if self.phi_in_rate > EPS || self.dissipation_rate > EPS {
            count += 1;
        }
        for rxn in &self.reactions {
            if rxn.is_active() {
                count += 1;
            }
        }
        count
    }

    /// Clamps every numerical parameter to CFL-safe, physically well-posed bounds.
    pub fn sanitize_cfl(&mut self) {
        self.poly_tot[0] = self.poly_tot[0].clamp(-2.5, 4.0);
        self.poly_tot[1] = self.poly_tot[1].clamp(-3.0, 3.0);
        self.poly_tot[2] = self.poly_tot[2].clamp(-6.0, 6.0);
        self.poly_tot[3] = self.poly_tot[3].clamp(0.0, 14.0);
        for c in 0..N_CHANNELS {
            self.poly_dev_lin[c] = self.poly_dev_lin[c].clamp(-0.5, 2.0);
            self.poly_dev_cub[c] = self.poly_dev_cub[c].clamp(0.0, 20.0);
            self.channel_stiffness_scale[c] = self.channel_stiffness_scale[c].clamp(0.0, 0.5);
            self.channel_mobility_scale[c] = self.channel_mobility_scale[c].clamp(0.5, 1.5);
            self.shell_outer_diag[c] = self.shell_outer_diag[c].clamp(-1.0, 1.0);
            for d in 0..N_CHANNELS {
                self.cross_potential[c][d] = self.cross_potential[c][d].clamp(-1.2, 1.2);
                self.shell_mid_matrix[c][d] = self.shell_mid_matrix[c][d].clamp(-1.0, 1.0);
                self.cross_advection[c][d] = self.cross_advection[c][d].clamp(-1.2, 1.2);
            }
        }
        self.stiff_tot = self.stiff_tot.clamp(0.0, 0.06);
        self.shell_core_repulsion = self.shell_core_repulsion.clamp(-0.6, 1.2);
        self.shell_outer_ring = self.shell_outer_ring.clamp(-1.0, 1.0);
        self.propagation_speed = self.propagation_speed.clamp(0.0, 0.75);
        self.mobility = self.mobility.clamp(0.0, 0.45);
        self.advection_coupling = self.advection_coupling.clamp(-0.8, 0.9);
        self.active_stress = self.active_stress.clamp(-0.5, 1.5);
        self.osmotic_threshold = self.osmotic_threshold.clamp(0.01, 0.20);
        self.yield_stress_coeff = self.yield_stress_coeff.clamp(0.0, 0.45);
        self.viscosity_coeff = self.viscosity_coeff.clamp(0.0, 1.0);
        self.anisotropy_coeff = self.anisotropy_coeff.clamp(-0.9, 0.9);
        self.admittance_coupling = self.admittance_coupling.clamp(-0.6, 0.8);
        self.transport_rate = self.transport_rate.clamp(0.0, 0.16);
        self.phase_coupling = self.phase_coupling.clamp(0.0, 3.0);
        self.variance_dissipation = self.variance_dissipation.clamp(0.0, 1.0);
        self.phi_in_rate = self.phi_in_rate.clamp(0.0, 0.25);
        self.dissipation_rate = self.dissipation_rate.clamp(0.0, 0.25);

        for rxn in &mut self.reactions {
            if rxn.src_ch >= N_CHANNELS as u8 || rxn.dst_ch >= N_CHANNELS as u8 {
                *rxn = StoichReaction::inactive();
                continue;
            }
            if rxn.catalyst_ch >= N_CHANNELS as u8 {
                rxn.catalyst_ch = NO_CHANNEL;
            }
            if rxn.inhibitor_ch >= N_CHANNELS as u8 {
                rxn.inhibitor_ch = NO_CHANNEL;
            }
            rxn.gate_mode = rxn.gate_mode.min(2);
            rxn.rate = rxn.rate.clamp(0.0, 0.9);
            rxn.cat_threshold = rxn.cat_threshold.clamp(0.05, 0.65);
            rxn.inh_threshold = rxn.inh_threshold.clamp(0.10, 0.90);
            if rxn.src_ch == rxn.dst_ch || rxn.rate <= 0.0 {
                rxn.rate = 0.0;
            }
        }
    }

    /// Produces a CFL-safe deterministic mutation of this operator program, perturbing polynomial,
    /// multi-shell, cross-channel, rheology, and `StoichReaction` slots.
    pub fn mutate(&self, seed: u64, scale: f64) -> Self {
        let mut rng = splitmix64(seed ^ 0xA24B_AED4_963E_E407);
        let s = scale.clamp(0.02, 1.0);
        let mut child = *self;

        // Perturb bulk polynomial weights.
        if next_unit(&mut rng) < 0.55 {
            child.poly_tot[0] += next_signed(&mut rng) * 0.40 * s;
        }
        if next_unit(&mut rng) < 0.45 {
            child.poly_tot[1] += next_signed(&mut rng) * 0.35 * s;
        }
        if next_unit(&mut rng) < 0.55 {
            child.poly_tot[2] += next_signed(&mut rng) * 0.85 * s;
        }
        if next_unit(&mut rng) < 0.70 {
            child.poly_tot[3] = (child.poly_tot[3] + next_signed(&mut rng) * 2.4 * s).max(0.0);
        }

        // Perturb channel polarization polynomials.
        for c in 0..N_CHANNELS {
            if next_unit(&mut rng) < 0.35 {
                child.poly_dev_lin[c] += next_signed(&mut rng) * 0.25 * s;
            }
            if next_unit(&mut rng) < 0.50 {
                child.poly_dev_cub[c] =
                    (child.poly_dev_cub[c] + next_signed(&mut rng) * 3.5 * s).max(0.0);
            }
        }

        // Perturb multi-shell & stiffness operators within strict CFL limits.
        if next_unit(&mut rng) < 0.60 {
            child.stiff_tot = (child.stiff_tot + next_signed(&mut rng) * 0.018 * s).clamp(0.005, 0.06);
        }
        if next_unit(&mut rng) < 0.50 {
            child.shell_core_repulsion += next_signed(&mut rng) * 0.30 * s;
        }
        if next_unit(&mut rng) < 0.60 {
            child.shell_outer_ring += next_signed(&mut rng) * 0.35 * s;
        }
        if next_unit(&mut rng) < 0.50 {
            for c in 0..N_CHANNELS {
                if next_unit(&mut rng) < 0.55 {
                    child.shell_outer_diag[c] += next_signed(&mut rng) * 0.35 * s;
                }
            }
        }

        // Perturb non-reciprocal cross-potential and Shell 1 matrices.
        if next_unit(&mut rng) < 0.60 {
            let r = (next_u64(&mut rng) % N_CHANNELS as u64) as usize;
            let c = (next_u64(&mut rng) % N_CHANNELS as u64) as usize;
            if r != c {
                let dv = next_signed(&mut rng) * 0.45 * s;
                child.cross_potential[r][c] += dv;
                if next_unit(&mut rng) < 0.65 {
                    // Skew-symmetric chiral pair
                    child.cross_potential[c][r] -= dv;
                } else {
                    child.cross_potential[c][r] += dv;
                }
            }
        }
        if next_unit(&mut rng) < 0.55 {
            let r = (next_u64(&mut rng) % N_CHANNELS as u64) as usize;
            let c = (next_u64(&mut rng) % N_CHANNELS as u64) as usize;
            let dv = next_signed(&mut rng) * 0.40 * s;
            child.shell_mid_matrix[r][c] += dv;
            if r != c && next_unit(&mut rng) < 0.60 {
                child.shell_mid_matrix[c][r] -= dv;
            }
        }

        // Perturb transport, advection, rheology, and open-energy rates.
        if next_unit(&mut rng) < 0.55 {
            child.mobility = (child.mobility + next_signed(&mut rng) * 0.10 * s).clamp(0.05, 0.45);
        }
        if next_unit(&mut rng) < 0.40 {
            child.propagation_speed =
                (child.propagation_speed + next_signed(&mut rng) * 0.12 * s).clamp(0.20, 0.70);
        }
        if next_unit(&mut rng) < 0.50 {
            child.advection_coupling += next_signed(&mut rng) * 0.25 * s;
        }
        if next_unit(&mut rng) < 0.45 {
            let r = (next_u64(&mut rng) % N_CHANNELS as u64) as usize;
            let c = (next_u64(&mut rng) % N_CHANNELS as u64) as usize;
            if r != c {
                let dv = next_signed(&mut rng) * 0.40 * s;
                child.cross_advection[r][c] += dv;
                child.cross_advection[c][r] -= dv;
            }
        }
        if next_unit(&mut rng) < 0.35 {
            child.active_stress += next_signed(&mut rng) * 0.35 * s;
        }
        if next_unit(&mut rng) < 0.35 {
            child.osmotic_threshold += next_signed(&mut rng) * 0.025 * s;
        }
        if next_unit(&mut rng) < 0.40 {
            child.yield_stress_coeff =
                (child.yield_stress_coeff + next_signed(&mut rng) * 0.12 * s).max(0.0);
        }
        if next_unit(&mut rng) < 0.35 {
            child.viscosity_coeff =
                (child.viscosity_coeff + next_signed(&mut rng) * 0.15 * s).max(0.0);
        }
        if next_unit(&mut rng) < 0.45 {
            child.anisotropy_coeff += next_signed(&mut rng) * 0.35 * s;
        }
        if next_unit(&mut rng) < 0.40 {
            child.phi_in_rate = (child.phi_in_rate + next_signed(&mut rng) * 0.04 * s).max(0.0);
            child.dissipation_rate =
                (child.dissipation_rate + next_signed(&mut rng) * 0.02 * s).max(0.0);
        }

        // Toggle, insert, or perturb one or two StoichReaction slots.
        let rxn_edits = 1 + (next_u64(&mut rng) % 2) as usize;
        for _ in 0..rxn_edits {
            if next_unit(&mut rng) >= 0.70 {
                continue;
            }
            let slot = (next_u64(&mut rng) % MAX_REACTIONS as u64) as usize;
            let roll = next_unit(&mut rng);
            if roll < 0.20 {
                // Disable slot
                child.reactions[slot] = StoichReaction::inactive();
            } else if roll < 0.60 || !child.reactions[slot].is_active() {
                // Synthesize a fresh conserved channel reaction
                let src = (next_u64(&mut rng) % N_CHANNELS as u64) as u8;
                let dst = (src + 1 + (next_u64(&mut rng) % (N_CHANNELS as u64 - 1)) as u8)
                    % N_CHANNELS as u8;
                let catalyst_ch = if next_unit(&mut rng) < 0.50 {
                    (next_u64(&mut rng) % N_CHANNELS as u64) as u8
                } else {
                    NO_CHANNEL
                };
                let inhibitor_ch = if next_unit(&mut rng) < 0.35 {
                    (next_u64(&mut rng) % N_CHANNELS as u64) as u8
                } else {
                    NO_CHANNEL
                };
                let gate_mode = (next_u64(&mut rng) % 3) as u8;
                let rate = 0.02 + 0.28 * next_unit(&mut rng) * s;
                let cat_threshold = 0.16 + 0.24 * next_unit(&mut rng);
                let inh_threshold = 0.18 + 0.30 * next_unit(&mut rng);
                child.reactions[slot] = StoichReaction {
                    src_ch: src,
                    dst_ch: dst,
                    catalyst_ch,
                    inhibitor_ch,
                    gate_mode,
                    rate,
                    cat_threshold,
                    inh_threshold,
                };
            } else {
                // Perturb existing reaction rate and thresholds
                child.reactions[slot].rate =
                    (child.reactions[slot].rate + next_signed(&mut rng) * 0.12 * s).max(0.0);
                child.reactions[slot].cat_threshold += next_signed(&mut rng) * 0.08 * s;
                child.reactions[slot].inh_threshold += next_signed(&mut rng) * 0.08 * s;
            }
        }

        child.sanitize_cfl();
        child.mobility = child.mobility.clamp(0.05, 0.45);
        child.propagation_speed = child.propagation_speed.clamp(0.20, 0.70);
        child
    }

    /// Recombines two operator programs block-wise (polynomials, shells, advection, rheology,
    /// and reaction slots), enforcing CFL safety on the result.
    pub fn crossover(&self, other: &Self, seed: u64) -> Self {
        let mut rng = splitmix64(seed ^ 0x517C_C1B7_2722_0A95);
        let mut child = *self;

        if next_unit(&mut rng) < 0.5 {
            child.poly_tot = other.poly_tot;
        }
        if next_unit(&mut rng) < 0.5 {
            child.poly_dev_lin = other.poly_dev_lin;
            child.poly_dev_cub = other.poly_dev_cub;
        }
        if next_unit(&mut rng) < 0.5 {
            child.stiff_tot = other.stiff_tot;
            child.channel_stiffness_scale = other.channel_stiffness_scale;
        }
        if next_unit(&mut rng) < 0.5 {
            child.shell_core_repulsion = other.shell_core_repulsion;
            child.shell_outer_ring = other.shell_outer_ring;
            child.shell_outer_diag = other.shell_outer_diag;
        }
        if next_unit(&mut rng) < 0.5 {
            child.cross_potential = other.cross_potential;
        }
        if next_unit(&mut rng) < 0.5 {
            child.shell_mid_matrix = other.shell_mid_matrix;
        }
        if next_unit(&mut rng) < 0.5 {
            child.advection_coupling = other.advection_coupling;
            child.cross_advection = other.cross_advection;
            child.active_stress = other.active_stress;
            child.osmotic_threshold = other.osmotic_threshold;
        }
        if next_unit(&mut rng) < 0.5 {
            child.yield_stress_coeff = other.yield_stress_coeff;
            child.viscosity_coeff = other.viscosity_coeff;
            child.anisotropy_coeff = other.anisotropy_coeff;
            child.admittance_coupling = other.admittance_coupling;
        }
        if next_unit(&mut rng) < 0.5 {
            child.mobility = 0.5 * (self.mobility + other.mobility);
            child.propagation_speed = 0.5 * (self.propagation_speed + other.propagation_speed);
            child.transport_rate = 0.5 * (self.transport_rate + other.transport_rate);
            child.phase_coupling = 0.5 * (self.phase_coupling + other.phase_coupling);
        }
        if next_unit(&mut rng) < 0.5 {
            child.phi_in_rate = other.phi_in_rate;
            child.dissipation_rate = other.dissipation_rate;
        }
        for slot in 0..MAX_REACTIONS {
            if next_unit(&mut rng) < 0.5 {
                child.reactions[slot] = other.reactions[slot];
            }
        }
        child.sanitize_cfl();
        child
    }

    /// Maps the operator structure into a dimensionless 24-element normalized feature vector
    /// for measuring genuine operator divergence across scales or across search niches.
    pub fn normalized_feature_vec(&self) -> [f64; 24] {
        let dev_lin_mean = self.poly_dev_lin.iter().sum::<f64>() / N_CHANNELS as f64;
        let dev_cub_mean = self.poly_dev_cub.iter().sum::<f64>() / N_CHANNELS as f64;
        let outer_diag_rms =
            (self.shell_outer_diag.iter().map(|v| v * v).sum::<f64>() / N_CHANNELS as f64).sqrt();

        let (cp_sym, cp_skew) = matrix_sym_skew_summary(&self.cross_potential);
        let (sm_sym, sm_skew) = matrix_sym_skew_summary(&self.shell_mid_matrix);
        let ca_rms = matrix_rms(&self.cross_advection);

        let mut uncatalyzed_rxn = 0.0_f64;
        let mut catalyzed_rxn = 0.0_f64;
        for rxn in &self.reactions {
            if !rxn.is_active() {
                continue;
            }
            if rxn.catalyst_ch < N_CHANNELS as u8 {
                catalyzed_rxn += rxn.rate;
            } else {
                uncatalyzed_rxn += rxn.rate;
            }
        }

        [
            self.poly_tot[0] / 2.0,
            self.poly_tot[1] / 2.0,
            self.poly_tot[2] / 4.0,
            self.poly_tot[3] / 10.0,
            dev_lin_mean,
            dev_cub_mean / 16.0,
            self.stiff_tot / 0.06,
            self.shell_core_repulsion,
            self.shell_outer_ring,
            outer_diag_rms,
            cp_sym,
            cp_skew,
            sm_sym,
            sm_skew,
            self.advection_coupling,
            ca_rms,
            self.active_stress / 1.5,
            self.yield_stress_coeff / 0.4,
            self.viscosity_coeff / 0.5,
            self.anisotropy_coeff,
            self.admittance_coupling,
            self.phi_in_rate / 0.1,
            uncatalyzed_rxn / 0.5,
            catalyzed_rxn / 0.5,
        ]
    }

    /// Root-mean-square L2 distance between normalized operator feature vectors (`0.0` iff equal).
    pub fn operator_divergence(&self, other: &Self) -> f64 {
        let a = self.normalized_feature_vec();
        let b = other.normalized_feature_vec();
        let mut sq = 0.0_f64;
        for i in 0..24 {
            let d = a[i] - b[i];
            sq += d * d;
        }
        (sq / 24.0).sqrt()
    }
}

#[inline]
fn matrix_max_abs(m: &[[f64; N_CHANNELS]; N_CHANNELS]) -> f64 {
    let mut best = 0.0_f64;
    for row in m {
        for &v in row {
            best = best.max(v.abs());
        }
    }
    best
}

#[inline]
fn matrix_rms(m: &[[f64; N_CHANNELS]; N_CHANNELS]) -> f64 {
    let mut sq = 0.0_f64;
    for row in m {
        for &v in row {
            sq += v * v;
        }
    }
    (sq / (N_CHANNELS * N_CHANNELS) as f64).sqrt()
}

#[inline]
fn matrix_sym_skew_summary(m: &[[f64; N_CHANNELS]; N_CHANNELS]) -> (f64, f64) {
    let mut sym_sq = 0.0_f64;
    for r in 0..N_CHANNELS {
        for c in 0..N_CHANNELS {
            let s = 0.5 * (m[r][c] + m[c][r]);
            sym_sq += s * s;
        }
    }
    let sym_rms = (sym_sq / (N_CHANNELS * N_CHANNELS) as f64).sqrt();
    let skew = 0.25 * ((m[0][1] - m[1][0]) + (m[2][3] - m[3][2]));
    (sym_rms, skew)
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

#[inline]
fn next_unit(state: &mut u64) -> f64 {
    ((next_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn next_signed(state: &mut u64) -> f64 {
    next_unit(state) * 2.0 - 1.0
}
