//! Shared scale-layer addressing, conserved moment summaries, and scale-uniform
//! multi-channel update kernel (`LocalKernel`) driving [`crate::pyramid::BrickPyramid`].

/// Fixed number of independently conserved density channels per lattice site.
pub const N_CHANNELS: usize = 4;

/// Scale layer ordinal `k` (`0` = base layer, `k + 1` = graduated coarse layer).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct LayerIndex(pub u16);

impl LayerIndex {
    #[inline]
    pub const fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

/// Global or cluster conserved quantities expressed in scale-invariant units (`quanta / QUANTA_SCALE`).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct ConservedTotals {
    pub density: f64,
    pub channels: [f64; N_CHANNELS],
    pub energy: f64,
    pub charge: f64,
    pub momentum: [f64; 3],
}

impl ConservedTotals {
    pub fn max_abs_diff(&self, other: &Self) -> f64 {
        let mut m = self.max_mass_moment_diff(other);
        for c in 0..N_CHANNELS {
            m = m.max((self.channels[c] - other.channels[c]).abs());
        }
        m
    }

    /// Maximum drift across total mass (`density`), energy, charge, and 3D momentum
    /// (exact invariant even when interconvertible stoichiometry or refractory cycles are active).
    pub fn max_mass_moment_diff(&self, other: &Self) -> f64 {
        let mut m = (self.density - other.density)
            .abs()
            .max((self.energy - other.energy).abs())
            .max((self.charge - other.charge).abs());
        for a in 0..3 {
            m = m.max((self.momentum[a] - other.momentum[a]).abs());
        }
        m
    }
}

/// Scale-agnostic multi-channel local update kernel `K_k`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LocalKernel {
    /// Finite signal and flux propagation speed `c_k >= 0`.
    pub propagation_speed: f64,
    /// Conservative face-flux mobility for density redistribution.
    pub mobility: f64,
    /// Nonlinear double-well total-density self-cohesion (`0.0` = pure diffusion).
    pub cohesion: f64,
    /// Gradient interface stiffness stabilizing sharp boundaries (clamped to `<= 0.06` in step).
    pub interface_stiffness: f64,
    /// Conservative transport rate for energy, charge, momentum, and variance.
    pub transport_rate: f64,
    /// Intrinsic harmonic phase advancement rate per unit energy.
    pub phase_coupling: f64,
    /// Fractional decay rate of subgrid variance per unit step (`0.0..=1.0`).
    pub variance_dissipation: f64,
    /// Conservative momentum-driven advection coupling across faces.
    pub advection_coupling: f64,
    /// Osmotic active stress pushing momentum along cross-channel interfaces.
    pub active_stress: f64,
    /// Per-channel mobility multipliers.
    pub channel_mobility_scale: [f64; N_CHANNELS],
    /// Per-channel polarization double-well cohesion strengths.
    pub channel_cohesion: [f64; N_CHANNELS],
    /// Per-channel gradient stiffness multipliers relative to `interface_stiffness`.
    pub channel_stiffness_scale: [f64; N_CHANNELS],
    /// Cross-channel chemical potential coupling matrix.
    pub cross_potential: [[f64; N_CHANNELS]; N_CHANNELS],
    /// Antisymmetric/asymmetric cross-channel advective face-flux coupling matrix.
    pub cross_advection: [[f64; N_CHANNELS]; N_CHANNELS],
    /// Bingham visco-elastoplastic yield threshold coefficient (`0.0` = fluid).
    pub yield_stress_coeff: f64,
    /// Shear viscosity damping coefficient (`>= 0.0`).
    pub viscosity_coeff: f64,
    /// Admittance-weighted multiscale potential `Phi_k` routing coupling.
    pub admittance_coupling: f64,
    /// Short-range core repulsion on `Shell 0` (`r^2 == 1`, 6 cardinal neighbors).
    pub shell_core_repulsion: f64,
    /// Non-reciprocal mid-range coupling matrix on `Shell 1` (`r^2 == 2`, 12 edge neighbors).
    pub shell_mid_matrix: [[f64; N_CHANNELS]; N_CHANNELS],
    /// Outer inhibitor / signaling shell coupling on `Shell 2` (`r^2 == 4`, 6 axial-2 neighbors).
    pub shell_outer_ring: f64,
    /// Energy-gated mass-exact channel stoichiometry rate (`c -> (c+1)%4`).
    pub stoichiometry_rate: f64,
    /// Open-system free-energy injection rate (`0.0` starves dissipative structures).
    pub phi_in_rate: f64,
    /// Open-system free-energy radiation rate toward vacuum baseline.
    pub dissipation_rate: f64,
    /// Excitable refractory cycle rate (`2 -> 0 -> 3 -> 2`, mass-exact, `[0.0, 2.0]`).
    pub refractory_rate: f64,
    /// Trace-preserving directional rheology anisotropy (`[-0.9, 0.9]`).
    pub anisotropy_coeff: f64,
}

impl Default for LocalKernel {
    fn default() -> Self {
        Self::coherent_default()
    }
}

impl LocalKernel {
    /// Inert kernel with zero mobility and zero transport (static freeze).
    pub const fn frozen_default() -> Self {
        Self {
            propagation_speed: 0.0,
            mobility: 0.0,
            cohesion: 0.0,
            interface_stiffness: 0.0,
            transport_rate: 0.0,
            phase_coupling: 0.0,
            variance_dissipation: 0.0,
            advection_coupling: 0.0,
            active_stress: 0.0,
            channel_mobility_scale: [1.0; N_CHANNELS],
            channel_cohesion: [0.0; N_CHANNELS],
            channel_stiffness_scale: [0.0; N_CHANNELS],
            cross_potential: [[0.0; N_CHANNELS]; N_CHANNELS],
            cross_advection: [[0.0; N_CHANNELS]; N_CHANNELS],
            yield_stress_coeff: 0.0,
            viscosity_coeff: 0.0,
            admittance_coupling: 0.0,
            shell_core_repulsion: 0.0,
            shell_mid_matrix: [[0.0; N_CHANNELS]; N_CHANNELS],
            shell_outer_ring: 0.0,
            stoichiometry_rate: 0.0,
            phi_in_rate: 0.0,
            dissipation_rate: 0.0,
            refractory_rate: 0.0,
            anisotropy_coeff: 0.0,
        }
    }

    /// Purely diffusive kernel with zero self-cohesion (tends toward uniform equilibrium).
    pub const fn diffusive_default() -> Self {
        Self {
            propagation_speed: 0.5,
            mobility: 0.18,
            cohesion: 0.0,
            interface_stiffness: 0.0,
            transport_rate: 0.12,
            phase_coupling: 0.20,
            variance_dissipation: 0.15,
            ..Self::frozen_default()
        }
    }

    /// Self-cohering kernel that forms persistent bounded domains from noisy initial states.
    pub const fn coherent_default() -> Self {
        Self {
            propagation_speed: 0.5,
            mobility: 0.26,
            cohesion: 8.0,
            interface_stiffness: 0.05,
            transport_rate: 0.08,
            phase_coupling: 1.6,
            variance_dissipation: 0.01,
            advection_coupling: 0.0,
            active_stress: 0.0,
            channel_mobility_scale: [1.0; N_CHANNELS],
            channel_cohesion: [1.5; N_CHANNELS],
            channel_stiffness_scale: [0.20; N_CHANNELS],
            cross_potential: [
                [0.0, -0.06, 0.0, 0.0],
                [0.06, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -0.06],
                [0.0, 0.0, 0.06, 0.0],
            ],
            cross_advection: [[0.0; N_CHANNELS]; N_CHANNELS],
            ..Self::frozen_default()
        }
    }

    /// Non-reciprocal cross-potential kernel driving internal limit-cycle channel oscillations.
    pub const fn oscillating_default() -> Self {
        Self {
            propagation_speed: 0.5,
            mobility: 0.35,
            cohesion: 9.0,
            interface_stiffness: 0.055,
            transport_rate: 0.05,
            phase_coupling: 1.8,
            variance_dissipation: 0.01,
            advection_coupling: 0.0,
            active_stress: 0.0,
            channel_mobility_scale: [1.0; N_CHANNELS],
            channel_cohesion: [16.0; N_CHANNELS],
            channel_stiffness_scale: [0.20; N_CHANNELS],
            cross_potential: [
                [0.0, -0.75, 0.20, 0.0],
                [0.75, 0.0, 0.0, 0.20],
                [0.20, 0.0, 0.0, -0.75],
                [0.0, 0.20, 0.75, 0.0],
            ],
            cross_advection: [[0.0; N_CHANNELS]; N_CHANNELS],
            ..Self::frozen_default()
        }
    }

    /// Polar cross-advection kernel producing self-propelled translating clusters.
    pub const fn motile_default() -> Self {
        Self {
            propagation_speed: 0.5,
            mobility: 0.35,
            cohesion: 8.5,
            interface_stiffness: 0.055,
            transport_rate: 0.015,
            phase_coupling: 1.6,
            variance_dissipation: 0.01,
            advection_coupling: 0.45,
            active_stress: 0.0,
            channel_mobility_scale: [1.0; N_CHANNELS],
            channel_cohesion: [14.0, 14.0, 0.0, 0.0],
            channel_stiffness_scale: [0.25; N_CHANNELS],
            cross_potential: [
                [0.0, 0.25, 0.0, 0.0],
                [0.25, 0.0, 0.0, 0.0],
                [0.0; N_CHANNELS],
                [0.0; N_CHANNELS],
            ],
            cross_advection: [
                [0.0, 0.55, 0.0, 0.0],
                [-0.55, 0.0, 0.0, 0.0],
                [-0.25, 0.25, 0.0, 0.0],
                [-0.25, 0.25, 0.0, 0.0],
            ],
            ..Self::frozen_default()
        }
    }

    /// Active-stress cleavage kernel supporting binary splitting and cluster scattering.
    pub const fn dividing_default() -> Self {
        Self {
            propagation_speed: 0.5,
            mobility: 0.35,
            cohesion: 9.5,
            interface_stiffness: 0.05,
            transport_rate: 0.015,
            phase_coupling: 1.6,
            variance_dissipation: 0.01,
            advection_coupling: 0.65,
            active_stress: 1.20,
            channel_mobility_scale: [1.0; N_CHANNELS],
            channel_cohesion: [12.0; N_CHANNELS],
            channel_stiffness_scale: [0.20; N_CHANNELS],
            cross_potential: [
                [0.0, 0.50, -0.15, 0.50],
                [0.50, 0.0, 0.50, -0.15],
                [-0.15, 0.50, 0.0, 0.50],
                [0.50, -0.15, 0.50, 0.0],
            ],
            cross_advection: [
                [0.0, -0.95, 0.0, -0.95],
                [-0.95, 0.0, -0.95, 0.0],
                [0.0, -0.95, 0.0, -0.95],
                [-0.95, 0.0, -0.95, 0.0],
            ],
            ..Self::frozen_default()
        }
    }

    /// Multi-ring activator-inhibitor kernel forming persistent spots and banded domains.
    pub const fn activator_inhibitor_default() -> Self {
        Self {
            propagation_speed: 0.5,
            mobility: 0.32,
            cohesion: 7.5,
            interface_stiffness: 0.05,
            transport_rate: 0.06,
            phase_coupling: 1.4,
            variance_dissipation: 0.01,
            channel_mobility_scale: [1.0, 0.85, 1.15, 0.90],
            channel_cohesion: [6.0, 6.0, 4.0, 4.0],
            channel_stiffness_scale: [0.20; N_CHANNELS],
            shell_core_repulsion: 0.35,
            shell_mid_matrix: [
                [-0.45, 0.20, -0.10, 0.0],
                [0.20, -0.45, 0.0, -0.10],
                [-0.10, 0.0, -0.35, 0.20],
                [0.0, -0.10, 0.20, -0.35],
            ],
            shell_outer_ring: -0.45,
            stoichiometry_rate: 0.04,
            phi_in_rate: 0.05,
            dissipation_rate: 0.025,
            ..Self::frozen_default()
        }
    }

    /// Faceted anisotropic visco-elastoplastic ridge and admittance-routed corridor kernel.
    pub const fn anisotropic_viscoplastic_default() -> Self {
        Self {
            propagation_speed: 0.5,
            mobility: 0.35,
            cohesion: 8.5,
            interface_stiffness: 0.055,
            transport_rate: 0.04,
            phase_coupling: 1.2,
            variance_dissipation: 0.01,
            advection_coupling: 0.35,
            channel_mobility_scale: [1.0; N_CHANNELS],
            channel_cohesion: [4.0; N_CHANNELS],
            channel_stiffness_scale: [0.25; N_CHANNELS],
            yield_stress_coeff: 0.18,
            viscosity_coeff: 0.30,
            admittance_coupling: 0.40,
            anisotropy_coeff: 0.65,
            phi_in_rate: 0.04,
            dissipation_rate: 0.02,
            ..Self::frozen_default()
        }
    }

    /// Alias for [`Self::anisotropic_viscoplastic_default`].
    pub const fn viscoplastic_corridor_default() -> Self {
        Self::anisotropic_viscoplastic_default()
    }

    /// Excitable refractory-wave kernel sustaining target and spiral wave fronts.
    pub const fn excitable_wave_default() -> Self {
        Self {
            propagation_speed: 0.5,
            mobility: 0.30,
            cohesion: 1.5,
            interface_stiffness: 0.04,
            transport_rate: 0.06,
            phase_coupling: 2.0,
            variance_dissipation: 0.01,
            channel_mobility_scale: [1.15, 0.90, 1.0, 0.85],
            channel_cohesion: [2.0; N_CHANNELS],
            channel_stiffness_scale: [0.15; N_CHANNELS],
            shell_outer_ring: 0.35,
            refractory_rate: 0.45,
            phi_in_rate: 0.08,
            dissipation_rate: 0.04,
            ..Self::frozen_default()
        }
    }

    /// Non-reciprocal multi-shell glider and chiral orbit kernel (`A_ij != A_ji`).
    pub const fn glider_shell_default() -> Self {
        Self {
            propagation_speed: 0.5,
            mobility: 0.35,
            cohesion: 8.5,
            interface_stiffness: 0.055,
            transport_rate: 0.02,
            phase_coupling: 1.6,
            variance_dissipation: 0.01,
            advection_coupling: 0.50,
            channel_mobility_scale: [1.0; N_CHANNELS],
            channel_cohesion: [10.0, 10.0, 4.0, 4.0],
            channel_stiffness_scale: [0.22; N_CHANNELS],
            cross_potential: [
                [0.0, -0.35, 0.15, 0.0],
                [0.35, 0.0, 0.0, 0.15],
                [0.15, 0.0, 0.0, -0.35],
                [0.0, 0.15, 0.35, 0.0],
            ],
            cross_advection: [
                [0.0, 0.55, 0.0, 0.0],
                [-0.55, 0.0, 0.0, 0.0],
                [-0.20, 0.20, 0.0, 0.0],
                [-0.20, 0.20, 0.0, 0.0],
            ],
            shell_core_repulsion: 0.40,
            shell_mid_matrix: [
                [0.0, -0.55, 0.15, 0.0],
                [0.55, 0.0, 0.0, 0.15],
                [-0.15, 0.0, 0.0, -0.55],
                [0.0, -0.15, 0.55, 0.0],
            ],
            stoichiometry_rate: 0.03,
            phi_in_rate: 0.06,
            dissipation_rate: 0.03,
            ..Self::frozen_default()
        }
    }
}
