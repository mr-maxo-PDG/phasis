//! Empirical SINDy-style sparse system identification (`GraduationFitter`) deriving emergent
//! coarse-layer [`KernelProgram`] operators directly from exact-coarsened fine-layer trajectories.
//!
//! Zero external dependencies: builds a linearly independent 10-column conserved flux & reaction
//! basis dictionary on exact `graduate_octant` coarse snapshots (`2` fine steps of `dt` = `1`
//! coarse step at `k+1`), then runs unit-column normalized Sequentially Thresholded Least Squares
//! (STLSQ) with partial-pivoting Gaussian elimination to discover sparse, CFL-safe coarse physics.

use std::collections::HashMap;

use crate::config::StableConfig;
use crate::graduation::{build_graduated_probe_program, spatial_quadrupole_anisotropy};
use crate::primitive::{LayerIndex, N_CHANNELS};
use crate::program::{KernelProgram, StoichReaction, MAX_REACTIONS, NO_CHANNEL};
use crate::pyramid::{
    Brick, BrickKey, BrickPyramid, CellQuanta, MortonBuildHasher, BRICK_CELLS, BRICK_DIM,
    QUANTA_SCALE, VAC_ENERGY_QUANTA_K0,
};

/// Number of linearly independent conserved basis columns in the SINDy dictionary.
pub const BASIS_COLS: usize = 10;

const STLSQ_ITERS: usize = 3;
const STLSQ_RIDGE: f64 = 0.015;
const STLSQ_THRESHOLD: f64 = 0.03;

/// Empirically fits an emergent coarse [`KernelProgram`] at `source_layer + 1` from exact
/// `graduate_octant` coarse trajectories over `fit_intervals.max(5)` Berger-Oliger intervals
/// (`2` fine steps of `dt` per interval = `1` coarse step at `k+1`).
///
/// Returns `(fitted_program, active_term_count, operator_divergence)` where `operator_divergence`
/// measures the normalized L2 distance between the STLSQ-discovered operator and the naive
/// analytical rescaling prior.
pub fn fit_coarse_program(
    pyramid: &BrickPyramid,
    source_layer: LayerIndex,
    configs: &[StableConfig],
    fit_intervals: usize,
    dt: f64,
) -> (KernelProgram, usize, f64) {
    let src_u8 = source_layer.0 as u8;
    let dst_u8 = src_u8.saturating_add(1);
    let fine_prog = pyramid.program_for_layer(src_u8);

    // Measure dimensionless emergent config statistics (`c_bar`, `v_bar`, `q_bar`).
    let n_cfg = configs.len().max(1) as f64;
    let c_bar = if configs.is_empty() {
        0.5
    } else {
        configs.iter().map(|c| c.phase_coherence).sum::<f64>() / n_cfg
    };
    let mean_speed = if configs.is_empty() {
        0.0
    } else {
        configs
            .iter()
            .map(|c| {
                let v = c.centroid_velocity;
                (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
            })
            .sum::<f64>()
            / n_cfg
    };
    let v_bar = (mean_speed / fine_prog.propagation_speed.max(1e-3)).clamp(0.0, 1.0);
    let q_bar = spatial_quadrupole_anisotropy(pyramid, src_u8);

    let coh_scale = 0.6 + 0.4 * c_bar;
    let b = 2.0_f64;

    // Split `fine_prog` into fixed non-dictionary terms + the 10-column analytical prior `w_prior`.
    let (mut base_fixed, rxn_template, rxn_base_total, w_prior) =
        build_base_and_prior(&fine_prog, coh_scale, v_bar, q_bar, b);
    base_fixed.sanitize_cfl();
    let rescaled_prior = assemble_program(
        &base_fixed,
        &rxn_template,
        rxn_base_total,
        &w_prior,
        &fine_prog,
        q_bar,
        v_bar,
    );

    let fine_keys: Vec<BrickKey> = pyramid
        .bricks
        .keys()
        .copied()
        .filter(|k| k.layer == src_u8)
        .collect();
    if fine_keys.is_empty() || fine_prog.propagation_speed <= 0.0 || dt <= 0.0 {
        let active = rescaled_prior.active_term_count();
        return (rescaled_prior, active, 0.0);
    }

    // Clone isolated fine probe (`auto_expand_frontier = false`) to collect `M >= 5` coarse transitions.
    let mut fine_probe = BrickPyramid::with_program(pyramid.universe_seed, fine_prog, false);
    fine_probe.set_layer_program(src_u8, fine_prog);
    for &fkey in &fine_keys {
        fine_probe.bricks.insert(fkey, pyramid.bricks[&fkey].clone());
    }
    fine_probe.max_layer = src_u8;

    let intervals = fit_intervals.max(5);
    let mut cols: [Vec<f64>; BASIS_COLS] = std::array::from_fn(|_| Vec::new());
    let mut y_resid: Vec<f64> = Vec::new();

    for _ in 0..intervals {
        let (coarse_before, covered) = build_graduated_probe_program(&fine_probe, src_u8, base_fixed);
        if covered.is_empty() {
            break;
        }

        // Advance 2 fine steps of `dt` (= 1 Berger-Oliger coarse step at `k+1`).
        fine_probe.step_layer_isolated(src_u8, dt);
        fine_probe.step_layer_isolated(src_u8, dt);
        let (coarse_after, _) = build_graduated_probe_program(&fine_probe, src_u8, base_fixed);

        // Compute fixed-term baseline increment on `coarse_before` so `Theta * w` fits cleanly
        // without double-counting non-dictionary terms (`poly_dev_lin`, `cross_advection`, etc.).
        let mut fixed_step = coarse_before.clone();
        fixed_step.step_layer_isolated(dst_u8, dt);

        // Evaluate the 10 conserved basis columns on `coarse_before` for every covered coarse cell.
        let basis_snapshot = eval_basis_on_coarse(
            &coarse_before,
            dst_u8,
            &base_fixed,
            &rxn_template,
            rxn_base_total,
            dt,
        );

        let inv_unit = 1.0 / CellQuanta::quanta_unit_f64(dst_u8);
        for &xyz in &covered {
            let c0 = coarse_before.get_cell(dst_u8, xyz);
            let c1 = coarse_after.get_cell(dst_u8, xyz);
            let cf = fixed_step.get_cell(dst_u8, xyz);
            let (bkey, [lx, ly, lz]) = BrickKey::from_cell(dst_u8, xyz);
            let lidx = Brick::cell_index(lx, ly, lz);
            let Some(b_entry) = basis_snapshot.get(&bkey) else {
                continue;
            };
            for c in 0..N_CHANNELS {
                let dy_obs = (c1.channels[c] - c0.channels[c]) as f64 * inv_unit;
                let dy_fix = (cf.channels[c] - c0.channels[c]) as f64 * inv_unit;
                y_resid.push(dy_obs - dy_fix);
                for j in 0..BASIS_COLS {
                    cols[j].push(b_entry[j][lidx][c]);
                }
            }
        }
    }

    if y_resid.is_empty() {
        let active = rescaled_prior.active_term_count();
        return (rescaled_prior, active, 0.0);
    }

    let w_fit = solve_stlsq(&cols, &y_resid, &w_prior);
    let fitted = assemble_program(
        &base_fixed,
        &rxn_template,
        rxn_base_total,
        &w_fit,
        &fine_prog,
        q_bar,
        v_bar,
    );
    let active_terms = fitted.active_term_count();
    let divergence = fitted.operator_divergence(&rescaled_prior);
    (fitted, active_terms, divergence)
}

/// Separates `fine_prog` into fixed non-dictionary coarse terms and the 10-column analytical prior.
fn build_base_and_prior(
    fine: &KernelProgram,
    coh_scale: f64,
    v_bar: f64,
    q_bar: f64,
    b: f64,
) -> (
    KernelProgram,
    [StoichReaction; MAX_REACTIONS],
    f64,
    [f64; BASIS_COLS],
) {
    // Extract symmetric parts of `cross_potential` and `shell_mid_matrix` for `base_fixed`,
    // and extract their `(0,1)+(2,3)` antisymmetric skew components for columns 6 and 8.
    let mut cp_fixed = [[0.0_f64; N_CHANNELS]; N_CHANNELS];
    let mut sm_fixed = [[0.0_f64; N_CHANNELS]; N_CHANNELS];
    let mut ca_fixed = [[0.0_f64; N_CHANNELS]; N_CHANNELS];
    let mut outer_diag_fixed = [0.0_f64; N_CHANNELS];

    for r in 0..N_CHANNELS {
        outer_diag_fixed[r] = fine.shell_outer_diag[r] * coh_scale;
        for c in 0..N_CHANNELS {
            cp_fixed[r][c] = fine.cross_potential[r][c] * coh_scale;
            sm_fixed[r][c] = fine.shell_mid_matrix[r][c] * coh_scale;
            ca_fixed[r][c] = fine.cross_advection[r][c] / b;
        }
    }

    // Skew projection along `[-dev1, +dev0, -dev3, +dev2]` (`J01 = -w6, J10 = +w6, J23 = -w6, J32 = +w6`).
    let cp_skew = 0.25
        * ((-cp_fixed[0][1] + cp_fixed[1][0]) + (-cp_fixed[2][3] + cp_fixed[3][2]));
    cp_fixed[0][1] += cp_skew;
    cp_fixed[1][0] -= cp_skew;
    cp_fixed[2][3] += cp_skew;
    cp_fixed[3][2] -= cp_skew;

    let sm_skew = 0.25
        * ((-sm_fixed[0][1] + sm_fixed[1][0]) + (-sm_fixed[2][3] + sm_fixed[3][2]))
        - 0.12 * v_bar;
    let sm_skew_orig = 0.25
        * ((-sm_fixed[0][1] + sm_fixed[1][0]) + (-sm_fixed[2][3] + sm_fixed[3][2]));
    sm_fixed[0][1] += sm_skew_orig;
    sm_fixed[1][0] -= sm_skew_orig;
    sm_fixed[2][3] += sm_skew_orig;
    sm_fixed[3][2] -= sm_skew_orig;

    // Reaction template: preserve fine reaction topology if any active slot exists, else cyclic `c -> (c+1)&3`.
    let mut rxn_template = fine.reactions;
    let mut rxn_total: f64 = rxn_template
        .iter()
        .filter(|r| r.is_active())
        .map(|r| r.rate)
        .sum();
    let had_active_rxn = rxn_total > 1e-8;
    if !had_active_rxn {
        rxn_template = [StoichReaction::inactive(); MAX_REACTIONS];
        for c in 0..N_CHANNELS {
            rxn_template[c] = StoichReaction {
                src_ch: c as u8,
                dst_ch: ((c + 1) & 3) as u8,
                catalyst_ch: NO_CHANNEL,
                inhibitor_ch: NO_CHANNEL,
                gate_mode: 1,
                rate: 0.25,
                cat_threshold: 0.0,
                inh_threshold: 1.0,
            };
        }
        rxn_total = 1.0;
    }

    let dev_cub_prior = fine.poly_dev_cub.iter().sum::<f64>() / N_CHANNELS as f64 * coh_scale;
    let stiff_prior = if fine.stiff_tot > 0.0 {
        (fine.stiff_tot / (b * b)).clamp(0.005, 0.06)
    } else {
        0.0
    };
    let rxn_prior = if had_active_rxn { rxn_total / b } else { 0.0 };

    let w_prior = [
        fine.poly_tot[0],
        fine.poly_tot[2] * coh_scale,
        fine.poly_tot[3] * coh_scale,
        stiff_prior,
        fine.shell_outer_ring * coh_scale,
        dev_cub_prior,
        cp_skew,
        fine.advection_coupling / b + 0.15 * v_bar,
        sm_skew,
        rxn_prior,
    ];

    let base_fixed = KernelProgram {
        poly_tot: [0.0, fine.poly_tot[1] * coh_scale, 0.0, 0.0],
        poly_dev_lin: fine.poly_dev_lin,
        poly_dev_cub: [0.0; N_CHANNELS],
        stiff_tot: 0.0,
        channel_stiffness_scale: fine.channel_stiffness_scale,
        shell_core_repulsion: fine.shell_core_repulsion * coh_scale,
        cross_potential: cp_fixed,
        shell_mid_matrix: sm_fixed,
        shell_outer_ring: 0.0,
        shell_outer_diag: outer_diag_fixed,
        // Fix propagation_speed and mobility at `1/2` to remove `mobility * mu` scale degeneracy.
        propagation_speed: fine.propagation_speed / b,
        mobility: fine.mobility / b,
        channel_mobility_scale: fine.channel_mobility_scale,
        advection_coupling: 0.0,
        cross_advection: ca_fixed,
        active_stress: fine.active_stress / b,
        osmotic_threshold: fine.osmotic_threshold,
        yield_stress_coeff: fine.yield_stress_coeff + 0.16 * q_bar * (1.0 - v_bar),
        viscosity_coeff: fine.viscosity_coeff,
        anisotropy_coeff: (fine.anisotropy_coeff * 0.7 + 0.45 * q_bar).clamp(-0.9, 0.9),
        admittance_coupling: fine.admittance_coupling / b,
        transport_rate: fine.transport_rate / (b * b),
        phase_coupling: fine.phase_coupling / b,
        variance_dissipation: fine.variance_dissipation,
        phi_in_rate: fine.phi_in_rate / b,
        dissipation_rate: fine.dissipation_rate / b,
        reactions: [StoichReaction::inactive(); MAX_REACTIONS],
    };

    (base_fixed, rxn_template, rxn_total, w_prior)
}

/// Evaluates the 10 linearly independent conserved step-increment basis columns on `coarse`
/// at `layer`, matching the exact discrete finite-volume flux and reaction operators of
/// `BrickPyramid::step_single_layer`.
fn eval_basis_on_coarse(
    coarse: &BrickPyramid,
    layer: u8,
    base: &KernelProgram,
    rxn_template: &[StoichReaction; MAX_REACTIONS],
    rxn_base_total: f64,
    dt: f64,
) -> HashMap<BrickKey, [Vec<[f64; N_CHANNELS]>; BASIS_COLS], MortonBuildHasher> {
    let mut out: HashMap<BrickKey, [Vec<[f64; N_CHANNELS]>; BASIS_COLS], MortonBuildHasher> =
        HashMap::with_hasher(MortonBuildHasher);

    let keys: Vec<BrickKey> = coarse
        .bricks
        .keys()
        .copied()
        .filter(|bk| bk.layer == layer)
        .collect();
    if keys.is_empty() {
        return out;
    }

    let dt_eff = dt.max(0.0) * base.propagation_speed.max(0.0);
    if dt_eff <= 0.0 {
        return out;
    }

    let quanta_unit = CellQuanta::quanta_unit_f64(layer);
    let inv_unit = 1.0 / quanta_unit;
    let vac_en_norm = VAC_ENERGY_QUANTA_K0 as f64 / QUANTA_SCALE as f64;
    let visc_damp = 1.0 / (1.0 + base.viscosity_coeff.max(0.0));
    let a_aniso = base.anisotropy_coeff.clamp(-0.9, 0.9);
    let card_w = 1.0 + 0.4 * a_aniso;
    let diag_w = 1.0 - 0.4 * a_aniso;
    let axis_weights = [
        1.0 + 0.5 * a_aniso,
        1.0 - 0.25 * a_aniso,
        1.0 - 0.25 * a_aniso,
    ];
    let mut mob_c = [0.0_f64; N_CHANNELS];
    for c in 0..N_CHANNELS {
        mob_c[c] = (dt_eff * base.mobility * base.channel_mobility_scale[c].max(0.0)).min(0.20);
    }

    const HALO: usize = 2;
    const PSIDE: usize = BRICK_DIM + 2 * HALO;
    const PCELLS: usize = PSIDE * PSIDE * PSIDE;
    let p_idx = |x: usize, y: usize, z: usize| -> usize { (z * PSIDE + y) * PSIDE + x };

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

    // 8 potential-driven basis columns (indices 0,1,2,3,4,5,6,8 -> stored in `pot_idx` 0..8).
    const POT_COL_MAP: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 8];

    let mut padded_cells: HashMap<BrickKey, Vec<CellQuanta>, MortonBuildHasher> =
        HashMap::with_hasher(MortonBuildHasher);
    let mut padded_mu_basis: HashMap<BrickKey, Vec<[[f64; N_CHANNELS]; 8]>, MortonBuildHasher> =
        HashMap::with_hasher(MortonBuildHasher);

    for &key in &keys {
        let origin = key.world_cell_origin();
        let center_brick = &coarse.bricks[&key];
        let mut cells = vec![CellQuanta::default(); PCELLS];
        for oz in 0..PSIDE {
            let cz = origin[2] + oz as i64 - HALO as i64;
            let in_z = oz >= HALO && oz < HALO + BRICK_DIM;
            for oy in 0..PSIDE {
                let cy = origin[1] + oy as i64 - HALO as i64;
                let in_yz = in_z && oy >= HALO && oy < HALO + BRICK_DIM;
                for ox in 0..PSIDE {
                    let cx = origin[0] + ox as i64 - HALO as i64;
                    let idx = p_idx(ox, oy, oz);
                    if in_yz && ox >= HALO && ox < HALO + BRICK_DIM {
                        cells[idx] = center_brick.cells
                            [Brick::cell_index(ox - HALO, oy - HALO, oz - HALO)];
                    } else {
                        let (nb_key, [nlx, nly, nlz]) = BrickKey::from_cell(layer, [cx, cy, cz]);
                        if let Some(nb_brick) = coarse.bricks.get(&nb_key) {
                            cells[idx] = nb_brick.cells[Brick::cell_index(nlx, nly, nlz)];
                        } else {
                            let clx = ox.saturating_sub(HALO).min(BRICK_DIM - 1);
                            let cly = oy.saturating_sub(HALO).min(BRICK_DIM - 1);
                            let clz = oz.saturating_sub(HALO).min(BRICK_DIM - 1);
                            cells[idx] = center_brick.cells[Brick::cell_index(clx, cly, clz)];
                        }
                    }
                }
            }
        }

        let mut mu_b = vec![[[0.0_f64; N_CHANNELS]; 8]; PCELLS];
        for oz in 1..(PSIDE - 1) {
            for oy in 1..(PSIDE - 1) {
                for ox in 1..(PSIDE - 1) {
                    let i = p_idx(ox, oy, oz);
                    let c_cell = cells[i];
                    let u = [
                        c_cell.channels[0] as f64 * inv_unit,
                        c_cell.channels[1] as f64 * inv_unit,
                        c_cell.channels[2] as f64 * inv_unit,
                        c_cell.channels[3] as f64 * inv_unit,
                    ];
                    let rho = u[0] + u[1] + u[2] + u[3];
                    let q_rho = 0.25 * rho;
                    let dev = [u[0] - q_rho, u[1] - q_rho, u[2] - q_rho, u[3] - q_rho];
                    let en_norm = c_cell.energy as f64 * inv_unit;
                    let g_active = if base.phi_in_rate > 0.0 || base.dissipation_rate > 0.0 {
                        ((en_norm - vac_en_norm) / 0.25).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };

                    let mut nb_rho_sum = 0.0_f64;
                    let mut nb_dev_sum = [0.0_f64; N_CHANNELS];
                    for &(dx, dy, dz) in &SHELL0 {
                        let ni = p_idx(
                            (ox as isize + dx) as usize,
                            (oy as isize + dy) as usize,
                            (oz as isize + dz) as usize,
                        );
                        let nc = cells[ni];
                        let n_rho = nc.mass() as f64 * inv_unit;
                        let n_q = 0.25 * n_rho;
                        nb_rho_sum += n_rho;
                        for c in 0..N_CHANNELS {
                            nb_dev_sum[c] += nc.channels[c] as f64 * inv_unit - n_q;
                        }
                    }

                    let mut s1_u = [0.0_f64; N_CHANNELS];
                    for &(dx, dy, dz) in &SHELL1 {
                        let ni = p_idx(
                            (ox as isize + dx) as usize,
                            (oy as isize + dy) as usize,
                            (oz as isize + dz) as usize,
                        );
                        let nc = cells[ni];
                        for c in 0..N_CHANNELS {
                            s1_u[c] += nc.channels[c] as f64 * inv_unit;
                        }
                    }
                    for s in &mut s1_u {
                        *s /= 12.0;
                    }

                    let mut s2_rho = 0.0_f64;
                    for &(dx, dy, dz) in &SHELL2 {
                        let nx_p = (ox as isize + dx).clamp(0, (PSIDE - 1) as isize) as usize;
                        let ny_p = (oy as isize + dy).clamp(0, (PSIDE - 1) as isize) as usize;
                        let nz_p = (oz as isize + dz).clamp(0, (PSIDE - 1) as isize) as usize;
                        s2_rho += cells[p_idx(nx_p, ny_p, nz_p)].mass() as f64 * inv_unit;
                    }
                    s2_rho /= 6.0;

                    let lap_rho = nb_rho_sum - 6.0 * rho;
                    let d0 = rho - 0.10;
                    let d5 = rho - 0.50;
                    let b_lin = d0;
                    let b_quad = d5 * d5;
                    let b_cub = d0 * (rho - 0.90) * d5;
                    let b_outer = card_w * g_active * s2_rho;
                    let pol_rad_sq = (0.15 * rho) * (0.15 * rho);
                    let cp_skew_vec = [-dev[1], dev[0], -dev[3], dev[2]];
                    let sm_skew_vec = [-s1_u[1], s1_u[0], -s1_u[3], s1_u[2]];

                    for c in 0..N_CHANNELS {
                        let share = if rho > 1e-6 { u[c] / rho } else { 0.25 };
                        let lap_dev = nb_dev_sum[c] - 6.0 * dev[c];
                        mu_b[i][0][c] = share * b_lin;
                        mu_b[i][1][c] = share * b_quad;
                        mu_b[i][2][c] = share * b_cub;
                        mu_b[i][3][c] =
                            -share * lap_rho - base.channel_stiffness_scale[c].max(0.0) * lap_dev;
                        mu_b[i][4][c] = share * b_outer;
                        mu_b[i][5][c] = dev[c] * (dev[c] * dev[c] - pol_rad_sq);
                        mu_b[i][6][c] = g_active * cp_skew_vec[c];
                        mu_b[i][7][c] = g_active * diag_w * sm_skew_vec[c];
                    }
                }
            }
        }

        padded_cells.insert(key, cells);
        padded_mu_basis.insert(key, mu_b);
        out.insert(
            key,
            std::array::from_fn(|_| vec![[0.0_f64; N_CHANNELS]; BRICK_CELLS]),
        );
    }

    // Accumulate strictly antisymmetric face-flux divergences for columns 0..7 and 8,
    // plus cell-local mass-conserving reaction increment for column 9.
    let inv_rxn_scale = if rxn_base_total > 1e-8 {
        1.0 / rxn_base_total
    } else {
        1.0
    };

    for &key in &keys {
        let origin = key.world_cell_origin();
        let pcells = &padded_cells[&key];
        let pmub = &padded_mu_basis[&key];

        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let a_world = [
                        origin[0] + lx as i64,
                        origin[1] + ly as i64,
                        origin[2] + lz as i64,
                    ];
                    let a_local = Brick::cell_index(lx, ly, lz);
                    let a_pad = p_idx(lx + HALO, ly + HALO, lz + HALO);
                    let ca = pcells[a_pad];

                    // Column 9: unit-rate mass-conserving reaction basis.
                    let rho_q = ca.mass();
                    if rho_q > 0 {
                        let inv_rho = 1.0 / rho_q as f64;
                        let shares = [
                            ca.channels[0] as f64 * inv_rho,
                            ca.channels[1] as f64 * inv_rho,
                            ca.channels[2] as f64 * inv_rho,
                            ca.channels[3] as f64 * inv_rho,
                        ];
                        let en_norm = ca.energy as f64 * inv_unit;
                        let ex_gate = ((en_norm - vac_en_norm) / 0.25).clamp(0.0, 1.0);
                        let g_active_rxn = if base.phi_in_rate > 0.0 || base.dissipation_rate > 0.0
                        {
                            ex_gate
                        } else {
                            1.0
                        };
                        let entry = out.get_mut(&key).unwrap();
                        for rxn in rxn_template {
                            if !rxn.is_active() {
                                continue;
                            }
                            let src = rxn.src_ch as usize;
                            let dst = rxn.dst_ch as usize;
                            if (rxn.catalyst_ch as usize) < N_CHANNELS
                                && shares[rxn.catalyst_ch as usize] <= rxn.cat_threshold
                            {
                                continue;
                            }
                            if (rxn.inhibitor_ch as usize) < N_CHANNELS
                                && shares[rxn.inhibitor_ch as usize] >= rxn.inh_threshold
                            {
                                continue;
                            }
                            let gate = match rxn.gate_mode {
                                0 => 1.0,
                                1 => g_active_rxn,
                                _ => ex_gate,
                            };
                            let u_src = ca.channels[src] as f64 * inv_unit;
                            let transfer = u_src * dt_eff * (rxn.rate * inv_rxn_scale) * gate;
                            entry[9][a_local][src] -= transfer;
                            entry[9][a_local][dst] += transfer;
                        }
                    }

                    // +x, +y, +z faces between loaded coarse cells.
                    for axis in 0..3 {
                        let mut b_world = a_world;
                        b_world[axis] += 1;
                        let (b_key, [blx, bly, blz]) = BrickKey::from_cell(layer, b_world);
                        if !coarse.bricks.contains_key(&b_key) {
                            continue;
                        }
                        let b_local = Brick::cell_index(blx, bly, blz);
                        let (cb, bmub_ref) = if b_key == key {
                            let b_pad = match axis {
                                0 => p_idx(lx + HALO + 1, ly + HALO, lz + HALO),
                                1 => p_idx(lx + HALO, ly + HALO + 1, lz + HALO),
                                _ => p_idx(lx + HALO, ly + HALO, lz + HALO + 1),
                            };
                            (pcells[b_pad], &pmub[b_pad])
                        } else {
                            let b_core = p_idx(blx + HALO, bly + HALO, blz + HALO);
                            (
                                padded_cells[&b_key][b_core],
                                &padded_mu_basis[&b_key][b_core],
                            )
                        };
                        let mob_fac = visc_damp * axis_weights[axis];

                        // Potential-driven basis columns (0,1,2,3,4,5,6,8).
                        for (pot_idx, &col_idx) in POT_COL_MAP.iter().enumerate() {
                            for c in 0..N_CHANNELS {
                                let flux =
                                    mob_c[c] * mob_fac * (pmub[a_pad][pot_idx][c] - bmub_ref[pot_idx][c]);
                                out.get_mut(&key).unwrap()[col_idx][a_local][c] -= flux;
                                out.get_mut(&b_key).unwrap()[col_idx][b_local][c] += flux;
                            }
                        }

                        // Column 7: momentum advection basis.
                        let v_mom = 0.5 * ((ca.momentum[axis] + cb.momentum[axis]) as f64 * inv_unit);
                        for c in 0..N_CHANNELS {
                            let u_avg = 0.5 * ((ca.channels[c] + cb.channels[c]) as f64 * inv_unit);
                            let flux = dt_eff * mob_fac * v_mom * u_avg;
                            out.get_mut(&key).unwrap()[7][a_local][c] -= flux;
                            out.get_mut(&b_key).unwrap()[7][b_local][c] += flux;
                        }
                    }
                }
            }
        }
    }

    out
}

/// Unit-column normalized Sequentially Thresholded Least Squares (STLSQ) with weak ridge toward
/// `w_prior` (`lambda = 0.015`) and hard relative contribution threshold `0.03`.
fn solve_stlsq(
    cols: &[Vec<f64>; BASIS_COLS],
    y: &[f64],
    w_prior: &[f64; BASIS_COLS],
) -> [f64; BASIS_COLS] {
    let n = y.len();
    let y_norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    if n == 0 || y_norm <= 1e-12 {
        return *w_prior;
    }

    let mut col_norms = [0.0_f64; BASIS_COLS];
    let mut active = [false; BASIS_COLS];
    for j in 0..BASIS_COLS {
        let norm = cols[j].iter().map(|v| v * v).sum::<f64>().sqrt();
        col_norms[j] = norm;
        active[j] = norm > 1e-8;
    }

    // Precompute normalized Gram matrix `G = Theta_tilde^T * Theta_tilde` and `b = Theta_tilde^T * y`.
    let mut gram = [[0.0_f64; BASIS_COLS]; BASIS_COLS];
    let mut rhs = [0.0_f64; BASIS_COLS];
    let mut w_prior_tilde = [0.0_f64; BASIS_COLS];

    for j in 0..BASIS_COLS {
        if !active[j] {
            continue;
        }
        let inv_j = 1.0 / col_norms[j];
        w_prior_tilde[j] = col_norms[j] * w_prior[j];
        let mut dot_y = 0.0_f64;
        for row in 0..n {
            dot_y += cols[j][row] * y[row];
        }
        rhs[j] = dot_y * inv_j;
        for k in j..BASIS_COLS {
            if !active[k] {
                continue;
            }
            let inv_k = 1.0 / col_norms[k];
            let mut dot = 0.0_f64;
            for row in 0..n {
                dot += cols[j][row] * cols[k][row];
            }
            let val = dot * inv_j * inv_k;
            gram[j][k] = val;
            gram[k][j] = val;
        }
    }

    let mut w_tilde = [0.0_f64; BASIS_COLS];
    for iter in 0..STLSQ_ITERS {
        let active_idx: Vec<usize> = (0..BASIS_COLS).filter(|&j| active[j]).collect();
        if active_idx.is_empty() {
            break;
        }
        let m = active_idx.len();
        let mut a_mat = vec![vec![0.0_f64; m]; m];
        let mut b_vec = vec![0.0_f64; m];
        for (r, &jr) in active_idx.iter().enumerate() {
            b_vec[r] = rhs[jr] + STLSQ_RIDGE * w_prior_tilde[jr];
            for (c, &jc) in active_idx.iter().enumerate() {
                a_mat[r][c] = gram[jr][jc] + if r == c { STLSQ_RIDGE } else { 0.0 };
            }
        }
        let Some(sol) = solve_linear_system(a_mat, b_vec) else {
            return *w_prior;
        };

        w_tilde = [0.0_f64; BASIS_COLS];
        for (r, &jr) in active_idx.iter().enumerate() {
            w_tilde[jr] = sol[r];
        }

        if iter + 1 < STLSQ_ITERS {
            let mut next_active = active;
            let mut best_j = active_idx[0];
            let mut best_mag = -1.0_f64;
            for &j in &active_idx {
                let mag = w_tilde[j].abs();
                if mag > best_mag {
                    best_mag = mag;
                    best_j = j;
                }
                if mag / y_norm.max(1e-8) < STLSQ_THRESHOLD {
                    next_active[j] = false;
                }
            }
            if !next_active.iter().any(|&f| f) {
                next_active[best_j] = true;
            }
            active = next_active;
        }
    }

    let mut w_out = [0.0_f64; BASIS_COLS];
    for j in 0..BASIS_COLS {
        if active[j] && col_norms[j] > 1e-8 {
            let v = w_tilde[j] / col_norms[j];
            if v.is_finite() {
                w_out[j] = v;
            }
        }
    }
    w_out
}

/// Partial-pivoting Gaussian elimination solving `A x = b` (`m <= 10`, zero external deps).
fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let m = b.len();
    for col in 0..m {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for row in (col + 1)..m {
            let v = a[row][col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if pivot_abs <= 1e-12 || !pivot_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for row in (col + 1)..m {
            let factor = a[row][col] / piv;
            if factor == 0.0 {
                continue;
            }
            for k in col..m {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; m];
    for row in (0..m).rev() {
        let mut sum = b[row];
        for k in (row + 1)..m {
            sum -= a[row][k] * x[k];
        }
        let diag = a[row][row];
        if diag.abs() <= 1e-12 || !sum.is_finite() {
            return None;
        }
        x[row] = sum / diag;
    }
    Some(x)
}

/// Assembles a CFL-safe [`KernelProgram`] from `base_fixed` and fitted dictionary weights `w`.
fn assemble_program(
    base_fixed: &KernelProgram,
    rxn_template: &[StoichReaction; MAX_REACTIONS],
    rxn_base_total: f64,
    w: &[f64; BASIS_COLS],
    fine: &KernelProgram,
    q_bar: f64,
    v_bar: f64,
) -> KernelProgram {
    let mut prog = *base_fixed;

    prog.poly_tot[0] = w[0].clamp(-2.0, 3.0);
    prog.poly_tot[2] = w[1].clamp(-5.0, 5.0);
    prog.poly_tot[3] = w[2].clamp(0.0, 12.0);
    prog.stiff_tot = if w[3].abs() > 1e-6 || fine.stiff_tot > 0.0 {
        w[3].clamp(0.005, 0.06)
    } else {
        0.0
    };
    prog.shell_outer_ring = w[4].clamp(-1.0, 1.0);

    // Preserve relative per-channel cubic polarization ratios while adopting fitted mean weight `w[5]`.
    let fine_dev_mean = fine.poly_dev_cub.iter().sum::<f64>() / N_CHANNELS as f64;
    let w_dev = w[5].clamp(0.0, 18.0);
    for c in 0..N_CHANNELS {
        let ratio = if fine_dev_mean > 1e-6 {
            (fine.poly_dev_cub[c] / fine_dev_mean).clamp(0.0, 2.0)
        } else {
            1.0
        };
        prog.poly_dev_cub[c] = (w_dev * ratio).clamp(0.0, 20.0);
    }

    // Re-apply fitted antisymmetric cross-potential skew (`w[6]`) and Shell 1 chiral skew (`w[8]`).
    let w_cp = w[6].clamp(-1.0, 1.0);
    prog.cross_potential[0][1] -= w_cp;
    prog.cross_potential[1][0] += w_cp;
    prog.cross_potential[2][3] -= w_cp;
    prog.cross_potential[3][2] += w_cp;

    prog.advection_coupling = w[7].clamp(-0.8, 0.9);

    let w_sm = w[8].clamp(-0.9, 0.9);
    prog.shell_mid_matrix[0][1] -= w_sm;
    prog.shell_mid_matrix[1][0] += w_sm;
    prog.shell_mid_matrix[2][3] -= w_sm;
    prog.shell_mid_matrix[3][2] += w_sm;

    // Re-apply fitted reaction rate (`w[9] >= 0.0`).
    let rxn_total_fit = w[9].clamp(0.0, 1.2);
    if rxn_total_fit > 1e-4 && rxn_base_total > 1e-8 {
        let scale = rxn_total_fit / rxn_base_total;
        for (slot, tmpl) in rxn_template.iter().enumerate() {
            if tmpl.is_active() {
                let mut r = *tmpl;
                r.rate = (r.rate * scale).clamp(0.0, 0.9);
                prog.reactions[slot] = r;
            }
        }
    }

    // Supplement rheology from measured quadrupole anisotropy `q_bar` & motility `v_bar`.
    prog.yield_stress_coeff = (fine.yield_stress_coeff + 0.16 * q_bar * (1.0 - v_bar)).clamp(0.0, 0.45);
    prog.anisotropy_coeff = (fine.anisotropy_coeff * 0.7 + 0.45 * q_bar).clamp(-0.9, 0.9);

    prog.sanitize_cfl();
    prog
}
