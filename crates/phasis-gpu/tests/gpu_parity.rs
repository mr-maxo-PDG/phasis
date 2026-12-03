//! Automated GPU sparse `8^3` brick-pyramid conservation, CPU-vs-GPU numerical parity,
//! pan + graduate/reify `0_i128` conservation, C2 tricubic render verification, and
//! anti-torus tests.

use std::f64::consts::{PI, TAU};

use phasis::{
    graduate_octant, Brick, BrickKey, BrickPyramid, CellQuanta, ImpulsePhaseSpec, KernelProgram,
    LayerIndex, LocalKernel, MapElitesArchive, ObserverWindow, RulesetConstraint, StoichReaction,
    BRICK_CELLS, MIN_ATTRACTOR_RECOVERY, N_CHANNELS, NO_CHANNEL, QUANTA_SCALE,
};
use phasis_gpu::{
    init_headless, GpuBatchProbe, GpuBrickAtlas, GpuBrickPyramid, GpuProbeRunner, OrbitCamera,
    PyramidRenderSettings, PyramidRenderer,
};

fn circular_angle_diff(a: f64, b: f64) -> f64 {
    ((a - b + PI).rem_euclid(TAU) - PI).abs()
}

fn max_brick_cell_error(cpu: &BrickPyramid, gpu: &BrickPyramid, keys: &[BrickKey]) -> f64 {
    let inv = 1.0 / QUANTA_SCALE as f64;
    let phase_scale = TAU / (u32::MAX as f64 + 1.0);
    let mut max_err = 0.0_f64;

    for &key in keys {
        let cb = &cpu.bricks[&key];
        let gb = &gpu.bricks[&key];
        for i in 0..BRICK_CELLS {
            let c = cb.cells[i];
            let g = gb.cells[i];
            for ch in 0..N_CHANNELS {
                max_err = max_err.max(((c.channels[ch] - g.channels[ch]) as f64 * inv).abs());
            }
            max_err = max_err.max(((c.mass() - g.mass()) as f64 * inv).abs());
            max_err = max_err.max(((c.energy - g.energy) as f64 * inv).abs());
            max_err = max_err.max(((c.charge - g.charge) as f64 * inv).abs());
            for a in 0..3 {
                max_err = max_err.max(((c.momentum[a] - g.momentum[a]) as f64 * inv).abs());
            }
            let cp = c.phase_q as f64 * phase_scale;
            let gp = g.phase_q as f64 * phase_scale;
            max_err = max_err.max(circular_angle_diff(cp, gp));
        }
    }
    max_err
}

/// Builds a sparse `2x2x2` active brick core surrounded by a 1-brick calm frontier (`4x4x4` total)
/// so brick topology is fixed across both CPU `BrickPyramid` and GPU `GpuBrickPyramid`.
fn build_seeded_sparse_cluster(kernel: LocalKernel) -> (BrickPyramid, Vec<BrickKey>) {
    let mut pyr = BrickPyramid::new(101, kernel);
    let mut core_keys = Vec::new();
    let vac = CellQuanta {
        channels: [25_000; N_CHANNELS],
        momentum: [0; 3],
        energy: 120_000,
        charge: 0,
        phase_q: 0,
        flags: 0,
    };
    for bz in -1_i64..=2 {
        for by in -1_i64..=2 {
            for bx in -1_i64..=2 {
                let key = BrickKey::new(0, [bx, by, bz]);
                let brick = pyr.ensure_brick(key);
                for cell in brick.cells.iter_mut() {
                    *cell = vac;
                }
                if (0..=1).contains(&bx) && (0..=1).contains(&by) && (0..=1).contains(&bz) {
                    core_keys.push(key);
                }
            }
        }
    }

    let scale = QUANTA_SCALE as f64;
    let phase_mul = (u32::MAX as f64 + 1.0) / TAU;
    for z in 3_i64..13 {
        for y in 3_i64..13 {
            for x in 3_i64..13 {
                let dx = x as f64 - 7.5;
                let dy = y as f64 - 7.5;
                let dz = z as f64 - 7.5;
                let r2 = dx * dx + dy * dy + dz * dz;
                let rho = if r2 <= 14.0 { 0.84 } else { 0.14 };
                let sx = (dx * 0.45).sin();
                let cy = (dy * 0.45).cos();
                let u0 = (0.25 * rho * (1.0 + 0.35 * sx) * scale).round() as i64;
                let u1 = (0.25 * rho * (1.0 - 0.35 * sx) * scale).round() as i64;
                let u2 = (0.25 * rho * (1.0 + 0.28 * cy) * scale).round() as i64;
                let u3 = ((rho * scale).round() as i64 - u0 - u1 - u2).max(1_000);
                pyr.set_cell(
                    0,
                    [x, y, z],
                    CellQuanta {
                        channels: [u0, u1, u2, u3],
                        momentum: [
                            (0.06 * cy * scale).round() as i64,
                            (-0.04 * sx * scale).round() as i64,
                            (0.03 * (dx - dy).sin() * scale).round() as i64,
                        ],
                        energy: ((0.18 + 0.42 * rho) * scale).round() as i64,
                        charge: (0.25 * sx * cy * scale).round() as i64,
                        phase_q: (((0.35 * dx + 0.55 * dy + 0.25 * dz).rem_euclid(TAU)) * phase_mul)
                            .floor() as u32,
                        flags: 0,
                    },
                );
            }
        }
    }
    (pyr, core_keys)
}

#[test]
fn gpu_sparse_brick_conservation_all_presets() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");
    let presets = [
        ("coherent", LocalKernel::coherent_default()),
        ("oscillating", LocalKernel::oscillating_default()),
        ("motile", LocalKernel::motile_default()),
        ("dividing", LocalKernel::dividing_default()),
        ("activator_inhibitor", LocalKernel::activator_inhibitor_default()),
        (
            "anisotropic_viscoplastic",
            LocalKernel::anisotropic_viscoplastic_default(),
        ),
        ("excitable_wave", LocalKernel::excitable_wave_default()),
        ("glider_shell", LocalKernel::glider_shell_default()),
    ];

    for (name, kernel) in presets {
        let (pyr, core_keys) = build_seeded_sparse_cluster(kernel);
        assert!(core_keys.len() >= 8);

        let mut gpu_pyr = GpuBrickPyramid::from_pyramid(&gpu, &pyr);
        let before = gpu_pyr.layer_totals(&gpu, 0);
        gpu_pyr.step_layer_n(&gpu, 0, 50, 0.5);
        let after = gpu_pyr.layer_totals(&gpu, 0);

        let include_channels = kernel.refractory_rate == 0.0 && kernel.stoichiometry_rate == 0.0;
        let abs_drift = before.max_abs_diff(&after, include_channels);
        let rel_drift = abs_drift / before.mass.max(1.0);
        assert!(
            rel_drift < 1e-4,
            "sparse GPU brick conservation drift exceeded 1e-4 on `{name}`: rel={rel_drift:e} abs={abs_drift:e} (before={before:?}, after={after:?})"
        );
    }
}

#[test]
fn cpu_vs_gpu_sparse_brick_parity_all_regimes() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");
    let regimes = [
        ("activator_inhibitor", LocalKernel::activator_inhibitor_default()),
        (
            "anisotropic_viscoplastic",
            LocalKernel::anisotropic_viscoplastic_default(),
        ),
        ("excitable_wave", LocalKernel::excitable_wave_default()),
        ("glider_shell", LocalKernel::glider_shell_default()),
    ];

    for (name, kernel) in regimes {
        let (mut cpu_pyr, core_keys) = build_seeded_sparse_cluster(kernel);
        let mut gpu_pyr = GpuBrickPyramid::from_pyramid(&gpu, &cpu_pyr);
        let mut gpu_snap = cpu_pyr.clone();

        let dt = 0.25;
        cpu_pyr.step_hierarchy(dt);
        gpu_pyr.step_layer_n(&gpu, 0, 1, dt as f32);
        gpu_pyr.download_to_pyramid(&gpu, &mut gpu_snap);
        let err_1 = max_brick_cell_error(&cpu_pyr, &gpu_snap, &core_keys);
        assert!(
            err_1 < 1.5e-4,
            "1-step sparse brick CPU-vs-GPU parity exceeded 1.5e-4 on `{name}`: err={err_1:e}"
        );

        for _ in 0..19 {
            cpu_pyr.step_hierarchy(dt);
        }
        gpu_pyr.step_layer_n(&gpu, 0, 19, dt as f32);
        gpu_pyr.download_to_pyramid(&gpu, &mut gpu_snap);
        let err_20 = max_brick_cell_error(&cpu_pyr, &gpu_snap, &core_keys);
        assert!(
            err_20 < 3.5e-3,
            "20-step sparse brick CPU-vs-GPU parity exceeded 3.5e-3 on `{name}`: err={err_20:e}"
        );
    }
}

#[test]
fn gpu_kernel_program_conservation_and_parity_custom_mutated() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");

    let mut custom_poly_rxn = KernelProgram::from_kernel(&LocalKernel::activator_inhibitor_default());
    custom_poly_rxn.poly_tot = [0.45, -0.30, 0.85, 4.2];
    custom_poly_rxn.poly_dev_lin = [0.18, 0.22, 0.12, 0.30];
    custom_poly_rxn.poly_dev_cub = [5.5, 4.0, 6.0, 3.5];
    custom_poly_rxn.shell_outer_diag = [-0.25, 0.18, -0.15, 0.22];
    custom_poly_rxn.osmotic_threshold = 0.06;
    custom_poly_rxn.active_stress = 0.14;
    custom_poly_rxn.phi_in_rate = 0.05;
    custom_poly_rxn.dissipation_rate = 0.025;
    // Multi-slot reactions including two concurrent drains from channel 0 to verify synchronous scaling cap.
    custom_poly_rxn.reactions[0] = StoichReaction {
        src_ch: 0,
        dst_ch: 1,
        catalyst_ch: NO_CHANNEL,
        inhibitor_ch: 3,
        gate_mode: 1,
        rate: 0.40,
        cat_threshold: 0.0,
        inh_threshold: 0.40,
    };
    custom_poly_rxn.reactions[1] = StoichReaction {
        src_ch: 0,
        dst_ch: 2,
        catalyst_ch: 1,
        inhibitor_ch: NO_CHANNEL,
        gate_mode: 2,
        rate: 0.35,
        cat_threshold: 0.15,
        inh_threshold: 1.0,
    };
    custom_poly_rxn.reactions[2] = StoichReaction {
        src_ch: 1,
        dst_ch: 3,
        catalyst_ch: NO_CHANNEL,
        inhibitor_ch: NO_CHANNEL,
        gate_mode: 0,
        rate: 0.18,
        cat_threshold: 0.0,
        inh_threshold: 1.0,
    };
    custom_poly_rxn.reactions[3] = StoichReaction {
        src_ch: 2,
        dst_ch: 0,
        catalyst_ch: NO_CHANNEL,
        inhibitor_ch: NO_CHANNEL,
        gate_mode: 0,
        rate: 0.22,
        cat_threshold: 0.0,
        inh_threshold: 1.0,
    };

    let mutated_a = KernelProgram::from_kernel(&LocalKernel::glider_shell_default()).mutate(1337, 0.35);
    let mutated_b = custom_poly_rxn.crossover(&mutated_a, 777).mutate(9001, 0.25);

    let programs = [
        ("custom_poly_rxn", custom_poly_rxn),
        ("mutated_glider", mutated_a),
        ("crossover_mutated", mutated_b),
    ];

    for (name, prog) in programs {
        let (mut cpu_pyr, core_keys) = build_seeded_sparse_cluster(prog.to_approx_kernel());
        cpu_pyr.set_layer_program(0, prog);

        // 50-step GPU conservation test (mass, 3D momentum, charge, closed EnergyLedger energy).
        let mut gpu_cons = GpuBrickPyramid::from_pyramid(&gpu, &cpu_pyr);
        let before = gpu_cons.layer_totals(&gpu, 0);
        gpu_cons.step_layer_n(&gpu, 0, 50, 0.4);
        let after = gpu_cons.layer_totals(&gpu, 0);
        let has_rxn = prog.reactions.iter().any(|r| r.is_active());
        let rel_drift = before.max_abs_diff(&after, !has_rxn) / before.mass.max(1.0);
        assert!(
            rel_drift < 1e-4,
            "GPU KernelProgram conservation drift exceeded 1e-4 on `{name}`: rel={rel_drift:e}"
        );

        // 1-step (< 2e-4) and 20-step (< 4e-3) CPU-vs-GPU parity.
        let mut gpu_pyr = GpuBrickPyramid::from_pyramid(&gpu, &cpu_pyr);
        let mut gpu_snap = cpu_pyr.clone();
        let dt = 0.25;
        cpu_pyr.step_hierarchy(dt);
        gpu_pyr.step_layer_n(&gpu, 0, 1, dt as f32);
        gpu_pyr.download_to_pyramid(&gpu, &mut gpu_snap);
        let err_1 = max_brick_cell_error(&cpu_pyr, &gpu_snap, &core_keys);
        assert!(
            err_1 < 2.0e-4,
            "1-step KernelProgram CPU-vs-GPU parity exceeded 2e-4 on `{name}`: err={err_1:e}"
        );

        for _ in 0..19 {
            cpu_pyr.step_hierarchy(dt);
        }
        gpu_pyr.step_layer_n(&gpu, 0, 19, dt as f32);
        gpu_pyr.download_to_pyramid(&gpu, &mut gpu_snap);
        let err_20 = max_brick_cell_error(&cpu_pyr, &gpu_snap, &core_keys);
        assert!(
            err_20 < 4.0e-3,
            "20-step KernelProgram CPU-vs-GPU parity exceeded 4e-3 on `{name}`: err={err_20:e}"
        );
    }
}

#[test]
fn gpu_probe_runner_reusable_evaluation() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");
    let mut runner = GpuProbeRunner::new(&gpu);

    let p0 = KernelProgram::from_kernel(&LocalKernel::activator_inhibitor_default());
    let p1 = KernelProgram::from_kernel(&LocalKernel::excitable_wave_default()).mutate(4242, 0.30);
    let p2 = p0.crossover(&p1, 999);

    let out0 = runner.evaluate(&gpu, &p0, 11, 0.48, 0.18, 25, 0.5);
    let out1 = runner.evaluate(&gpu, &p1, 11, 0.48, 0.18, 25, 0.5);
    let out2 = runner.evaluate(&gpu, &p2, 11, 0.48, 0.18, 25, 0.5);

    assert_eq!(out0.bricks.len(), 8);
    assert_eq!(out1.bricks.len(), 8);
    assert_eq!(out2.bricks.len(), 8);

    // Same seed & initial mass -> all three evolved probes must preserve total mass closely.
    let mut init = BrickPyramid::with_program(11, p0, false);
    init.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 11, 0.48, 0.18);
    let init_mass = init.world_anomaly().mass as f64;

    for (label, out) in [("p0", &out0), ("p1", &out1), ("p2", &out2)] {
        let m = out.world_anomaly().mass as f64;
        let rel = (m - init_mass).abs() / init_mass.abs().max(1.0);
        assert!(
            rel < 1e-3,
            "GpuProbeRunner mass drift exceeded 1e-3 on `{label}`: rel={rel:e}"
        );
        assert!(
            out.layer_density_variance(0) > 1e-4,
            "GpuProbeRunner produced flat density on `{label}`"
        );
    }

    let k0 = BrickKey::new(0, [0, 0, 0]);
    assert_ne!(
        out0.bricks[&k0].cells[0].channels, out1.bricks[&k0].cells[0].channels,
        "distinct KernelPrograms should produce distinct GPU probe states"
    );
}

#[test]
fn gpu_restrict_matches_cpu_graduate_octant() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");
    let mut pyr = BrickPyramid::new(55, LocalKernel::activator_inhibitor_default());
    pyr.seed_multiscale([0, 0, 0], 55);

    let mut gpu_pyr = GpuBrickPyramid::from_pyramid(&gpu, &pyr);
    gpu_pyr.step_layer_n(&gpu, 0, 8, 0.5);
    gpu_pyr.restrict_all_to_parents(&gpu);

    // Download evolved layer 0 into CPU `pyr` and compute exact CPU `graduate_octant` into layer 1.
    let mut cpu_snap = pyr.clone();
    gpu_pyr.download_to_pyramid(&gpu, &mut cpu_snap);

    let l0_keys = gpu_pyr.layers.iter().find(|l| l.layer == 0).unwrap().keys.clone();
    let l1_keys = gpu_pyr.layers.iter().find(|l| l.layer == 1).unwrap().keys.clone();
    let l1_gpu_cells = gpu_pyr.download_layer_cells(&gpu, 1);

    let inv_unit_l1 = 1.0 / CellQuanta::quanta_unit_f64(1);
    let phase_scale = TAU / (u32::MAX as f64 + 1.0);
    let mut max_err = 0.0_f64;
    let mut checked = 0usize;

    for &ckey in &l0_keys {
        let pkey = ckey.parent();
        let Some(p_bi) = l1_keys.iter().position(|&k| k == pkey) else {
            continue;
        };
        let oct = ckey.child_octant_in_parent();
        let child_brick = &cpu_snap.bricks[&ckey];
        for pz_off in 0..4 {
            for py_off in 0..4 {
                for px_off in 0..4 {
                    let mut kids = [CellQuanta::default(); 8];
                    for m in 0..8 {
                        let lx = px_off * 2 + (m & 1);
                        let ly = py_off * 2 + ((m >> 1) & 1);
                        let lz = pz_off * 2 + ((m >> 2) & 1);
                        kids[m] = child_brick.cells[Brick::cell_index(lx, ly, lz)];
                    }
                    let (pcell, sigma) = graduate_octant(&kids);
                    let plx = oct[0] * 4 + px_off;
                    let ply = oct[1] * 4 + py_off;
                    let plz = oct[2] * 4 + pz_off;
                    let pidx = Brick::cell_index(plx, ply, plz);
                    let gc = l1_gpu_cells[p_bi * BRICK_CELLS + pidx];

                    for c in 0..N_CHANNELS {
                        let cpu_v = pcell.channels[c] as f64 * inv_unit_l1;
                        max_err = max_err.max((cpu_v - f64::from(gc.channels[c])).abs());
                    }
                    max_err = max_err
                        .max((pcell.energy as f64 * inv_unit_l1 - f64::from(gc.kinematics[0])).abs());
                    max_err = max_err
                        .max((pcell.charge as f64 * inv_unit_l1 - f64::from(gc.kinematics[1])).abs());
                    for a in 0..3 {
                        let cpu_m = pcell.momentum[a] as f64 * inv_unit_l1;
                        max_err = max_err.max((cpu_m - f64::from(gc.momentum_density[a])).abs());
                    }
                    let cpu_ph = pcell.phase_q as f64 * phase_scale;
                    max_err = max_err.max(circular_angle_diff(cpu_ph, f64::from(gc.kinematics[2])));
                    let cpu_sig = sigma.l1_norm as f64 * inv_unit_l1;
                    max_err = max_err.max((cpu_sig - f64::from(gc.kinematics[3])).abs());
                    checked += 1;
                }
            }
        }
    }
    assert!(checked >= 512, "expected to verify >= 512 restricted parent cells");
    assert!(
        max_err < 2.0e-5,
        "GPU restrict_child_to_parent diverged from CPU graduate_octant: max_err={max_err:e}"
    );

    // Also verify persistent zero-alloc `pack_into_atlas` reuse produces a valid render.
    let mut atlas = gpu_pyr.build_gpu_atlas(&gpu, [0.0; 3]);
    let prev_bricks = atlas.brick_count;
    gpu_pyr.step_all_layers(&gpu, 0.25);
    gpu_pyr.pack_into_atlas(&gpu, &mut atlas, [0.0; 3]);
    assert_eq!(atlas.brick_count, prev_bricks);
}

#[test]
fn gpu_impulse_phase_conservation_and_cpu_parity() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");
    let (mut cpu_pyr, core_keys) =
        build_seeded_sparse_cluster(LocalKernel::activator_inhibitor_default());
    let mut gpu_pyr = GpuBrickPyramid::from_pyramid(&gpu, &cpu_pyr);

    // Off-center spec straddling brick boundaries (x=8, y=8, z=8).
    let spec = ImpulsePhaseSpec {
        world_center: [7.8, 8.2, 7.6],
        radius: 6.5,
        momentum_impulse: [0.22, -0.14, 0.11],
        phase_target: 2.15,
        phase_strength: 0.65,
        charge_dipole: 0.18,
        energy_delta: 0.25,
    };

    let before = gpu_pyr.layer_totals(&gpu, 0);
    cpu_pyr.apply_impulse_phase(0, &spec);
    gpu_pyr.inject_impulse_phase(&gpu, 0, &spec);
    let after = gpu_pyr.layer_totals(&gpu, 0);

    let abs_drift = before.max_abs_diff(&after, true);
    let rel_drift = abs_drift / before.mass.max(1.0);
    assert!(
        rel_drift < 1e-4,
        "GPU inject_impulse_phase conservation drift exceeded 1e-4: rel={rel_drift:e} abs={abs_drift:e} (before={before:?}, after={after:?})"
    );
    assert!(
        after.energy > before.energy + 1.0,
        "expected positive injected energy delta"
    );

    let mut gpu_snap = cpu_pyr.clone();
    gpu_pyr.download_to_pyramid(&gpu, &mut gpu_snap);
    let err = max_brick_cell_error(&cpu_pyr, &gpu_snap, &core_keys);
    assert!(
        err < 2.0e-4,
        "GPU inject_impulse_phase diverged from CPU apply_impulse_phase: err={err:e}"
    );
}

#[test]
fn gpu_harmonic_stats_64b_matches_cpu() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");
    let mut pyr = BrickPyramid::new(88, LocalKernel::excitable_wave_default());
    pyr.seed_multiscale([0, 0, 0], 88);

    // Run 6 GPU steps + restrict, download to CPU, then re-upload so CPU & GPU have identical state.
    let mut gpu_pyr = GpuBrickPyramid::from_pyramid(&gpu, &pyr);
    gpu_pyr.step_layer_n(&gpu, 0, 6, 0.4);
    gpu_pyr.download_to_pyramid(&gpu, &mut pyr);
    let gpu_synced = GpuBrickPyramid::from_pyramid(&gpu, &pyr);

    for layer in [0u8, 1u8] {
        let cpu_s = pyr.harmonic_stats(layer);
        let gpu_s = gpu_synced.reduce_harmonic_stats(&gpu, layer);
        let c_vals = [
            cpu_s.total_mass,
            cpu_s.total_energy,
            cpu_s.mean_phase_cos,
            cpu_s.mean_phase_sin,
            cpu_s.phase_coherence,
            cpu_s.mean_sigma,
            cpu_s.activity_rms,
            cpu_s.max_density,
            cpu_s.channel_shares[0],
            cpu_s.channel_shares[1],
            cpu_s.channel_shares[2],
            cpu_s.channel_shares[3],
            cpu_s.harmonic_bands[0],
            cpu_s.harmonic_bands[1],
            cpu_s.harmonic_bands[2],
            cpu_s.harmonic_bands[3],
        ];
        let g_vals = [
            gpu_s.total_mass,
            gpu_s.total_energy,
            gpu_s.mean_phase_cos,
            gpu_s.mean_phase_sin,
            gpu_s.phase_coherence,
            gpu_s.mean_sigma,
            gpu_s.activity_rms,
            gpu_s.max_density,
            gpu_s.channel_shares[0],
            gpu_s.channel_shares[1],
            gpu_s.channel_shares[2],
            gpu_s.channel_shares[3],
            gpu_s.harmonic_bands[0],
            gpu_s.harmonic_bands[1],
            gpu_s.harmonic_bands[2],
            gpu_s.harmonic_bands[3],
        ];
        for (idx, (&cv, &gv)) in c_vals.iter().zip(g_vals.iter()).enumerate() {
            let denom = cv.abs().max(1.0);
            let rel_err = (cv - gv).abs() / denom;
            assert!(
                rel_err < 1e-3,
                "64B HarmonicStats mismatch on layer {layer} field {idx}: cpu={cv} gpu={gv} rel={rel_err:e}"
            );
        }
    }
}

#[test]
fn gpu_batch_probe_matches_single_probe_zero_bleed() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");
    let programs = [
        KernelProgram::from_kernel(&LocalKernel::frozen_default()),
        KernelProgram::from_kernel(&LocalKernel::diffusive_default()),
        KernelProgram::from_kernel(&LocalKernel::activator_inhibitor_default()),
        KernelProgram::from_kernel(&LocalKernel::anisotropic_viscoplastic_default()),
        KernelProgram::from_kernel(&LocalKernel::excitable_wave_default()),
        KernelProgram::from_kernel(&LocalKernel::glider_shell_default()),
        KernelProgram::from_kernel(&LocalKernel::coherent_default()).mutate(1234, 0.28),
        KernelProgram::from_kernel(&LocalKernel::motile_default()).mutate(5678, 0.25),
    ];
    let b = programs.len();
    let seeds: Vec<u64> = (0..b).map(|i| 300 + i as u64 * 17).collect();
    let dt = 0.25_f32;
    let steps = 20u32;

    let mut init_pyrs = Vec::with_capacity(b);
    for i in 0..b {
        let mut p = BrickPyramid::with_program(seeds[i], programs[i], false);
        p.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], seeds[i], 0.48, 0.18);
        init_pyrs.push(p);
    }

    // Run all 8 isolated candidates simultaneously in ONE batched GPU probe (1-step + 20-step).
    let mut batch = GpuBatchProbe::new(&gpu, b);
    let mut single = GpuProbeRunner::new(&gpu);
    let all_keys: Vec<BrickKey> = init_pyrs[0].bricks.keys().copied().collect();
    let slots: Vec<usize> = (0..b).collect();

    // 1-step check: <= 1 integer quantum (1e-6) across every slot vs independent GpuProbeRunner.
    batch.upload_batch(&gpu, &programs, &init_pyrs, dt);
    batch.step_n(&gpu, 1);
    let mut batch_1 = init_pyrs.clone();
    batch.download_slots(&gpu, &slots, &mut batch_1);
    for i in 0..b {
        let single_1 = single.evaluate_pyramid(&gpu, &init_pyrs[i], 1, dt);
        let diff_1 = max_brick_cell_error(&single_1, &batch_1[i], &all_keys);
        assert!(
            diff_1 <= 1.01e-6,
            "1-step GpuBatchProbe slot {i} differed from single GpuProbeRunner: diff={diff_1:e}"
        );
    }

    // 20-step check: < 1e-5 vs single GpuProbeRunner (zero bleed) and < 4e-3 vs CPU BrickPyramid.
    batch.step_n(&gpu, steps - 1);
    let summaries = batch.reduce_summaries(&gpu, b);
    let mut batch_out = init_pyrs.clone();
    batch.download_slots(&gpu, &slots, &mut batch_out);

    // Frozen slot 0 must have zero activity; active slot 2 must have non-zero variance.
    assert!(
        summaries[0].activity < 1e-6,
        "frozen slot 0 should have ~0 activity, got {}",
        summaries[0].activity
    );
    assert!(
        summaries[2].density_variance > 1e-4,
        "active slot 2 should have non-zero density variance"
    );

    for i in 0..b {
        let single_out = single.evaluate_pyramid(&gpu, &init_pyrs[i], steps, dt);
        let gpu_diff = max_brick_cell_error(&single_out, &batch_out[i], &all_keys);
        assert!(
            gpu_diff < 1e-5,
            "20-step GpuBatchProbe slot {i} differed from single GpuProbeRunner (cross-candidate bleed?): diff={gpu_diff:e}"
        );

        let mut cpu_ref = init_pyrs[i].clone();
        for _ in 0..steps {
            cpu_ref.step_layer_isolated(0, f64::from(dt));
        }
        let cpu_err = max_brick_cell_error(&cpu_ref, &batch_out[i], &all_keys);
        assert!(
            cpu_err < 4e-3,
            "GpuBatchProbe slot {i} diverged from CPU BrickPyramid over 20 steps: cpu_err={cpu_err:e}"
        );
    }
}

#[test]
fn brick_pyramid_pan_conservation_and_tricubic_render() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");
    let mut pyramid = BrickPyramid::new(77, LocalKernel::anisotropic_viscoplastic_default());
    pyramid.seed_multiscale([0, 0, 0], 77);
    let mut window = ObserverWindow::new(LayerIndex(2), 3, [0, 0, 0], 12).expect("valid window");

    let before = pyramid.world_anomaly();
    pyramid.step_hierarchy(0.5);
    let after_step = pyramid.world_anomaly();
    assert_eq!(before.mass, after_step.mass, "mass anomaly drifted on step");
    assert_eq!(
        before.momentum, after_step.momentum,
        "momentum anomaly drifted on step"
    );
    assert_eq!(
        before.charge, after_step.charge,
        "charge anomaly drifted on step"
    );

    let renderer = PyramidRenderer::new(&gpu.device, wgpu::TextureFormat::Rgba8Unorm);
    let cam = OrbitCamera {
        yaw: 0.62,
        pitch: 0.42,
        distance: 46.0,
        fov_y_rad: 0.72,
    };
    let settings = PyramidRenderSettings::default();
    assert!(
        !settings.show_brick_bounds,
        "brick debug wireframes must be OFF by default"
    );

    let atlas_0 = GpuBrickAtlas::from_pyramid(&gpu, &pyramid, &window);
    assert!(atlas_0.brick_count > 0);
    let rgba_0 = renderer.render_atlas_rgba(&gpu, 160, 120, &cam, &settings, &atlas_0);

    let zoom_settings = PyramidRenderSettings {
        zoom: 0.35,
        ..settings
    };
    let zoom_cam = OrbitCamera {
        distance: 150.0,
        ..cam
    };
    let rgba_zoom = renderer.render_atlas_rgba(&gpu, 160, 120, &zoom_cam, &zoom_settings, &atlas_0);

    let mut pan_win = ObserverWindow::new(LayerIndex(0), 1, [0, 0, 0], 8).expect("pan window");
    pan_win.pan_by([12, 0, 0]);
    pyramid.pan_frustum(&pan_win);
    window.pan_by([12, 0, 0]);
    let after_pan = pyramid.world_anomaly();
    assert_eq!(before.mass, after_pan.mass, "mass anomaly drifted on pan");
    assert_eq!(
        before.momentum, after_pan.momentum,
        "momentum anomaly drifted on pan"
    );
    assert_eq!(
        before.charge, after_pan.charge,
        "charge anomaly drifted on pan"
    );
    assert!(
        pyramid.outer_wavelet_sigma(&pan_win) > 0.0,
        "expected non-zero WaveletSigma on coarsened bricks"
    );

    let atlas_1 = GpuBrickAtlas::from_pyramid(&gpu, &pyramid, &window);
    let rgba_1 = renderer.render_atlas_rgba(&gpu, 160, 120, &cam, &settings, &atlas_1);

    for (label, rgba) in [
        ("pre-pan", &rgba_0),
        ("post-pan", &rgba_1),
        ("multi-octave-zoom", &rgba_zoom),
    ] {
        let mut min_lum = 255u8;
        let mut max_lum = 0u8;
        for px in rgba.chunks_exact(4) {
            let lum = ((u16::from(px[0]) + u16::from(px[1]) + u16::from(px[2])) / 3) as u8;
            min_lum = min_lum.min(lum);
            max_lum = max_lum.max(lum);
        }
        assert!(
            max_lum.saturating_sub(min_lum) >= 35,
            "tricubic pyramid render `{label}` appears blank (min_lum={min_lum}, max_lum={max_lum})"
        );
    }
    assert_ne!(
        rgba_0, rgba_1,
        "panned frustum render should reflect shifted brick coordinates"
    );
    assert_ne!(
        rgba_0, rgba_zoom,
        "multi-octave zoomed render should differ from fine k=0 render"
    );
}

#[test]
fn gpu_batch_screen_rejects_warmup_freeze_and_matches_l1_tail_activity() {
    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");

    // Slot 0: Clock-only frozen blob (`phase_q` spins rapidly, conserved channels/mom/en locked).
    let mut clock_k = LocalKernel::frozen_default();
    clock_k.propagation_speed = 0.5;
    clock_k.phase_coupling = 2.2;
    let clock_only = KernelProgram::from_kernel(&clock_k);

    // Slot 1: Warmup-slump Bingham-quenched lump (slumps during warmup so peak > 0, then locks
    // completely below yield threshold `tau_y` in the tail window).
    let mut bingham_k = LocalKernel::coherent_default();
    bingham_k.cohesion = 0.0;
    bingham_k.interface_stiffness = 0.0;
    bingham_k.cross_potential = [[0.0; 4]; 4];
    bingham_k.channel_cohesion = [0.0; 4];
    bingham_k.yield_stress_coeff = 4.0;
    bingham_k.viscosity_coeff = 0.50;
    bingham_k.transport_rate = 0.0;
    bingham_k.phase_coupling = 2.0;
    let bingham_quenched = KernelProgram::from_kernel(&bingham_k);

    // Slots 2 & 3: Active dynamic equilibria.
    let excitable = KernelProgram::from_kernel(&LocalKernel::excitable_wave_default());
    let activator = KernelProgram::from_kernel(&LocalKernel::activator_inhibitor_default());

    let progs = [clock_only, bingham_quenched, excitable, activator];
    let seeds = [41u64, 42, 43, 44];
    let dt = 0.5_f32;

    let mut init_pyrs = Vec::with_capacity(progs.len());
    for i in 0..progs.len() {
        let mut p = BrickPyramid::with_program(seeds[i], progs[i], false);
        p.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], seeds[i], 0.50, 0.16);
        init_pyrs.push(p);
    }

    // 1. Exact 1-step conserved L1 flux parity between GPU `reduce_batch_candidates` and CPU
    //    `BrickPyramid::layer_conserved_flux_l1`.
    let mut probe = GpuBatchProbe::new(&gpu, progs.len());
    probe.upload_batch(&gpu, &progs, &init_pyrs, dt);
    probe.step_n(&gpu, 1);
    let gpu_sums = probe.reduce_summaries(&gpu, progs.len());

    for i in 0..progs.len() {
        let mut cpu_curr = init_pyrs[i].clone();
        cpu_curr.step_layer_isolated(0, f64::from(dt));
        let cpu_l1 = BrickPyramid::layer_conserved_flux_l1(&init_pyrs[i], &cpu_curr, 0, 1);
        let gpu_l1 = f64::from(gpu_sums[i].activity);
        let err = (gpu_l1 - cpu_l1).abs();
        assert!(
            err < 1e-4,
            "slot {i} GPU conserved L1 flux diverged from CPU: gpu={gpu_l1:e} cpu={cpu_l1:e} err={err:e}"
        );
    }
    assert!(
        gpu_sums[0].activity < 1e-6,
        "clock-only spinning-phase frozen blob must have ~0 conserved L1 flux, got {:e}",
        gpu_sums[0].activity
    );
    assert!(
        gpu_sums[2].activity > 1e-3 && gpu_sums[3].activity > 1e-3,
        "active dynamic equilibria must report strong conserved L1 flux (slot2={:e}, slot3={:e})",
        gpu_sums[2].activity,
        gpu_sums[3].activity
    );

    // 2. GPU pre-screen must reject BOTH clock-only and warmup-slump Bingham-quenched lumps
    //    directly in Phase 1 (zero survivors, zero archive entries).
    let constraint = RulesetConstraint::default();
    let mut freeze_archive = MapElitesArchive::new();
    let (freeze_surv, freeze_ins) = probe.evaluate_batch_for_archive(
        &gpu,
        &mut freeze_archive,
        0,
        &[clock_only, bingham_quenched],
        &[41, 42],
        constraint,
    );
    assert_eq!(
        freeze_surv, 0,
        "GPU tail-window pre-screen should reject clock-only and warmup-freeze candidates, got {freeze_surv} survivors"
    );
    assert_eq!(freeze_ins, 0);
    assert_eq!(freeze_archive.occupied_count(), 0);

    // 3. Mixed batch rejects frozen slots on GPU while certifying genuinely dynamic equilibria.
    let mut mixed_archive = MapElitesArchive::new();
    let (mixed_surv, _mixed_ins) = probe.evaluate_batch_for_archive(
        &gpu,
        &mut mixed_archive,
        0,
        &progs,
        &seeds,
        constraint,
    );
    assert!(
        (1..=2).contains(&mixed_surv),
        "mixed batch should reject both frozen slots and keep dynamic slots, got {mixed_surv} survivors"
    );
    assert!(
        mixed_archive.occupied_count() >= 1,
        "mixed batch should certify at least one dynamic equilibrium into MapElitesArchive"
    );
    for entry in mixed_archive.entries_sorted_by_quality() {
        assert!(
            entry.descriptors.tail_activity >= 5e-6,
            "certified elite must have sustained tail_activity >= 5e-6, got {:e}",
            entry.descriptors.tail_activity
        );
        assert!(
            entry.descriptors.recovery_score >= MIN_ATTRACTOR_RECOVERY,
            "certified elite must satisfy recovery_score >= {MIN_ATTRACTOR_RECOVERY}, got {}",
            entry.descriptors.recovery_score
        );
    }
}
