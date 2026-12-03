//! Verification suite: dynamic-equilibrium tail-window gating, purely empirical
//! `ConfigTracker` cycles, multi-channel salience segmentation, motion-compensated tracking,
//! zero-sum attractor perturbation-recovery, and dynamic-equilibrium MAP-Elites scoring.

use phasis::{
    evaluate_program_with_descriptors, evaluate_ruleset, run_map_elites,
    verify_attractor_stability, BehaviorDescriptors, BrickKey, BrickPyramid, CartridgeRegime,
    CellQuanta, ConfigTracker, DetectionParams, KernelProgram, LayerIndex, LocalKernel,
    MapElitesArchive, RulesetCartridge, RulesetConstraint, MIN_ATTRACTOR_RECOVERY,
};

/// Proves the tail-window conserved flux gate rejects warmup-slump Bingham-quenched lumps and
/// phase-only frozen clocks as `StaticFreeze`, while preserving `coherent_default()` on both
/// `[1, 1, 1]` and `[2, 2, 2]` probes.
#[test]
fn tail_window_gate_rejects_warmup_freeze_and_clock_only_blob() {
    // 1. Warmup-slump Bingham-quenched lump: high gradients slump during warmup (`peak_activity > 0`),
    // then every face locks below yield threshold `tau_y` during observation (`tail_activity == 0`).
    let mut bingham_freeze = LocalKernel::coherent_default();
    bingham_freeze.cohesion = 0.0;
    bingham_freeze.interface_stiffness = 0.0;
    bingham_freeze.cross_potential = [[0.0; 4]; 4];
    bingham_freeze.channel_cohesion = [0.0; 4];
    bingham_freeze.yield_stress_coeff = 4.0;
    bingham_freeze.viscosity_coeff = 0.50;
    bingham_freeze.transport_rate = 0.0;
    bingham_freeze.phase_coupling = 2.0;

    let constraint = RulesetConstraint {
        warmup_steps: 45,
        observe_steps: 100,
        verify_steps: 4,
        ..RulesetConstraint::default()
    };
    let (eval_b, cart_b) = evaluate_ruleset(
        42,
        bingham_freeze,
        constraint,
        DetectionParams::default(),
    );
    assert_eq!(
        eval_b.regime,
        CartridgeRegime::StaticFreeze,
        "Bingham-quenched lump must be rejected as StaticFreeze (peak={:.3e})",
        eval_b.peak_activity
    );
    assert!(cart_b.is_none());

    // 2. Clock-only frozen blob: mobility = 0, phase_coupling = 2.2 (phase spins in place, F_cons == 0).
    let mut clock_only = LocalKernel::frozen_default();
    clock_only.propagation_speed = 0.5;
    clock_only.phase_coupling = 2.2;

    let mut clock_pyr = BrickPyramid::with_auto_frontier(7, clock_only, false);
    let _ = clock_pyr.ensure_brick(BrickKey::new(0, [0, 0, 0]));
    for z in 2..6_i64 {
        for y in 2..6_i64 {
            for x in 2..6_i64 {
                clock_pyr.set_cell(
                    0,
                    [x, y, z],
                    CellQuanta::from_intensive([0.22; 4], 0.65, 0.0, [0.0; 3], 0.5, 0),
                );
            }
        }
    }
    let mut tracker = ConfigTracker::new(DetectionParams::default());
    for _ in 0..40 {
        let prev = clock_pyr.clone();
        clock_pyr.step_layer_isolated(0, 1.0);
        let flux = BrickPyramid::layer_conserved_flux_l1(&prev, &clock_pyr, 0, 1);
        assert_eq!(flux, 0.0, "clock-only blob must have 0 conserved flux");
        tracker.observe(&clock_pyr, LayerIndex(0));
    }
    assert!(!tracker.configs().is_empty());
    for cfg in tracker.configs() {
        assert!(
            cfg.internal_cycle_ticks >= 1.0e8,
            "frozen clock blob must get anti-freeze cycle period 1e9, got {}",
            cfg.internal_cycle_ticks
        );
        assert!(
            cfg.persistence_ratio() < 1e-4,
            "frozen clock blob must never reach persistence_ratio >= 10, got {}",
            cfg.persistence_ratio()
        );
    }

    let (eval_c, cart_c) = evaluate_ruleset(42, clock_only, constraint, DetectionParams::default());
    assert_eq!(eval_c.regime, CartridgeRegime::StaticFreeze);
    assert!(cart_c.is_none());

    // 3. coherent_default() at seed=42 remains Graduable on both [1,1,1] and [2,2,2] probes.
    for extent in [[1, 1, 1], [2, 2, 2]] {
        let c_ext = RulesetConstraint {
            probe_brick_extent: extent,
            ..RulesetConstraint::default()
        };
        let (ev, cart) = evaluate_ruleset(
            42,
            LocalKernel::coherent_default(),
            c_ext,
            DetectionParams::default(),
        );
        assert_eq!(
            ev.regime,
            CartridgeRegime::Graduable,
            "coherent_default must remain Graduable on extent {extent:?}: {ev:?}"
        );
        assert!(cart.is_some());
    }
}

/// Proves multi-channel salience segmentation detects constant-mass channel-ratio structures
/// (`layer_density_variance == 0`) while returning zero false positives on uniform soup.
#[test]
fn multichannel_salience_detects_constant_mass_polarization_wave() {
    // Flat unpolarized soup yields 0 configs.
    let mut soup = BrickPyramid::with_auto_frontier(11, LocalKernel::coherent_default(), false);
    let _ = soup.ensure_brick(BrickKey::new(0, [0, 0, 0]));
    let mut soup_tracker = ConfigTracker::new(DetectionParams::default());
    soup_tracker.observe(&soup, LayerIndex(0));
    assert!(soup_tracker.configs().is_empty());

    // Constant-mass polarization core: rho == 0.50 everywhere (variance == 0.0), polarized inside core.
    let mut wave = BrickPyramid::with_auto_frontier(12, LocalKernel::oscillating_default(), false);
    for bz in 0..=1_i64 {
        for by in 0..=1_i64 {
            for bx in 0..=1_i64 {
                let _ = wave.ensure_brick(BrickKey::new(0, [bx, by, bz]));
            }
        }
    }
    for z in 0..16_i64 {
        for y in 0..16_i64 {
            for x in 0..16_i64 {
                let d2 = (x - 8).pow(2) + (y - 8).pow(2) + (z - 8).pow(2);
                let channels = if d2 <= 9 {
                    [0.40, 0.04, 0.03, 0.03]
                } else {
                    [0.125, 0.125, 0.125, 0.125]
                };
                wave.set_cell(
                    0,
                    [x, y, z],
                    CellQuanta::from_intensive(channels, 0.45, 0.0, [0.0; 3], 0.0, 0),
                );
            }
        }
    }
    assert!(
        wave.layer_density_variance(0) < 1e-12,
        "constant-mass wave must have zero total-density variance"
    );

    let mut tracker = ConfigTracker::new(DetectionParams::default());
    tracker.observe(&wave, LayerIndex(0));
    assert_eq!(
        tracker.configs().len(),
        1,
        "multi-channel salience must detect constant-mass polarization structure"
    );
    assert!(tracker.configs()[0].boundary_contrast >= 0.12);
}

/// Proves motion-compensated `ConfigTracker::observe_strided` preserves `StableConfigId` across
/// rapid translation (where raw overlap == 0.0) and brief 2-tick breathing dropouts.
#[test]
fn motion_compensated_tracker_preserves_id_on_fast_glider_and_breathing() {
    let build_soliton = |cx: i64, present: bool| -> BrickPyramid {
        let mut pyr = BrickPyramid::with_auto_frontier(5, LocalKernel::glider_shell_default(), false);
        for bx in 0..=2_i64 {
            let _ = pyr.ensure_brick(BrickKey::new(0, [bx, 0, 0]));
        }
        if present {
            for z in 3..=5_i64 {
                for y in 3..=5_i64 {
                    for x in (cx - 1)..=(cx + 1) {
                        pyr.set_cell(
                            0,
                            [x, y, z],
                            CellQuanta::from_intensive(
                                [0.45, 0.15, 0.15, 0.15],
                                0.65,
                                0.0,
                                [0.3, 0.0, 0.0],
                                0.2,
                                0,
                            ),
                        );
                    }
                }
            }
        }
        pyr
    };

    let mut tracker = ConfigTracker::new(DetectionParams::default());
    let mut first_id = None;

    // 8 strided ticks moving +1/tick (+2 per 2-tick step), then +3 jump (raw Jaccard == 0.0!).
    let mut x = 3_i64;
    for step in 0..6 {
        let pyr = build_soliton(x, true);
        let dt = if step == 0 { 1 } else { 2 };
        let cfgs = tracker.observe_strided(&pyr, LayerIndex(0), dt);
        assert_eq!(cfgs.len(), 1);
        match first_id {
            None => first_id = Some(cfgs[0].id),
            Some(id) => assert_eq!(
                cfgs[0].id, id,
                "motion-compensated tracker must preserve ID across fast translation at step {step}"
            ),
        }
        x += 2;
    }

    // Fast jump of +3 cells over 3 ticks (zero raw overlap with 3x3x3 box!).
    x += 1; // total +3 from previous
    let pyr_jump = build_soliton(x, true);
    let cfgs_jump = tracker.observe_strided(&pyr_jump, LayerIndex(0), 3);
    assert_eq!(cfgs_jump.len(), 1);
    assert_eq!(
        cfgs_jump[0].id,
        first_id.unwrap(),
        "motion-compensated tracker must preserve ID even when raw Jaccard == 0"
    );
    assert!(cfgs_jump[0].centroid_velocity[0] > 0.7);

    // Brief 2-tick breathing dropout followed by recovery keeps the same StableConfigId.
    let empty_pyr = build_soliton(x, false);
    tracker.observe_strided(&empty_pyr, LayerIndex(0), 2);
    x += 2;
    let pyr_return = build_soliton(x, true);
    let cfgs_ret = tracker.observe_strided(&pyr_return, LayerIndex(0), 1);
    assert_eq!(cfgs_ret.len(), 1);
    assert_eq!(
        cfgs_ret[0].id,
        first_id.unwrap(),
        "brief 2-tick dropout must recover established StableConfigId via hysteresis"
    );
}

/// Proves `verify_attractor_stability` rewards dynamic attractors while scoring frozen lumps and
/// diffusive soup near zero.
#[test]
fn attractor_perturbation_recovery_distinguishes_attractor_from_frozen_and_soup() {
    let presets = [
        ("coherent", LocalKernel::coherent_default()),
        ("oscillating", LocalKernel::oscillating_default()),
        ("motile", LocalKernel::motile_default()),
        ("dividing", LocalKernel::dividing_default()),
        ("activator_inhibitor", LocalKernel::activator_inhibitor_default()),
        ("excitable_wave", LocalKernel::excitable_wave_default()),
        ("glider_shell", LocalKernel::glider_shell_default()),
    ];

    let mut passing_attractors = 0usize;
    for (name, kernel) in presets {
        let mut pyr = BrickPyramid::with_auto_frontier(42, kernel, false);
        pyr.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 42, 0.50, 0.16);
        for _ in 0..120 {
            pyr.step_layer_isolated(0, 1.0);
        }
        let rep = verify_attractor_stability(&pyr, 0, 16, 1.0);
        println!(
            "attractor[{name}]: d0={:.5} d_res={:.5} flux={:.3e} score={:.4}",
            rep.initial_displacement, rep.residual_displacement, rep.post_relax_flux, rep.recovery_score
        );
        if rep.recovery_score >= MIN_ATTRACTOR_RECOVERY {
            passing_attractors += 1;
        }
    }
    assert!(
        passing_attractors >= 4,
        "expected >= 4 default dynamic presets to pass MIN_ATTRACTOR_RECOVERY, got {passing_attractors}"
    );

    // Frozen lump must score 0.0.
    let mut frozen = BrickPyramid::with_auto_frontier(42, LocalKernel::frozen_default(), false);
    frozen.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 42, 0.50, 0.16);
    let rep_frozen = verify_attractor_stability(&frozen, 0, 16, 1.0);
    assert_eq!(rep_frozen.post_relax_flux, 0.0);
    assert_eq!(rep_frozen.recovery_score, 0.0);

    // Diffusive soup has orders-of-magnitude lower post-relax flux than dynamic attractors
    // and is rejected cleanly as UniformSoup by `evaluate_program_with_descriptors`.
    let mut soup = BrickPyramid::with_auto_frontier(42, LocalKernel::diffusive_default(), false);
    soup.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 42, 0.50, 0.16);
    for _ in 0..140 {
        soup.step_layer_isolated(0, 1.0);
    }
    let rep_soup = verify_attractor_stability(&soup, 0, 16, 1.0);
    assert!(
        rep_soup.post_relax_flux < 5e-3,
        "diffusive soup post-relax flux must stay low, got {:.3e}",
        rep_soup.post_relax_flux
    );
    let (ev_soup, _, cart_soup) = evaluate_program_with_descriptors(
        42,
        KernelProgram::from_kernel(&LocalKernel::diffusive_default()),
        RulesetConstraint {
            warmup_steps: 25,
            observe_steps: 90,
            verify_steps: 4,
            ..RulesetConstraint::default()
        },
        DetectionParams::default(),
    );
    assert_eq!(ev_soup.regime, CartridgeRegime::UniformSoup);
    assert!(cart_soup.is_none());
}

/// Proves `MapElitesArchive::quality_score` assigns strictly `0.0` to frozen lumps (`tail_activity < 5e-6`),
/// rewards dynamic vitality & recovery, and `run_map_elites` populates dynamic verified `V3` elites.
#[test]
fn dynamic_map_elites_quality_score_zeroes_freezes_and_rewards_vitality() {
    let base = LocalKernel::oscillating_default();
    let prog = KernelProgram::from_kernel(&base);
    let cart = RulesetCartridge {
        seed: 1,
        base_kernel: base,
        layer_kernels: vec![base, base],
        layer_programs: vec![prog, prog],
        coarse_factor: 2,
        verified_persistence_ratio: 100.0,
        verified_coarse_error: 0.0,
        operator_divergence: 0.25,
        active_term_count: prog.active_term_count(),
    };

    let frozen_desc = BehaviorDescriptors {
        activity: 0.15,
        tail_activity: 1.0e-7,
        persistence_ratio: 100.0,
        motility: 0.0,
        structural_complexity: 0.4,
        event_rate: 0.0,
        starvation_drop: 0.0,
        recovery_score: 0.0,
    };
    assert_eq!(MapElitesArchive::quality_score(&cart, &frozen_desc), 0.0);

    let weak_dyn = BehaviorDescriptors {
        activity: 0.10,
        tail_activity: 2.0e-5,
        persistence_ratio: 30.0,
        motility: 0.05,
        structural_complexity: 0.4,
        event_rate: 0.005,
        starvation_drop: 0.0,
        recovery_score: 0.15,
    };
    let strong_dyn = BehaviorDescriptors {
        activity: 0.15,
        tail_activity: 1.5e-3,
        persistence_ratio: 30.0,
        motility: 0.12,
        structural_complexity: 0.5,
        event_rate: 0.06,
        starvation_drop: 0.45,
        recovery_score: 0.75,
    };
    let q_weak = MapElitesArchive::quality_score(&cart, &weak_dyn);
    let q_strong = MapElitesArchive::quality_score(&cart, &strong_dyn);
    assert!(q_weak > 0.0);
    assert!(
        q_strong > q_weak * 2.0,
        "active recovering dissipative attractor ({q_strong:.2}) must heavily outscore sluggish state ({q_weak:.2})"
    );

    // End-to-end dynamic search certifies only non-frozen recovering attractors.
    let constraint = RulesetConstraint {
        warmup_steps: 25,
        observe_steps: 90,
        verify_steps: 4,
        ..RulesetConstraint::default()
    };
    let (ev_osc, desc_osc, cart_osc) = evaluate_program_with_descriptors(
        42,
        KernelProgram::from_kernel(&LocalKernel::oscillating_default()),
        constraint,
        DetectionParams::default(),
    );
    assert_eq!(ev_osc.regime, CartridgeRegime::Graduable);
    assert!(desc_osc.tail_activity >= 5.0e-6);
    assert!(desc_osc.recovery_score >= MIN_ATTRACTOR_RECOVERY);
    assert!(cart_osc.is_some());

    let archive = run_map_elites(2026, 8, 4, constraint, DetectionParams::default());
    assert!(archive.occupied_count() >= 2);
    for e in archive.entries_sorted_by_quality() {
        assert!(e.descriptors.tail_activity >= 5.0e-6);
        assert!(e.descriptors.recovery_score >= MIN_ATTRACTOR_RECOVERY);
        assert!(e.quality > 0.0);
    }
}
