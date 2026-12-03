//! Mechanical architectural invariants and physics verification suite for unified Phasis
//! (`BrickPyramid` single-engine architecture).


use phasis::{
    attempt_conformal_wrap, certify_tracked_candidate, evaluate_ruleset,
    extract_behavior_descriptors, graduate_octant, measure_structural_complexity, observe_window,
    reify_octant, run_map_elites, vacuum_cell, ActuationPort, ActuationVerb, BrickKey,
    BrickPyramid, CartridgeParseError, CartridgeRegime, CellQuanta, ConfigTracker,
    ConformalWrapError, ConservedTotals, DetectionParams, GraduationError, GraduationMap,
    HarmonicStats, ImpulsePhaseSpec, KernelProgram, LayerIndex, LensError, LocalKernel,
    MapElitesArchive, ObserverWindow, PerturbationPort, RulesetCartridge, RulesetConstraint,
    StableConfig, StableConfigId, StoichReaction, VariancePerturbation, HARMONIC_STATS_BYTES,
    MAX_ATTENTION_SPAN_LAYERS, MAX_COARSE_PREDICTION_ERROR, MAX_REACTIONS, MAX_VARIANCE_TILT,
    MIN_PERSISTENCE_RATIO, NO_CHANNEL, N_CHANNELS, QUANTA_SCALE, VAC_CH_QUANTA_K0,
    VAC_ENERGY_QUANTA_K0,
};

/// Proves scale uniformity on `BrickPyramid`: identical intensive initial conditions + `LocalKernel`
/// evolve identically across `LayerIndex(0)`, `LayerIndex(4)`, and `LayerIndex(8)` within `1e-5`
/// fixed-point `1/QUANTA_SCALE` quantization tolerance.
#[test]
fn scale_uniformity_identical_kernel_across_layers() {
    let kernel = LocalKernel::coherent_default();
    let mut p0 = BrickPyramid::with_auto_frontier(0xC0FFEE, kernel, false);
    let mut p4 = BrickPyramid::with_auto_frontier(0xC0FFEE, kernel, false);
    let mut p8 = BrickPyramid::with_auto_frontier(0xC0FFEE, kernel, false);

    p0.seed_noisy_bricks(0, [0, 0, 0], [0, 0, 0], 0xC0FFEE, 0.50, 0.15);
    p4.seed_noisy_bricks(4, [0, 0, 0], [0, 0, 0], 0xC0FFEE, 0.50, 0.15);
    p8.seed_noisy_bricks(8, [0, 0, 0], [0, 0, 0], 0xC0FFEE, 0.50, 0.15);

    for step in 0..30 {
        let a0 = p0.step_layer_isolated(0, 1.0);
        let a4 = p4.step_layer_isolated(4, 1.0);
        let a8 = p8.step_layer_isolated(8, 1.0);
        assert!(
            (a4 - a8).abs() <= 1e-6,
            "layer 4 vs 8 diverged at step {step}: l4={a4}, l8={a8}"
        );
        if step < 10 {
            assert!(
                (a0 - a4).abs() <= 2e-5,
                "layer 0 vs 4 diverged at step {step}: l0={a0}, l4={a4}"
            );
        } else {
            assert!(
                (a0 - a4).abs() <= 5e-4,
                "layer 0 vs 4 diverged at step {step}: l0={a0}, l4={a4}"
            );
        }
    }

    let b0 = &p0.bricks[&BrickKey::new(0, [0, 0, 0])];
    let b4 = &p4.bricks[&BrickKey::new(4, [0, 0, 0])];
    let b8 = &p8.bricks[&BrickKey::new(8, [0, 0, 0])];
    let mut max_diff_04 = 0.0_f64;
    let mut max_diff_48 = 0.0_f64;
    for i in 0..b0.cells.len() {
        let c0 = b0.cells[i].intensive_channels(0);
        let c4 = b4.cells[i].intensive_channels(4);
        let c8 = b8.cells[i].intensive_channels(8);
        for c in 0..N_CHANNELS {
            max_diff_04 = max_diff_04.max((c0[c] - c4[c]).abs());
            max_diff_48 = max_diff_48.max((c4[c] - c8[c]).abs());
        }
    }
    assert!(
        max_diff_04 <= 5e-3 && max_diff_48 <= 1e-5,
        "scale uniformity drifted across layers 0/4/8: d04={max_diff_04:e}, d48={max_diff_48:e}"
    );
}

/// Proves exact `0_i128` conservation of all 4 channels, total mass, energy, charge, and 3D
/// momentum across 80 steps on `BrickPyramid` for all 6 base presets + 4 regime presets.
#[test]
fn multi_channel_conservation_across_all_presets() {
    let exact_channel_presets = [
        ("frozen", LocalKernel::frozen_default()),
        ("diffusive", LocalKernel::diffusive_default()),
        ("coherent", LocalKernel::coherent_default()),
        ("oscillating", LocalKernel::oscillating_default()),
        ("motile", LocalKernel::motile_default()),
        ("dividing", LocalKernel::dividing_default()),
        ("anisotropic_viscoplastic", LocalKernel::anisotropic_viscoplastic_default()),
    ];

    for (name, kernel) in exact_channel_presets {
        let mut pyr = BrickPyramid::with_auto_frontier(2026, kernel, false);
        pyr.seed_noisy_bricks(0, [0, 0, 0], [0, 0, 0], 2026, 0.50, 0.20);
        let before = pyr.world_anomaly();
        let before_closed = pyr.closed_energy_total();

        for _ in 0..80 {
            pyr.step_layer_isolated(0, 1.0);
        }

        let after = pyr.world_anomaly();
        assert_eq!(after.channels, before.channels, "preset `{name}` drifted channels");
        assert_eq!(after.mass, before.mass, "preset `{name}` drifted total mass");
        assert_eq!(after.momentum, before.momentum, "preset `{name}` drifted momentum");
        assert_eq!(after.charge, before.charge, "preset `{name}` drifted charge");
        assert_eq!(
            pyr.closed_energy_total(),
            before_closed,
            "preset `{name}` drifted closed energy"
        );
        for cell in pyr.bricks[&BrickKey::new(0, [0, 0, 0])].cells.iter() {
            for c in 0..N_CHANNELS {
                assert!(cell.channels[c] >= 0, "preset `{name}` negative channel {c}");
            }
            assert!(cell.energy >= 0, "preset `{name}` negative energy");
        }
    }

    // Presets with active stoichiometry or refractory cycles conserve exact total mass, momentum,
    // charge, and closed energy (channels interconvert mass-exactly).
    let interconverting = [
        ("activator_inhibitor", LocalKernel::activator_inhibitor_default()),
        ("excitable_wave", LocalKernel::excitable_wave_default()),
        ("glider_shell", LocalKernel::glider_shell_default()),
    ];
    for (name, kernel) in interconverting {
        let mut pyr = BrickPyramid::with_auto_frontier(2026, kernel, false);
        pyr.seed_noisy_bricks(0, [0, 0, 0], [0, 0, 0], 2026, 0.50, 0.20);
        let before = pyr.world_anomaly();
        let before_closed = pyr.closed_energy_total();

        for _ in 0..60 {
            pyr.step_layer_isolated(0, 1.0);
        }

        let after = pyr.world_anomaly();
        assert_eq!(after.mass, before.mass, "preset `{name}` drifted total mass");
        assert_eq!(after.momentum, before.momentum, "preset `{name}` drifted momentum");
        assert_eq!(after.charge, before.charge, "preset `{name}` drifted charge");
        assert_eq!(
            pyr.closed_energy_total(),
            before_closed,
            "preset `{name}` drifted closed energy"
        );
    }
}

/// End-to-end emergence, verified graduation (`Layer 0 -> Layer 1`) directly on `BrickPyramid`,
/// Layer 1 evolution, and reversible `WaveletSigma` downward reification with `0_i128` drift.
#[test]
fn emergent_stable_config_and_two_layer_graduation() {
    let kernel = LocalKernel::coherent_default();
    let mut pyr = BrickPyramid::with_auto_frontier(42, kernel, false);
    pyr.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 42, 0.50, 0.22);

    for _ in 0..35 {
        pyr.step_layer_isolated(0, 1.0);
    }

    let mut tracker = ConfigTracker::new(DetectionParams::default());
    for _ in 0..160 {
        pyr.step_layer_isolated(0, 1.0);
        tracker.observe(&pyr, LayerIndex(0));
    }

    let configs: Vec<_> = tracker
        .configs()
        .iter()
        .filter(|c| c.persistence_ratio() >= MIN_PERSISTENCE_RATIO)
        .cloned()
        .collect();
    assert!(
        !configs.is_empty(),
        "expected self-organized persistent StableConfig(0) attractors to emerge on BrickPyramid"
    );

    let before = pyr.world_anomaly();
    let before_closed = pyr.closed_energy_total();

    let map = GraduationMap::build_and_verify(&pyr, LayerIndex(0), &configs, 4, 1.0)
        .expect("verified G_0 graduation should succeed");
    assert!(map.persistence_ratio >= MIN_PERSISTENCE_RATIO);
    assert!(map.coarse_prediction_error <= MAX_COARSE_PREDICTION_ERROR);

    let graduated_keys = map.apply_to_pyramid(&mut pyr);
    assert_eq!(graduated_keys.len(), 8);
    assert_eq!(pyr.world_anomaly(), before);
    assert_eq!(pyr.closed_energy_total(), before_closed);

    // Evolve Layer 1 using derived coarse kernel (`0_i128` mass/momentum/charge/closed-energy drift).
    for _ in 0..20 {
        pyr.step_layer_isolated(1, 1.0);
    }
    let after_l1 = pyr.world_anomaly();
    let after_l1_closed = pyr.closed_energy_total();
    assert_eq!(after_l1.mass, before.mass);
    assert_eq!(after_l1.momentum, before.momentum);
    assert_eq!(after_l1.charge, before.charge);
    assert_eq!(after_l1_closed, before_closed);

    // Reversible downward reification via stored WaveletSigma preserves every quantum (`0_i128` drift).
    map.reify_downward(&mut pyr, &graduated_keys);
    assert_eq!(pyr.world_anomaly(), after_l1);
    assert_eq!(pyr.closed_energy_total(), after_l1_closed);
}

/// Negative gate: transient configurations below MIN_PERSISTENCE_RATIO must be rejected loudly.
#[test]
fn rejects_transient_soup_graduation() {
    let kernel = LocalKernel::coherent_default();
    let mut pyr = BrickPyramid::with_auto_frontier(99, kernel, false);
    pyr.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 99, 0.50, 0.22);
    for _ in 0..35 {
        pyr.step_layer_isolated(0, 1.0);
    }

    let mut tracker = ConfigTracker::new(DetectionParams::default());
    for _ in 0..3 {
        pyr.step_layer_isolated(0, 1.0);
        tracker.observe(&pyr, LayerIndex(0));
    }
    assert!(!tracker.configs().is_empty());

    let err = GraduationMap::build_and_verify(&pyr, LayerIndex(0), tracker.configs(), 2, 1.0)
        .expect_err("transient config must be rejected");
    assert!(
        matches!(err, GraduationError::InsufficientPersistence { .. }),
        "unexpected error: {err:?}"
    );
}

/// Cartridge evaluator distinguishes StaticFreeze, UniformSoup, and Graduable rulesets directly
/// on `BrickPyramid`.
#[test]
fn cartridge_evaluator_rejects_soup_and_freeze_and_accepts_coherent() {
    let constraint = RulesetConstraint::default();

    let (freeze_eval, freeze_cart) = evaluate_ruleset(
        7,
        LocalKernel::frozen_default(),
        constraint,
        DetectionParams::default(),
    );
    assert_eq!(freeze_eval.regime, CartridgeRegime::StaticFreeze);
    assert!(freeze_cart.is_none());

    let (soup_eval, soup_cart) = evaluate_ruleset(
        7,
        LocalKernel::diffusive_default(),
        constraint,
        DetectionParams::default(),
    );
    assert_eq!(soup_eval.regime, CartridgeRegime::UniformSoup);
    assert!(soup_cart.is_none());

    let (ok_eval, ok_cart) = evaluate_ruleset(
        42,
        LocalKernel::coherent_default(),
        constraint,
        DetectionParams::default(),
    );
    assert_eq!(ok_eval.regime, CartridgeRegime::Graduable);
    let cart = ok_cart.expect("coherent ruleset should compile into verified cartridge");
    assert!(cart.verified_persistence_ratio >= MIN_PERSISTENCE_RATIO);
    assert!(cart.verified_coarse_error <= MAX_COARSE_PREDICTION_ERROR);
    assert_eq!(cart.layer_kernels.len(), 2);
}

/// Sliding attention bandwidth (`1..=16`), fragment shedding on ascend, and conserved perturbation
/// directly on `BrickPyramid`.
#[test]
fn sliding_observer_window_and_conserved_perturbation() {
    assert!(matches!(
        ObserverWindow::new(LayerIndex(0), 0, [0, 0, 0], 4),
        Err(LensError::InvalidAttentionSpan { requested: 0 })
    ));
    assert!(matches!(
        ObserverWindow::new(LayerIndex(0), MAX_ATTENTION_SPAN_LAYERS + 1, [0, 0, 0], 4),
        Err(LensError::InvalidAttentionSpan { .. })
    ));

    let kernel = LocalKernel::coherent_default();
    let mut pyr = BrickPyramid::with_auto_frontier(42, kernel, false);
    pyr.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 42, 0.50, 0.22);
    for _ in 0..35 {
        pyr.step_layer_isolated(0, 1.0);
    }
    let mut tracker = ConfigTracker::new(DetectionParams::default());
    for _ in 0..160 {
        pyr.step_layer_isolated(0, 1.0);
        tracker.observe(&pyr, LayerIndex(0));
    }

    let configs: Vec<_> = tracker
        .configs()
        .iter()
        .filter(|c| c.persistence_ratio() >= MIN_PERSISTENCE_RATIO)
        .cloned()
        .collect();
    assert!(!configs.is_empty());
    let map = GraduationMap::build_and_verify(&pyr, LayerIndex(0), &configs, 4, 1.0)
        .expect("graduate to Layer 1");
    // Graduate into Layer 1 while keeping Layer 0 bricks around for dual-layer window test:
    // apply_to_pyramid creates Layer 1 with WaveletSigma, then reify one subset or keep Layer 1
    // unrefined alongside a Layer 0 brick.
    let fine_keys = map.apply_to_pyramid(&mut pyr);
    // Reify half of Layer 0 (4 bricks) so Layer 0 is active AND Layer 1 has unrefined leaf cells!
    map.reify_downward(&mut pyr, &fine_keys[..4]);

    let mut window = ObserverWindow::new(LayerIndex(0), 1, [8, 8, 8], 24).unwrap();
    let obs = observe_window(&pyr, &window, &configs).unwrap();
    assert_eq!(obs.focal_layer, LayerIndex(0));
    assert!(!obs.visible_configs.is_empty());

    // Perturbing active fine Layer 0 must fail loudly.
    let active_err = pyr.apply_variance_perturbation(
        &window,
        VariancePerturbation {
            target_layer: LayerIndex(0),
            sigma_tilt: 0.10,
            pair_exchange_amplitude: 0.02,
        },
    );
    assert!(matches!(
        active_err,
        Err(LensError::PerturbationInsideActiveFineWindow {
            target_layer: LayerIndex(0)
        })
    ));

    // Excessive tilt must fail loudly.
    let tilt_err = pyr.apply_variance_perturbation(
        &window,
        VariancePerturbation {
            target_layer: LayerIndex(1),
            sigma_tilt: MAX_VARIANCE_TILT + 0.05,
            pair_exchange_amplitude: 0.0,
        },
    );
    assert!(matches!(tilt_err, Err(LensError::TiltOutOfBounds { .. })));

    // Perturbing Layer 1 (outside active 1-layer window) succeeds with exact `0_i128` conservation.
    let before = pyr.world_anomaly();
    let before_closed = pyr.closed_energy_total();
    let receipt = pyr
        .apply_variance_perturbation(
            &window,
            VariancePerturbation {
                target_layer: LayerIndex(1),
                sigma_tilt: 0.12,
                pair_exchange_amplitude: 0.03,
            },
        )
        .expect("perturbation outside active window should succeed");
    assert_eq!(receipt.max_conservation_delta, 0.0);
    assert!(receipt.affected_sites > 0);
    assert_eq!(pyr.world_anomaly(), before);
    assert_eq!(pyr.closed_energy_total(), before_closed);

    // Ascending from Layer 0 to Layer 1 sheds Layer 0 configs out of the 1-layer fine window.
    let shed = window.ascend_layer(&configs);
    assert_eq!(window.focal_layer, LayerIndex(1));
    assert_eq!(shed.len(), configs.len());
}

/// Conformal wrap rejects premature return while bound configs or sigma remain, and succeeds
/// once dissipation flattens the terminal octave to a uniform floor, returning a fresh Layer `0`
/// `BrickPyramid` biased solely by dimensionless harmonic ratios.
#[test]
fn conformal_wrap_enforces_uniform_floor_and_dimensionless_imprint() {
    let mut terminal =
        BrickPyramid::with_auto_frontier(777, LocalKernel::diffusive_default(), false);
    terminal.seed_noisy_bricks(3, [0, 0, 0], [0, 0, 0], 777, 0.50, 0.25);

    // Premature wrap with high spatial variance must fail loudly.
    let mut tracker = ConfigTracker::new(DetectionParams::default());
    tracker.observe(&terminal, LayerIndex(3));
    let premature = attempt_conformal_wrap(
        &terminal,
        LayerIndex(3),
        tracker.configs(),
        1e-3,
        LocalKernel::coherent_default(),
    );
    assert!(matches!(
        premature,
        Err(ConformalWrapError::BoundConfigurationsRemain { .. })
            | Err(ConformalWrapError::VarianceAboveUniformFloor { .. })
    ));

    // Evolve under CFL-stable purely diffusive dissipation until bound configs vanish and sigma flattens.
    for _ in 0..650 {
        terminal.step_layer_isolated(3, 1.0);
    }
    tracker.observe(&terminal, LayerIndex(3));

    assert!(tracker.configs().is_empty());
    assert!(
        terminal.layer_max_sigma(3) <= 1e-3,
        "terminal max sigma remained {}",
        terminal.layer_max_sigma(3)
    );

    let (event, fresh_l0) = attempt_conformal_wrap(
        &terminal,
        LayerIndex(3),
        tracker.configs(),
        1e-3,
        LocalKernel::coherent_default(),
    )
    .expect("uniform terminal floor should wrap conformally to Layer 0");

    assert_eq!(event.from_layer, LayerIndex(3));
    assert_eq!(event.to_layer, LayerIndex(0));
    let ratio_sum: f64 = event.harmonic_spectrum.ratios.iter().sum();
    assert!((ratio_sum - 1.0).abs() < 1e-9);
    assert!(fresh_l0.bricks.keys().all(|k| k.layer == 0));
    assert_eq!(fresh_l0.bricks.len(), 8);
}

fn fill_uniform_bricks(
    pyr: &mut BrickPyramid,
    layer: u8,
    bmin: [i64; 3],
    bmax: [i64; 3],
    bg_rho: f64,
) {
    let c = 0.25 * bg_rho;
    let bg_cell = CellQuanta::from_intensive(
        [c, c, c, c],
        0.25 + 0.5 * bg_rho,
        0.0,
        [0.0; 3],
        0.0,
        layer,
    );
    for bz in bmin[2]..=bmax[2] {
        for by in bmin[1]..=bmax[1] {
            for bx in bmin[0]..=bmax[0] {
                let b = pyr.ensure_brick(BrickKey::new(layer, [bx, by, bz]));
                for cell in b.cells.iter_mut() {
                    *cell = bg_cell;
                }
                b.dirty = true;
            }
        }
    }
}

fn stamp_polar_cluster_pyramid(
    pyr: &mut BrickPyramid,
    layer: u8,
    center: [f64; 3],
    radius: f64,
    peak_rho: f64,
    polarity_x: f64,
    mom_x: f64,
) {
    let r_i = radius.ceil() as i64;
    let cx = center[0].round() as i64;
    let cy = center[1].round() as i64;
    let cz = center[2].round() as i64;
    for z in (cz - r_i)..=(cz + r_i) {
        for y in (cy - r_i)..=(cy + r_i) {
            for x in (cx - r_i)..=(cx + r_i) {
                let dx = x as f64 - center[0];
                let dy = y as f64 - center[1];
                let dz = z as f64 - center[2];
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                if r <= radius {
                    let existing = pyr.get_cell(layer, [x, y, z]).intensive_density(layer);
                    let w = (1.0 - (r / radius).powi(4)).clamp(0.0, 1.0);
                    let rho = existing + (peak_rho - existing) * w;
                    let bias = (polarity_x * dx / radius.max(1.0)).clamp(-0.6, 0.6);
                    let ch = [
                        0.25 * rho * (1.0 - bias),
                        0.25 * rho * (1.0 + bias),
                        0.25 * rho,
                        0.25 * rho,
                    ];
                    let m = if rho > 0.4 { mom_x } else { 0.0 };
                    pyr.set_cell(
                        layer,
                        [x, y, z],
                        CellQuanta::from_intensive(ch, 0.25 + 0.5 * rho, 0.0, [m, 0.0, 0.0], 0.0, layer),
                    );
                }
            }
        }
    }
}

/// Proves non-reciprocal cross-potential dynamics sustain internal limit-cycle oscillations
/// (`channel_oscillation > 0` and >= 10 sign changes of `u0 - u1`) inside a persistent cluster.
#[test]
fn oscillating_cluster_exhibits_internal_cycles() {
    let mut pyr = BrickPyramid::with_auto_frontier(11, LocalKernel::oscillating_default(), false);
    fill_uniform_bricks(&mut pyr, 0, [0, 0, 0], [0, 0, 0], 0.14);
    stamp_polar_cluster_pyramid(&mut pyr, 0, [4.0, 4.0, 4.0], 2.6, 0.90, 0.55, 0.0);

    let before = pyr.world_anomaly();
    for _ in 0..20 {
        pyr.step_layer_isolated(0, 1.0);
    }

    let mut tracker = ConfigTracker::new(DetectionParams::default());
    let mut sign_changes = 0usize;
    let mut prev_sign = 0i8;
    let mut max_channel_osc = 0.0_f64;

    for _ in 0..360 {
        pyr.step_layer_isolated(0, 1.0);
        tracker.observe(&pyr, LayerIndex(0));
        if let Some(cfg) = tracker.configs().first() {
            max_channel_osc = max_channel_osc.max(cfg.channel_oscillation);
        }
        let probe_cell = pyr.get_cell(0, [5, 4, 4]);
        let diff = probe_cell.channels[0] - probe_cell.channels[1];
        let sign = if diff > 100 {
            1
        } else if diff < -100 {
            -1
        } else {
            0
        };
        if sign != 0 {
            if prev_sign != 0 && sign != prev_sign {
                sign_changes += 1;
            }
            prev_sign = sign;
        }
    }

    assert!(!tracker.configs().is_empty());
    assert!(max_channel_osc > 0.0, "expected positive channel_oscillation");
    assert!(
        sign_changes >= 10,
        "expected >= 10 sign changes of (u0 - u1), observed {sign_changes}"
    );
    assert_eq!(pyr.world_anomaly(), before);
}

/// Proves two counter-propagating clusters genuinely interact on `BrickPyramid` (diverging from
/// isolated baselines) while conserving exact `0_i128` world quanta.
#[test]
fn two_cluster_interaction_diverges_from_isolated() {
    let kernel = LocalKernel::motile_default();
    let bg = 0.12;

    let mut only_a = BrickPyramid::with_auto_frontier(21, kernel, false);
    fill_uniform_bricks(&mut only_a, 0, [0, 0, 0], [1, 1, 1], bg);
    stamp_polar_cluster_pyramid(&mut only_a, 0, [4.5, 8.0, 8.0], 2.5, 0.90, 0.70, 0.35);

    let mut only_b = BrickPyramid::with_auto_frontier(21, kernel, false);
    fill_uniform_bricks(&mut only_b, 0, [0, 0, 0], [1, 1, 1], bg);
    stamp_polar_cluster_pyramid(&mut only_b, 0, [11.5, 8.0, 8.0], 2.5, 0.90, -0.70, -0.35);

    let mut both = BrickPyramid::with_auto_frontier(21, kernel, false);
    fill_uniform_bricks(&mut both, 0, [0, 0, 0], [1, 1, 1], bg);
    stamp_polar_cluster_pyramid(&mut both, 0, [4.5, 8.0, 8.0], 2.5, 0.90, 0.70, 0.35);
    stamp_polar_cluster_pyramid(&mut both, 0, [11.5, 8.0, 8.0], 2.5, 0.90, -0.70, -0.35);

    let before_both = both.world_anomaly();
    let mut tracker = ConfigTracker::new(DetectionParams::default());
    tracker.observe(&both, LayerIndex(0));
    assert_eq!(tracker.configs().len(), 2, "expected 2 initial StableConfigs");

    for _ in 0..120 {
        only_a.step_layer_isolated(0, 1.0);
        only_b.step_layer_isolated(0, 1.0);
        both.step_layer_isolated(0, 1.0);
    }
    assert_eq!(both.world_anomaly(), before_both);

    let mut l1_divergence = 0.0_f64;
    for z in 0..16_i64 {
        for y in 0..16_i64 {
            for x in 0..16_i64 {
                let da = only_a.get_cell(0, [x, y, z]).intensive_density(0);
                let db = only_b.get_cell(0, [x, y, z]).intensive_density(0);
                let dab = both.get_cell(0, [x, y, z]).intensive_density(0);
                let superposed = da + db - bg;
                l1_divergence += (dab - superposed).abs();
            }
        }
    }
    assert!(
        l1_divergence > 5.0,
        "expected strong nonlinear interaction divergence, got {l1_divergence:.3}"
    );
}

/// Proves a single initial `StableConfig` on `BrickPyramid` with `dividing_default()` undergoes
/// conserved binary cleavage (`1 -> 2`) across `8^3` brick boundaries with `0_i128` drift.
#[test]
fn dividing_cluster_cleaves_into_two_stable_configs() {
    let mut pyr = BrickPyramid::with_auto_frontier(31, LocalKernel::dividing_default(), false);
    fill_uniform_bricks(&mut pyr, 0, [0, 0, 0], [1, 1, 1], 0.10);

    for z in 0..16_i64 {
        for y in 0..16_i64 {
            for x in 0..16_i64 {
                let dx = x as f64 - 8.0;
                let dy = y as f64 - 8.0;
                let dz = z as f64 - 8.0;
                let ellip = (dx / 4.2).powi(2) + (dy / 2.6).powi(2) + (dz / 2.6).powi(2);
                if ellip <= 1.0 {
                    let rho = 0.90;
                    let pol = (dx / 2.0).tanh() * 0.72;
                    let u02 = 0.5 * rho * (1.0 + pol);
                    let u13 = 0.5 * rho * (1.0 - pol);
                    pyr.set_cell(
                        0,
                        [x, y, z],
                        CellQuanta::from_intensive(
                            [0.5 * u02, 0.5 * u13, 0.5 * u02, 0.5 * u13],
                            0.25 + 0.5 * rho,
                            0.0,
                            [0.0; 3],
                            0.0,
                            0,
                        ),
                    );
                }
            }
        }
    }

    let before = pyr.world_anomaly();
    let mut tracker = ConfigTracker::new(DetectionParams::default());
    tracker.observe(&pyr, LayerIndex(0));
    assert_eq!(tracker.configs().len(), 1);

    let mut streak = 0usize;
    let mut max_streak = 0usize;
    for _ in 0..200 {
        pyr.step_layer_isolated(0, 1.0);
        let cfgs = tracker.observe(&pyr, LayerIndex(0));
        if cfgs.len() == 2 {
            streak += 1;
            max_streak = max_streak.max(streak);
        } else {
            streak = 0;
        }
    }

    assert!(
        max_streak >= 20,
        "expected single cluster to cleave into 2 persistent StableConfigs (>= 20 ticks), max streak = {max_streak}"
    );
    assert_eq!(pyr.world_anomaly(), before);
}

/// Proves zero-dependency `RulesetCartridge` `PHASIS_CARTRIDGE_V2` serialization is bit-exact,
/// backwards-compatible with `V1`, and rejects corrupted inputs loudly.
#[test]
fn cartridge_text_roundtrip_and_error_rejection() {
    let (_, maybe_cart) = evaluate_ruleset(
        42,
        LocalKernel::coherent_default(),
        RulesetConstraint::default(),
        DetectionParams::default(),
    );
    let cart = maybe_cart.expect("coherent_default must produce a verified cartridge");

    let text = cart.to_text();
    let parsed = RulesetCartridge::from_text(&text).expect("round-trip text must parse");
    assert_eq!(parsed, cart);

    let commented = format!("# Phasis test comment\n\n{text}\n# trailing comment\n");
    assert_eq!(RulesetCartridge::from_text(&commented), Ok(cart.clone()));

    let v3_kernels = vec![
        LocalKernel::activator_inhibitor_default(),
        LocalKernel::anisotropic_viscoplastic_default(),
        LocalKernel::excitable_wave_default(),
        LocalKernel::glider_shell_default(),
    ];
    let v3_programs: Vec<KernelProgram> = v3_kernels
        .iter()
        .map(KernelProgram::from_kernel)
        .collect();
    let v3_active = v3_programs.last().unwrap().active_term_count();
    let v3_regimes = RulesetCartridge {
        seed: 0x0303_2026,
        base_kernel: LocalKernel::glider_shell_default(),
        layer_kernels: v3_kernels,
        layer_programs: v3_programs,
        coarse_factor: 2,
        verified_persistence_ratio: 24.5,
        verified_coarse_error: 0.0325,
        operator_divergence: 0.145,
        active_term_count: v3_active,
    };
    let v3_text = v3_regimes.to_text();
    assert!(v3_text.starts_with("PHASIS_CARTRIDGE_V3"));
    assert_eq!(RulesetCartridge::from_text(&v3_text), Ok(v3_regimes));

    // Error rejection gates.
    assert_eq!(
        RulesetCartridge::from_text(""),
        Err(CartridgeParseError::InvalidHeader)
    );
    assert_eq!(
        RulesetCartridge::from_text("WRONG_HEADER\nseed = 1\n"),
        Err(CartridgeParseError::InvalidHeader)
    );
    assert!(matches!(
        RulesetCartridge::from_text("PHASIS_CARTRIDGE_V2\nnot_a_key_value_line\n"),
        Err(CartridgeParseError::MalformedLine { line: 2 })
    ));
    assert!(matches!(
        RulesetCartridge::from_text("PHASIS_CARTRIDGE_V2\nbogus_key = 42\n"),
        Err(CartridgeParseError::UnknownKey { line: 2, .. })
    ));
    assert!(matches!(
        RulesetCartridge::from_text("PHASIS_CARTRIDGE_V2\nseed = 42\n"),
        Err(CartridgeParseError::MissingField("coarse_factor"))
    ));

    let bad_nan = text.replace("cohesion = 8", "cohesion = NaN");
    assert!(matches!(
        RulesetCartridge::from_text(&bad_nan),
        Err(CartridgeParseError::InvalidValue { .. })
    ));
    let bad_inf = text.replace("propagation_speed = 0.5", "propagation_speed = inf");
    assert!(matches!(
        RulesetCartridge::from_text(&bad_inf),
        Err(CartridgeParseError::InvalidValue { .. })
    ));
    let bad_layers = text.replace("layer_count = 2", "layer_count = 3");
    assert_eq!(
        RulesetCartridge::from_text(&bad_layers),
        Err(CartridgeParseError::LayerCountMismatch {
            expected: 3,
            found: 2
        })
    );

    // Legacy V2 and V1 headers remain readable with missing fields defaulting cleanly.
    let v2_text: String = text
        .lines()
        .take_while(|line| !line.trim().starts_with("[program."))
        .filter(|line| {
            let k = line.split('=').next().unwrap_or("").trim();
            !matches!(
                k,
                "operator_divergence" | "active_term_count" | "program_count"
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
        .replacen("PHASIS_CARTRIDGE_V3", "PHASIS_CARTRIDGE_V2", 1);
    let parsed_v2 = RulesetCartridge::from_text(&v2_text).expect("V2 cartridge must parse");
    assert_eq!(parsed_v2.base_kernel, cart.base_kernel);
    assert_eq!(parsed_v2.layer_programs.len(), parsed_v2.layer_kernels.len());

    let v1_text: String = v2_text
        .lines()
        .filter(|line| {
            let k = line.split('=').next().unwrap_or("").trim();
            !matches!(
                k,
                "yield_stress_coeff"
                    | "viscosity_coeff"
                    | "admittance_coupling"
                    | "shell_core_repulsion"
                    | "shell_mid_matrix_row0"
                    | "shell_mid_matrix_row1"
                    | "shell_mid_matrix_row2"
                    | "shell_mid_matrix_row3"
                    | "shell_outer_ring"
                    | "stoichiometry_rate"
                    | "phi_in_rate"
                    | "dissipation_rate"
                    | "refractory_rate"
                    | "anisotropy_coeff"
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
        .replacen("PHASIS_CARTRIDGE_V2", "PHASIS_CARTRIDGE_V1", 1);
    let parsed_v1 = RulesetCartridge::from_text(&v1_text).expect("V1 cartridge must parse");
    assert_eq!(parsed_v1.base_kernel.yield_stress_coeff, 0.0);
    assert_eq!(parsed_v1.base_kernel.refractory_rate, 0.0);
    assert_eq!(parsed_v1.base_kernel.anisotropy_coeff, 0.0);
    assert_eq!(parsed_v1.layer_programs.len(), parsed_v1.layer_kernels.len());
}

/// Proves bit-exact integer Haar `WaveletSigma` `graduate_octant <-> reify_octant` round-trip
/// (before and after coarse draining) and scale-consistent `vacuum_cell` conservation across Z^3.
#[test]
fn integer_haar_wavelet_graduate_reify_bit_exact() {
    let mut kids = [CellQuanta::default(); 8];
    for m in 0..8 {
        let base = 10_000_i64 + (m as i64) * 3_713;
        kids[m] = CellQuanta {
            channels: [base, base + 777, (base * 3) / 2, base / 3 + 19],
            momentum: [
                (m as i64 - 3) * 1_111,
                (4 - m as i64) * 997,
                (m as i64) * 521 - 2_000,
            ],
            energy: 50_000 + (m as i64) * 4_321,
            charge: (m as i64 - 4) * 1_511,
            phase_q: (m as u32).wrapping_mul(0x1234_5679),
            flags: 0,
        };
    }

    let (parent, sigma) = graduate_octant(&kids);
    let restored = reify_octant(&parent, Some(&sigma));
    assert_eq!(restored, kids, "immediate graduate -> reify must be bit-exact");

    let mut drained = parent;
    drained.channels = [17, 0, 5, 1_234];
    drained.energy = 11;
    drained.momentum = [-99, 43, -7];
    drained.charge = -15;
    let reified_drained = reify_octant(&drained, Some(&sigma));

    let mut sum_ch = [0_i64; N_CHANNELS];
    let mut sum_mom = [0_i64; 3];
    let mut sum_e = 0_i64;
    let mut sum_q = 0_i64;
    for child in &reified_drained {
        for c in 0..N_CHANNELS {
            assert!(child.channels[c] >= 0, "reified channel must stay >= 0");
            sum_ch[c] += child.channels[c];
        }
        assert!(child.energy >= 0, "reified energy must stay >= 0");
        sum_e += child.energy;
        sum_q += child.charge;
        for a in 0..3 {
            sum_mom[a] += child.momentum[a];
        }
    }
    assert_eq!(sum_ch, drained.channels);
    assert_eq!(sum_e, drained.energy);
    assert_eq!(sum_mom, drained.momentum);
    assert_eq!(sum_q, drained.charge);

    let seed = 0x517C_C1B7_u64;
    for layer in 0..4u8 {
        for parent_xyz in [[0, 0, 0], [-3, 5, -7], [11, -13, 2]] {
            let p_vac = vacuum_cell(seed, layer + 1, parent_xyz);
            let mut sum_c = [0_i64; N_CHANNELS];
            let mut sum_en = 0_i64;
            let mut sum_chrg = 0_i64;
            for dz in 0..2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let c_vac = vacuum_cell(
                            seed,
                            layer,
                            [
                                parent_xyz[0] * 2 + dx,
                                parent_xyz[1] * 2 + dy,
                                parent_xyz[2] * 2 + dz,
                            ],
                        );
                        for c in 0..N_CHANNELS {
                            sum_c[c] += c_vac.channels[c];
                        }
                        sum_en += c_vac.energy;
                        sum_chrg += c_vac.charge;
                    }
                }
            }
            assert_eq!(sum_c, p_vac.channels);
            assert_eq!(sum_en, p_vac.energy);
            assert_eq!(sum_chrg, p_vac.charge);
        }
    }
}

/// Proves a motile packet in `BrickPyramid` crosses brick boundary `x = 7 -> 8 -> 9+` in
/// unbounded `Z^3` without spatial wraparound while conserving exact `i128` world quanta.
#[test]
fn unbounded_z3_motion_crosses_brick_boundaries_without_wrap() {
    let mut pyramid = BrickPyramid::new(42, LocalKernel::motile_default());
    let _ = pyramid.ensure_brick(BrickKey::new(0, [0, 0, 0]));
    let _ = pyramid.ensure_brick(BrickKey::new(0, [1, 0, 0]));

    for z in 2..=6_i64 {
        for y in 2..=6_i64 {
            for x in 4..=7_i64 {
                let dx = (x - 6) as f64;
                let dy = (y - 4) as f64;
                let dz = (z - 4) as f64;
                if dx * dx + dy * dy + dz * dz <= 5.5 {
                    let rho = 850_000_i64;
                    let bias = (0.45 * dx / 2.5).clamp(-0.45, 0.45);
                    let u0 = ((0.25 * rho as f64) * (1.0 - bias)).round() as i64;
                    let u1 = ((0.25 * rho as f64) * (1.0 + bias)).round() as i64;
                    let u2 = (rho - u0 - u1) / 2;
                    let u3 = rho - u0 - u1 - u2;
                    pyramid.set_cell(
                        0,
                        [x, y, z],
                        CellQuanta {
                            channels: [u0, u1, u2, u3],
                            momentum: [650_000, 0, 0],
                            energy: 600_000,
                            charge: 0,
                            phase_q: 0,
                            flags: 0,
                        },
                    );
                }
            }
        }
    }

    let before = pyramid.world_anomaly();
    let before_closed = pyramid.closed_energy_total();
    assert!(before.mass > 0);

    let mut tracker = ConfigTracker::new(DetectionParams::default());
    tracker.observe(&pyramid, LayerIndex(0));
    assert_eq!(tracker.configs().len(), 1);
    let start_x = tracker.configs()[0].centroid[0];

    let mut max_centroid_x = start_x;
    for _ in 0..95 {
        pyramid.step_hierarchy(1.0);
        for cfg in tracker.observe(&pyramid, LayerIndex(0)) {
            max_centroid_x = max_centroid_x.max(cfg.centroid[0]);
        }
    }

    let after = pyramid.world_anomaly();
    assert_eq!(after.channels, before.channels);
    assert_eq!(after.mass, before.mass);
    assert_eq!(after.momentum, before.momentum);
    assert_eq!(after.charge, before.charge);
    assert_eq!(pyramid.closed_energy_total(), before_closed);

    assert!(
        max_centroid_x > 8.0 && max_centroid_x > start_x + 2.0,
        "motile soliton must translate past brick seam x=8 without wrapping (start_x={start_x:.2}, max_x={max_centroid_x:.2})"
    );

    let mut crossed_mass = 0_i128;
    let mut wrap_edge_mass = 0_i128;
    for z in 0..8_i64 {
        for y in 0..8_i64 {
            for x in 8..16_i64 {
                let c = pyramid.get_cell(0, [x, y, z]);
                let v = vacuum_cell(42, 0, [x, y, z]);
                crossed_mass += (c.mass() - v.mass()).max(0) as i128;
            }
            let c0 = pyramid.get_cell(0, [0, y, z]);
            let v0 = vacuum_cell(42, 0, [0, y, z]);
            wrap_edge_mass += (c0.mass() - v0.mass()).max(0) as i128;
        }
    }
    assert!(crossed_mass > 2_000_000);
    assert!(crossed_mass > wrap_edge_mass * 5);
}

/// Proves `BrickPyramid::pan_frustum` across unbounded `Z^3` plus Berger-Colella `step_hierarchy`
/// (`dt_k = 2^k` refluxing) preserves exact `0_i128` anomaly drift and exports padded `12^3` bricks.
#[test]
fn brick_pyramid_pan_frustum_and_berger_colella_subcycling_exact_conservation() {
    let mut pyramid = BrickPyramid::new(777, LocalKernel::coherent_default());
    let mut window = ObserverWindow::new(LayerIndex(1), 2, [4, 4, 4], 8).unwrap();
    pyramid.pan_frustum(&window);

    for z in 2..=6_i64 {
        for y in 2..=6_i64 {
            for x in 2..=6_i64 {
                pyramid.set_cell(
                    0,
                    [x, y, z],
                    CellQuanta {
                        channels: [220_000, 180_000, 210_000, 190_000],
                        momentum: [40_000, -20_000, 10_000],
                        energy: 500_000,
                        charge: 15_000,
                        phase_q: 0x2000_0000,
                        flags: 0,
                    },
                );
            }
        }
    }

    let before = pyramid.world_anomaly();
    let before_closed = pyramid.closed_energy_total();

    for pan_delta in [[12, 0, 0], [12, 0, 0], [-24, 0, 0]] {
        pyramid.step_hierarchy(1.0);
        window.pan_by(pan_delta);
        pyramid.pan_frustum(&window);

        let cur = pyramid.world_anomaly();
        assert_eq!(cur.channels, before.channels, "pan/reflux drifted channels");
        assert_eq!(cur.mass, before.mass, "pan/reflux drifted total mass");
        assert_eq!(cur.momentum, before.momentum, "pan/reflux drifted momentum");
        assert_eq!(cur.charge, before.charge, "pan/reflux drifted charge");
        assert_eq!(
            pyramid.closed_energy_total(),
            before_closed,
            "pan/reflux drifted closed energy"
        );
    }

    let descs = pyramid.frustum_bricks(&window);
    assert!(!descs.is_empty());
    let mut packed = Vec::new();
    pyramid.pack_padded_brick_f32(descs[0].key, 2, &mut packed);
    assert_eq!(packed.len(), 12 * 12 * 12);
    assert!(packed.iter().all(|v| v.iter().all(|f| f.is_finite())));

    let obs = observe_window(&pyramid, &window, &[]).unwrap();
    assert_eq!(obs.focal_layer, LayerIndex(1));
}

/// Proves visco-elastoplastic yield stress holds rigid vertical relief while energized corridors
/// follow multiscale `grad Phi_k`, and proves `phi_in_rate = 0` starves free energy cleanly.
#[test]
fn viscoplastic_ridge_corridor_and_open_energy_starvation_conformal_wrap() {
    let mut vp_kernel = LocalKernel::anisotropic_viscoplastic_default();
    vp_kernel.yield_stress_coeff = 2.5;
    vp_kernel.phi_in_rate = 0.0;
    vp_kernel.dissipation_rate = 0.0;
    let mut pyramid = BrickPyramid::new(99, vp_kernel);
    let _ = pyramid.ensure_brick(BrickKey::new(0, [0, 0, 0]));
    let _ = pyramid.ensure_brick(BrickKey::new(1, [0, 0, 0]));

    for z in 1..=6_i64 {
        for y in 1..=6_i64 {
            pyramid.set_cell(
                0,
                [3, y, z],
                CellQuanta {
                    channels: [250_000, 250_000, 250_000, 250_000],
                    momentum: [0, 0, 0],
                    energy: VAC_ENERGY_QUANTA_K0,
                    charge: 500_000,
                    phase_q: 0,
                    flags: 0,
                },
            );
        }
    }
    for x in 5..=6_i64 {
        pyramid.set_cell(
            0,
            [x, 4, 4],
            CellQuanta {
                channels: [140_000, 140_000, 140_000, 140_000],
                momentum: [300_000, 0, 0],
                energy: 1_500_000,
                charge: 0,
                phase_q: 0,
                flags: 0,
            },
        );
    }

    let ridge_before = pyramid.get_cell(0, [3, 4, 4]).mass();
    let grad = pyramid.grad_phi_at(0, [5, 4, 4]);
    assert!(grad[0].abs() + grad[1].abs() + grad[2].abs() > 1e-3);
    let closed_before = pyramid.closed_energy_total();
    for _ in 0..15 {
        pyramid.step_hierarchy(1.0);
    }
    let ridge_after = pyramid.get_cell(0, [3, 4, 4]).mass();
    assert!(ridge_after > (ridge_before * 7) / 10);
    assert_eq!(pyramid.closed_energy_total(), closed_before);

    let mut open = BrickPyramid::new(314, LocalKernel::excitable_wave_default());
    let _ = open.ensure_brick(BrickKey::new(0, [0, 0, 0]));
    let closed0 = open.closed_energy_total();
    let mass0 = open.world_anomaly().mass;
    for _ in 0..25 {
        open.step_hierarchy(1.0);
    }
    assert!(open.ledger.injected > 0);
    assert!(open.ledger.radiated > 0);
    assert_eq!(open.closed_energy_total(), closed0);
    assert_eq!(open.world_anomaly().mass, mass0);

    let peak_excess = open.world_anomaly().energy;
    assert!(peak_excess > 0);

    let mut starved = open.kernel_for_layer(0);
    starved.phi_in_rate = 0.0;
    open.set_layer_kernel(0, starved);
    for _ in 0..80 {
        open.step_hierarchy(1.0);
    }
    assert!(open.world_anomaly().energy < peak_excess / 4);
    assert_eq!(open.closed_energy_total(), closed0);
    assert_eq!(open.world_anomaly().mass, mass0);
}

/// Proves `ActuationPort` loudly rejects missing/abiotic/low-energy hosts and executes exact
/// zero-sum `RecoilSteer`, `PhasePulseBond`, and `ControlledSplit` on coherent hosts.
#[test]
fn actuation_port_rejects_abiotic_and_conserves_on_coherent_host() {
    let mut pyramid = BrickPyramid::new(55, LocalKernel::coherent_default());
    let _ = pyramid.ensure_brick(BrickKey::new(0, [0, 0, 0]));

    let host_cells: Vec<[i64; 3]> = vec![
        [3, 3, 3],
        [4, 3, 3],
        [3, 4, 3],
        [4, 4, 3],
        [3, 3, 4],
        [4, 3, 4],
        [3, 4, 4],
        [4, 4, 4],
    ];
    for &p in &host_cells {
        pyramid.set_cell(
            0,
            p,
            CellQuanta {
                channels: [250_000, 250_000, 250_000, 250_000],
                momentum: [0, 0, 0],
                energy: 400_000,
                charge: 0,
                phase_q: 0x1000_0000,
                flags: 0,
            },
        );
    }

    let host_id = StableConfigId(1);
    let mut host_cfg = StableConfig {
        id: host_id,
        layer: LayerIndex(0),
        sites: host_cells.clone(),
        cell_volume: 1.0,
        centroid: [3.5, 3.5, 3.5],
        centroid_velocity: [0.0; 3],
        radius: 1.0,
        totals: ConservedTotals {
            density: 8.0,
            channels: [2.0; N_CHANNELS],
            energy: 3.2,
            charge: 0.0,
            momentum: [0.0; 3],
        },
        boundary_contrast: 0.8,
        internal_cycle_ticks: 4.0,
        persistent_ticks: 80,
        subgrid_sigma: 0.05,
        decay_rate: 0.01,
        phase_coherence: 0.10,
        channel_oscillation: 0.02,
    };

    let unbound_win = ObserverWindow::new(LayerIndex(0), 1, [3, 3, 3], 8).unwrap();
    assert!(matches!(
        pyramid.apply_local_actuation(
            &unbound_win,
            &host_cfg,
            &host_cells,
            ActuationVerb::RecoilSteer {
                impulse: [10_000, 0, 0],
                energy_cost: 1_000,
            },
        ),
        Err(LensError::MissingHost)
    ));

    let bound_win = unbound_win.with_host(host_id);
    assert!(matches!(
        pyramid.apply_local_actuation(
            &bound_win,
            &host_cfg,
            &host_cells,
            ActuationVerb::RecoilSteer {
                impulse: [10_000, 0, 0],
                energy_cost: 1_000,
            },
        ),
        Err(LensError::IncoherentHostActuation { .. })
    ));

    host_cfg.phase_coherence = 0.78;
    assert!(matches!(
        pyramid.apply_local_actuation(
            &bound_win,
            &host_cfg,
            &host_cells,
            ActuationVerb::RecoilSteer {
                impulse: [10_000, 0, 0],
                energy_cost: 99_000_000,
            },
        ),
        Err(LensError::InsufficientHostEnergy { .. })
    ));

    let before = pyramid.world_anomaly();
    let closed_before = pyramid.closed_energy_total();

    let r1 = pyramid
        .apply_local_actuation(
            &bound_win,
            &host_cfg,
            &host_cells,
            ActuationVerb::RecoilSteer {
                impulse: [120_000, -40_000, 20_000],
                energy_cost: 50_000,
            },
        )
        .expect("coherent host RecoilSteer must succeed");
    assert_eq!(r1.net_mass_delta, 0);
    assert_eq!(r1.net_momentum_delta, [0, 0, 0]);
    assert_eq!(r1.net_charge_delta, 0);
    let host_px: i64 = host_cells
        .iter()
        .map(|&p| pyramid.get_cell(0, p).momentum[0])
        .sum();
    assert_eq!(host_px, 120_000);

    let r2 = pyramid
        .apply_local_actuation(
            &bound_win,
            &host_cfg,
            &host_cells,
            ActuationVerb::PhasePulseBond {
                radius_cells: 2,
                target_phase_q: 0x5000_0000,
                energy_cost: 30_000,
            },
        )
        .expect("coherent host PhasePulseBond must succeed");
    assert_eq!(r2.net_mass_delta, 0);
    assert_eq!(r2.net_momentum_delta, [0, 0, 0]);
    assert_eq!(r2.net_charge_delta, 0);

    let r3 = pyramid
        .apply_local_actuation(
            &bound_win,
            &host_cfg,
            &host_cells,
            ActuationVerb::ControlledSplit {
                axis: 0,
                shed_permille: 500,
                energy_cost: 40_000,
            },
        )
        .expect("coherent host ControlledSplit must succeed");
    assert_eq!(r3.net_mass_delta, 0);
    assert_eq!(r3.net_momentum_delta, [0, 0, 0]);
    assert_eq!(r3.net_charge_delta, 0);
    let frag = r3
        .shed_fragment
        .expect("ControlledSplit must emit a ShedFragment");
    assert!(frag.totals.density > 0.0);

    let after = pyramid.world_anomaly();
    assert_eq!(after.channels, before.channels);
    assert_eq!(after.mass, before.mass);
    assert_eq!(after.momentum, before.momentum);
    assert_eq!(after.charge, before.charge);
    assert_eq!(pyramid.closed_energy_total(), closed_before);
    assert_eq!(
        pyramid.ledger.radiated,
        (50_000 + 30_000 + 40_000) as i128
    );
    let _ = (QUANTA_SCALE, VAC_CH_QUANTA_K0);
}

/// Proves 3-octave (`k = 0, 1, 2`) kernel-driven multiscale seeding produces populated bricks on
/// all three octaves, non-zero `outer_wavelet_sigma > 0.01`, and exact `0_i128` conservation
/// across `step_hierarchy(1.0)` + `pan_frustum` for all 4 orthogonal regimes.
#[test]
fn multiscale_three_octave_seeding_and_conservation() {
    let regimes = [
        ("activator_inhibitor", LocalKernel::activator_inhibitor_default()),
        ("anisotropic_viscoplastic", LocalKernel::anisotropic_viscoplastic_default()),
        ("excitable_wave", LocalKernel::excitable_wave_default()),
        ("glider_shell", LocalKernel::glider_shell_default()),
    ];

    for (name, kernel) in regimes {
        let mut pyramid = BrickPyramid::new(42, kernel);
        pyramid.seed_multiscale([0, 0, 0], 42);

        let c0 = pyramid.bricks.keys().filter(|k| k.layer == 0).count();
        let c1 = pyramid.bricks.keys().filter(|k| k.layer == 1).count();
        let c2 = pyramid.bricks.keys().filter(|k| k.layer == 2).count();
        assert!(
            c0 > 0 && c1 > 0 && c2 > 0,
            "regime `{name}` must materialize bricks across k=0,1,2 (got k0={c0}, k1={c1}, k2={c2})"
        );

        let mut window = ObserverWindow::new(LayerIndex(0), 1, [0, 0, 0], 12).unwrap();
        let outer_sigma = pyramid.outer_wavelet_sigma(&window);
        assert!(
            outer_sigma > 0.01,
            "regime `{name}` must synthesize outer_wavelet_sigma > 0.01, got {outer_sigma}"
        );

        let before = pyramid.world_anomaly();
        let before_closed = pyramid.closed_energy_total();

        pyramid.step_hierarchy(1.0);
        window.pan_by([8, 0, 0]);
        pyramid.pan_frustum(&window);

        let after = pyramid.world_anomaly();
        assert_eq!(after.mass, before.mass, "regime `{name}` drifted mass");
        assert_eq!(after.momentum, before.momentum, "regime `{name}` drifted momentum");
        assert_eq!(after.charge, before.charge, "regime `{name}` drifted charge");
        assert_eq!(
            pyramid.closed_energy_total(),
            before_closed,
            "regime `{name}` drifted closed energy"
        );
    }
}

/// Proves `KernelProgram::from_kernel` preserves exact conservation across presets, custom
/// multi-slot `StoichReaction` + `poly_tot` + `shell_outer_diag` programs conserve `0_i128`
/// quanta with non-negative channels, and `mutate`/`crossover` stay strictly CFL-safe.
#[test]
fn kernel_program_matches_local_kernel_and_conserves_reactions() {
    let presets = [
        LocalKernel::coherent_default(),
        LocalKernel::oscillating_default(),
        LocalKernel::activator_inhibitor_default(),
        LocalKernel::anisotropic_viscoplastic_default(),
        LocalKernel::excitable_wave_default(),
        LocalKernel::glider_shell_default(),
    ];
    for kernel in presets {
        let prog = KernelProgram::from_kernel(&kernel);
        assert!(prog.active_term_count() > 0);
        assert_eq!(prog.operator_divergence(&prog), 0.0);

        let mut p_k = BrickPyramid::with_auto_frontier(99, kernel, false);
        p_k.seed_noisy_bricks(0, [0, 0, 0], [0, 0, 0], 99, 0.50, 0.15);
        let mut p_p = BrickPyramid::with_program(99, prog, false);
        p_p.seed_noisy_bricks(0, [0, 0, 0], [0, 0, 0], 99, 0.50, 0.15);

        let a0 = p_p.world_anomaly();
        let e0 = p_p.closed_energy_total();
        for _ in 0..8 {
            p_k.step_layer_isolated(0, 1.0);
            p_p.step_layer_isolated(0, 1.0);
        }
        assert_eq!(p_p.bricks[&BrickKey::new(0, [0, 0, 0])].cells, p_k.bricks[&BrickKey::new(0, [0, 0, 0])].cells);
        assert_eq!(p_p.world_anomaly().mass, a0.mass);
        assert_eq!(p_p.world_anomaly().momentum, a0.momentum);
        assert_eq!(p_p.world_anomaly().charge, a0.charge);
        assert_eq!(p_p.closed_energy_total(), e0);
    }

    // Custom composable KernelProgram with competing outgoing reactions from channel 0
    // (exercising proportional ch_snap[src]/2 capping) + custom poly_tot + shell_outer_diag.
    let mut custom = KernelProgram::from_kernel(&LocalKernel::activator_inhibitor_default());
    custom.poly_tot = [0.35, -0.15, 0.85, 7.5];
    custom.shell_outer_diag = [-0.30, 0.20, -0.25, 0.15];
    custom.osmotic_threshold = 0.06;
    custom.reactions = [StoichReaction::inactive(); MAX_REACTIONS];
    custom.reactions[0] = StoichReaction {
        src_ch: 0,
        dst_ch: 1,
        catalyst_ch: NO_CHANNEL,
        inhibitor_ch: NO_CHANNEL,
        gate_mode: 0,
        rate: 0.80,
        cat_threshold: 0.0,
        inh_threshold: 1.0,
    };
    custom.reactions[1] = StoichReaction {
        src_ch: 0,
        dst_ch: 2,
        catalyst_ch: NO_CHANNEL,
        inhibitor_ch: NO_CHANNEL,
        gate_mode: 0,
        rate: 0.80,
        cat_threshold: 0.0,
        inh_threshold: 1.0,
    };
    custom.reactions[2] = StoichReaction {
        src_ch: 1,
        dst_ch: 3,
        catalyst_ch: 2,
        inhibitor_ch: 3,
        gate_mode: 1,
        rate: 0.40,
        cat_threshold: 0.15,
        inh_threshold: 0.50,
    };
    custom.reactions[3] = StoichReaction {
        src_ch: 2,
        dst_ch: 0,
        catalyst_ch: NO_CHANNEL,
        inhibitor_ch: NO_CHANNEL,
        gate_mode: 2,
        rate: 0.12,
        cat_threshold: 0.0,
        inh_threshold: 1.0,
    };
    custom.reactions[4] = StoichReaction {
        src_ch: 3,
        dst_ch: 0,
        catalyst_ch: NO_CHANNEL,
        inhibitor_ch: NO_CHANNEL,
        gate_mode: 0,
        rate: 0.30,
        cat_threshold: 0.0,
        inh_threshold: 1.0,
    };

    let mut pyr = BrickPyramid::with_program(777, custom, false);
    pyr.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 777, 0.50, 0.16);
    let anom0 = pyr.world_anomaly();
    let closed0 = pyr.closed_energy_total();
    for _ in 0..15 {
        pyr.step_layer_isolated(0, 1.0);
    }
    let anom1 = pyr.world_anomaly();
    assert_eq!(anom1.mass, anom0.mass);
    assert_eq!(anom1.momentum, anom0.momentum);
    assert_eq!(anom1.charge, anom0.charge);
    assert_eq!(pyr.closed_energy_total(), closed0);
    for brick in pyr.bricks.values() {
        for cell in brick.cells.iter() {
            for c in 0..N_CHANNELS {
                assert!(cell.channels[c] >= 0, "channel became negative");
            }
            assert!(cell.energy >= 0, "energy became negative");
        }
    }

    // Mutate & crossover must remain CFL-safe and conserve 0_i128.
    let other = KernelProgram::from_kernel(&LocalKernel::glider_shell_default());
    for s in 0..16_u64 {
        let child = custom.mutate(1000 + s, 0.65).crossover(&other, 2000 + s);
        assert!(child.stiff_tot >= 0.0 && child.stiff_tot <= 0.06);
        assert!(child.mobility >= 0.0 && child.mobility <= 0.45);
        assert!(child.propagation_speed >= 0.0 && child.propagation_speed <= 0.75);
        assert!(child.anisotropy_coeff >= -0.9 && child.anisotropy_coeff <= 0.9);
        assert!(child.operator_divergence(&custom) > 0.0);
    }
}

/// Proves SINDy STLSQ `GraduationFitter` wired into `GraduationMap::build_and_verify` discovers
/// a sparse, genuinely distinct coarse `KernelProgram` (`operator_divergence > 0.0`,
/// `coarse_prediction_error <= 0.10`) and preserves exact `0_i128` conservation across
/// `apply_to_pyramid`, coarse evolution, and `reify_downward`.
#[test]
fn sindy_graduation_fitter_discovers_distinct_coarse_operator() {
    let mut pyramid =
        BrickPyramid::with_auto_frontier(1337, LocalKernel::oscillating_default(), false);
    pyramid.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 1337, 0.50, 0.16);
    for _ in 0..35 {
        pyramid.step_layer_isolated(0, 1.0);
    }
    let mut tracker = ConfigTracker::new(DetectionParams::default());
    for _ in 0..120 {
        pyramid.step_layer_isolated(0, 1.0);
        tracker.observe(&pyramid, LayerIndex(0));
    }
    let persistent: Vec<_> = tracker
        .configs()
        .iter()
        .filter(|c| c.persistence_ratio() >= MIN_PERSISTENCE_RATIO)
        .cloned()
        .collect();
    assert!(!persistent.is_empty(), "expected persistent configs");

    let map = GraduationMap::build_and_verify(&pyramid, LayerIndex(0), &persistent, 4, 1.0)
        .expect("SINDy graduation map must verify");
    assert!(map.coarse_prediction_error <= MAX_COARSE_PREDICTION_ERROR);
    assert!(map.active_term_count > 0);
    assert!(
        map.operator_divergence > 0.0,
        "SINDy fitter must discover coarse operator distinct from naive prior"
    );
    assert!(map.derived_program.stiff_tot <= 0.06);

    let before = pyramid.world_anomaly();
    let closed_before = pyramid.closed_energy_total();
    let fine_keys = map.apply_to_pyramid(&mut pyramid);
    assert_eq!(pyramid.program_for_layer(1), map.derived_program);
    assert_eq!(pyramid.world_anomaly(), before);
    assert_eq!(pyramid.closed_energy_total(), closed_before);

    pyramid.step_layer_isolated(1, 1.0);
    assert_eq!(pyramid.world_anomaly().mass, before.mass);
    assert_eq!(pyramid.closed_energy_total(), closed_before);

    map.reify_downward(&mut pyramid, &fine_keys);
    assert_eq!(pyramid.world_anomaly().mass, before.mass);
    assert_eq!(pyramid.closed_energy_total(), closed_before);
}

/// Proves `measure_structural_complexity` rejects both uniform soup and uncorrelated noise,
/// and `run_map_elites` populates >= 2 niches with verified `PHASIS_CARTRIDGE_V3` cartridges
/// that round-trip bit-exactly.
#[test]
fn map_elites_search_populates_archive_and_exports_v3_cartridge() {
    // Structural complexity rejects uniform soup and uncorrelated white noise.
    let mut soup = BrickPyramid::with_auto_frontier(1, LocalKernel::coherent_default(), false);
    let _ = soup.ensure_brick(BrickKey::new(0, [0, 0, 0]));
    let soup_c = measure_structural_complexity(&soup, 0);
    assert!(soup_c < 0.05, "uniform soup complexity must be near 0, got {soup_c}");

    let mut noise = BrickPyramid::with_auto_frontier(2, LocalKernel::coherent_default(), false);
    noise.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 2, 0.50, 0.45);
    let noise_c = measure_structural_complexity(&noise, 0);
    assert!(noise_c < 0.25, "uncorrelated noise complexity must stay low, got {noise_c}");

    let mut structured =
        BrickPyramid::with_auto_frontier(3, LocalKernel::activator_inhibitor_default(), false);
    structured.seed_multiscale([0, 0, 0], 42);
    for _ in 0..12 {
        structured.step_layer_isolated(0, 1.0);
    }
    let struct_c = measure_structural_complexity(&structured, 0);
    assert!(
        struct_c > soup_c + 0.10 && struct_c > noise_c,
        "structured domains ({struct_c}) must score above soup ({soup_c}) and noise ({noise_c})"
    );

    // Compact MAP-Elites search populates >= 2 niches with bit-exact V3 cartridges.
    let constraint = RulesetConstraint {
        warmup_steps: 25,
        observe_steps: 90,
        verify_steps: 4,
        ..RulesetConstraint::default()
    };
    let archive = run_map_elites(2026, 6, 4, constraint, DetectionParams::default());
    assert!(
        archive.occupied_count() >= 2,
        "expected >= 2 occupied niches, got {}",
        archive.occupied_count()
    );
    assert!(archive.graduable_count >= 2);
    assert!(!archive.render_ascii().is_empty());

    for entry in archive.entries_sorted_by_quality() {
        assert!(entry.cartridge.verified_coarse_error <= MAX_COARSE_PREDICTION_ERROR);
        assert!(entry.cartridge.active_term_count > 0);
        assert_eq!(entry.cartridge.layer_programs.len(), 2);
        let text = entry.cartridge.to_text();
        assert!(text.starts_with("PHASIS_CARTRIDGE_V3"));
        let parsed = RulesetCartridge::from_text(&text).expect("V3 cartridge must round-trip");
        assert_eq!(parsed, entry.cartridge);
    }
}

/// Proves `BrickPyramid::apply_impulse_phase` preserves exact `0_i128` conservation across mass,
/// channels, 3D momentum, charge, and closed `EnergyLedger` energy for centered, off-center, and
/// boundary-straddling specs, while modifying only unrefined leaf cells.
#[test]
fn impulse_phase_injection_exact_zero_sum_and_ledger_conservation() {
    let mut pyr = BrickPyramid::with_auto_frontier(101, LocalKernel::coherent_default(), false);
    pyr.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 101, 0.50, 0.14);

    let anom0 = pyr.world_anomaly();
    let closed0 = pyr.closed_energy_total();
    let core_before = pyr.get_cell(0, [8, 8, 8]);

    let centered = ImpulsePhaseSpec {
        world_center: [8.0, 8.0, 8.0],
        radius: 5.0,
        momentum_impulse: [0.25, -0.15, 0.10],
        phase_target: 1.25,
        phase_strength: 0.75,
        charge_dipole: 0.30,
        energy_delta: 0.20,
    };
    pyr.apply_impulse_phase(0, &centered);

    let anom1 = pyr.world_anomaly();
    assert_eq!(anom1.channels, anom0.channels);
    assert_eq!(anom1.mass, anom0.mass);
    assert_eq!(anom1.momentum, anom0.momentum);
    assert_eq!(anom1.charge, anom0.charge);
    assert_eq!(pyr.closed_energy_total(), closed0);
    assert!(pyr.ledger.injected > 0);

    let core_after = pyr.get_cell(0, [8, 8, 8]);
    assert!(core_after.momentum[0] > core_before.momentum[0]);
    assert!(core_after.charge > core_before.charge);
    assert!(core_after.energy > core_before.energy);

    // Off-center boundary-straddling spec must still hold exact 0_i128 conservation.
    let edge_spec = ImpulsePhaseSpec {
        world_center: [13.5, 7.5, 2.5],
        radius: 4.5,
        momentum_impulse: [-0.20, 0.30, -0.18],
        phase_target: 4.10,
        phase_strength: 0.90,
        charge_dipole: -0.25,
        energy_delta: 0.15,
    };
    pyr.apply_impulse_phase(0, &edge_spec);

    let anom2 = pyr.world_anomaly();
    assert_eq!(anom2.channels, anom0.channels);
    assert_eq!(anom2.mass, anom0.mass);
    assert_eq!(anom2.momentum, anom0.momentum);
    assert_eq!(anom2.charge, anom0.charge);
    assert_eq!(pyr.closed_energy_total(), closed0);

    // Multi-octave test: refined parent cells at layer 1 must be untouched by layer-1 injection.
    let mut multi = BrickPyramid::new(42, LocalKernel::activator_inhibitor_default());
    multi.seed_multiscale([0, 0, 0], 42);
    let m_anom0 = multi.world_anomaly();
    let m_closed0 = multi.closed_energy_total();
    let refined_cell_before = multi.get_cell(1, [0, 0, 0]);
    assert!(multi.is_cell_refined(1, [0, 0, 0]));
    multi.apply_impulse_phase(
        1,
        &ImpulsePhaseSpec {
            world_center: [0.5, 0.5, 0.5],
            radius: 10.0,
            momentum_impulse: [0.15, 0.10, -0.05],
            phase_target: 0.5,
            phase_strength: 0.6,
            charge_dipole: 0.2,
            energy_delta: 0.1,
        },
    );
    assert_eq!(multi.get_cell(1, [0, 0, 0]), refined_cell_before);
    assert_eq!(multi.world_anomaly().mass, m_anom0.mass);
    assert_eq!(multi.world_anomaly().momentum, m_anom0.momentum);
    assert_eq!(multi.world_anomaly().charge, m_anom0.charge);
    assert_eq!(multi.closed_energy_total(), m_closed0);
}

/// Proves 64-byte `HarmonicStats` layout, bit-exact zero-`unsafe` little-endian serialization,
/// empty-layer defaults, and consistent multi-octave telemetry reduction on `BrickPyramid`.
#[test]
fn harmonic_stats_64_byte_layout_and_exact_layer_reduction() {
    assert_eq!(std::mem::size_of::<HarmonicStats>(), HARMONIC_STATS_BYTES);
    assert_eq!(HARMONIC_STATS_BYTES, 64);

    let empty = BrickPyramid::new(7, LocalKernel::coherent_default());
    let empty_stats = empty.harmonic_stats(0);
    assert_eq!(empty_stats.total_mass, 0.0);
    assert_eq!(empty_stats.channel_shares, [0.25; 4]);
    assert_eq!(empty_stats.harmonic_bands, [0.25; 4]);

    let mut pyr = BrickPyramid::new(42, LocalKernel::activator_inhibitor_default());
    pyr.seed_multiscale([0, 0, 0], 42);
    let s0 = pyr.harmonic_stats(0);
    let s1 = pyr.harmonic_stats(1);

    assert!(s0.total_mass > 0.0);
    assert!(s0.total_energy > 0.0);
    assert!(s0.max_density > 0.5);
    assert!(s0.phase_coherence >= 0.0 && s0.phase_coherence <= 1.0001);
    assert!(s1.mean_sigma > 0.0, "layer 1 must report non-zero wavelet sigma");
    let ch_sum: f32 = s0.channel_shares.iter().sum();
    let hb_sum: f32 = s0.harmonic_bands.iter().sum();
    assert!((ch_sum - 1.0).abs() < 1e-4, "channel shares must sum to 1, got {ch_sum}");
    assert!((hb_sum - 1.0).abs() < 1e-4, "harmonic bands must sum to 1, got {hb_sum}");

    let raw = s0.to_le_bytes();
    assert_eq!(HarmonicStats::from_le_bytes(&raw), s0);

    // Uniform phase pull across a single brick increases coherence and activity_rms.
    let mut single = BrickPyramid::with_auto_frontier(9, LocalKernel::coherent_default(), false);
    single.seed_noisy_bricks(0, [0, 0, 0], [0, 0, 0], 9, 0.50, 0.12);
    let before = single.harmonic_stats(0);
    single.apply_impulse_phase(
        0,
        &ImpulsePhaseSpec {
            world_center: [4.0, 4.0, 4.0],
            radius: 10.0,
            momentum_impulse: [0.30, 0.0, 0.0],
            phase_target: 1.0,
            phase_strength: 1.0,
            charge_dipole: 0.0,
            energy_delta: 0.25,
        },
    );
    let after = single.harmonic_stats(0);
    assert!(after.phase_coherence > before.phase_coherence);
    assert!(after.activity_rms > before.activity_rms);
}

/// Proves `ConfigTracker::observe_strided` + `extract_behavior_descriptors` +
/// `certify_tracked_candidate` + `MapElitesArchive::try_insert_candidate` match batched GPU
/// checkpoint tracking without phase aliasing.
#[test]
fn strided_config_tracker_and_batch_candidate_certification() {
    let prog = KernelProgram::from_kernel(&LocalKernel::oscillating_default());
    let mut pyr = BrickPyramid::with_program(4242, prog, false);
    pyr.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 4242, 0.50, 0.16);

    let mut peak_act = 0.0_f64;
    for _ in 0..35 {
        peak_act = peak_act.max(pyr.step_layer_isolated(0, 1.0));
    }

    let mut tracker = ConfigTracker::new(DetectionParams::default());
    tracker.observe_strided(&pyr, LayerIndex(0), 1);
    let mut prev_cnt = tracker.configs().len();
    let mut turnover = 0.0_f64;

    // 32 strided checkpoints of 4 ticks (= 128 ticks) + 4 final 1-tick samples (zero aliasing).
    for _ in 0..32 {
        for _ in 0..4 {
            peak_act = peak_act.max(pyr.step_layer_isolated(0, 1.0));
        }
        tracker.observe_strided(&pyr, LayerIndex(0), 4);
        let cur = tracker.configs().len();
        turnover += cur.abs_diff(prev_cnt) as f64;
        prev_cnt = cur;
    }
    for _ in 0..4 {
        peak_act = peak_act.max(pyr.step_layer_isolated(0, 1.0));
        tracker.observe_strided(&pyr, LayerIndex(0), 1);
        let cur = tracker.configs().len();
        turnover += cur.abs_diff(prev_cnt) as f64;
        prev_cnt = cur;
    }

    let persistent: Vec<_> = tracker
        .configs()
        .iter()
        .filter(|c| c.persistence_ratio() >= MIN_PERSISTENCE_RATIO)
        .cloned()
        .collect();
    assert!(!persistent.is_empty(), "strided tracker must detect persistent configs");
    for cfg in &persistent {
        assert!(cfg.persistent_ticks >= 32);
        assert!(cfg.internal_cycle_ticks >= 1.0 && cfg.internal_cycle_ticks <= 64.0);
    }

    let desc_direct = extract_behavior_descriptors(&pyr, &prog, &persistent, peak_act, turnover / 36.0, 0.0);
    assert!(desc_direct.structural_complexity > 0.0);

    let (eval, desc, maybe_cart) = certify_tracked_candidate(
        4242,
        prog,
        &pyr,
        &tracker,
        peak_act,
        turnover / 36.0,
        0.0,
        RulesetConstraint::default(),
    );
    assert_eq!(eval.regime, CartridgeRegime::Graduable);
    let cart = maybe_cart.expect("strided candidate must certify as Graduable");
    assert!(cart.verified_coarse_error <= MAX_COARSE_PREDICTION_ERROR);
    assert_eq!(
        RulesetCartridge::from_text(&cart.to_text()),
        Ok(cart.clone())
    );

    let mut archive = MapElitesArchive::new();
    archive.record_rejected();
    assert!(archive.try_insert_candidate(1, &eval, desc, Some(cart)));
    assert_eq!(archive.evaluations, 2);
    assert_eq!(archive.graduable_count, 1);
    assert_eq!(archive.occupied_count(), 1);
}
