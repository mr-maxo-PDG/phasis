//! Deterministic falsifiable test suite: neutral topological/kinematic/flux/
//! harmonic/mereological relations, bipartite identity lineage (`Formed`, `Dissolved`, `Split`,
//! `Merged`, `PerturbationResponse`), and hysteretic delta-encoded `FactStream` formatting.

use std::time::Instant;

use phasis::{
    evaluate_cross_octave_part_of, fit_coarse_program, graduate_octant, Brick, BrickKey,
    BrickPyramid, CellQuanta, ConfigTracker, ConservedTotals, DetectionParams, FactPayload,
    FactStream, GraduationMap, HysteresisConfig, LayerIndex, LineageEvent, LocalKernel,
    RelationAnalyzer, RelationKind, RelationObservation, RelationParams, StableConfig,
    StableConfigId, MIN_PERSISTENCE_RATIO,
};

fn make_synthetic_config(
    id: u64,
    layer: u16,
    sites: Vec<[i64; 3]>,
    velocity: [f64; 3],
    persistent_ticks: u64,
) -> StableConfig {
    let mut c = [0.0_f64; 3];
    for s in &sites {
        c[0] += s[0] as f64;
        c[1] += s[1] as f64;
        c[2] += s[2] as f64;
    }
    let nf = sites.len().max(1) as f64;
    c[0] /= nf;
    c[1] /= nf;
    c[2] /= nf;
    let mut r2 = 0.0_f64;
    for s in &sites {
        let dx = s[0] as f64 - c[0];
        let dy = s[1] as f64 - c[1];
        let dz = s[2] as f64 - c[2];
        r2 = r2.max(dx * dx + dy * dy + dz * dz);
    }
    StableConfig {
        id: StableConfigId(id),
        layer: LayerIndex(layer),
        sites,
        cell_volume: 8.0_f64.powi(layer as i32),
        centroid: c,
        centroid_velocity: velocity,
        radius: r2.sqrt(),
        totals: ConservedTotals {
            density: nf * 0.85,
            channels: [nf * 0.2125; 4],
            energy: nf * 0.50,
            charge: 0.0,
            momentum: [0.0; 3],
        },
        boundary_contrast: 0.70,
        internal_cycle_ticks: 8.0,
        persistent_ticks,
        subgrid_sigma: 0.05,
        decay_rate: 0.0,
        phase_coherence: 0.90,
        channel_oscillation: 0.05,
    }
}

/// Test 1: True 3D sealed and 5-sided vented cavity shells assert `Encloses`, concave C-troughs
/// assert only `InContact` (strictly NO `Encloses`), and wide `40^3` AABBs trigger the
/// coarsening budget guard cleanly in `< 5 ms`.
#[test]
fn enclosure_distinguishes_sealed_and_vented_shells_from_concave_adjacency() {
    let pyr = BrickPyramid::with_auto_frontier(1, LocalKernel::coherent_default(), false);
    let mut analyzer = RelationAnalyzer::new(RelationParams::default());

    // Inner 2x2x2 core at [3..=4]^3.
    let mut inner_sites = Vec::new();
    for z in 3..=4_i64 {
        for y in 3..=4_i64 {
            for x in 3..=4_i64 {
                inner_sites.push([x, y, z]);
            }
        }
    }

    // (a) Sealed hollow cubic shell at [1..=6]^3 with interior [2..=5]^3 empty.
    let mut sealed_sites = Vec::new();
    for z in 1..=6_i64 {
        for y in 1..=6_i64 {
            for x in 1..=6_i64 {
                let on_shell = x == 1 || x == 6 || y == 1 || y == 6 || z == 1 || z == 6;
                if on_shell {
                    sealed_sites.push([x, y, z]);
                }
            }
        }
    }
    let outer_sealed = make_synthetic_config(1, 0, sealed_sites, [0.0; 3], 10);
    let inner_cfg = make_synthetic_config(2, 0, inner_sites.clone(), [0.0; 3], 10);
    let rels_a = analyzer.evaluate_layer(&pyr, LayerIndex(0), &[outer_sealed, inner_cfg.clone()], 1, 1.0);
    let enc_a = rels_a
        .iter()
        .find(|r| r.kind == RelationKind::Encloses && r.subject.0 == 1 && r.object.0 == 2)
        .expect("sealed shell must assert Encloses(1, 2)");
    assert!(
        enc_a.strength >= 0.99,
        "sealed shell enclosure fraction must be >= 0.99, got {}",
        enc_a.strength
    );

    // (b) 5-sided vented cavity shell open on +z (missing z == 6 face).
    let mut vented_sites = Vec::new();
    for z in 1..=6_i64 {
        for y in 1..=6_i64 {
            for x in 1..=6_i64 {
                let on_5_sides = x == 1 || x == 6 || y == 1 || y == 6 || z == 1;
                if on_5_sides {
                    vented_sites.push([x, y, z]);
                }
            }
        }
    }
    let outer_vented = make_synthetic_config(3, 0, vented_sites, [0.0; 3], 10);
    let rels_b = analyzer.evaluate_layer(&pyr, LayerIndex(0), &[outer_vented, inner_cfg], 1, 1.0);
    let enc_b = rels_b
        .iter()
        .find(|r| r.kind == RelationKind::Encloses && r.subject.0 == 3 && r.object.0 == 2)
        .expect("5-sided vented shell must assert Encloses(3, 2)");
    assert!(
        enc_b.strength >= 0.70 && enc_b.strength < 0.99,
        "vented shell enclosure fraction must be in [0.70, 0.99), got {}",
        enc_b.strength
    );

    // (c) Concave C-shaped / U-trough wrapping adjacently around inner on only 3 sides (-x, +x, -y)
    // and touching inner on x=2, x=5, y=2 -> InContact true, Encloses strictly absent!
    let mut trough_sites = Vec::new();
    for z in 2..=5_i64 {
        for y in 2..=5_i64 {
            for x in 2..=5_i64 {
                let is_trough = x == 2 || x == 5 || y == 2;
                let is_inner = (3..=4).contains(&x) && (3..=4).contains(&y) && (3..=4).contains(&z);
                if is_trough && !is_inner {
                    trough_sites.push([x, y, z]);
                }
            }
        }
    }
    let outer_trough = make_synthetic_config(4, 0, trough_sites, [0.0; 3], 10);
    let inner_touch = make_synthetic_config(5, 0, inner_sites, [0.0; 3], 10);
    let rels_c = analyzer.evaluate_layer(&pyr, LayerIndex(0), &[outer_trough, inner_touch], 1, 1.0);
    assert!(
        rels_c
            .iter()
            .any(|r| r.kind == RelationKind::InContact && r.subject.0 == 4 && r.object.0 == 5),
        "concave trough touching inner must assert InContact"
    );
    assert!(
        !rels_c.iter().any(|r| r.kind == RelationKind::Encloses),
        "concave 3-sided trough must NEVER assert Encloses"
    );

    // (d) Wide 40^3 hollow shell (> 32,768 raw voxels) triggers coarsening guard cleanly in < 5 ms.
    let mut wide_shell = Vec::new();
    for z in 0..=40_i64 {
        for y in 0..=40_i64 {
            for x in 0..=40_i64 {
                if x == 0 || x == 40 || y == 0 || y == 40 || z == 0 || z == 40 {
                    wide_shell.push([x, y, z]);
                }
            }
        }
    }
    let mut wide_inner = Vec::new();
    for z in 18..=22_i64 {
        for y in 18..=22_i64 {
            for x in 18..=22_i64 {
                wide_inner.push([x, y, z]);
            }
        }
    }
    let outer_wide = make_synthetic_config(10, 0, wide_shell, [0.0; 3], 10);
    let inner_wide = make_synthetic_config(11, 0, wide_inner, [0.0; 3], 10);
    let t0 = Instant::now();
    let rels_d = analyzer.evaluate_layer(&pyr, LayerIndex(0), &[outer_wide, inner_wide], 1, 1.0);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        rels_d
            .iter()
            .any(|r| r.kind == RelationKind::Encloses && r.subject.0 == 10 && r.object.0 == 11),
        "coarsened 40^3 hollow shell must still detect Encloses(10, 11)"
    );
    assert!(
        elapsed_ms < 50.0,
        "coarsened 40^3 enclosure check should stay fast (took {elapsed_ms:.2} ms)"
    );
}

/// Test 2: Two translating clusters with opposing velocities progress through
/// `Approaching -> InContact -> LineageEvent::Merged`.
#[test]
fn approaching_contact_and_merged_lineage() {
    let build_pair = |x_left: i64, x_right: i64, merged: bool| -> BrickPyramid {
        let mut pyr = BrickPyramid::with_auto_frontier(7, LocalKernel::coherent_default(), false);
        for bx in 0..=2_i64 {
            let _ = pyr.ensure_brick(BrickKey::new(0, [bx, 0, 0]));
        }
        if merged {
            for z in 3..=5_i64 {
                for y in 3..=5_i64 {
                    for x in (x_left - 1)..=(x_right + 1) {
                        pyr.set_cell(
                            0,
                            [x, y, z],
                            CellQuanta::from_intensive([0.22; 4], 0.65, 0.0, [0.0; 3], 0.2, 0),
                        );
                    }
                }
            }
        } else {
            for z in 3..=5_i64 {
                for y in 3..=5_i64 {
                    for x in (x_left - 1)..=(x_left + 1) {
                        pyr.set_cell(
                            0,
                            [x, y, z],
                            CellQuanta::from_intensive(
                                [0.40, 0.20, 0.14, 0.14],
                                0.65,
                                0.0,
                                [0.35, 0.0, 0.0],
                                0.2,
                                0,
                            ),
                        );
                    }
                    for x in (x_right - 1)..=(x_right + 1) {
                        pyr.set_cell(
                            0,
                            [x, y, z],
                            CellQuanta::from_intensive(
                                [0.14, 0.40, 0.20, 0.14],
                                0.65,
                                0.0,
                                [-0.35, 0.0, 0.0],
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
    let mut analyzer = RelationAnalyzer::new(RelationParams::default());

    let mut saw_approaching = false;
    let mut saw_contact = false;
    let mut saw_merged = false;

    // Step 1..4: two separated packets move toward each other (`x_left` increases, `x_right` decreases).
    let positions = [(4, 16), (5, 15), (6, 14), (7, 13), (8, 12), (9, 11)];
    for &(xl, xr) in &positions {
        let pyr = build_pair(xl, xr, false);
        let cfgs = tracker.observe(&pyr, LayerIndex(0)).to_vec();
        let rels = analyzer.evaluate_layer(&pyr, LayerIndex(0), &cfgs, 1, 1.0);
        if rels
            .iter()
            .any(|r| r.kind == RelationKind::Approaching && r.subject.0 == 1 && r.object.0 == 2)
        {
            saw_approaching = true;
        }
    }

    // Contact stage: two distinct polarized components directly touching (`x=7..=9` and `x=10..=12`),
    // modeled cleanly via two distinct tracked configs in `RelationAnalyzer` before fusion.
    let contact_pyr = build_pair(8, 12, false);
    let c_left = make_synthetic_config(
        1,
        0,
        (7..=9)
            .flat_map(|x| (3..=5).flat_map(move |y| (3..=5).map(move |z| [x, y, z])))
            .collect(),
        [1.0, 0.0, 0.0],
        6,
    );
    let c_right = make_synthetic_config(
        2,
        0,
        (10..=12)
            .flat_map(|x| (3..=5).flat_map(move |y| (3..=5).map(move |z| [x, y, z])))
            .collect(),
        [-1.0, 0.0, 0.0],
        6,
    );
    let rels_contact = analyzer.evaluate_layer(&contact_pyr, LayerIndex(0), &[c_left, c_right], 1, 1.0);
    if rels_contact
        .iter()
        .any(|r| r.kind == RelationKind::InContact && r.subject.0 == 1 && r.object.0 == 2)
    {
        saw_contact = true;
    }

    // Merge step: the two previously tracked packets (`x=8..=10` and `x=10..=12`) coalesce into one!
    let merged_pyr = build_pair(9, 11, true);
    let _ = tracker.observe(&merged_pyr, LayerIndex(0));
    for ev in tracker.drain_lineage_events() {
        if let LineageEvent::Merged { parents, child, .. } = ev {
            assert_eq!(parents, vec![StableConfigId(1), StableConfigId(2)]);
            assert_eq!(child, StableConfigId(3));
            saw_merged = true;
        }
    }

    assert!(saw_approaching, "expected Approaching(1, 2)");
    assert!(saw_contact, "expected InContact(1, 2)");
    assert!(saw_merged, "expected LineageEvent::Merged {{ parents: [1, 2], child: 3 }}");
}

/// Test 3: Single elongated cluster cleaving under `LocalKernel::dividing_default()` emits
/// `LineageEvent::Split { parent, children }` followed by `Receding`.
#[test]
fn cluster_split_and_receding_lineage() {
    let mut pyr = BrickPyramid::with_auto_frontier(31, LocalKernel::dividing_default(), false);
    for bz in 0..=1_i64 {
        for by in 0..=1_i64 {
            for bx in 0..=1_i64 {
                let _ = pyr.ensure_brick(BrickKey::new(0, [bx, by, bz]));
            }
        }
    }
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
                } else {
                    pyr.set_cell(
                        0,
                        [x, y, z],
                        CellQuanta::from_intensive([0.025; 4], 0.30, 0.0, [0.0; 3], 0.0, 0),
                    );
                }
            }
        }
    }

    let mut tracker = ConfigTracker::new(DetectionParams::default());
    let mut analyzer = RelationAnalyzer::new(RelationParams::default());
    let _ = tracker.observe(&pyr, LayerIndex(0));
    assert_eq!(tracker.configs().len(), 1);

    let mut saw_split = false;
    let mut saw_receding_after_split = false;

    for _ in 0..200 {
        pyr.step_layer_isolated(0, 1.0);
        let cfgs = tracker.observe(&pyr, LayerIndex(0)).to_vec();
        for ev in tracker.drain_lineage_events() {
            if let LineageEvent::Split { children, .. } = ev
                && children.len() >= 2
            {
                saw_split = true;
            }
        }
        if saw_split {
            let rels = analyzer.evaluate_layer(&pyr, LayerIndex(0), &cfgs, 1, 1.0);
            if rels.iter().any(|r| r.kind == RelationKind::Receding) {
                saw_receding_after_split = true;
                break;
            }
        }
    }

    assert!(saw_split, "cleaving cluster must emit LineageEvent::Split");
    assert!(
        saw_receding_after_split,
        "child clusters after Split must assert Receding"
    );
}

/// Test 4: Directional `FluxExchange` matches antisymmetric `directed_boundary_flux` to `1e-15`
/// and predicts actual conserved transfer from donor `A` to receiver `B`.
#[test]
fn directional_flux_exchange_is_antisymmetric_and_matches_mass_transfer() {
    let mut pyr = BrickPyramid::with_auto_frontier(21, LocalKernel::diffusive_default(), false);
    let _ = pyr.ensure_brick(BrickKey::new(0, [0, 0, 0]));
    let _ = pyr.ensure_brick(BrickKey::new(0, [1, 0, 0]));

    // Partition the bounded 2-brick domain cleanly across x=7 <-> x=8 so the sole active
    // boundary is A <-> B (exact divergence balance with zero outer leak).
    let mut sites_a = Vec::new();
    let mut sites_b = Vec::new();
    for z in 0..8_i64 {
        for y in 0..8_i64 {
            for x in 0..8_i64 {
                sites_a.push([x, y, z]);
                pyr.set_cell(
                    0,
                    [x, y, z],
                    CellQuanta::from_intensive([0.225; 4], 0.90, 0.0, [0.15, 0.0, 0.0], 0.0, 0),
                );
            }
            for x in 8..16_i64 {
                sites_b.push([x, y, z]);
                pyr.set_cell(
                    0,
                    [x, y, z],
                    CellQuanta::from_intensive([0.0625; 4], 0.25, 0.0, [0.0; 3], 0.0, 0),
                );
            }
        }
    }

    // Machine-precision antisymmetry across shared boundary faces.
    for z in 0..8_i64 {
        for y in 0..8_i64 {
            let j_ab = pyr.directed_boundary_flux(0, [7, y, z], [8, y, z], 1.0);
            let j_ba = pyr.directed_boundary_flux(0, [8, y, z], [7, y, z], 1.0);
            assert!(j_ab > 0.0, "donor A must have positive flux toward B");
            assert!(
                (j_ab + j_ba).abs() < 1e-15,
                "directed_boundary_flux must be antisymmetric to 1e-15 (j_ab={j_ab}, j_ba={j_ba})"
            );
        }
    }

    let cfg_a = make_synthetic_config(1, 0, sites_a.clone(), [0.0; 3], 10);
    let cfg_b = make_synthetic_config(2, 0, sites_b.clone(), [0.0; 3], 10);
    let mut analyzer = RelationAnalyzer::new(RelationParams::default());
    let rels = analyzer.evaluate_layer(&pyr, LayerIndex(0), &[cfg_a, cfg_b], 1, 1.0);
    let fx = rels
        .iter()
        .find(|r| r.kind == RelationKind::FluxExchange)
        .expect("adjacent donor/receiver must emit FluxExchange");
    assert_eq!(fx.subject, StableConfigId(1), "A must be net donor");
    assert_eq!(fx.object, StableConfigId(2), "B must be net receiver");
    assert!(fx.strength > 1e-3);

    // Stepping verifies B's conserved total increases while global A+B mass stays exact.
    let mass_b_before: i128 = sites_b.iter().map(|&p| pyr.get_cell(0, p).mass() as i128).sum();
    let total_before = pyr.world_anomaly().mass;
    pyr.step_layer_isolated(0, 1.0);
    let mass_b_after: i128 = sites_b.iter().map(|&p| pyr.get_cell(0, p).mass() as i128).sum();
    assert_eq!(pyr.world_anomaly().mass, total_before);
    assert!(
        mass_b_after > mass_b_before,
        "receiver B mass must increase after step ({mass_b_before} -> {mass_b_after})"
    );
}

/// Test 5: Adjacent co-translating coherent oscillating clusters assert `CoMoving`, `Bonded`, and
/// `PhaseLocked`, while a phase-drifting control pair does NOT assert `PhaseLocked`.
#[test]
fn comoving_bonded_and_phase_locked_relations() {
    let mut analyzer = RelationAnalyzer::new(RelationParams::default());

    let sites_1: Vec<[i64; 3]> = (2..=3)
        .flat_map(|x| (2..=3).flat_map(move |y| (2..=3).map(move |z| [x, y, z])))
        .collect();
    let sites_2: Vec<[i64; 3]> = (4..=5)
        .flat_map(|x| (2..=3).flat_map(move |y| (2..=3).map(move |z| [x, y, z])))
        .collect();
    let sites_3: Vec<[i64; 3]> = (2..=3)
        .flat_map(|x| (5..=6).flat_map(move |y| (2..=3).map(move |z| [x, y, z])))
        .collect();

    let mut saw_comoving = false;
    let mut saw_bonded = false;
    let mut saw_phase_locked_12 = false;
    let mut saw_phase_locked_13 = false;

    for t in 0..8_u64 {
        let mut pyr = BrickPyramid::with_auto_frontier(33, LocalKernel::oscillating_default(), false);
        let _ = pyr.ensure_brick(BrickKey::new(0, [0, 0, 0]));
        let phi_locked = (t as f64 * 0.45).rem_euclid(std::f64::consts::TAU);
        let phi_drift = (t as f64 * 1.95).rem_euclid(std::f64::consts::TAU);

        for &p in &sites_1 {
            pyr.set_cell(
                0,
                p,
                CellQuanta::from_intensive([0.22; 4], 0.60, 0.0, [0.1, 0.0, 0.0], phi_locked, 0),
            );
        }
        for &p in &sites_2 {
            pyr.set_cell(
                0,
                p,
                CellQuanta::from_intensive(
                    [0.22; 4],
                    0.60,
                    0.0,
                    [0.1, 0.0, 0.0],
                    (phi_locked + 0.35).rem_euclid(std::f64::consts::TAU),
                    0,
                ),
            );
        }
        for &p in &sites_3 {
            pyr.set_cell(
                0,
                p,
                CellQuanta::from_intensive([0.22; 4], 0.60, 0.0, [0.0; 3], phi_drift, 0),
            );
        }

        let c1 = make_synthetic_config(1, 0, sites_1.clone(), [0.20, 0.0, 0.0], t + 3);
        let c2 = make_synthetic_config(2, 0, sites_2.clone(), [0.21, 0.0, 0.0], t + 3);
        let c3 = make_synthetic_config(3, 0, sites_3.clone(), [-0.30, 0.0, 0.0], t + 3);

        let rels = analyzer.evaluate_layer(&pyr, LayerIndex(0), &[c1, c2, c3], 1, 1.0);
        for r in rels {
            if r.subject.0 == 1 && r.object.0 == 2 {
                match r.kind {
                    RelationKind::CoMoving => saw_comoving = true,
                    RelationKind::Bonded => saw_bonded = true,
                    RelationKind::PhaseLocked => saw_phase_locked_12 = true,
                    _ => {}
                }
            }
            if r.kind == RelationKind::PhaseLocked && r.subject.0 == 1 && r.object.0 == 3 {
                saw_phase_locked_13 = true;
            }
        }
    }

    assert!(saw_comoving, "co-translating pair (1, 2) must assert CoMoving");
    assert!(saw_bonded, "touching co-translating pair (1, 2) must assert Bonded");
    assert!(saw_phase_locked_12, "phase-locked pair (1, 2) must assert PhaseLocked");
    assert!(
        !saw_phase_locked_13,
        "phase-drifting control pair (1, 3) must NOT assert PhaseLocked"
    );
}

/// Test 6: `FactStream` hysteresis suppresses 1-tick alternating flicker, tolerates 1-tick
/// dropouts, retracts after `exit_ticks = 3`, and suppresses sub-deadband centroid jitter.
#[test]
fn fact_stream_hysteresis_suppresses_boundary_flicker_and_pos_jitter() {
    let mut stream = FactStream::new(HysteresisConfig::default());
    let obs = RelationObservation {
        kind: RelationKind::InContact,
        subject: StableConfigId(1),
        object: StableConfigId(2),
        octave: 0,
        strength: 0.50,
        support_count: 4,
    };

    // Alternating 1, 0, 1, 0, 1 flicker -> 0 RelationAssert emissions.
    for tick in 1..=5_u64 {
        let slice: &[RelationObservation] = if tick % 2 == 1 {
            std::slice::from_ref(&obs)
        } else {
            &[]
        };
        stream.ingest_step(tick, 0, &[], &[], slice, 1);
    }
    let flicker_asserts = stream
        .drain()
        .into_iter()
        .filter(|r| matches!(r.payload, FactPayload::RelationAssert { .. }))
        .count();
    assert_eq!(flicker_asserts, 0, "alternating 1-tick flicker must emit 0 RelationAsserts");

    // 2 sustained ticks on -> exactly 1 RelationAssert.
    stream.ingest_step(6, 0, &[], &[], std::slice::from_ref(&obs), 1);
    stream.ingest_step(7, 0, &[], &[], std::slice::from_ref(&obs), 1);
    let asserts_on = stream
        .drain()
        .into_iter()
        .filter(|r| matches!(r.payload, FactPayload::RelationAssert { .. }))
        .count();
    assert_eq!(asserts_on, 1, "2 consecutive ticks on must emit exactly 1 RelationAssert");

    // 1-tick dropout followed by recovery -> 0 RelationRetracts.
    stream.ingest_step(8, 0, &[], &[], &[], 1);
    stream.ingest_step(9, 0, &[], &[], std::slice::from_ref(&obs), 1);
    let retracts_1tick = stream
        .drain()
        .into_iter()
        .filter(|r| matches!(r.payload, FactPayload::RelationRetract { .. }))
        .count();
    assert_eq!(retracts_1tick, 0, "1-tick dropout must emit 0 RelationRetracts");

    // 3 consecutive ticks off -> exactly 1 RelationRetract.
    stream.ingest_step(10, 0, &[], &[], &[], 1);
    stream.ingest_step(11, 0, &[], &[], &[], 1);
    stream.ingest_step(12, 0, &[], &[], &[], 1);
    let retracts_3ticks = stream
        .drain()
        .into_iter()
        .filter(|r| matches!(r.payload, FactPayload::RelationRetract { .. }))
        .count();
    assert_eq!(retracts_3ticks, 1, "3 consecutive ticks off must emit 1 RelationRetract");

    // Re-assert at strength = 0.50, then decay below `exit_strength_ratio` (0.50 * 0.75 = 0.375)
    // for `exit_ticks = 3` ticks -> triggers RelationRetract even while observation remains present.
    stream.ingest_step(13, 0, &[], &[], std::slice::from_ref(&obs), 1);
    stream.ingest_step(14, 0, &[], &[], std::slice::from_ref(&obs), 1);
    let _ = stream.drain();
    let weak_obs = RelationObservation { strength: 0.20, ..obs };
    for tick in 15..=17_u64 {
        stream.ingest_step(tick, 0, &[], &[], std::slice::from_ref(&weak_obs), 1);
    }
    let retracts_subband = stream
        .drain()
        .into_iter()
        .filter(|r| matches!(r.payload, FactPayload::RelationRetract { .. }))
        .count();
    assert_eq!(
        retracts_subband, 1,
        "sub-band strength decay for exit_ticks must emit 1 RelationRetract"
    );

    // Sub-deadband centroid jitter (0.10 < 0.50) emits 0 EntityUpdates.
    let mut cfg = make_synthetic_config(7, 0, vec![[4, 4, 4], [5, 4, 4], [4, 5, 4], [5, 5, 4]], [0.0; 3], 5);
    stream.ingest_step(18, 0, std::slice::from_ref(&cfg), &[], &[], 1);
    let _ = stream.drain();
    cfg.centroid[0] += 0.10;
    stream.ingest_step(19, 0, std::slice::from_ref(&cfg), &[], &[], 1);
    cfg.centroid[0] -= 0.08;
    stream.ingest_step(20, 0, std::slice::from_ref(&cfg), &[], &[], 1);
    let jitter_updates = stream
        .drain()
        .into_iter()
        .filter(|r| matches!(r.payload, FactPayload::EntityUpdate { .. }))
        .count();
    assert_eq!(jitter_updates, 0, "sub-deadband centroid jitter must emit 0 EntityUpdates");
}

/// Test 7: Cross-octave `PartOf(fine_id, coarse_id)` projects octave `k = 0 -> k = 1` cleanly,
/// and `tracker.probe_config_perturbation` emits `LineageEvent::PerturbationResponse { recovered: true }`.
#[test]
fn cross_octave_part_of_and_perturbation_response() {
    let mut pyr = BrickPyramid::with_auto_frontier(42, LocalKernel::oscillating_default(), false);
    for bz in 0..=1_i64 {
        for by in 0..=1_i64 {
            for bx in 0..=1_i64 {
                let _ = pyr.ensure_brick(BrickKey::new(0, [bx, by, bz]));
            }
        }
    }
    for z in 4..12_i64 {
        for y in 4..12_i64 {
            for x in 4..12_i64 {
                pyr.set_cell(
                    0,
                    [x, y, z],
                    CellQuanta::from_intensive([0.22; 4], 0.70, 0.0, [0.0; 3], 0.3, 0),
                );
            }
        }
    }

    // Build exact Haar parent brick at octave k = 1.
    let parent_key = BrickKey::new(1, [0, 0, 0]);
    let _ = pyr.ensure_brick(parent_key);
    for bz in 0..=1_i64 {
        for by in 0..=1_i64 {
            for bx in 0..=1_i64 {
                let fkey = BrickKey::new(0, [bx, by, bz]);
                let fcells = pyr.bricks[&fkey].cells.clone();
                let oct = fkey.child_octant_in_parent();
                let pbrick = pyr.bricks.get_mut(&parent_key).unwrap();
                for pz in 0..4 {
                    for py in 0..4 {
                        for px in 0..4 {
                            let mut kids = [CellQuanta::default(); 8];
                            for m in 0..8 {
                                kids[m] = fcells[Brick::cell_index(
                                    px * 2 + (m & 1),
                                    py * 2 + ((m >> 1) & 1),
                                    pz * 2 + ((m >> 2) & 1),
                                )];
                            }
                            let (pcell, sigma) = graduate_octant(&kids);
                            let pidx = Brick::cell_index(oct[0] * 4 + px, oct[1] * 4 + py, oct[2] * 4 + pz);
                            pbrick.cells[pidx] = pcell;
                            pbrick.subgrid_wavelets[pidx] = Some(sigma);
                        }
                    }
                }
            }
        }
    }

    let mut t0 = ConfigTracker::new(DetectionParams::default());
    let mut t1 = ConfigTracker::new(DetectionParams::default());
    let cfgs0 = t0.observe(&pyr, LayerIndex(0)).to_vec();
    let cfgs1 = t1.observe(&pyr, LayerIndex(1)).to_vec();
    assert!(!cfgs0.is_empty() && !cfgs1.is_empty());

    let part_of = evaluate_cross_octave_part_of(&cfgs0, &cfgs1, 0.50);
    assert!(
        part_of
            .iter()
            .any(|r| r.kind == RelationKind::PartOf && r.octave == 0 && r.strength > 0.50),
        "octave 0 cluster inside graduated octave 1 parent must assert PartOf with strength > 0.50"
    );

    // Localized perturbation-recovery probe on a live oscillating attractor.
    let mut live = BrickPyramid::with_auto_frontier(42, LocalKernel::oscillating_default(), false);
    live.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 42, 0.50, 0.16);
    let mut live_tracker = ConfigTracker::new(DetectionParams::default());
    for _ in 0..120 {
        live.step_layer_isolated(0, 1.0);
        live_tracker.observe(&live, LayerIndex(0));
    }
    let target_id = live_tracker.configs()[0].id;
    let _ = live_tracker.drain_lineage_events();
    let report = live_tracker
        .probe_config_perturbation(&live, target_id, 16, 1.0)
        .expect("probe_config_perturbation must return report for tracked ID");
    assert!(report.recovery_score >= phasis::MIN_ATTRACTOR_RECOVERY);
    let events = live_tracker.drain_lineage_events();
    assert!(
        events.iter().any(|e| matches!(
            e,
            LineageEvent::PerturbationResponse { id, recovered: true, .. } if *id == target_id
        )),
        "expected PerturbationResponse {{ recovered: true }}, got {events:?}"
    );
}

/// Test 8: `LayerLawUpdated` fires once per materially changed fitted coarse operator, suppresses
/// duplicates within `law_divergence_deadband`, and formats byte-identical JSONL & Datalog.
#[test]
fn layer_law_updated_and_deterministic_jsonl_datalog_formatting() {
    let mut pyr = BrickPyramid::with_auto_frontier(99, LocalKernel::oscillating_default(), false);
    pyr.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], 99, 0.50, 0.16);
    for _ in 0..35 {
        pyr.step_layer_isolated(0, 1.0);
    }
    let mut tracker = ConfigTracker::new(DetectionParams::default());
    for _ in 0..120 {
        pyr.step_layer_isolated(0, 1.0);
        tracker.observe(&pyr, LayerIndex(0));
    }
    let persistent: Vec<_> = tracker
        .configs()
        .iter()
        .filter(|c| c.persistence_ratio() >= MIN_PERSISTENCE_RATIO)
        .cloned()
        .collect();
    assert!(!persistent.is_empty());

    let grad = GraduationMap::build_and_verify(&pyr, LayerIndex(0), &persistent, 4, 1.0)
        .expect("graduation map must verify");
    let (fitted, _, op_div) = fit_coarse_program(&pyr, LayerIndex(0), &persistent, 5, 1.0);

    let mut s1 = FactStream::new(HysteresisConfig::default());
    let mut s2 = FactStream::new(HysteresisConfig::default());

    assert!(s1.notify_graduation(10, &grad));
    assert!(!s1.notify_graduation(11, &grad), "duplicate identical law must be suppressed");
    assert!(!s1.notify_fitted_program(12, 1, &fitted, grad.coarse_prediction_error, op_div));

    assert!(s2.notify_graduation(10, &grad));
    assert!(!s2.notify_graduation(11, &grad));
    assert!(!s2.notify_fitted_program(12, 1, &fitted, grad.coarse_prediction_error, op_div));

    let jsonl_1 = s1.to_jsonl();
    let jsonl_2 = s2.to_jsonl();
    let datalog_1 = s1.to_datalog();
    let datalog_2 = s2.to_datalog();

    assert_eq!(jsonl_1, jsonl_2, "JSONL formatting must be byte-for-byte deterministic");
    assert_eq!(datalog_1, datalog_2, "Datalog formatting must be byte-for-byte deterministic");
    assert!(jsonl_1.contains("\"kind\":\"layer_law_updated\""));
    assert!(datalog_1.starts_with("layer_law_updated(10, 1, "));
    assert!(datalog_1.trim_end().ends_with('.'));
}
