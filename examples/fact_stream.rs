//! Zero-dependency symbolic grounding demo emitting live tick-stamped neutral entities,
//! topological/kinematic/flux/harmonic relations, identity lineage events, cross-octave `PartOf`,
//! and fitted empirical coarse laws via [`FactStream`].
//!
//! Usage:
//!   cargo run --release --example fact_stream -- [--steps 48] [--format datalog|jsonl|both] [--cartridge <path>]

use std::env;
use std::fs;
use std::path::PathBuf;

use phasis::{
    evaluate_cross_octave_part_of, fit_coarse_program, BrickKey, BrickPyramid, CellQuanta,
    ConfigTracker, DetectionParams, FactPayload, FactStream, HysteresisConfig, LayerIndex,
    LocalKernel, RelationAnalyzer, RelationParams, RulesetCartridge,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Datalog,
    Jsonl,
    Both,
}

fn main() {
    let mut steps: usize = 48;
    let mut format = OutputFormat::Datalog;
    let mut cartridge_path: Option<PathBuf> = None;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" => {
                if let Some(v) = args.get(i + 1) {
                    steps = v.parse().expect("--steps expects integer");
                    i += 2;
                } else {
                    panic!("--steps requires a value");
                }
            }
            "--format" => {
                if let Some(v) = args.get(i + 1) {
                    format = match v.as_str() {
                        "datalog" => OutputFormat::Datalog,
                        "jsonl" => OutputFormat::Jsonl,
                        "both" => OutputFormat::Both,
                        other => panic!("--format expects datalog|jsonl|both, got `{other}`"),
                    };
                    i += 2;
                } else {
                    panic!("--format requires a value");
                }
            }
            "--cartridge" => {
                if let Some(v) = args.get(i + 1) {
                    cartridge_path = Some(PathBuf::from(v));
                    i += 2;
                } else {
                    panic!("--cartridge requires a file path");
                }
            }
            other => {
                eprintln!(
                    "Unknown flag `{other}`. Usage: fact_stream [--steps N] [--format datalog|jsonl|both] [--cartridge <path>]"
                );
                std::process::exit(2);
            }
        }
    }

    let mut pyramid = if let Some(path) = cartridge_path {
        let text = fs::read_to_string(&path).expect("read cartridge file");
        let cart = RulesetCartridge::from_text(&text).expect("parse cartridge");
        let p0 = cart
            .layer_programs
            .first()
            .copied()
            .expect("cartridge contains base program");
        let mut pyr = BrickPyramid::with_program(cart.seed, p0, false);
        for (layer_idx, prog) in cart.layer_programs.iter().enumerate() {
            pyr.set_layer_program(layer_idx as u8, *prog);
        }
        pyr.seed_multiscale([0, 0, 0], cart.seed);
        pyr
    } else {
        let mut pyr = BrickPyramid::with_auto_frontier(2026, LocalKernel::dividing_default(), false);
        for bz in 0..=1_i64 {
            for by in 0..=1_i64 {
                for bx in 0..=1_i64 {
                    let _ = pyr.ensure_brick(BrickKey::new(0, [bx, by, bz]));
                }
            }
        }
        // Seed an elongating polarized core + a nearby orbiting companion to drive splits,
        // contacts, flux exchange, and cross-octave mereology within ~48 steps.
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
        // Materialize octave k = 1 parent brick via exact Haar graduation for cross-octave PartOf.
        let _ = pyr.ensure_brick(BrickKey::new(1, [0, 0, 0]));
        pyr
    };

    let mut tracker_k0 = ConfigTracker::new(DetectionParams::default());
    let mut tracker_k1 = ConfigTracker::new(DetectionParams::default());
    let mut rel_analyzer = RelationAnalyzer::new(RelationParams::default());
    let mut stream = FactStream::new(HysteresisConfig::default());

    let mut entity_asserts = 0usize;
    let mut entity_updates = 0usize;
    let mut entity_retracts = 0usize;
    let mut rel_asserts = 0usize;
    let mut rel_retracts = 0usize;
    let mut lineage_cnt = 0usize;
    let mut law_updates = 0usize;
    let mut probed_once = false;

    for tick in 1..=steps as u64 {
        pyramid.step_hierarchy(1.0);

        let cfgs_k0 = tracker_k0.observe(&pyramid, LayerIndex(0)).to_vec();
        // Run one localized perturbation-recovery check mid-rollout before draining lineage so
        // `ingest_step` runs strictly once per tick.
        if !probed_once
            && tick >= (steps as u64 / 2).max(12)
            && let Some(first) = cfgs_k0.first()
            && tracker_k0
                .probe_config_perturbation(&pyramid, first.id, 12, 1.0)
                .is_some()
        {
            probed_once = true;
        }
        let lin_k0 = tracker_k0.drain_lineage_events();
        let rels_k0 = rel_analyzer.evaluate_layer(&pyramid, LayerIndex(0), &cfgs_k0, 1, 1.0);
        stream.ingest_step(tick, 0, &cfgs_k0, &lin_k0, &rels_k0, 1);

        let cfgs_k1 = tracker_k1.observe(&pyramid, LayerIndex(1)).to_vec();
        let lin_k1 = tracker_k1.drain_lineage_events();
        let rels_k1 = rel_analyzer.evaluate_layer(&pyramid, LayerIndex(1), &cfgs_k1, 1, 1.0);
        stream.ingest_step(tick, 1, &cfgs_k1, &lin_k1, &rels_k1, 1);

        let part_of = evaluate_cross_octave_part_of(
            &cfgs_k0,
            &cfgs_k1,
            rel_analyzer.params.min_part_of_fraction,
        );
        stream.ingest_cross_octave(tick, &part_of, 1);

        // Periodically fit empirical coarse law for octave 1.
        if tick % 16 == 0 && !cfgs_k0.is_empty() {
            let (fitted, _terms, op_div) =
                fit_coarse_program(&pyramid, LayerIndex(0), &cfgs_k0, 5, 1.0);
            stream.notify_fitted_program(tick, 1, &fitted, 0.0, op_div);
        }

        for rec in stream.drain() {
            match &rec.payload {
                FactPayload::EntityAssert { .. } => entity_asserts += 1,
                FactPayload::EntityUpdate { .. } => entity_updates += 1,
                FactPayload::EntityRetract { .. } => entity_retracts += 1,
                FactPayload::RelationAssert { .. } => rel_asserts += 1,
                FactPayload::RelationRetract { .. } => rel_retracts += 1,
                FactPayload::Lineage(_) => lineage_cnt += 1,
                FactPayload::LayerLawUpdated { .. } => law_updates += 1,
            }
            match format {
                OutputFormat::Datalog => println!("{}", rec.to_datalog_fact()),
                OutputFormat::Jsonl => println!("{}", rec.to_json_line()),
                OutputFormat::Both => {
                    println!("{}", rec.to_datalog_fact());
                    println!("{}", rec.to_json_line());
                }
            }
        }
    }

    println!(
        "# summary steps={steps} entity_assert={entity_asserts} entity_update={entity_updates} entity_retract={entity_retracts} relation_assert={rel_asserts} relation_retract={rel_retracts} lineage={lineage_cnt} layer_law_updated={law_updates}"
    );
}
