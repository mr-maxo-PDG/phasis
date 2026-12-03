//! Local MAP-Elites rule search CLI discovering novel graduable `KernelProgram`s
//! with empirical SINDy coarse operators and exporting verified `PHASIS_CARTRIDGE_V3` files.
//!
//! Usage:
//!   cargo run --release --example map_elites -- [--generations N] [--init M] [--seed S] [--out-dir <dir>]

use std::env;
use std::fs;
use std::path::PathBuf;

use phasis::{run_map_elites, DetectionParams, RulesetConstraint};

fn main() {
    let mut generations: usize = 24;
    let mut init_count: usize = 12;
    let mut seed: u64 = 2026;
    let mut out_dir: Option<PathBuf> = None;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--generations" => {
                if let Some(v) = args.get(i + 1) {
                    generations = v.parse().expect("--generations expects integer");
                    i += 2;
                } else {
                    panic!("--generations requires a value");
                }
            }
            "--init" => {
                if let Some(v) = args.get(i + 1) {
                    init_count = v.parse().expect("--init expects integer");
                    i += 2;
                } else {
                    panic!("--init requires a value");
                }
            }
            "--seed" => {
                if let Some(v) = args.get(i + 1) {
                    seed = v.parse().expect("--seed expects u64");
                    i += 2;
                } else {
                    panic!("--seed requires a value");
                }
            }
            "--out-dir" => {
                if let Some(v) = args.get(i + 1) {
                    out_dir = Some(PathBuf::from(v));
                    i += 2;
                } else {
                    panic!("--out-dir requires a directory path");
                }
            }
            other => {
                eprintln!(
                    "Unknown flag `{other}`. Usage: map_elites [--generations N] [--init M] [--seed S] [--out-dir <dir>]"
                );
                std::process::exit(2);
            }
        }
    }

    let constraint = RulesetConstraint::default();
    let detection = DetectionParams::default();

    println!(
        "Phasis Dynamic-Equilibrium MAP-Elites + SINDy Search (init={init_count}, generations={generations}, seed={seed})"
    );
    let archive = run_map_elites(seed, init_count, generations, constraint, detection);

    println!();
    print!("{}", archive.render_ascii());
    println!(
        "Evaluated: {} | Graduable: {} | Occupied niches: {}/36",
        archive.evaluations,
        archive.graduable_count,
        archive.occupied_count()
    );
    println!();
    println!(
        "{:<8} {:>7} {:>7} {:>7} {:>9} {:>6} {:>7} {:>8} {:>6} {:>7} {:>4}",
        "Niche", "Quality", "Motil", "Cmplx", "TailAct", "Recov", "Pers", "CoarseE", "Terms", "OpDiv", "Gen"
    );
    println!("{}", "-".repeat(88));

    let ranked = archive.entries_sorted_by_quality();
    for entry in &ranked {
        println!(
            "m{}_c{:<4} {:>7.2} {:>7.3} {:>7.3} {:>9.2e} {:>6.3} {:>7.1} {:>8.5} {:>6} {:>7.4} {:>4}",
            entry.bin.0,
            entry.bin.1,
            entry.quality,
            entry.descriptors.motility,
            entry.descriptors.structural_complexity,
            entry.descriptors.tail_activity,
            entry.descriptors.recovery_score,
            entry.cartridge.verified_persistence_ratio,
            entry.cartridge.verified_coarse_error,
            entry.cartridge.active_term_count,
            entry.cartridge.operator_divergence,
            entry.generation
        );
    }

    if let Some(dir) = out_dir {
        fs::create_dir_all(&dir).expect("create --out-dir");
        for (rank, entry) in ranked.iter().enumerate() {
            let fname = format!("niche_m{}_c{}_rank{:02}.phasis", entry.bin.0, entry.bin.1, rank + 1);
            let path = dir.join(fname);
            fs::write(&path, entry.cartridge.to_text()).expect("write .phasis cartridge");
        }

        let distinct = archive.top_distinct_entries(2);
        let labels = ["niche_a.phasis", "niche_b.phasis"];
        println!();
        for (idx, entry) in distinct.iter().enumerate() {
            let path = dir.join(labels[idx]);
            fs::write(&path, entry.cartridge.to_text()).expect("write distinct .phasis cartridge");
            println!(
                "Exported distinct elite {} (m{}_c{}, quality={:.2}, terms={}, op_div={:.4}, coarse_err={:.5}) -> {}",
                labels[idx],
                entry.bin.0,
                entry.bin.1,
                entry.quality,
                entry.cartridge.active_term_count,
                entry.cartridge.operator_divergence,
                entry.cartridge.verified_coarse_error,
                path.display()
            );
        }
    }
}
