//! Batched parallel GPU MAP-Elites rule-discovery CLI for Phasis.
//!
//! Usage:
//! `cargo run --release --bin gpu_map_elites -- [--batch 16] [--batches 3] [--seed 2026] [--out-dir <dir>]`

use std::path::PathBuf;
use std::time::Instant;

use phasis::{
    KernelProgram, LocalKernel, MapElitesArchive, RulesetConstraint, ARCHIVE_COMPLEXITY_BINS,
    ARCHIVE_MOTILITY_BINS,
};
use phasis_gpu::{init_headless, GpuBatchProbe};

struct Cli {
    batch: usize,
    batches: usize,
    seed: u64,
    out_dir: Option<PathBuf>,
}

fn parse_args() -> Result<Cli, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = Cli {
        batch: 16,
        batches: 3,
        seed: 2026,
        out_dir: None,
    };
    let mut i = 0;
    while i < args.len() {
        let next = |idx: usize, name: &str| -> Result<&str, String> {
            args.get(idx + 1)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match args[i].as_str() {
            "--batch" => {
                cfg.batch = next(i, "--batch")?
                    .parse()
                    .map_err(|e| format!("invalid --batch: {e}"))?;
                i += 2;
            }
            "--batches" => {
                cfg.batches = next(i, "--batches")?
                    .parse()
                    .map_err(|e| format!("invalid --batches: {e}"))?;
                i += 2;
            }
            "--seed" => {
                cfg.seed = next(i, "--seed")?
                    .parse()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
                i += 2;
            }
            "--out-dir" => {
                cfg.out_dir = Some(PathBuf::from(next(i, "--out-dir")?));
                i += 2;
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(cfg)
}

fn base_seed_programs() -> Vec<KernelProgram> {
    [
        LocalKernel::activator_inhibitor_default(),
        LocalKernel::anisotropic_viscoplastic_default(),
        LocalKernel::excitable_wave_default(),
        LocalKernel::glider_shell_default(),
        LocalKernel::coherent_default(),
        LocalKernel::oscillating_default(),
        LocalKernel::motile_default(),
        LocalKernel::dividing_default(),
    ]
    .iter()
    .map(KernelProgram::from_kernel)
    .collect()
}

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let gpu = pollster::block_on(init_headless()).expect("headless wgpu device");
    let batch_size = cfg.batch.clamp(1, 64);
    let mut probe = GpuBatchProbe::new(&gpu, batch_size);
    let mut archive = MapElitesArchive::new();
    let constraint = RulesetConstraint::default();
    let bases = base_seed_programs();

    let mut rng = cfg.seed;
    let t0 = Instant::now();
    println!(
        "Phasis Batched GPU MAP-Elites Search (batch={batch_size}, batches={}, seed={})",
        cfg.batches, cfg.seed
    );

    for batch_idx in 0..cfg.batches {
        let mut progs = Vec::with_capacity(batch_size);
        let mut seeds = Vec::with_capacity(batch_size);

        for slot in 0..batch_size {
            let s = splitmix64(&mut rng);
            let prog = if batch_idx == 0 && slot < bases.len() {
                bases[slot]
            } else {
                let elites = archive.entries_sorted_by_quality();
                if elites.len() >= 2 && (s & 1) == 0 {
                    let a = elites[(s as usize) % elites.len()].cartridge.layer_programs[0];
                    let b = elites[((s >> 8) as usize) % elites.len()]
                        .cartridge
                        .layer_programs[0];
                    a.crossover(&b, s).mutate(s ^ 0xa5a5_5a5a, 0.25)
                } else if !elites.is_empty() {
                    let a = elites[(s as usize) % elites.len()].cartridge.layer_programs[0];
                    a.mutate(s, 0.28)
                } else {
                    bases[(s as usize) % bases.len()].mutate(s, 0.30)
                }
            };
            progs.push(prog);
            seeds.push(cfg.seed.wrapping_add((batch_idx * batch_size + slot) as u64 * 13 + 7));
        }

        let (survivors, inserted) = probe.evaluate_batch_for_archive(
            &gpu,
            &mut archive,
            batch_idx,
            &progs,
            &seeds,
            constraint,
        );
        println!(
            "Batch {}/{}: gpu_survivors={survivors}/{batch_size}, archive_inserted={inserted}, occupied={}/36",
            batch_idx + 1,
            cfg.batches,
            archive.occupied_count()
        );
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let throughput = archive.evaluations as f64 / elapsed;

    println!("\nMAP-Elites 6x6 Archive (rows = complexity high->low, cols = motility 0.00..0.50)");
    print!("    ");
    for m in 0..ARCHIVE_MOTILITY_BINS {
        print!("   m{m}   ");
    }
    println!();
    for c in (0..ARCHIVE_COMPLEXITY_BINS).rev() {
        print!("c{c} |");
        for m in 0..ARCHIVE_MOTILITY_BINS {
            if let Some(entry) = &archive.cells[m][c] {
                print!(" {:5.1}  ", entry.quality);
            } else {
                print!("   .    ");
            }
        }
        println!("|");
    }
    println!(
        "Evaluated: {} | Graduable: {} | Occupied niches: {}/36 | Elapsed: {:.2}s ({:.2} candidates/sec)",
        archive.evaluations,
        archive.graduable_count,
        archive.occupied_count(),
        elapsed,
        throughput
    );

    if let Some(out_dir) = &cfg.out_dir {
        if let Err(e) = std::fs::create_dir_all(out_dir) {
            eprintln!("failed to create {}: {e}", out_dir.display());
            std::process::exit(1);
        }
        for (rank, entry) in archive.top_distinct_entries(4).iter().enumerate() {
            let name = format!("gpu_elite_{rank}.phasis");
            let path = out_dir.join(&name);
            std::fs::write(&path, entry.cartridge.to_text()).expect("write V3 cartridge");
            println!(
                "Exported {} (m{}_c{}, quality={:.2}, coarse_err={:.5}, op_div={:.4}, tail_act={:.2e}, recovery={:.3})",
                path.display(),
                entry.bin.0,
                entry.bin.1,
                entry.quality,
                entry.cartridge.verified_coarse_error,
                entry.cartridge.operator_divergence,
                entry.descriptors.tail_activity,
                entry.descriptors.recovery_score,
            );
        }
    }
}
