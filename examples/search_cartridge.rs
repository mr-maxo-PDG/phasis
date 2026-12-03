//! Zero-dependency CLI ruleset search and cartridge round-trip verification example.
//!
//! Usage:
//!   cargo run --release --example search_cartridge [-- --out path/to/cartridge.txt]

use std::env;
use std::fs;
use std::process;

use phasis::{
    evaluate_ruleset, CartridgeRegime, DetectionParams, LocalKernel, RulesetCartridge,
    RulesetConstraint, N_CHANNELS,
};

struct Candidate {
    name: String,
    seed: u64,
    kernel: LocalKernel,
}

fn next_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn mutate_kernel(base: LocalKernel, state: &mut u64, scale: f64) -> LocalKernel {
    let mut k = base;
    let mut jitter = |v: f64, lo: f64, hi: f64| -> f64 {
        let f = 1.0 + (next_unit(state) * 2.0 - 1.0) * scale;
        (v * f).clamp(lo, hi)
    };
    k.mobility = jitter(k.mobility, 0.05, 0.50);
    k.cohesion = jitter(k.cohesion, 4.0, 14.0);
    k.interface_stiffness = jitter(k.interface_stiffness, 0.02, 0.06);
    k.phase_coupling = jitter(k.phase_coupling, 0.4, 3.0);
    for c in 0..N_CHANNELS {
        k.channel_cohesion[c] = jitter(k.channel_cohesion[c], 0.0, 20.0);
        for d in 0..N_CHANNELS {
            if c != d && k.cross_potential[c][d] != 0.0 {
                k.cross_potential[c][d] = jitter(k.cross_potential[c][d], -1.2, 1.2);
            }
        }
    }
    k
}

fn main() {
    let mut out_path: Option<String> = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                let Some(path) = args.next() else {
                    eprintln!("error: --out requires a file path");
                    process::exit(2);
                };
                out_path = Some(path);
            }
            "--help" | "-h" => {
                println!("Usage: search_cartridge [--out <file>]");
                return;
            }
            other => {
                eprintln!("error: unknown argument `{other}`");
                process::exit(2);
            }
        }
    }

    let mut rng_state: u64 = 0x517C_C1B7_2722_0A95;
    let mut candidates = vec![
        Candidate {
            name: "frozen_default".to_string(),
            seed: 42,
            kernel: LocalKernel::frozen_default(),
        },
        Candidate {
            name: "diffusive_default".to_string(),
            seed: 42,
            kernel: LocalKernel::diffusive_default(),
        },
        Candidate {
            name: "coherent_default".to_string(),
            seed: 42,
            kernel: LocalKernel::coherent_default(),
        },
        Candidate {
            name: "oscillating_default".to_string(),
            seed: 42,
            kernel: LocalKernel::oscillating_default(),
        },
        Candidate {
            name: "motile_default".to_string(),
            seed: 42,
            kernel: LocalKernel::motile_default(),
        },
        Candidate {
            name: "dividing_default".to_string(),
            seed: 42,
            kernel: LocalKernel::dividing_default(),
        },
        Candidate {
            name: "activator_inhibitor".to_string(),
            seed: 42,
            kernel: LocalKernel::activator_inhibitor_default(),
        },
        Candidate {
            name: "aniso_viscoplastic".to_string(),
            seed: 42,
            kernel: LocalKernel::anisotropic_viscoplastic_default(),
        },
        Candidate {
            name: "excitable_wave".to_string(),
            seed: 42,
            kernel: LocalKernel::excitable_wave_default(),
        },
        Candidate {
            name: "glider_shell".to_string(),
            seed: 42,
            kernel: LocalKernel::glider_shell_default(),
        },
    ];

    for idx in 0..3 {
        candidates.push(Candidate {
            name: format!("coherent_mut_{idx}"),
            seed: 100 + idx,
            kernel: mutate_kernel(LocalKernel::coherent_default(), &mut rng_state, 0.15),
        });
    }
    for idx in 0..2 {
        candidates.push(Candidate {
            name: format!("oscillating_mut_{idx}"),
            seed: 200 + idx,
            kernel: mutate_kernel(LocalKernel::oscillating_default(), &mut rng_state, 0.15),
        });
    }

    let constraint = RulesetConstraint::default();
    let detection = DetectionParams::default();

    println!(
        "{:<22} {:<13} {:>10} {:>10} {:>7} {:>11} {:>10}",
        "candidate", "regime", "activity", "variance", "configs", "persistence", "coarse_err"
    );
    println!("{}", "-".repeat(90));

    let mut verified_count = 0usize;
    let mut best: Option<(f64, String, RulesetCartridge)> = None;

    for cand in &candidates {
        let (eval, maybe_cart) = evaluate_ruleset(cand.seed, cand.kernel, constraint, detection);
        let (pers_str, err_str) = match &eval.graduation_result {
            Ok((p, e)) => (format!("{p:>11.2}"), format!("{e:>10.4}")),
            Err(_) => (format!("{:>11}", "-"), format!("{:>10}", "-")),
        };

        println!(
            "{:<22} {:<13} {:>10.5} {:>10.5} {:>7} {} {}",
            cand.name,
            format!("{:?}", eval.regime),
            eval.peak_activity,
            eval.final_variance,
            eval.stable_config_count,
            pers_str,
            err_str
        );

        if let Some(cart) = maybe_cart {
            assert_eq!(eval.regime, CartridgeRegime::Graduable);
            let encoded = cart.to_text();
            let decoded = RulesetCartridge::from_text(&encoded)
                .expect("serialized cartridge must parse cleanly");
            assert_eq!(
                decoded, cart,
                "cartridge text round-trip must be bit-exact for {}",
                cand.name
            );
            verified_count += 1;

            // Higher score prefers lower coarse prediction error and strong persistence.
            let score = cart.verified_persistence_ratio * (1.0 - cart.verified_coarse_error)
                + (eval.stable_config_count as f64) * 2.0;
            if best.as_ref().is_none_or(|(bs, _, _)| score > *bs) {
                best = Some((score, cand.name.clone(), cart));
            }
        }
    }

    println!("{}", "-".repeat(90));
    println!(
        "verified cartridges: {verified_count}/{} (all passed bit-exact text round-trip)",
        candidates.len()
    );

    if let Some((score, name, cart)) = best {
        println!(
            "top cartridge: {name} (score={score:.2}, persistence={:.2}, coarse_err={:.4})",
            cart.verified_persistence_ratio, cart.verified_coarse_error
        );
        if let Some(path) = out_path {
            let text = cart.to_text();
            if let Err(err) = fs::write(&path, text) {
                eprintln!("error writing cartridge to `{path}`: {err}");
                process::exit(1);
            }
            println!("wrote cartridge to {path}");
        }
    } else {
        eprintln!("error: no candidate ruleset graduated");
        process::exit(1);
    }
}
