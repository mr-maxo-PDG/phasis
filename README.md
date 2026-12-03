# Phasis: Field renormalization engine

**A sparse 3D field simulator that detects patterns that persist at one scale and fits a coarse update law that carries them at the next scale. On the CPU, every step and every coarse-graining conserves mass, momentum, energy and charge exactly in integer quanta. Rust + WebGPU; the core crate has zero dependencies.**

> This repository is exported from a private monorepo. Each release is published as one commit, so the history here is not the development history.

## What it does

- **One rule set, several scales.** A coarse layer runs a law fitted from the fine layer's own trajectories rather than a separately authored one.
- **A sandbox for emergence experiments.** A small MAP-Elites quality-diversity search mutates kernel programs, keeps the best one per behaviour cell (stationary to motile, simple to complex), and saves each as a plain-text cartridge file.
- **Fitted coarse laws, checked against the fine run.** The graduation fitter (a fixed 10-term sparse regression in the style of SINDy, regularised toward an analytic prior) outputs the coarse layer's kernel coefficients. It rejects a fit when, on the same probe region it was fitted from, a 4-step coarse rollout differs from the coarse-grained fine rollout by more than 10% in L1 density.
- **Exact seams on the CPU.** Coarse-graining and refinement are bit-exact integer Haar maps, so nothing is gained or lost moving between scales.

It is not a validated physics solver. The fitted coarse laws are checked against Phasis's own fine dynamics, in-sample, not against experiment. The GPU path (`crates/phasis-gpu`, the viewer and the browser demo) runs in `f32` and conserves totals only to rounding (the parity tests allow 1e-4 relative drift).

Phasis simulates conserved multi-channel continuous-CA / reaction-diffusion dynamics on an **unbounded `Z^3` sparse `8^3` brick pyramid** with exact `i64` quanta, integer Haar `WaveletSigma` coarse-graining and Berger-Colella `dt_k = 2^k` subcycling. There is no spatial wraparound. When the top layer drains to uniform vacuum, the engine restarts from a fresh pyramid whose cohesion, stiffness and phase-coupling parameters are scaled by 0.9 to 1.1 from the top layer's spectrum (the API calls this the conformal wrap, `k_max -> 0`).

![Activator-inhibitor starting state across octaves k=0, 1 and 2, brick bounds drawn](docs/media/multioctave_zoom.png)

`cargo run --release -- --preset activator_inhibitor --zoom 1.5 --wireframe --shot multioctave_zoom.png` (from `crates/phasis-gpu`). The lines are brick bounds; the three octaves of bricks nest around the centre.

## Four kernel regimes

The engine itself has no regime code: each regime is a parameter set of the same 4-channel `LocalKernel`. The starting shapes are not emergent. `src/seeding.rs` picks one of four hand-written starting fields from the kernel's parameters (a gyroid, a spiral front, ribbed arches, a ring of 14 dipoles), so that each kernel starts near the structure it is meant to sustain. The images below are taken 185 steps in (the screener's 35 warm-up plus 150 observed steps), so they show what each kernel did to its starting shape.

The screener (`cargo run --release --example search_cartridge`) judges each kernel separately, from a noisy start rather than these shapes: the activator-inhibitor, excitable and glider kernels hold persistent structures and pass graduation; the viscoplastic kernel dissolves to uniform soup.

| Activator-inhibitor (`shell_outer_ring < 0`) | Anisotropic visco-elastoplastic (`yield_stress_coeff > 0`) |
| :---: | :---: |
| ![Activator-inhibitor kernel, gyroid starting field after 185 steps](docs/media/regime_activator_inhibitor.png) | ![Visco-elastoplastic kernel, arch starting field after 185 steps](docs/media/regime_anisotropic_viscoplastic.png) |
| Core repulsion with outer inhibition. The gyroid holds as a perforated shell. Passes graduation. | Bingham yield stress with anisotropy. The ribbed arches smooth into one slab. From noise it dissolves to soup. |

| Excitable refractory waves (`refractory_rate > 0`) | Non-reciprocal glider shell (`A_ij != A_ji`, `advection_coupling > 0`) |
| :---: | :---: |
| ![Excitable kernel, spiral starting field after 185 steps](docs/media/regime_excitable_wave.png) | ![Non-reciprocal kernel, dipole starting field after 185 steps](docs/media/regime_glider_shell.png) |
| Mass-exact `2 -> 0 -> 3 -> 2` refractory cycle. The spiral front breaks into droplets. Passes graduation. | Skewed cross-couplings and cross-advection. The ring of dipoles merges into a few clusters. Passes graduation. |

Each image: `cargo run --release -- --preset <name> --steps 185 --shot <file>.png` from `crates/phasis-gpu` (1440x900, seed 42). The bottom-left marks are the octave-zoom bar and one colour swatch per channel.

## Search results

`examples/map_elites.rs` runs MAP-Elites over composable `KernelProgram`s (polynomial bulk terms, per-channel outer shells, up to 8 mass-exact reactions) in a `6 x 6` grid of motility by complexity. A candidate enters the grid only if it stays active in the tail window, recovers from a perturbation, and passes graduation. The default run evaluates 36 candidates.

| Niche A (motility 0, complexity row 1) | Niche B (top motility column, complexity row 1) |
| :---: | :---: |
| ![MAP-Elites niche A cartridge after 40 steps](docs/media/discovered_niche_a.png) | ![MAP-Elites niche B cartridge after 40 steps](docs/media/discovered_niche_b.png) |

The cartridges set the kernel; the starting field is again picked by `src/seeding.rs` from the cartridge's parameters. To reproduce:

```sh
cargo run --release --example map_elites -- --init 12 --generations 24 --out-dir discovered_cartridges
cd crates/phasis-gpu
cargo run --release -- --cartridge ../../discovered_cartridges/niche_a.phasis --steps 40 --shot discovered_niche_a.png
cargo run --release -- --cartridge ../../discovered_cartridges/niche_b.phasis --steps 40 --shot discovered_niche_b.png
```

## Architecture at a glance

- **Core crate (`src/`, zero external dependencies, native + `wasm32`):**
  - `src/program.rs`: composable conserved `KernelProgram` (bulk/polarization polynomials `poly_tot`/`poly_dev_lin`/`poly_dev_cub`, per-channel `shell_outer_diag`, `osmotic_threshold`, up to `MAX_REACTIONS = 8` mass-exact catalyst/inhibitor-gated `StoichReaction`s), CFL-safe `mutate`/`crossover`, and 24-dim normalized `operator_divergence`.
  - `src/pyramid.rs`: Morton-hashed unbounded `Z^3` sparse `8^3` `BrickPyramid` running one `KernelProgram` per layer, `#[repr(C)] CellQuanta` (`i64` channels, 3D momentum, energy, charge, `u32` phase), integer Haar `WaveletSigma` (`graduate_octant` <-> `reify_octant` with zero drift), Berger-Colella `FluxRegister` refluxing (`dt_k = 2^k`), multiscale potential `Phi_k`, and `pack_padded_brick_f32(..., halo = 2)` export.
  - `src/seeding.rs`: 3-octave (`k = 0, 1, 2`) starting fields. Picks one of four hand-written shape functions from the layer-0 program's parameters, then syncs octaves bottom-up with exact Haar maps.
  - `src/primitive.rs`: shared `N_CHANNELS`, `LayerIndex`, `ConservedTotals`, and 10 `const fn` `LocalKernel` presets.
  - `src/config.rs`, `src/fitter.rs`, `src/graduation.rs`: `ConfigTracker` (multi-channel salience segmentation, motion-compensated matching, lineage events), the 10-term STLSQ `GraduationFitter`, and `GraduationMap` (`persistence_ratio >= 10.0`, in-sample `coarse_prediction_error <= 0.10`).
  - `src/conformal.rs`: the restart described above, carrying only dimensionless spectral ratios.
  - `src/lens.rs`: `observe_window`, a moving `ObserverWindow` (`1..=16` octaves), a conserving `PerturbationPort`, and `ActuationPort`.
  - `src/cartridge.rs`, `src/search.rs`: freeze and soup rejection, `PHASIS_CARTRIDGE_V3` plain-text format (reads `V1`/`V2`), `BehaviorDescriptors`, `certify_dynamic_candidate`, and the `6 x 6` `MapElitesArchive`. The quality score and acceptance thresholds are hand-set weights, not derived quantities.
  - `src/telemetry.rs`: zero-sum `apply_impulse_phase`, conserved-flux measures, `verify_attractor_stability` (a perturbed probe against an unperturbed twin, passing above a fixed recovery score of 0.12), and 64-byte `HarmonicStats` CPU references for the GPU passes.
  - `src/relations.rs`, `src/facts.rs`: pairwise relations between tracked structures (`InContact`, `Encloses`, `Approaching`/`Receding`, `CoMoving`/`Bonded`, `FluxExchange`, `PhaseLocked`, cross-octave `PartOf`), lineage events (`Formed`, `Dissolved`, `Split`, `Merged`, `PerturbationResponse`), and a hysteretic `FactStream` that exports JSONL or Datalog, including the fitted coarse-law terms.
- **GPU compute and viewer (`crates/phasis-gpu/`, separate `wgpu` workspace, `f32`):** sparse brick compute running the same `KernelProgram` as `GpuKernelProgram`, cross-octave restriction, impulse injection, harmonic-stats reduction, a batched probe runner with the `gpu_map_elites` CLI, a C2 tricubic B-spline raymarcher, `--cartridge` loading, and headless PNG capture (`--shot`). The viewer steps each octave on its own with no refluxing between them, so each octave keeps its own totals but the octaves drift apart while running; the drawn coarse cells are re-synced from the finer octave before rendering. Parity with the CPU is tested in `tests/gpu_parity.rs`; those tests need a GPU.
- **Browser viewer (`web/`):** HTML + ES module + WGSL with its own copy of the compute shaders and seeding, on a fixed grid of 4x4x4 bricks per octave, 3 octaves. It is a demo and is not covered by the parity tests.

## Quick start

Needs Rust 1.85 or later (edition 2024).

### Core library, tests and WebAssembly

```sh
cargo test --release
rustup target add wasm32-unknown-unknown
cargo build --target wasm32-unknown-unknown --release
```

### Search, fact stream and cartridge export

```sh
cargo run --release --example fact_stream -- --steps 48 --format datalog
cargo run --release --example map_elites -- --init 12 --generations 24 --out-dir discovered_cartridges
cargo run --release --example search_cartridge -- --out cartridge.txt

# GPU-batched MAP-Elites (32 candidates per dispatch)
cd crates/phasis-gpu
cargo run --release --bin gpu_map_elites -- --batch 32 --batches 4 --out-dir ../../discovered_gpu
```

### Native GPU viewer and headless capture

```sh
cd crates/phasis-gpu
cargo test --release
cargo run --release -- --preset activator_inhibitor
cargo run --release -- --cartridge ../../discovered_cartridges/niche_a.phasis --steps 40 --shot discovered_a.png
```

### Browser viewer

```sh
cd web
python -m http.server 8080
# Open http://localhost:8080 in a WebGPU-enabled browser
```

## Invariants tested in `tests/invariants.rs`

1. **No wraparound:** packets cross `8^3` brick boundaries freely on unbounded `Z^3` while world totals stay exact in `i128`.
2. **Scale uniformity:** the stepping code is identical at every `LayerIndex(k)` and never branches on the layer number; layers differ only in the `KernelProgram` each one runs.
3. **Exact conservation (CPU):** `graduate_octant <-> reify_octant`, seeding, panning, refluxing and `ActuationPort` keep mass, 3D momentum, charge and closed-ledger energy drift at exactly zero.
4. **Graduation fails loudly:** transient soup and coarse maps over the error limit return errors; starving the energy input drains the top layer to vacuum and triggers the restart.
5. **Cartridge round-trip:** `PHASIS_CARTRIDGE_V3` text round-trips bit-exactly and rejects malformed or non-finite values.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
