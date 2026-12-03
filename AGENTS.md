# Phasis

Standalone, zero-dependency, Apache-2.0 open-source substrate simulation engine.

## Build & verify

- `cargo test` — runs the integration suites in `tests/` (scale uniformity, conservation, graduation, observer and perturbation ports, conformal wrap, dynamic equilibrium, relations and facts). There are no unit tests.

## Standing architecture rules

1. **Zero macro semantics in `src/`.** Phasis models only conserved `Primitive(k)` fields, local update kernels `K_k`, dynamically detected `StableConfig(k)` attractors, verified `GraduationMap` coarse-graining (`G_k: StableConfig(k) -> Primitive(k+1)`), conformal loop closure (`k_max -> 0`), and neutral observer/perturbation/cartridge ports. Never add hardcoded astronomical, geological, biological, ecological, or gameplay nouns.
2. **Scale uniformity.** `BrickPyramid` stepping must run the exact same dynamics at any `LayerIndex(k)`. Never branch on layer index or physical meter thresholds.
3. **Strict conservation.** Every local step, graduation map, downward reification, and external subgrid variance perturbation must preserve total density, energy, charge, and momentum.
4. **Fail loudly.** Invalid graduation (insufficient persistence or excessive coarse prediction error), premature conformal wraps, out-of-range observer windows (`1..=16`), and perturbations targeting active fine windows must return explicit errors — never silently clamp or fake success.
5. **Zero external dependencies** in the core `phasis` crate so it compiles cleanly to both native targets and WebAssembly.
