//! Kernel-driven 3-octave (`k = 0, 1, 2`) telescoping multiscale seeding for [`BrickPyramid`].
//!
//! Branching depends strictly on dimensionless `LocalKernel` invariants (never preset strings or
//! macro nouns), populating octaves `k = 2 -> 1 -> 0` and synchronizing bottom-up via exact
//! integer Haar `graduate_octant` so `sum(8 children) == parent` bit-exactly across every octave.

use std::f64::consts::TAU;

use crate::primitive::N_CHANNELS;
use crate::program::NO_CHANNEL;
use crate::pyramid::{
    graduate_octant, vacuum_cell, Brick, BrickKey, BrickPyramid, CellQuanta, WaveletSigma,
    BRICK_CELLS, BRICK_DIM, QUANTA_SCALE, VAC_ENERGY_QUANTA_K0,
};

#[derive(Clone, Copy)]
struct SampleState {
    rho: f64,
    shares: [f64; N_CHANNELS],
    energy: f64,
    charge: f64,
    momentum: [f64; 3],
    phase: f64,
}

impl Default for SampleState {
    fn default() -> Self {
        Self {
            rho: 0.10,
            shares: [0.25; N_CHANNELS],
            energy: VAC_ENERGY_QUANTA_K0 as f64 / QUANTA_SCALE as f64,
            charge: 0.0,
            momentum: [0.0; 3],
            phase: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct DipoleAnchor {
    center: [f64; 3],
    tangent: [f64; 3],
    radius: f64,
    phase0: f64,
}

#[inline]
const fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = splitmix64(*state);
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn build_dipole_anchors(seed: u64, layer: u8, r_k: f64, s: f64) -> [DipoleAnchor; 14] {
    let mut rng = seed ^ ((layer as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut out = [DipoleAnchor {
        center: [0.0; 3],
        tangent: [1.0, 0.0, 0.0],
        radius: 2.5,
        phase0: 0.0,
    }; 14];

    for (i, slot) in out.iter_mut().enumerate() {
        let fi = i as f64;
        let y_unit = 1.0 - (fi + 0.5) * (2.0 / 14.0);
        let ring = (1.0 - y_unit * y_unit).max(0.0).sqrt();
        let az = golden * fi + 0.35 * (next_unit(&mut rng) - 0.5);
        let rad_frac = 0.28 + 0.50 * ((fi * 0.618_033_988_75).fract());
        let dist = r_k * rad_frac;
        let cx = dist * ring * az.cos();
        let cy = dist * y_unit * 0.82;
        let cz = dist * ring * az.sin();

        // Azimuthal orbital tangent with mild poloidal tilt.
        let tilt = (next_unit(&mut rng) - 0.5) * 0.45;
        let mut tx = -az.sin();
        let mut ty = tilt;
        let mut tz = az.cos();
        let t_len = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-6);
        tx /= t_len;
        ty /= t_len;
        tz /= t_len;

        let droplet_r = (2.35 + 1.05 * next_unit(&mut rng)) * s.sqrt();
        let phase0 = next_unit(&mut rng) * TAU;
        *slot = DipoleAnchor {
            center: [cx, cy, cz],
            tangent: [tx, ty, tz],
            radius: droplet_r,
            phase0,
        };
    }
    out
}

fn eval_viscoplastic(x: f64, y: f64, z: f64, s: f64) -> SampleState {
    let cz = 3.2 * (0.16 * x / s).sin();
    let dz = (z - cz).abs();

    let rib_arg = (dz - 5.2 * s - 0.9 * (0.35 * y + 0.20 * x).sin()).powi(2) / (4.8 * s)
        + (y / (8.5 * s)).powi(4)
        + (x / (15.5 * s)).powi(6);
    let rib = (-rib_arg).exp() * (0.72 + 0.28 * (0.48 * x - 0.30 * y).cos());

    let arch_arg = (y - (4.8 * s - 0.14 * z * z / s)).powi(2) / (3.6 * s)
        + (x.abs() - 5.5 * s).powi(2) / (14.0 * s)
        + (z / (9.5 * s)).powi(4);
    let arch = (-arch_arg).exp();
    let solid = rib.max(0.92 * arch);

    let core_arg = (z - cz - 1.2 * (0.32 * x).cos()).powi(2) / (4.2 * s)
        + (y + 0.8 - 1.4 * (0.28 * x).sin()).powi(2) / (4.2 * s)
        + (x / (15.0 * s)).powi(6);
    let core = 0.96 * (-core_arg).exp();

    if core >= solid && core > 0.06 {
        let w = smoothstep(0.06, 0.28, core);
        let rho = (0.10 + (0.46 + 0.44 * core) * w).clamp(0.10, 0.98);
        let braid = (0.45 * x / s.sqrt() + 0.55 * y / s.sqrt()).sin();
        let shares = if braid >= 0.0 {
            [0.24, 0.10, 0.46, 0.20]
        } else {
            [0.34, 0.10, 0.14, 0.42]
        };
        SampleState {
            rho,
            shares,
            energy: 0.12 + 0.60 * core,
            charge: 0.12 * braid * core,
            momentum: [
                0.14 * core,
                0.03 * (0.28 * x / s.sqrt()).cos() * core,
                -0.03 * (0.32 * x / s.sqrt()).sin() * core,
            ],
            phase: (0.45 * x / s.sqrt() + 0.30 * z / s.sqrt()).rem_euclid(TAU),
        }
    } else if solid > 0.06 {
        let w = smoothstep(0.06, 0.26, solid);
        let rho = (0.10 + (0.42 + 0.40 * solid) * w).clamp(0.10, 0.94);
        let sign = if z >= cz { 1.0 } else { -1.0 };
        let shares = if z >= cz {
            [0.62, 0.14, 0.12, 0.12]
        } else {
            [0.14, 0.62, 0.12, 0.12]
        };
        SampleState {
            rho,
            shares,
            energy: 0.12 + 0.04 * w,
            charge: sign * 0.72 * w,
            momentum: [0.0; 3],
            phase: (0.35 * x / s.sqrt() + 0.25 * y / s.sqrt()).rem_euclid(TAU),
        }
    } else {
        SampleState::default()
    }
}

fn eval_excitable_wave(x: f64, y: f64, z: f64, s: f64, r_k: f64) -> SampleState {
    let r = (x * x + y * y + z * z).sqrt();
    let theta = z.atan2(x);
    let s_sqrt = s.sqrt();
    let arg = 0.82 * r / s_sqrt - 2.0 * theta + 0.35 * (0.4 * y / s_sqrt).sin();
    let c_arg = arg.cos();
    let s_arg = arg.sin();
    let wave = 0.5 + 0.5 * c_arg;
    let env = (-(r * r) / (2.0 * r_k * r_k)).exp();
    let cut = if x > 1.5 * s && z < -1.5 * s && y > -1.0 * s {
        0.25
    } else {
        1.0
    };

    let amp = env * (0.12 + 0.88 * wave) * cut;
    let rho = (0.10 + 0.84 * amp).clamp(0.10, 0.96);
    if rho <= 0.13 {
        return SampleState::default();
    }

    let (shares, target_en) = if c_arg > 0.25 {
        ([0.64, 0.10, 0.16, 0.10], 0.76)
    } else if s_arg > 0.15 {
        ([0.12, 0.12, 0.16, 0.60], 0.34)
    } else {
        ([0.14, 0.14, 0.58, 0.14], 0.48)
    };
    let w = smoothstep(0.13, 0.36, rho);

    SampleState {
        rho,
        shares,
        energy: 0.12 + (target_en - 0.12) * w,
        charge: 0.18 * c_arg * w,
        momentum: [0.0; 3],
        phase: arg.rem_euclid(TAU),
    }
}

fn eval_activator_inhibitor(x: f64, y: f64, z: f64, s: f64, r_k: f64) -> SampleState {
    let f_k = 0.52 / s.sqrt();
    let g = ((f_k * x).sin() * (f_k * y).cos()
        + (f_k * y).sin() * (f_k * z).cos()
        + (f_k * z).sin() * (f_k * x).cos())
        / 1.5;
    let r = (x * x + y * y + z * z).sqrt();
    let env = (-(r * r) / (2.0 * r_k * r_k)).exp();
    let v = env * (0.52 + 0.62 * g).clamp(0.0, 1.0);
    let rho = (0.10 + 0.84 * v).clamp(0.10, 0.95);
    if rho <= 0.13 {
        return SampleState::default();
    }

    let shares = if g >= 0.0 {
        [0.62, 0.10, 0.18, 0.10]
    } else {
        [0.10, 0.56, 0.10, 0.24]
    };

    SampleState {
        rho,
        shares,
        energy: 0.12 + 0.46 * v,
        charge: 0.22 * g * env,
        momentum: [0.0; 3],
        phase: (f_k * (x + y + z)).rem_euclid(TAU),
    }
}

fn eval_glider_shell(x: f64, y: f64, z: f64, anchors: &[DipoleAnchor; 14]) -> SampleState {
    let mut best_strength = 0.0_f64;
    let mut best_shares = [0.25; N_CHANNELS];
    let mut best_mom = [0.0; 3];
    let mut best_en = 0.12_f64;
    let mut best_phase = 0.0_f64;
    let mut best_charge = 0.0_f64;

    for a in anchors {
        let dx = x - a.center[0];
        let dy = y - a.center[1];
        let dz = z - a.center[2];
        let along = dx * a.tangent[0] + dy * a.tangent[1] + dz * a.tangent[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        let perp2 = (d2 - along * along).max(0.0);
        let r2 = a.radius * a.radius;
        if d2 > 9.0 * r2 {
            continue;
        }

        // Cupped asymmetric crescent droplet + curved wake ribbon behind `-tangent`.
        let cup_along = along + 0.22 * (perp2 / a.radius);
        let body = (-((cup_along * cup_along) / r2 + 1.15 * (perp2 / r2))).exp();
        let wake = if along < 0.0 && along > -2.8 * a.radius {
            0.52 * (-(perp2 / (0.45 * r2) + (along / (2.4 * a.radius)).powi(2))).exp()
        } else {
            0.0
        };
        let strength = body.max(wake);
        if strength <= best_strength {
            continue;
        }

        best_strength = strength;
        let perp_norm = (perp2 / r2).sqrt();
        let mut sh = if along >= 0.0 {
            [0.64, 0.10, 0.14, 0.12]
        } else {
            [0.10, 0.62, 0.14, 0.14]
        };
        if perp_norm > 0.55 {
            let ring_w = ((perp_norm - 0.55) / 0.65).clamp(0.0, 0.55);
            sh[0] *= 1.0 - ring_w;
            sh[1] *= 1.0 - ring_w;
            sh[2] += 0.5 * ring_w * (0.64 + 0.10);
            sh[3] += 0.5 * ring_w * (0.64 + 0.10);
            let sum: f64 = sh.iter().sum();
            for v in &mut sh {
                *v /= sum;
            }
        }
        best_shares = sh;
        best_mom = [
            0.14 * a.tangent[0] * body,
            0.14 * a.tangent[1] * body,
            0.14 * a.tangent[2] * body,
        ];
        best_en = 0.12 + 0.50 * body.max(0.70 * wake);
        best_phase = (a.phase0 + 0.55 * along / a.radius).rem_euclid(TAU);
        best_charge = 0.25 * (along / a.radius).clamp(-1.0, 1.0) * body;
    }

    if best_strength <= 0.04 {
        return SampleState::default();
    }
    let rho = (0.10 + 0.86 * best_strength).clamp(0.10, 0.96);
    SampleState {
        rho,
        shares: best_shares,
        energy: best_en,
        charge: best_charge,
        momentum: best_mom,
        phase: best_phase,
    }
}

fn sample_to_quanta(sample: &SampleState, layer: u8) -> CellQuanta {
    let scale = CellQuanta::quanta_unit_f64(layer);
    let total_q = (sample.rho.max(0.0) * scale).round() as i64;
    let c0 = ((total_q as f64) * sample.shares[0]).round() as i64;
    let c1 = ((total_q as f64) * sample.shares[1]).round() as i64;
    let c2 = ((total_q as f64) * sample.shares[2]).round() as i64;
    let c3 = (total_q - c0 - c1 - c2).max(0);
    let phase_norm = sample.phase.rem_euclid(TAU) / TAU;
    let phase_q = (phase_norm * (u32::MAX as f64 + 1.0)).floor() as u32;
    CellQuanta {
        channels: [c0.max(0), c1.max(0), c2.max(0), c3],
        momentum: [
            (sample.momentum[0] * scale).round() as i64,
            (sample.momentum[1] * scale).round() as i64,
            (sample.momentum[2] * scale).round() as i64,
        ],
        energy: (sample.energy.max(0.0) * scale).round() as i64,
        charge: (sample.charge * scale).round() as i64,
        phase_q,
        flags: 0,
    }
}

/// Synthesizes a valid zero-sum deterministic `WaveletSigma` for an unrefined coarse cell
/// (`sum_m detail[m] == 0` identically so reification conserves every quantum).
fn synthesize_outer_wavelet(
    seed: u64,
    layer: u8,
    cell_xyz: [i64; 3],
    cell: &CellQuanta,
    amp_q: i64,
) -> WaveletSigma {
    let mut w = WaveletSigma::default();
    if amp_q <= 0 {
        return w;
    }
    let mut h = splitmix64(
        seed ^ (layer as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cell_xyz[0] as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (cell_xyz[1] as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ (cell_xyz[2] as u64).wrapping_mul(0xD1B5_4A32_D192_ED03),
    );
    let mut l1 = 0_u64;
    for c in 0..N_CHANNELS {
        let cap = (cell.channels[c] / 16).min(amp_q / 4).max(0);
        if cap == 0 {
            continue;
        }
        for pair in 0..4 {
            h = splitmix64(h);
            let mag = ((h % (cap as u64 + 1)) as i64).max(cap / 2);
            let sign = if (h >> 63) == 0 { 1 } else { -1 };
            let d = sign * mag;
            w.ch_detail[c][2 * pair] = d;
            w.ch_detail[c][2 * pair + 1] = -d;
            l1 = l1.saturating_add((2 * mag) as u64);
        }
    }
    let e_cap = (cell.energy / 16).min(amp_q / 4).max(0);
    if e_cap > 0 {
        for pair in 0..4 {
            h = splitmix64(h);
            let mag = (h % (e_cap as u64 + 1)) as i64;
            w.energy_detail[2 * pair] = mag;
            w.energy_detail[2 * pair + 1] = -mag;
            l1 = l1.saturating_add((2 * mag) as u64);
        }
    }
    w.l1_norm = l1;
    w
}

/// Populates a telescoping 3-octave (`k = 0, 1, 2`) multiscale field around `center` driven
/// solely by `pyramid.program_for_layer(0)` invariants, followed by bottom-up exact Haar sync
/// (`k=0->1->2`) and outer unrefined `WaveletSigma` synthesis.
pub fn seed_multiscale_pyramid(pyramid: &mut BrickPyramid, center: [i64; 3], seed: u64) {
    let p = pyramid.program_for_layer(0);
    let has_catalyzed_rxn = p
        .reactions
        .iter()
        .any(|r| r.is_active() && r.catalyst_ch != NO_CHANNEL && r.rate > 0.02);
    let has_outer_inhibitor =
        p.shell_outer_ring < -0.10 || p.shell_outer_diag.iter().any(|&v| v < -0.10);
    let use_viscoplastic = p.yield_stress_coeff > 0.05;
    let use_excitable = !use_viscoplastic && has_catalyzed_rxn;
    let use_act_inh = !use_viscoplastic && !use_excitable && has_outer_inhibitor;

    const OCTAVE_RADII: [f64; 3] = [13.5, 27.0, 52.0];
    let bd = BRICK_DIM as i64;

    // 1. Populate octaves coarse-to-fine (`k = 2, 1, 0`), materializing only non-vacuum bricks.
    for layer in [2u8, 1u8, 0u8] {
        let s = (1_u64 << layer as u32) as f64;
        let r_k = OCTAVE_RADII[layer as usize];
        let anchors = if !use_viscoplastic && !use_excitable && !use_act_inh {
            Some(build_dipole_anchors(seed, layer, r_k, s))
        } else {
            None
        };

        let c_layer = [
            center[0].div_euclid(1_i64 << layer as u32),
            center[1].div_euclid(1_i64 << layer as u32),
            center[2].div_euclid(1_i64 << layer as u32),
        ];
        let base_b = [
            c_layer[0].div_euclid(bd),
            c_layer[1].div_euclid(bd),
            c_layer[2].div_euclid(bd),
        ];

        for dbz in -2_i64..=1_i64 {
            for dby in -2_i64..=1_i64 {
                for dbx in -2_i64..=1_i64 {
                    let bkey = BrickKey::new(
                        layer,
                        [base_b[0] + dbx, base_b[1] + dby, base_b[2] + dbz],
                    );
                    let origin = bkey.world_cell_origin();
                    let mut buf = [CellQuanta::default(); BRICK_CELLS];
                    let mut has_active = false;

                    for lz in 0..BRICK_DIM {
                        let cz = origin[2] + lz as i64;
                        let wz = (cz as f64 + 0.5) * s - center[2] as f64;
                        for ly in 0..BRICK_DIM {
                            let cy = origin[1] + ly as i64;
                            let wy = (cy as f64 + 0.5) * s - center[1] as f64;
                            for lx in 0..BRICK_DIM {
                                let cx = origin[0] + lx as i64;
                                let wx = (cx as f64 + 0.5) * s - center[0] as f64;
                                let sample = if use_viscoplastic {
                                    eval_viscoplastic(wx, wy, wz, s)
                                } else if use_excitable {
                                    eval_excitable_wave(wx, wy, wz, s, r_k)
                                } else if use_act_inh {
                                    eval_activator_inhibitor(wx, wy, wz, s, r_k)
                                } else {
                                    eval_glider_shell(
                                        wx,
                                        wy,
                                        wz,
                                        anchors.as_ref().expect("anchors built"),
                                    )
                                };

                                let lidx = Brick::cell_index(lx, ly, lz);
                                if sample.rho > 0.13 {
                                    has_active = true;
                                    buf[lidx] = sample_to_quanta(&sample, layer);
                                } else {
                                    buf[lidx] =
                                        vacuum_cell(pyramid.universe_seed, layer, [cx, cy, cz]);
                                }
                            }
                        }
                    }

                    if has_active {
                        let brick = pyramid.ensure_brick(bkey);
                        *brick.cells = buf;
                        brick.dirty = true;
                    }
                }
            }
        }
    }

    // 2. Bottom-up exact integer Haar synchronization (`k = 0 -> 1 -> 2`).
    for fine_layer in [0u8, 1u8] {
        let fine_keys: Vec<BrickKey> = pyramid
            .bricks
            .keys()
            .copied()
            .filter(|bk| bk.layer == fine_layer)
            .collect();

        for fkey in fine_keys {
            let fine_cells = pyramid.bricks[&fkey].cells.clone();
            let pkey = fkey.parent();
            let oct = fkey.child_octant_in_parent();
            let parent = pyramid.ensure_brick(pkey);

            for pz_off in 0..4 {
                for py_off in 0..4 {
                    for px_off in 0..4 {
                        let mut kids = [CellQuanta::default(); 8];
                        for m in 0..8 {
                            let lx = px_off * 2 + (m & 1);
                            let ly = py_off * 2 + ((m >> 1) & 1);
                            let lz = pz_off * 2 + ((m >> 2) & 1);
                            kids[m] = fine_cells[Brick::cell_index(lx, ly, lz)];
                        }
                        let (pcell, sigma) = graduate_octant(&kids);
                        let pidx = Brick::cell_index(
                            oct[0] * 4 + px_off,
                            oct[1] * 4 + py_off,
                            oct[2] * 4 + pz_off,
                        );
                        parent.cells[pidx] = pcell;
                        parent.subgrid_wavelets[pidx] = Some(sigma);
                    }
                }
            }
            parent.dirty = true;
        }
    }

    // 3. Synthesize zero-sum outer `WaveletSigma` on unrefined coarse cells (`k = 1, 2`) with rho > 0.22.
    for layer in [1u8, 2u8] {
        let keys: Vec<BrickKey> = pyramid
            .bricks
            .keys()
            .copied()
            .filter(|bk| bk.layer == layer)
            .collect();
        let quanta_unit = CellQuanta::quanta_unit_f64(layer);
        let inv = 1.0 / quanta_unit;

        for key in keys {
            let origin = key.world_cell_origin();
            let mut synth: Vec<(usize, WaveletSigma)> = Vec::new();
            {
                let brick = &pyramid.bricks[&key];
                for lz in 0..BRICK_DIM {
                    for ly in 0..BRICK_DIM {
                        for lx in 0..BRICK_DIM {
                            let cell_xyz = [
                                origin[0] + lx as i64,
                                origin[1] + ly as i64,
                                origin[2] + lz as i64,
                            ];
                            if pyramid.is_cell_refined(layer, cell_xyz) {
                                continue;
                            }
                            let lidx = Brick::cell_index(lx, ly, lz);
                            if brick.subgrid_wavelets[lidx].is_some() {
                                continue;
                            }
                            let cell = brick.cells[lidx];
                            let rho = cell.mass() as f64 * inv;
                            if rho <= 0.22 {
                                continue;
                            }
                            let rx = brick.cells
                                [Brick::cell_index((lx + 1).min(BRICK_DIM - 1), ly, lz)]
                                .mass() as f64
                                * inv
                                - brick.cells[Brick::cell_index(lx.saturating_sub(1), ly, lz)]
                                    .mass() as f64
                                    * inv;
                            let ry = brick.cells
                                [Brick::cell_index(lx, (ly + 1).min(BRICK_DIM - 1), lz)]
                                .mass() as f64
                                * inv
                                - brick.cells[Brick::cell_index(lx, ly.saturating_sub(1), lz)]
                                    .mass() as f64
                                    * inv;
                            let rz = brick.cells
                                [Brick::cell_index(lx, ly, (lz + 1).min(BRICK_DIM - 1))]
                                .mass() as f64
                                * inv
                                - brick.cells[Brick::cell_index(lx, ly, lz.saturating_sub(1))]
                                    .mass() as f64
                                    * inv;
                            let grad_mag = (rx * rx + ry * ry + rz * rz).sqrt();
                            let amp_q = (0.08 * ((rho - 0.12) + 0.5 * grad_mag) * quanta_unit)
                                .round() as i64;
                            let w = synthesize_outer_wavelet(seed, layer, cell_xyz, &cell, amp_q);
                            synth.push((lidx, w));
                        }
                    }
                }
            }
            if !synth.is_empty() {
                let brick = pyramid.bricks.get_mut(&key).expect("brick exists");
                for (lidx, w) in synth {
                    brick.subgrid_wavelets[lidx] = Some(w);
                }
            }
        }
    }

    pyramid.max_layer = pyramid.max_layer.max(2);
}
