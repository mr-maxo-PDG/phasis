//! Involuntary scale-only conformal loop closure (`k_max -> 0`) on [`BrickPyramid`].
//!
//! When dissipation flattens all bound configurations at `terminal_layer` until `layer_max_sigma`
//! reaches the uniform floor, the flattened field wraps conformally back onto a fresh Layer `0`
//! [`BrickPyramid`], carrying strictly dimensionless surviving harmonic ratios to bias `K_0'` —
//! never mass, entities, or persistent stats.

use std::f64::consts::TAU;

use crate::config::StableConfig;
use crate::primitive::{LayerIndex, LocalKernel, N_CHANNELS};
use crate::pyramid::{Brick, BrickPyramid, BRICK_DIM};

/// Number of low-frequency dimensionless harmonic ratios retained across a conformal wrap.
pub const HARMONIC_BANDS: usize = 4;

/// Dimensionless surviving harmonic signature extracted from a uniform terminal layer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct HarmonicSpectrum {
    /// Normalized amplitudes in `[0.0, 1.0]` summing to `1.0`.
    pub ratios: [f64; HARMONIC_BANDS],
    /// Deterministic fingerprint derived solely from the dimensionless ratios.
    pub seed_imprint: u64,
}

/// Record of an involuntary conformal return from `k_max` to Layer `0`.
#[derive(Clone, Debug)]
pub struct ConformalWrapEvent {
    pub from_layer: LayerIndex,
    pub to_layer: LayerIndex,
    pub terminal_max_sigma: f64,
    pub harmonic_spectrum: HarmonicSpectrum,
    pub next_kernel: LocalKernel,
}

/// Errors returned when a conformal wrap is attempted before the uniform floor is reached.
#[derive(Clone, Debug, PartialEq)]
pub enum ConformalWrapError {
    BoundConfigurationsRemain { count: usize },
    VarianceAboveUniformFloor { max_sigma: f64, floor: f64 },
}

/// Attempts a scale-only conformal wrap from `terminal_layer` of `pyramid` back to a fresh
/// Layer `0` [`BrickPyramid`].
///
/// Fails loudly if any bound `StableConfig` persists or if `layer_max_sigma > uniform_sigma_floor`.
pub fn attempt_conformal_wrap(
    pyramid: &BrickPyramid,
    terminal_layer: LayerIndex,
    active_configs: &[StableConfig],
    uniform_sigma_floor: f64,
    base_kernel: LocalKernel,
) -> Result<(ConformalWrapEvent, BrickPyramid), ConformalWrapError> {
    if !active_configs.is_empty() {
        return Err(ConformalWrapError::BoundConfigurationsRemain {
            count: active_configs.len(),
        });
    }
    let layer_u8 = terminal_layer.0 as u8;
    let max_sigma = pyramid.layer_max_sigma(layer_u8);
    if max_sigma > uniform_sigma_floor {
        return Err(ConformalWrapError::VarianceAboveUniformFloor {
            max_sigma,
            floor: uniform_sigma_floor,
        });
    }

    let spectrum = extract_dimensionless_harmonics(pyramid, layer_u8);

    // Bias K_0' smoothly using only dimensionless ratios (bounded, zero stat carryover).
    let bias_coh = 0.90 + 0.20 * spectrum.ratios[0];
    let bias_stiff = 0.90 + 0.20 * spectrum.ratios[1];
    let bias_phase = 0.90 + 0.20 * spectrum.ratios[2];
    let mut channel_cohesion = base_kernel.channel_cohesion;
    for c in 0..N_CHANNELS {
        let bias_c = 0.90 + 0.20 * spectrum.ratios[c % HARMONIC_BANDS];
        channel_cohesion[c] *= bias_c;
    }
    let next_kernel = LocalKernel {
        cohesion: base_kernel.cohesion * bias_coh,
        interface_stiffness: base_kernel.interface_stiffness * bias_stiff,
        phase_coupling: base_kernel.phase_coupling * bias_phase,
        channel_cohesion,
        ..base_kernel
    };

    let mut fresh_layer_zero = BrickPyramid::new(spectrum.seed_imprint, next_kernel);
    fresh_layer_zero.seed_noisy_bricks(0, [0, 0, 0], [1, 1, 1], spectrum.seed_imprint, 0.50, 0.08);

    let event = ConformalWrapEvent {
        from_layer: terminal_layer,
        to_layer: LayerIndex(0),
        terminal_max_sigma: max_sigma,
        harmonic_spectrum: spectrum,
        next_kernel,
    };

    Ok((event, fresh_layer_zero))
}

fn extract_dimensionless_harmonics(pyramid: &BrickPyramid, layer: u8) -> HarmonicSpectrum {
    let mut raw = [0.0_f64; HARMONIC_BANDS];

    // Determine coordinate span across loaded terminal bricks for dimensionless wave numbers.
    let mut min_c = [i64::MAX; 3];
    let mut max_c = [i64::MIN; 3];
    let mut any_brick = false;
    for key in pyramid.bricks.keys() {
        if key.layer != layer {
            continue;
        }
        any_brick = true;
        let o = key.world_cell_origin();
        for a in 0..3 {
            min_c[a] = min_c[a].min(o[a]);
            max_c[a] = max_c[a].max(o[a] + BRICK_DIM as i64);
        }
    }

    if any_brick {
        let span = [
            (max_c[0] - min_c[0]).max(1) as f64,
            (max_c[1] - min_c[1]).max(1) as f64,
            (max_c[2] - min_c[2]).max(1) as f64,
        ];
        for (band, slot) in raw.iter_mut().enumerate() {
            let mode = (band + 1) as f64;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (&key, brick) in &pyramid.bricks {
                if key.layer != layer {
                    continue;
                }
                let o = key.world_cell_origin();
                for lz in 0..BRICK_DIM {
                    for ly in 0..BRICK_DIM {
                        for lx in 0..BRICK_DIM {
                            let c = brick.cells[Brick::cell_index(lx, ly, lz)];
                            let nx = (o[0] + lx as i64 - min_c[0]) as f64 / span[0];
                            let ny = (o[1] + ly as i64 - min_c[1]) as f64 / span[1];
                            let nz = (o[2] + lz as i64 - min_c[2]) as f64 / span[2];
                            let theta = TAU * mode * (nx + ny + nz) + c.phase_rad();
                            let amp = c.intensive_density(layer) + 1e-6;
                            re += amp * theta.cos();
                            im += amp * theta.sin();
                        }
                    }
                }
            }
            *slot = (re * re + im * im).sqrt() + 1e-9;
        }
    } else {
        raw = [0.25; HARMONIC_BANDS];
    }

    let sum: f64 = raw.iter().sum();
    let mut ratios = [0.0; HARMONIC_BANDS];
    let mut imprint: u64 = 0x517C_C1B7_2722_0A95;
    for b in 0..HARMONIC_BANDS {
        ratios[b] = raw[b] / sum;
        let quant = (ratios[b] * 1_000_000.0).round() as u64;
        imprint ^= quant.wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ (b as u64 + 1));
        imprint = imprint.rotate_left(17);
    }

    HarmonicSpectrum {
        ratios,
        seed_imprint: imprint,
    }
}
