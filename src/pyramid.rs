//! Unbounded Z^3 sparse `8^3` brick pyramid with exact `i64` conserved quanta,
//! bit-exact integer Haar `WaveletSigma`, Berger-Colella `FluxRegister` subcycling,
//! admittance-weighted multiscale potential `Phi_k`, and padded `f32` GPU brick packing.
//!
//! Sections:
//! - L26: Brick constants & unbounded `BrickKey` addressing
//! - L119: Morton 60-bit spatial hashing (`morton_code_64`, `MortonHasher`, `MortonBuildHasher`)
//! - L184: Fixed-point extensive `CellQuanta`
//! - L264: Exact integer Haar `WaveletSigma`, `graduate_octant`, `reify_octant`
//! - L450: Scale-consistent deterministic `vacuum_cell`, `Brick`, `vacuum_brick`
//! - L586: `EnergyLedger`, `WorldAnomaly`, `CellQuantaDelta`, Berger-Colella `FluxRegister`
//! - L707: `BrickPyramid` storage, `layer_programs`, probes, `pan_frustum`, `frustum_bricks`, `pack_padded_brick_f32`
//! - L1328: Admittance-weighted multiscale `Phi_k`, `grad_phi_at`, `outer_wavelet_sigma`
//! - L1482: `step_layer_isolated`, Berger-Oliger `step_hierarchy`, `step_single_layer`, `reflux_from_finer`, `seed_multiscale`
//! - L2403: Integer antisymmetric `compute_face_flux_quanta` (visco-elastoplastic + anisotropy)

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;
use std::hash::{BuildHasher, Hasher};

use crate::lens::ObserverWindow;
use crate::primitive::{LocalKernel, N_CHANNELS};
use crate::program::{KernelProgram, MAX_REACTIONS};

/// Side length of one sparse cubic brick in cells (`8 x 8 x 8`).
pub const BRICK_DIM: usize = 8;

/// Total cells per brick (`8^3 = 512`).
pub const BRICK_CELLS: usize = BRICK_DIM * BRICK_DIM * BRICK_DIM;

/// Fixed-point extensive quanta corresponding to `1.0` intensive unit at Layer `0`.
pub const QUANTA_SCALE: i64 = 1_000_000;

/// Baseline calm vacuum density quanta per channel at Layer `0` (total = `0.10 * QUANTA_SCALE`).
pub const VAC_CH_QUANTA_K0: i64 = 25_000;

/// Baseline calm vacuum energy quanta per cell at Layer `0`.
pub const VAC_ENERGY_QUANTA_K0: i64 = 120_000;

/// Highest octave carrying deterministic zero-sum vacuum ripples.
const MAX_VAC_RIPPLE_LAYER: u8 = 8;

/// Unbounded signed `Z^3` sparse brick address at scale octave `layer`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BrickKey {
    pub layer: u8,
    pub brick_xyz: [i64; 3],
}

impl BrickKey {
    #[inline]
    pub const fn new(layer: u8, brick_xyz: [i64; 3]) -> Self {
        Self { layer, brick_xyz }
    }

    #[inline]
    pub const fn parent(self) -> Self {
        Self {
            layer: self.layer + 1,
            brick_xyz: [
                self.brick_xyz[0].div_euclid(2),
                self.brick_xyz[1].div_euclid(2),
                self.brick_xyz[2].div_euclid(2),
            ],
        }
    }

    #[inline]
    pub const fn child_octant_in_parent(self) -> [usize; 3] {
        [
            self.brick_xyz[0].rem_euclid(2) as usize,
            self.brick_xyz[1].rem_euclid(2) as usize,
            self.brick_xyz[2].rem_euclid(2) as usize,
        ]
    }

    #[inline]
    pub const fn world_cell_origin(self) -> [i64; 3] {
        [
            self.brick_xyz[0] * BRICK_DIM as i64,
            self.brick_xyz[1] * BRICK_DIM as i64,
            self.brick_xyz[2] * BRICK_DIM as i64,
        ]
    }

    #[inline]
    pub const fn from_cell(layer: u8, cell_xyz: [i64; 3]) -> (Self, [usize; 3]) {
        let bd = BRICK_DIM as i64;
        let key = Self {
            layer,
            brick_xyz: [
                cell_xyz[0].div_euclid(bd),
                cell_xyz[1].div_euclid(bd),
                cell_xyz[2].div_euclid(bd),
            ],
        };
        let local = [
            cell_xyz[0].rem_euclid(bd) as usize,
            cell_xyz[1].rem_euclid(bd) as usize,
            cell_xyz[2].rem_euclid(bd) as usize,
        ];
        (key, local)
    }
}

#[inline]
const fn part1by2(mut x: u64) -> u64 {
    x &= 0x000F_FFFF;
    x = (x | (x << 32)) & 0x001F_0000_0000_FFFF;
    x = (x | (x << 16)) & 0x001F_0000_FF00_00FF;
    x = (x | (x << 8)) & 0x100F_00F0_0F00_F00F;
    x = (x | (x << 4)) & 0x10C3_0C30_C30C_30C3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// 60-bit 3D Morton code interleaved from low 20 bits of signed brick coordinates, mixed with layer.
#[inline]
pub const fn morton_code_64(layer: u8, brick_xyz: [i64; 3]) -> u64 {
    let m = part1by2(brick_xyz[0] as u64)
        | (part1by2(brick_xyz[1] as u64) << 1)
        | (part1by2(brick_xyz[2] as u64) << 2);
    m ^ ((layer as u64) << 56)
}

#[inline]
const fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Zero-dependency Morton-spatial hasher with SplitMix64 finalizer for `BrickKey` maps.
#[derive(Clone, Copy, Debug, Default)]
pub struct MortonHasher {
    layer: u8,
    coords: [i64; 3],
    coord_idx: usize,
    extra: u64,
}

impl Hasher for MortonHasher {
    fn finish(&self) -> u64 {
        let code = morton_code_64(self.layer, self.coords) ^ self.extra;
        splitmix64(code)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.extra = self.extra.rotate_left(7) ^ (b as u64);
        }
    }

    fn write_u8(&mut self, i: u8) {
        self.layer = i;
    }

    fn write_i64(&mut self, i: i64) {
        if self.coord_idx < 3 {
            self.coords[self.coord_idx] = i;
            self.coord_idx += 1;
        } else {
            self.extra ^= splitmix64(i as u64);
        }
    }
}

/// `BuildHasher` constructing [`MortonHasher`] instances with zero external dependencies.
#[derive(Clone, Copy, Debug, Default)]
pub struct MortonBuildHasher;

impl BuildHasher for MortonBuildHasher {
    type Hasher = MortonHasher;

    fn build_hasher(&self) -> Self::Hasher {
        MortonHasher::default()
    }
}

/// Fixed-point extensive conserved state of a single lattice site at octave `k` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CellQuanta {
    pub channels: [i64; N_CHANNELS],
    pub momentum: [i64; 3],
    pub energy: i64,
    pub charge: i64,
    pub phase_q: u32,
    pub flags: u32,
}

impl CellQuanta {
    /// Total extensive mass quanta summed across all `N_CHANNELS`.
    #[inline]
    pub const fn mass(&self) -> i64 {
        self.channels[0] + self.channels[1] + self.channels[2] + self.channels[3]
    }

    /// Cell volume scale factor `QUANTA_SCALE * 8^layer` as `f64`.
    #[inline]
    pub fn quanta_unit_f64(layer: u8) -> f64 {
        (QUANTA_SCALE as f64) * (8.0_f64).powi(layer as i32)
    }

    /// Intensive channel densities `[u_0..u_3]` at octave `layer`.
    #[inline]
    pub fn intensive_channels(&self, layer: u8) -> [f64; N_CHANNELS] {
        let inv = 1.0 / Self::quanta_unit_f64(layer);
        [
            self.channels[0] as f64 * inv,
            self.channels[1] as f64 * inv,
            self.channels[2] as f64 * inv,
            self.channels[3] as f64 * inv,
        ]
    }

    /// Total intensive density `sum(channels) / quanta_unit(layer)` at octave `layer`.
    #[inline]
    pub fn intensive_density(&self, layer: u8) -> f64 {
        self.mass() as f64 / Self::quanta_unit_f64(layer)
    }

    /// Harmonic phase angle in `[0, 2*pi)`.
    #[inline]
    pub fn phase_rad(&self) -> f64 {
        (self.phase_q as f64 / (u32::MAX as f64 + 1.0)) * TAU
    }

    /// Constructs extensive integer quanta at octave `layer` from intensive quantities.
    pub fn from_intensive(
        channels: [f64; N_CHANNELS],
        energy: f64,
        charge: f64,
        momentum: [f64; 3],
        phase_rad: f64,
        layer: u8,
    ) -> Self {
        let scale = Self::quanta_unit_f64(layer);
        let phase_norm = phase_rad.rem_euclid(TAU) / TAU;
        let phase_q = (phase_norm * (u32::MAX as f64 + 1.0)).floor() as u32;
        Self {
            channels: [
                (channels[0].max(0.0) * scale).round() as i64,
                (channels[1].max(0.0) * scale).round() as i64,
                (channels[2].max(0.0) * scale).round() as i64,
                (channels[3].max(0.0) * scale).round() as i64,
            ],
            momentum: [
                (momentum[0] * scale).round() as i64,
                (momentum[1] * scale).round() as i64,
                (momentum[2] * scale).round() as i64,
            ],
            energy: (energy.max(0.0) * scale).round() as i64,
            charge: (charge * scale).round() as i64,
            phase_q,
            flags: 0,
        }
    }
}

/// Zero-sum integer Haar wavelet detail enabling bit-exact `graduate_octant <-> reify_octant`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WaveletSigma {
    pub ch_detail: [[i64; 8]; N_CHANNELS],
    pub mom_detail: [[i64; 8]; 3],
    pub energy_detail: [i64; 8],
    pub charge_detail: [i64; 8],
    pub phase_offsets: [i32; 8],
    pub l1_norm: u64,
}

impl Default for WaveletSigma {
    fn default() -> Self {
        Self {
            ch_detail: [[0; 8]; N_CHANNELS],
            mom_detail: [[0; 8]; 3],
            energy_detail: [0; 8],
            charge_detail: [0; 8],
            phase_offsets: [0; 8],
            l1_norm: 0,
        }
    }
}

/// Canonical integer baseline for slot `m in 0..8` satisfying `sum_{m=0..8} baseline(P, m) == P`.
#[inline]
pub const fn octant_baseline(parent_val: i64, slot: usize) -> i64 {
    let q = parent_val.div_euclid(8);
    let r = parent_val.rem_euclid(8) as usize;
    q + if slot < r { 1 } else { 0 }
}

/// Coarsens 8 sibling fine cells into 1 parent cell + zero-sum integer Haar `WaveletSigma`.
pub fn graduate_octant(children: &[CellQuanta; 8]) -> (CellQuanta, WaveletSigma) {
    let mut parent = CellQuanta::default();
    let mut sin_sum = 0.0_f64;
    let mut cos_sum = 0.0_f64;

    for child in children {
        for c in 0..N_CHANNELS {
            parent.channels[c] += child.channels[c];
        }
        for a in 0..3 {
            parent.momentum[a] += child.momentum[a];
        }
        parent.energy += child.energy;
        parent.charge += child.charge;
        let angle = (child.phase_q as f64 / (u32::MAX as f64 + 1.0)) * TAU;
        sin_sum += angle.sin();
        cos_sum += angle.cos();
    }

    let mean_ang = sin_sum.atan2(cos_sum).rem_euclid(TAU);
    parent.phase_q = ((mean_ang / TAU) * (u32::MAX as f64 + 1.0)).floor() as u32;

    let mut sigma = WaveletSigma::default();
    let mut l1 = 0_u64;

    for m in 0..8 {
        for c in 0..N_CHANNELS {
            let d = children[m].channels[c] - octant_baseline(parent.channels[c], m);
            sigma.ch_detail[c][m] = d;
            l1 = l1.saturating_add(d.unsigned_abs());
        }
        for a in 0..3 {
            let d = children[m].momentum[a] - octant_baseline(parent.momentum[a], m);
            sigma.mom_detail[a][m] = d;
            l1 = l1.saturating_add(d.unsigned_abs());
        }
        let de = children[m].energy - octant_baseline(parent.energy, m);
        sigma.energy_detail[m] = de;
        l1 = l1.saturating_add(de.unsigned_abs());

        let dq = children[m].charge - octant_baseline(parent.charge, m);
        sigma.charge_detail[m] = dq;
        l1 = l1.saturating_add(dq.unsigned_abs());

        sigma.phase_offsets[m] = children[m].phase_q.wrapping_sub(parent.phase_q) as i32;
    }
    sigma.l1_norm = l1;

    (parent, sigma)
}

/// Reconstructs 8 non-negative sibling values summing bit-identically to `parent_val`.
fn reconstruct_nonneg_octant(parent_val: i64, detail: &[i64; 8]) -> [i64; 8] {
    let target = parent_val.max(0);
    let mut out = [0_i64; 8];
    let mut any_neg = false;
    for m in 0..8 {
        out[m] = octant_baseline(target, m) + detail[m];
        if out[m] < 0 {
            any_neg = true;
        }
    }
    if !any_neg {
        return out;
    }

    // Find tightest integer scale num/den keeping b[m] + detail[m] * num/den >= 0.
    let mut num = 1_i128;
    let mut den = 1_i128;
    for m in 0..8 {
        let b = octant_baseline(target, m);
        let d = detail[m];
        if d < 0 && b + d < 0 {
            let cand_num = b as i128;
            let cand_den = (-d) as i128;
            if cand_num * den < num * cand_den {
                num = cand_num;
                den = cand_den;
            }
        }
    }

    let mut sum = 0_i128;
    for m in 0..8 {
        let b = octant_baseline(target, m) as i128;
        let scaled = if den > 0 {
            (detail[m] as i128 * num) / den
        } else {
            0
        };
        let v = (b + scaled).max(0);
        out[m] = v as i64;
        sum += v;
    }

    let mut rem = target as i128 - sum;
    let mut slot = 0usize;
    while rem > 0 {
        out[slot] += 1;
        rem -= 1;
        slot = (slot + 1) & 7;
    }
    let mut guard = 0usize;
    while rem < 0 && guard < 64 {
        if out[slot] > 0 {
            out[slot] -= 1;
            rem += 1;
        }
        slot = (slot + 1) & 7;
        guard += 1;
    }

    out
}

/// Reifies 1 parent cell + optional `WaveletSigma` into 8 sibling fine cells with `0_i64` drift.
pub fn reify_octant(parent: &CellQuanta, sigma: Option<&WaveletSigma>) -> [CellQuanta; 8] {
    let mut children = [CellQuanta::default(); 8];
    match sigma {
        None => {
            for m in 0..8 {
                for c in 0..N_CHANNELS {
                    children[m].channels[c] = octant_baseline(parent.channels[c], m);
                }
                for a in 0..3 {
                    children[m].momentum[a] = octant_baseline(parent.momentum[a], m);
                }
                children[m].energy = octant_baseline(parent.energy, m);
                children[m].charge = octant_baseline(parent.charge, m);
                children[m].phase_q = parent.phase_q;
            }
        }
        Some(w) => {
            for c in 0..N_CHANNELS {
                let vals = reconstruct_nonneg_octant(parent.channels[c], &w.ch_detail[c]);
                for m in 0..8 {
                    children[m].channels[c] = vals[m];
                }
            }
            let energies = reconstruct_nonneg_octant(parent.energy, &w.energy_detail);
            for m in 0..8 {
                for a in 0..3 {
                    children[m].momentum[a] =
                        octant_baseline(parent.momentum[a], m) + w.mom_detail[a][m];
                }
                children[m].energy = energies[m];
                children[m].charge = octant_baseline(parent.charge, m) + w.charge_detail[m];
                children[m].phase_q = parent.phase_q.wrapping_add(w.phase_offsets[m] as u32);
            }
        }
    }
    children
}

#[inline]
fn octant_slot(x: i64, y: i64, z: i64) -> usize {
    ((z.rem_euclid(2) as usize) << 2)
        | ((y.rem_euclid(2) as usize) << 1)
        | (x.rem_euclid(2) as usize)
}

/// Generates a deterministic zero-sum 8-slot ripple bounded by `max_amp` (exact sum == 0).
fn zero_sum_ripple(seed: u64, layer: u8, parent_xyz: [i64; 3], tag: u64, max_amp: i64) -> [i64; 8] {
    if max_amp <= 0 {
        return [0; 8];
    }
    let mut h = splitmix64(
        seed ^ morton_code_64(layer, parent_xyz)
            ^ tag.wrapping_mul(0xD1B5_4A32_D192_ED03),
    );
    let mut r = [0_i64; 8];
    let span = (2 * max_amp + 1) as u64;
    for pair in 0..4 {
        h = splitmix64(h);
        let v = (h % span) as i64 - max_amp;
        r[2 * pair] = v;
        r[2 * pair + 1] = -v;
    }
    r
}

/// Scale-consistent deterministic vacuum baseline for cell `(layer, cell_xyz)`.
///
/// Satisfies `sum_{8 children} vacuum_cell(seed, k, child) == vacuum_cell(seed, k+1, parent)`
/// bit-exactly for every `k >= 0` and every coordinate in `Z^3`.
pub fn vacuum_cell(universe_seed: u64, layer: u8, cell_xyz: [i64; 3]) -> CellQuanta {
    let top = MAX_VAC_RIPPLE_LAYER.max(layer);
    let shift = 3 * (top as u32);
    let mut cell = CellQuanta {
        channels: [VAC_CH_QUANTA_K0.saturating_mul(1_i64.checked_shl(shift).unwrap_or(i64::MAX));
            N_CHANNELS],
        momentum: [0; 3],
        energy: VAC_ENERGY_QUANTA_K0.saturating_mul(1_i64.checked_shl(shift).unwrap_or(i64::MAX)),
        charge: 0,
        phase_q: 0,
        flags: 0,
    };

    if layer >= MAX_VAC_RIPPLE_LAYER {
        let ph_hash = splitmix64(universe_seed ^ morton_code_64(layer, cell_xyz));
        cell.phase_q = (ph_hash >> 32) as u32;
        return cell;
    }

    // Descend from `MAX_VAC_RIPPLE_LAYER` down to `layer`, adding exact zero-sum octant ripples.
    for lvl in (layer..MAX_VAC_RIPPLE_LAYER).rev() {
        let step_shift = (lvl - layer) as u32;
        let cx = cell_xyz[0].div_euclid(1_i64 << step_shift);
        let cy = cell_xyz[1].div_euclid(1_i64 << step_shift);
        let cz = cell_xyz[2].div_euclid(1_i64 << step_shift);
        let parent_xyz = [cx.div_euclid(2), cy.div_euclid(2), cz.div_euclid(2)];
        let slot = octant_slot(cx, cy, cz);

        let amp_ch = 128_i64 << (3 * lvl as u32).min(24);
        let amp_en = 256_i64 << (3 * lvl as u32).min(24);
        let amp_q = 64_i64 << (3 * lvl as u32).min(24);

        for c in 0..N_CHANNELS {
            let rip = zero_sum_ripple(universe_seed, lvl, parent_xyz, c as u64 + 1, amp_ch);
            cell.channels[c] = octant_baseline(cell.channels[c], slot) + rip[slot];
        }
        let rip_e = zero_sum_ripple(universe_seed, lvl, parent_xyz, 11, amp_en);
        cell.energy = octant_baseline(cell.energy, slot) + rip_e[slot];

        let rip_q = zero_sum_ripple(universe_seed, lvl, parent_xyz, 17, amp_q);
        cell.charge = octant_baseline(cell.charge, slot) + rip_q[slot];
    }

    let ph_hash = splitmix64(universe_seed ^ morton_code_64(layer, cell_xyz));
    cell.phase_q = (ph_hash >> 32) as u32;
    cell
}

/// Sparse `8^3` brick storing exact conserved `CellQuanta` and optional subgrid `WaveletSigma`.
#[derive(Clone, Debug)]
pub struct Brick {
    pub key: BrickKey,
    pub cells: Box<[CellQuanta; BRICK_CELLS]>,
    pub subgrid_wavelets: Box<[Option<WaveletSigma>; BRICK_CELLS]>,
    pub dirty: bool,
}

impl Brick {
    #[inline]
    pub const fn cell_index(lx: usize, ly: usize, lz: usize) -> usize {
        (lz * BRICK_DIM + ly) * BRICK_DIM + lx
    }

    #[inline]
    pub const fn local_coords(idx: usize) -> [usize; 3] {
        let lx = idx % BRICK_DIM;
        let ly = (idx / BRICK_DIM) % BRICK_DIM;
        let lz = idx / (BRICK_DIM * BRICK_DIM);
        [lx, ly, lz]
    }

    pub fn has_any_wavelet(&self) -> bool {
        self.subgrid_wavelets.iter().any(Option::is_some)
    }
}

/// Materializes the deterministic scale-consistent vacuum brick for `key`.
pub fn vacuum_brick(universe_seed: u64, key: BrickKey) -> Brick {
    let origin = key.world_cell_origin();
    let mut cells = Box::new([CellQuanta::default(); BRICK_CELLS]);
    for lz in 0..BRICK_DIM {
        for ly in 0..BRICK_DIM {
            for lx in 0..BRICK_DIM {
                let idx = Brick::cell_index(lx, ly, lz);
                cells[idx] = vacuum_cell(
                    universe_seed,
                    key.layer,
                    [
                        origin[0] + lx as i64,
                        origin[1] + ly as i64,
                        origin[2] + lz as i64,
                    ],
                );
            }
        }
    }
    Brick {
        key,
        cells,
        subgrid_wavelets: Box::new([None; BRICK_CELLS]),
        dirty: false,
    }
}

/// Open-system free-energy accounting ledger (tracks exact quanta injected and radiated).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct EnergyLedger {
    pub injected: i128,
    pub radiated: i128,
}

/// Exact `i128` global anomaly summed over all leaf cells relative to the deterministic vacuum.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct WorldAnomaly {
    pub channels: [i128; N_CHANNELS],
    pub mass: i128,
    pub momentum: [i128; 3],
    pub energy: i128,
    pub charge: i128,
}

impl WorldAnomaly {
    /// Closed energy total `anomaly.energy + ledger.radiated - ledger.injected` (exact invariant).
    #[inline]
    pub const fn closed_energy(&self, ledger: &EnergyLedger) -> i128 {
        self.energy + ledger.radiated - ledger.injected
    }
}

/// Extensive integer flux delta transferred across one cell face.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CellQuantaDelta {
    pub channels: [i64; N_CHANNELS],
    pub momentum: [i64; 3],
    pub energy: i64,
    pub charge: i64,
}

impl CellQuantaDelta {
    #[inline]
    pub fn add_assign(&mut self, rhs: &Self) {
        for c in 0..N_CHANNELS {
            self.channels[c] += rhs.channels[c];
        }
        for a in 0..3 {
            self.momentum[a] += rhs.momentum[a];
        }
        self.energy += rhs.energy;
        self.charge += rhs.charge;
    }

    #[inline]
    pub fn sub_assign(&mut self, rhs: &Self) {
        for c in 0..N_CHANNELS {
            self.channels[c] -= rhs.channels[c];
        }
        for a in 0..3 {
            self.momentum[a] -= rhs.momentum[a];
        }
        self.energy -= rhs.energy;
        self.charge -= rhs.charge;
    }

    #[inline]
    pub const fn is_zero(&self) -> bool {
        self.channels[0] == 0
            && self.channels[1] == 0
            && self.channels[2] == 0
            && self.channels[3] == 0
            && self.momentum[0] == 0
            && self.momentum[1] == 0
            && self.momentum[2] == 0
            && self.energy == 0
            && self.charge == 0
    }
}

/// Key for a coarse-fine Berger-Colella interface face on an unrefined coarse cell.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FluxRegisterKey {
    pub coarse_layer: u8,
    pub coarse_cell_xyz: [i64; 3],
    /// Encodes `(axis * 2 + is_pos)` in `0..6` for the face bordering a refined neighbor.
    pub face_axis_sign: u8,
}

/// Berger-Colella flux register accumulating `F_coarse - sum(F_fine)` across coarse-fine seams.
#[derive(Clone, Debug, Default)]
pub struct FluxRegister {
    entries: HashMap<FluxRegisterKey, CellQuantaDelta>,
}

impl FluxRegister {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn record_coarse(&mut self, key: FluxRegisterKey, delta: &CellQuantaDelta) {
        self.entries.entry(key).or_default().add_assign(delta);
    }

    pub fn record_fine(&mut self, key: FluxRegisterKey, delta: &CellQuantaDelta) {
        self.entries.entry(key).or_default().sub_assign(delta);
    }

    pub fn iter(&self) -> impl Iterator<Item = (&FluxRegisterKey, &CellQuantaDelta)> {
        self.entries.iter()
    }
}

/// Public frustum descriptor exposed to external GPU tricubic pyramid renderers.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BrickFrustumDescriptor {
    pub key: BrickKey,
    pub world_min: [f64; 3],
    pub voxel_size: f64,
    pub lod_octave: u8,
}

/// Unbounded `Z^3` sparse multi-octave `8^3` brick pyramid with exact conservation.
#[derive(Clone, Debug)]
pub struct BrickPyramid {
    pub universe_seed: u64,
    pub base_kernel: LocalKernel,
    pub layer_kernels: Vec<LocalKernel>,
    pub layer_programs: Vec<KernelProgram>,
    pub bricks: HashMap<BrickKey, Brick, MortonBuildHasher>,
    pub ledger: EnergyLedger,
    pub tick: u64,
    pub max_layer: u8,
    /// When `true` (default), dense clusters reaching an unloaded brick frontier automatically
    /// materialize neighbor bricks in unbounded `Z^3`. Set `false` for bounded probe screening.
    pub auto_expand_frontier: bool,
}

impl BrickPyramid {
    pub fn new(universe_seed: u64, base_kernel: LocalKernel) -> Self {
        Self::with_auto_frontier(universe_seed, base_kernel, true)
    }

    pub fn with_auto_frontier(
        universe_seed: u64,
        base_kernel: LocalKernel,
        auto_expand_frontier: bool,
    ) -> Self {
        let base_program = KernelProgram::from_kernel(&base_kernel);
        Self {
            universe_seed,
            base_kernel,
            layer_kernels: vec![base_kernel],
            layer_programs: vec![base_program],
            bricks: HashMap::with_hasher(MortonBuildHasher),
            ledger: EnergyLedger::default(),
            tick: 0,
            max_layer: 0,
            auto_expand_frontier,
        }
    }

    /// Constructs a pyramid driven directly by a composable [`KernelProgram`].
    pub fn with_program(
        universe_seed: u64,
        base_program: KernelProgram,
        auto_expand_frontier: bool,
    ) -> Self {
        let base_kernel = base_program.to_approx_kernel();
        Self {
            universe_seed,
            base_kernel,
            layer_kernels: vec![base_kernel],
            layer_programs: vec![base_program],
            bricks: HashMap::with_hasher(MortonBuildHasher),
            ledger: EnergyLedger::default(),
            tick: 0,
            max_layer: 0,
            auto_expand_frontier,
        }
    }

    #[inline]
    pub fn kernel_for_layer(&self, layer: u8) -> LocalKernel {
        self.layer_kernels
            .get(layer as usize)
            .copied()
            .unwrap_or(self.base_kernel)
    }

    /// Returns the composable [`KernelProgram`] active at octave `layer`.
    #[inline]
    pub fn program_for_layer(&self, layer: u8) -> KernelProgram {
        self.layer_programs
            .get(layer as usize)
            .copied()
            .unwrap_or_else(|| KernelProgram::from_kernel(&self.kernel_for_layer(layer)))
    }

    /// Sets the `LocalKernel` used for octave `layer`, extending `layer_kernels` and
    /// `layer_programs` cleanly.
    pub fn set_layer_kernel(&mut self, layer: u8, kernel: LocalKernel) {
        let idx = layer as usize;
        if self.layer_kernels.len() <= idx {
            self.layer_kernels.resize(idx + 1, self.base_kernel);
        }
        self.layer_kernels[idx] = kernel;
        let prog = KernelProgram::from_kernel(&kernel);
        let default_prog = self
            .layer_programs
            .first()
            .copied()
            .unwrap_or_else(|| KernelProgram::from_kernel(&self.base_kernel));
        if self.layer_programs.len() <= idx {
            self.layer_programs.resize(idx + 1, default_prog);
        }
        self.layer_programs[idx] = prog;
        if layer == 0 {
            self.base_kernel = kernel;
        }
        self.max_layer = self.max_layer.max(layer);
    }

    /// Sets the composable [`KernelProgram`] used for octave `layer`, synchronizing the
    /// approximate `layer_kernels` metadata.
    pub fn set_layer_program(&mut self, layer: u8, prog: KernelProgram) {
        let idx = layer as usize;
        let default_prog = self
            .layer_programs
            .first()
            .copied()
            .unwrap_or_else(|| KernelProgram::from_kernel(&self.base_kernel));
        if self.layer_programs.len() <= idx {
            self.layer_programs.resize(idx + 1, default_prog);
        }
        self.layer_programs[idx] = prog;

        let approx = prog.to_approx_kernel();
        if self.layer_kernels.len() <= idx {
            self.layer_kernels.resize(idx + 1, self.base_kernel);
        }
        self.layer_kernels[idx] = approx;
        if layer == 0 {
            self.base_kernel = approx;
        }
        self.max_layer = self.max_layer.max(layer);
    }

    /// Deterministically seeds bricks in `brick_min..=brick_max` at octave `layer` with perturbed
    /// multi-channel intensive densities around `mean_density ± amplitude`.
    pub fn seed_noisy_bricks(
        &mut self,
        layer: u8,
        brick_min: [i64; 3],
        brick_max: [i64; 3],
        seed: u64,
        mean_density: f64,
        amplitude: f64,
    ) {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_unit = || -> f64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = splitmix64(state);
            ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        for bz in brick_min[2]..=brick_max[2] {
            for by in brick_min[1]..=brick_max[1] {
                for bx in brick_min[0]..=brick_max[0] {
                    let key = BrickKey::new(layer, [bx, by, bz]);
                    let brick = self.ensure_brick(key);
                    for lz in 0..BRICK_DIM {
                        for ly in 0..BRICK_DIM {
                            for lx in 0..BRICK_DIM {
                                let r_d = (next_unit() * 2.0 - 1.0) * amplitude;
                                let d = (mean_density + r_d).max(0.01);
                                let r_c = (next_unit() * 2.0 - 1.0) * 0.25;
                                let r_p = next_unit() * TAU;
                                let (sp, cp) = r_p.sin_cos();
                                let channels = [
                                    0.25 * d * (1.0 + 0.18 * cp),
                                    0.25 * d * (1.0 - 0.18 * cp),
                                    0.25 * d * (1.0 + 0.18 * sp),
                                    0.25 * d * (1.0 - 0.18 * sp),
                                ];
                                let mom = [
                                    (next_unit() * 2.0 - 1.0) * 0.05,
                                    (next_unit() * 2.0 - 1.0) * 0.05,
                                    (next_unit() * 2.0 - 1.0) * 0.05,
                                ];
                                let _sigma_draw = next_unit();
                                brick.cells[Brick::cell_index(lx, ly, lz)] =
                                    CellQuanta::from_intensive(
                                        channels,
                                        0.25 + 0.5 * d,
                                        r_c,
                                        mom,
                                        r_p,
                                        layer,
                                    );
                            }
                        }
                    }
                    brick.dirty = true;
                }
            }
        }
    }

    /// Spatial variance of intensive total density across loaded bricks at octave `layer`.
    pub fn layer_density_variance(&self, layer: u8) -> f64 {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for (key, brick) in &self.bricks {
            if key.layer != layer {
                continue;
            }
            for cell in brick.cells.iter() {
                sum += cell.intensive_density(layer);
                count += 1;
            }
        }
        if count == 0 {
            return 0.0;
        }
        let mean = sum / count as f64;
        let mut var = 0.0_f64;
        for (key, brick) in &self.bricks {
            if key.layer != layer {
                continue;
            }
            for cell in brick.cells.iter() {
                let d = cell.intensive_density(layer) - mean;
                var += d * d;
            }
        }
        var / count as f64
    }

    /// Maximum subgrid + spatial deviation `wavelet_l1_intensive + |rho - mean_rho|` over loaded
    /// leaf cells at octave `layer`.
    pub fn layer_max_sigma(&self, layer: u8) -> f64 {
        let inv = 1.0 / CellQuanta::quanta_unit_f64(layer);
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for (&key, brick) in &self.bricks {
            if key.layer != layer {
                continue;
            }
            let origin = key.world_cell_origin();
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let w = [
                            origin[0] + lx as i64,
                            origin[1] + ly as i64,
                            origin[2] + lz as i64,
                        ];
                        if self.is_cell_refined(layer, w) {
                            continue;
                        }
                        sum += brick.cells[Brick::cell_index(lx, ly, lz)].mass() as f64 * inv;
                        count += 1;
                    }
                }
            }
        }
        if count == 0 {
            return 0.0;
        }
        let mean = sum / count as f64;
        let mut max_sig = 0.0_f64;
        for (&key, brick) in &self.bricks {
            if key.layer != layer {
                continue;
            }
            let origin = key.world_cell_origin();
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let w = [
                            origin[0] + lx as i64,
                            origin[1] + ly as i64,
                            origin[2] + lz as i64,
                        ];
                        if self.is_cell_refined(layer, w) {
                            continue;
                        }
                        let lidx = Brick::cell_index(lx, ly, lz);
                        let rho = brick.cells[lidx].mass() as f64 * inv;
                        let w_norm = brick.subgrid_wavelets[lidx]
                            .as_ref()
                            .map_or(0.0, |ws| ws.l1_norm as f64 * inv);
                        max_sig = max_sig.max(w_norm + (rho - mean).abs());
                    }
                }
            }
        }
        max_sig
    }

    /// Returns true if coarse cell `(layer, cell_xyz)` is covered by a loaded child brick at `layer - 1`.
    #[inline]
    pub fn is_cell_refined(&self, layer: u8, cell_xyz: [i64; 3]) -> bool {
        if layer == 0 {
            return false;
        }
        let child_brick = BrickKey::new(
            layer - 1,
            [
                cell_xyz[0].div_euclid(4),
                cell_xyz[1].div_euclid(4),
                cell_xyz[2].div_euclid(4),
            ],
        );
        self.bricks.contains_key(&child_brick)
    }

    /// Reads cell `(layer, cell_xyz)` from loaded brick, else reifies from loaded parent, else vacuum.
    pub fn get_cell(&self, layer: u8, cell_xyz: [i64; 3]) -> CellQuanta {
        let (key, [lx, ly, lz]) = BrickKey::from_cell(layer, cell_xyz);
        if let Some(brick) = self.bricks.get(&key) {
            return brick.cells[Brick::cell_index(lx, ly, lz)];
        }

        // Walk up loaded ancestors to reify seamlessly when fine brick is absent.
        let mut cur_layer = layer;
        let mut cur_xyz = cell_xyz;
        let mut path: Vec<usize> = Vec::new();
        while cur_layer < self.max_layer.saturating_add(1) {
            let slot = octant_slot(cur_xyz[0], cur_xyz[1], cur_xyz[2]);
            let parent_xyz = [
                cur_xyz[0].div_euclid(2),
                cur_xyz[1].div_euclid(2),
                cur_xyz[2].div_euclid(2),
            ];
            let p_layer = cur_layer + 1;
            let (pkey, [plx, ply, plz]) = BrickKey::from_cell(p_layer, parent_xyz);
            path.push(slot);
            if let Some(pbrick) = self.bricks.get(&pkey) {
                let pidx = Brick::cell_index(plx, ply, plz);
                let mut val = pbrick.cells[pidx];
                let mut first_wavelet = pbrick.subgrid_wavelets[pidx].as_ref();
                for &s in path.iter().rev() {
                    let kids = reify_octant(&val, first_wavelet);
                    val = kids[s];
                    first_wavelet = None;
                }
                return val;
            }
            cur_layer = p_layer;
            cur_xyz = parent_xyz;
        }

        vacuum_cell(self.universe_seed, layer, cell_xyz)
    }

    /// Ensures brick `key` is loaded, reifying from loaded parent/ancestors + `WaveletSigma`
    /// if present (preserving proper nesting and exact `0_i128` conservation).
    pub fn ensure_brick(&mut self, key: BrickKey) -> &mut Brick {
        if key.layer > self.max_layer {
            self.max_layer = key.layer;
        }
        if !self.bricks.contains_key(&key) {
            let pkey = key.parent();
            if !self.bricks.contains_key(&pkey) && pkey.layer <= self.max_layer {
                // If any coarser ancestor is loaded, materialize intermediate parent first so
                // leaf ownership and WaveletSigma transfer down without double-counting.
                let mut anc = pkey.parent();
                let mut has_loaded_ancestor = false;
                while anc.layer <= self.max_layer {
                    if self.bricks.contains_key(&anc) {
                        has_loaded_ancestor = true;
                        break;
                    }
                    anc = anc.parent();
                }
                if has_loaded_ancestor {
                    let _ = self.ensure_brick(pkey);
                }
            }
            let brick = if let Some(parent) = self.bricks.get_mut(&pkey) {
                let oct = key.child_octant_in_parent();
                let mut cells = Box::new([CellQuanta::default(); BRICK_CELLS]);
                for pz_off in 0..4 {
                    for py_off in 0..4 {
                        for px_off in 0..4 {
                            let plx = oct[0] * 4 + px_off;
                            let ply = oct[1] * 4 + py_off;
                            let plz = oct[2] * 4 + pz_off;
                            let pidx = Brick::cell_index(plx, ply, plz);
                            let pcell = parent.cells[pidx];
                            let w = parent.subgrid_wavelets[pidx].take();
                            let kids = reify_octant(&pcell, w.as_ref());
                            for m in 0..8 {
                                let lx = px_off * 2 + (m & 1);
                                let ly = py_off * 2 + ((m >> 1) & 1);
                                let lz = pz_off * 2 + ((m >> 2) & 1);
                                cells[Brick::cell_index(lx, ly, lz)] = kids[m];
                            }
                        }
                    }
                }
                Brick {
                    key,
                    cells,
                    subgrid_wavelets: Box::new([None; BRICK_CELLS]),
                    dirty: false,
                }
            } else {
                vacuum_brick(self.universe_seed, key)
            };
            self.bricks.insert(key, brick);
        }
        self.bricks.get_mut(&key).expect("brick just inserted")
    }

    /// Writes `cell` at `(layer, cell_xyz)`, allocating its brick if needed.
    pub fn set_cell(&mut self, layer: u8, cell_xyz: [i64; 3], cell: CellQuanta) {
        let (key, [lx, ly, lz]) = BrickKey::from_cell(layer, cell_xyz);
        let brick = self.ensure_brick(key);
        brick.cells[Brick::cell_index(lx, ly, lz)] = cell;
        brick.dirty = true;
    }

    /// Graduates a loaded child brick into its parent brick (storing exact `WaveletSigma`),
    /// then unloads the child brick with `0_i128` conservation drift.
    pub fn unload_brick_to_parent(&mut self, key: BrickKey) -> bool {
        let Some(child) = self.bricks.remove(&key) else {
            return false;
        };

        // Pure unmodified vacuum brick with no wavelets unloads directly only if no parent holds it.
        let pkey = key.parent();
        if !child.has_any_wavelet() && !self.bricks.contains_key(&pkey) {
            let vac = vacuum_brick(self.universe_seed, key);
            if *child.cells == *vac.cells {
                return true;
            }
        }

        let oct = key.child_octant_in_parent();
        let parent = self.ensure_brick(pkey);
        for pz_off in 0..4 {
            for py_off in 0..4 {
                for px_off in 0..4 {
                    let mut kids = [CellQuanta::default(); 8];
                    for m in 0..8 {
                        let lx = px_off * 2 + (m & 1);
                        let ly = py_off * 2 + ((m >> 1) & 1);
                        let lz = pz_off * 2 + ((m >> 2) & 1);
                        kids[m] = child.cells[Brick::cell_index(lx, ly, lz)];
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
        true
    }

    /// Exact `i128` global anomaly summed over every leaf cell in the sparse pyramid.
    pub fn world_anomaly(&self) -> WorldAnomaly {
        let mut total = WorldAnomaly::default();
        for (&key, brick) in &self.bricks {
            let origin = key.world_cell_origin();
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let cell_xyz = [
                            origin[0] + lx as i64,
                            origin[1] + ly as i64,
                            origin[2] + lz as i64,
                        ];
                        if self.is_cell_refined(key.layer, cell_xyz) {
                            continue;
                        }
                        let cell = brick.cells[Brick::cell_index(lx, ly, lz)];
                        let vac = vacuum_cell(self.universe_seed, key.layer, cell_xyz);
                        for c in 0..N_CHANNELS {
                            let d = cell.channels[c] as i128 - vac.channels[c] as i128;
                            total.channels[c] += d;
                            total.mass += d;
                        }
                        for a in 0..3 {
                            total.momentum[a] +=
                                cell.momentum[a] as i128 - vac.momentum[a] as i128;
                        }
                        total.energy += cell.energy as i128 - vac.energy as i128;
                        total.charge += cell.charge as i128 - vac.charge as i128;
                    }
                }
            }
        }
        total
    }

    /// Exact closed-system energy invariant (`anomaly.energy + radiated - injected`).
    pub fn closed_energy_total(&self) -> i128 {
        self.world_anomaly().closed_energy(&self.ledger)
    }

    /// Streams bricks inside `window`'s moving refinement frustum (reifying from parent +
    /// `WaveletSigma` when available) and coarsens/unloads trailing fine bricks outside it.
    pub fn pan_frustum(&mut self, window: &ObserverWindow) {
        let focal = window.focal_layer.0 as u8;
        let min_layer = window.min_resolved_layer().0 as u8;
        let radius_bricks = ((window.horizon_radius as i64) + BRICK_DIM as i64 - 1)
            .div_euclid(BRICK_DIM as i64)
            .max(1);

        let mut keep_keys: HashSet<BrickKey> = HashSet::new();

        for layer in min_layer..=focal {
            let shift = (layer - min_layer) as u32;
            let c_layer = [
                window.center[0].div_euclid(1_i64 << shift),
                window.center[1].div_euclid(1_i64 << shift),
                window.center[2].div_euclid(1_i64 << shift),
            ];
            let (cb, _) = BrickKey::from_cell(layer, c_layer);
            let r = radius_bricks;
            for dz in -r..=r {
                for dy in -r..=r {
                    for dx in -r..=r {
                        let k = BrickKey::new(
                            layer,
                            [cb.brick_xyz[0] + dx, cb.brick_xyz[1] + dy, cb.brick_xyz[2] + dz],
                        );
                        keep_keys.insert(k);
                    }
                }
            }
        }

        // Load coarse-to-fine so reification pulls exact WaveletSigma from parent bricks.
        for layer in (min_layer..=focal).rev() {
            let layer_keys: Vec<BrickKey> = keep_keys
                .iter()
                .copied()
                .filter(|k| k.layer == layer)
                .collect();
            for key in layer_keys {
                let _ = self.ensure_brick(key);
            }
        }

        // Unload fine-to-coarse any bricks at `layer <= focal` outside the active frustum.
        for layer in min_layer..=focal {
            let to_unload: Vec<BrickKey> = self
                .bricks
                .keys()
                .copied()
                .filter(|k| k.layer == layer && !keep_keys.contains(k))
                .collect();
            for key in to_unload {
                self.unload_brick_to_parent(key);
            }
        }
    }

    /// Returns descriptors for all bricks currently loaded inside `window`'s frustum.
    pub fn frustum_bricks(&self, window: &ObserverWindow) -> Vec<BrickFrustumDescriptor> {
        let focal = window.focal_layer.0 as u8;
        let min_layer = window.min_resolved_layer().0 as u8;
        let mut out = Vec::new();

        for &key in self.bricks.keys() {
            if key.layer < min_layer || key.layer > focal.saturating_add(2) {
                continue;
            }
            let voxel_size = (1_u64 << key.layer as u32) as f64;
            let brick_span = voxel_size * BRICK_DIM as f64;
            let world_min = [
                key.brick_xyz[0] as f64 * brick_span,
                key.brick_xyz[1] as f64 * brick_span,
                key.brick_xyz[2] as f64 * brick_span,
            ];
            out.push(BrickFrustumDescriptor {
                key,
                world_min,
                voxel_size,
                lod_octave: key.layer,
            });
        }
        out.sort_by_key(|d| (d.lod_octave, d.key.brick_xyz));
        out
    }

    /// Packs a `(BRICK_DIM + 2*halo)^3` padded brick (`halo = 2` -> `12x12x12 = 1728` entries)
    /// into `[u0, u1, u2, u3, energy, charge, phase_rad, sigma_norm]` in intensive `f32` units
    /// with seamless ghost borders for crack-free C1 GPU tricubic raymarching.
    pub fn pack_padded_brick_f32(&self, key: BrickKey, halo: usize, out: &mut Vec<[f32; 8]>) {
        let side = BRICK_DIM + 2 * halo;
        out.clear();
        out.reserve(side * side * side);
        let origin = key.world_cell_origin();
        let inv = 1.0 / CellQuanta::quanta_unit_f64(key.layer);
        let phase_scale = TAU / (u32::MAX as f64 + 1.0);
        let brick_ref = self.bricks.get(&key);

        for oz in 0..side {
            let cz = origin[2] + oz as i64 - halo as i64;
            for oy in 0..side {
                let cy = origin[1] + oy as i64 - halo as i64;
                for ox in 0..side {
                    let cx = origin[0] + ox as i64 - halo as i64;
                    let cell = self.get_cell(key.layer, [cx, cy, cz]);
                    let sigma_norm = if ox >= halo
                        && ox < halo + BRICK_DIM
                        && oy >= halo
                        && oy < halo + BRICK_DIM
                        && oz >= halo
                        && oz < halo + BRICK_DIM
                    {
                        let lidx = Brick::cell_index(ox - halo, oy - halo, oz - halo);
                        brick_ref
                            .and_then(|b| b.subgrid_wavelets[lidx].as_ref())
                            .map_or(0.0_f32, |w| (w.l1_norm as f64 * inv) as f32)
                    } else {
                        0.0_f32
                    };
                    out.push([
                        (cell.channels[0] as f64 * inv) as f32,
                        (cell.channels[1] as f64 * inv) as f32,
                        (cell.channels[2] as f64 * inv) as f32,
                        (cell.channels[3] as f64 * inv) as f32,
                        (cell.energy as f64 * inv) as f32,
                        (cell.charge as f64 * inv) as f32,
                        (cell.phase_q as f64 * phase_scale) as f32,
                        sigma_norm,
                    ]);
                }
            }
        }
    }

    /// Evaluates admittance-weighted multiscale potential `Phi_k` across `layer..=min(layer+6, max_layer)`.
    pub fn multiscale_phi_at(&self, layer: u8, cell_xyz: [i64; 3]) -> f64 {
        let local_cell = self.get_cell(layer, cell_xyz);
        let inv0 = 1.0 / CellQuanta::quanta_unit_f64(layer);
        let rho_norm = (local_cell.mass() as f64 * inv0).max(0.0);
        let adm = 1.0 / (1.0 + 2.5 * rho_norm);

        let top = (layer.saturating_add(6)).min(self.max_layer);
        let mut phi = 0.0_f64;
        let mut weight = 1.0_f64;
        let mut cur_xyz = cell_xyz;

        for oct in layer..=top {
            let c = self.get_cell(oct, cur_xyz);
            let inv = 1.0 / CellQuanta::quanta_unit_f64(oct);
            let rho = c.mass() as f64 * inv;
            let en = c.energy as f64 * inv;
            // Potential combines density excess and free-energy elevation; high admittance conducts it.
            let local_phi = rho + 0.5 * en;
            phi += weight * (if oct == layer { 1.0 } else { adm }) * local_phi;
            weight *= 0.5;
            cur_xyz = [
                cur_xyz[0].div_euclid(2),
                cur_xyz[1].div_euclid(2),
                cur_xyz[2].div_euclid(2),
            ];
        }
        phi
    }

    /// Central-difference gradient of admittance-weighted multiscale potential `Phi_k`.
    pub fn grad_phi_at(&self, layer: u8, cell_xyz: [i64; 3]) -> [f64; 3] {
        let px = self.multiscale_phi_at(layer, [cell_xyz[0] + 1, cell_xyz[1], cell_xyz[2]]);
        let mx = self.multiscale_phi_at(layer, [cell_xyz[0] - 1, cell_xyz[1], cell_xyz[2]]);
        let py = self.multiscale_phi_at(layer, [cell_xyz[0], cell_xyz[1] + 1, cell_xyz[2]]);
        let my = self.multiscale_phi_at(layer, [cell_xyz[0], cell_xyz[1] - 1, cell_xyz[2]]);
        let pz = self.multiscale_phi_at(layer, [cell_xyz[0], cell_xyz[1], cell_xyz[2] + 1]);
        let mz = self.multiscale_phi_at(layer, [cell_xyz[0], cell_xyz[1], cell_xyz[2] - 1]);
        [0.5 * (px - mx), 0.5 * (py - my), 0.5 * (pz - mz)]
    }

    /// Mean normalized `WaveletSigma` magnitude stored on coarse bricks surrounding `window`.
    pub fn outer_wavelet_sigma(&self, window: &ObserverWindow) -> f64 {
        let focal = window.focal_layer.0 as u8;
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for (&key, brick) in &self.bricks {
            if key.layer <= focal {
                continue;
            }
            let inv = 1.0 / CellQuanta::quanta_unit_f64(key.layer);
            for w in brick.subgrid_wavelets.iter().flatten() {
                sum += w.l1_norm as f64 * inv;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f64
        }
    }

    /// Auto-materializes immediate neighbor bricks at `layer` when any boundary cell of a loaded
    /// brick deviates from vacuum, so moving packets seamlessly expand into unbounded `Z^3`.
    fn activate_frontier_neighbors(&mut self, layer: u8) {
        let keys: Vec<BrickKey> = self
            .bricks
            .keys()
            .copied()
            .filter(|k| k.layer == layer)
            .collect();
        let mut to_load: Vec<BrickKey> = Vec::new();
        for key in keys {
            let Some(brick) = self.bricks.get(&key) else {
                continue;
            };
            let mut faces_active = [false; 6];
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let on_face = lx == 0
                            || lx == BRICK_DIM - 1
                            || ly == 0
                            || ly == BRICK_DIM - 1
                            || lz == 0
                            || lz == BRICK_DIM - 1;
                        if !on_face {
                            continue;
                        }
                        let cell = brick.cells[Brick::cell_index(lx, ly, lz)];
                        let vac_mass = (4 * VAC_CH_QUANTA_K0)
                            .saturating_mul(1_i64.checked_shl(3 * layer as u32).unwrap_or(1));
                        let mass_thresh = 150_000_i64
                            .saturating_mul(1_i64.checked_shl(3 * layer as u32).unwrap_or(1));
                        let active = (cell.mass() - vac_mass) > mass_thresh;
                        if !active {
                            continue;
                        }
                        if lx == 0 {
                            faces_active[0] = true;
                        }
                        if lx == BRICK_DIM - 1 {
                            faces_active[1] = true;
                        }
                        if ly == 0 {
                            faces_active[2] = true;
                        }
                        if ly == BRICK_DIM - 1 {
                            faces_active[3] = true;
                        }
                        if lz == 0 {
                            faces_active[4] = true;
                        }
                        if lz == BRICK_DIM - 1 {
                            faces_active[5] = true;
                        }
                    }
                }
            }
            const DIRS: [[i64; 3]; 6] = [
                [-1, 0, 0],
                [1, 0, 0],
                [0, -1, 0],
                [0, 1, 0],
                [0, 0, -1],
                [0, 0, 1],
            ];
            for (d_idx, &flag) in faces_active.iter().enumerate() {
                if flag {
                    let nb = BrickKey::new(
                        layer,
                        [
                            key.brick_xyz[0] + DIRS[d_idx][0],
                            key.brick_xyz[1] + DIRS[d_idx][1],
                            key.brick_xyz[2] + DIRS[d_idx][2],
                        ],
                    );
                    if !self.bricks.contains_key(&nb) {
                        // Only auto-expand when parent isn't holding a coarse-fine seam.
                        let p_loaded = self.bricks.contains_key(&nb.parent());
                        if !p_loaded {
                            to_load.push(nb);
                        }
                    }
                }
            }
        }
        for nb in to_load {
            let _ = self.ensure_brick(nb);
        }
    }

    /// Advances only octave `layer` by one conservative step `dt` (respecting `auto_expand_frontier`),
    /// returning the mean intensive `|delta_mass|` across stepped cells.
    pub fn step_layer_isolated(&mut self, layer: u8, dt: f64) -> f64 {
        let activity = self.step_single_layer(layer, dt, None, None);
        self.tick += 1;
        activity
    }

    /// Advances the entire multi-octave pyramid by one top-level step using Berger-Oliger
    /// `dt_k = 2^k` recursive subcycling and Berger-Colella `FluxRegister` refluxing.
    pub fn step_hierarchy(&mut self, dt_base: f64) {
        let top = self
            .bricks
            .keys()
            .map(|k| k.layer)
            .max()
            .unwrap_or(0);
        self.max_layer = self.max_layer.max(top);
        let mut reg = FluxRegister::new();
        self.step_level_recursive(top, dt_base, &mut reg);
        self.tick += 1;
    }

    fn step_level_recursive(&mut self, layer: u8, dt_base: f64, parent_reg: &mut FluxRegister) {
        let has_finer = layer > 0 && self.bricks.keys().any(|k| k.layer == layer - 1);
        let mut child_reg = FluxRegister::new();

        // Advance `layer` by one step; record coarse fluxes on seams with `layer - 1`, and if
        // `parent_reg` is active, record fine fluxes on seams with `layer + 1`.
        let _ = self.step_single_layer(
            layer,
            dt_base,
            if has_finer { Some(&mut child_reg) } else { None },
            Some(parent_reg),
        );

        if has_finer {
            // Berger-Oliger `dt_k = 2^k`: 2 fine substeps per 1 coarse step.
            for _ in 0..2 {
                self.step_level_recursive(layer - 1, dt_base, &mut child_reg);
            }
            self.reflux_from_finer(layer, &child_reg);
        }
    }

    /// Steps all loaded bricks at `layer` with exact integer antisymmetric face fluxes,
    /// 24-point 3-shell kernel (`r^2 in {1, 2, 4}`), visco-elastoplastic yield stress,
    /// admittance-weighted multiscale `Phi_k`, stoichiometry, and open free-energy throughput.
    /// Returns mean intensive `|delta_mass|` across all stepped cells.
    fn step_single_layer(
        &mut self,
        layer: u8,
        dt: f64,
        mut record_coarse_for_finer: Option<&mut FluxRegister>,
        mut record_fine_for_coarser: Option<&mut FluxRegister>,
    ) -> f64 {
        if self.auto_expand_frontier {
            self.activate_frontier_neighbors(layer);
        }

        let p = self.program_for_layer(layer);
        let dt_eff = dt.max(0.0) * p.propagation_speed.max(0.0);
        if dt_eff == 0.0 {
            return 0.0;
        }

        let keys: Vec<BrickKey> = self
            .bricks
            .keys()
            .copied()
            .filter(|bk| bk.layer == layer)
            .collect();
        if keys.is_empty() {
            return 0.0;
        }

        let quanta_unit = CellQuanta::quanta_unit_f64(layer);
        let inv_unit = 1.0 / quanta_unit;
        let stiff_tot = p.stiff_tot.clamp(0.0, 0.06);
        let mut stiff_dev = [0.0_f64; N_CHANNELS];
        for c in 0..N_CHANNELS {
            stiff_dev[c] = (stiff_tot * p.channel_stiffness_scale[c].max(0.0)).min(0.025);
        }

        // Snapshot 12x12x12 padded bricks (halo = 2) for all active bricks on this layer.
        const HALO: usize = 2;
        const PSIDE: usize = BRICK_DIM + 2 * HALO;
        const PCELLS: usize = PSIDE * PSIDE * PSIDE;
        let p_idx = |x: usize, y: usize, z: usize| -> usize { (z * PSIDE + y) * PSIDE + x };

        let mut padded_cells: HashMap<BrickKey, Vec<CellQuanta>, MortonBuildHasher> =
            HashMap::with_hasher(MortonBuildHasher);
        let mut padded_mu: HashMap<BrickKey, Vec<[f64; N_CHANNELS]>, MortonBuildHasher> =
            HashMap::with_hasher(MortonBuildHasher);
        let mut padded_posm: HashMap<BrickKey, Vec<f64>, MortonBuildHasher> =
            HashMap::with_hasher(MortonBuildHasher);
        let mut padded_phi: HashMap<BrickKey, Vec<f64>, MortonBuildHasher> =
            HashMap::with_hasher(MortonBuildHasher);

        for &key in &keys {
            let origin = key.world_cell_origin();
            let mut cells = vec![CellQuanta::default(); PCELLS];
            let mut phi_buf = vec![0.0_f64; PCELLS];
            let center_brick = &self.bricks[&key];
            for oz in 0..PSIDE {
                let cz = origin[2] + oz as i64 - HALO as i64;
                let in_z = oz >= HALO && oz < HALO + BRICK_DIM;
                for oy in 0..PSIDE {
                    let cy = origin[1] + oy as i64 - HALO as i64;
                    let in_yz = in_z && oy >= HALO && oy < HALO + BRICK_DIM;
                    for ox in 0..PSIDE {
                        let cx = origin[0] + ox as i64 - HALO as i64;
                        let idx = p_idx(ox, oy, oz);
                        if in_yz && ox >= HALO && ox < HALO + BRICK_DIM {
                            cells[idx] = center_brick.cells
                                [Brick::cell_index(ox - HALO, oy - HALO, oz - HALO)];
                        } else if !self.auto_expand_frontier {
                            let (nb_key, [nlx, nly, nlz]) = BrickKey::from_cell(layer, [cx, cy, cz]);
                            if let Some(nb_brick) = self.bricks.get(&nb_key) {
                                cells[idx] = nb_brick.cells[Brick::cell_index(nlx, nly, nlz)];
                            } else {
                                // Clamped zero-Neumann reflection on bounded probes preserves
                                // scale-uniformity and matches GPU `fill_brick_halos`.
                                let clx = ox.saturating_sub(HALO).min(BRICK_DIM - 1);
                                let cly = oy.saturating_sub(HALO).min(BRICK_DIM - 1);
                                let clz = oz.saturating_sub(HALO).min(BRICK_DIM - 1);
                                cells[idx] = center_brick.cells[Brick::cell_index(clx, cly, clz)];
                            }
                        } else {
                            cells[idx] = self.get_cell(layer, [cx, cy, cz]);
                        }
                        if p.admittance_coupling != 0.0 {
                            phi_buf[idx] = self.multiscale_phi_at(layer, [cx, cy, cz]);
                        }
                    }
                }
            }

            // Compute chemical potential `mu` and `p_osm` on the 10x10x10 interior (1-cell halo).
            let mut mu = vec![[0.0_f64; N_CHANNELS]; PCELLS];
            let mut p_osm = vec![0.0_f64; PCELLS];

            // 6 axial shell-0 offsets, 12 edge shell-1 offsets, 6 axial-2 shell-2 offsets.
            const SHELL0: [(isize, isize, isize); 6] = [
                (-1, 0, 0),
                (1, 0, 0),
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1),
            ];
            const SHELL1: [(isize, isize, isize); 12] = [
                (-1, -1, 0),
                (-1, 1, 0),
                (1, -1, 0),
                (1, 1, 0),
                (-1, 0, -1),
                (-1, 0, 1),
                (1, 0, -1),
                (1, 0, 1),
                (0, -1, -1),
                (0, -1, 1),
                (0, 1, -1),
                (0, 1, 1),
            ];
            const SHELL2: [(isize, isize, isize); 6] = [
                (-2, 0, 0),
                (2, 0, 0),
                (0, -2, 0),
                (0, 2, 0),
                (0, 0, -2),
                (0, 0, 2),
            ];

            let vac_en_norm = VAC_ENERGY_QUANTA_K0 as f64 / QUANTA_SCALE as f64;
            for oz in 1..(PSIDE - 1) {
                for oy in 1..(PSIDE - 1) {
                    for ox in 1..(PSIDE - 1) {
                        let i = p_idx(ox, oy, oz);
                        let c_cell = cells[i];
                        let u = [
                            c_cell.channels[0] as f64 * inv_unit,
                            c_cell.channels[1] as f64 * inv_unit,
                            c_cell.channels[2] as f64 * inv_unit,
                            c_cell.channels[3] as f64 * inv_unit,
                        ];
                        let rho = u[0] + u[1] + u[2] + u[3];
                        let q_rho = 0.25 * rho;
                        let dev = [u[0] - q_rho, u[1] - q_rho, u[2] - q_rho, u[3] - q_rho];

                        let en_norm = c_cell.energy as f64 * inv_unit;
                        // Active drive scales cleanly to 0 when free energy drops to vacuum.
                        let g_active = if p.phi_in_rate > 0.0 || p.dissipation_rate > 0.0 {
                            ((en_norm - vac_en_norm) / 0.25).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };

                        let mut nb_rho_sum = 0.0_f64;
                        let mut nb_dev_sum = [0.0_f64; N_CHANNELS];
                        for &(dx, dy, dz) in &SHELL0 {
                            let ni = p_idx(
                                (ox as isize + dx) as usize,
                                (oy as isize + dy) as usize,
                                (oz as isize + dz) as usize,
                            );
                            let nc = cells[ni];
                            let n_rho = nc.mass() as f64 * inv_unit;
                            let n_q = 0.25 * n_rho;
                            nb_rho_sum += n_rho;
                            for c in 0..N_CHANNELS {
                                nb_dev_sum[c] += nc.channels[c] as f64 * inv_unit - n_q;
                            }
                        }

                        // Shell 1 (12 edge neighbors): non-reciprocal multi-channel ring.
                        let mut s1_u = [0.0_f64; N_CHANNELS];
                        if p.shell_mid_matrix != [[0.0; N_CHANNELS]; N_CHANNELS] {
                            for &(dx, dy, dz) in &SHELL1 {
                                let ni = p_idx(
                                    (ox as isize + dx) as usize,
                                    (oy as isize + dy) as usize,
                                    (oz as isize + dz) as usize,
                                );
                                let nc = cells[ni];
                                for c in 0..N_CHANNELS {
                                    s1_u[c] += nc.channels[c] as f64 * inv_unit;
                                }
                            }
                            for s in &mut s1_u {
                                *s /= 12.0;
                            }
                        }

                        // Shell 2 (6 axial-2 neighbors, clamped to padded boundary): outer inhibitor.
                        let has_shell2 = p.shell_outer_ring != 0.0
                            || p.shell_outer_diag != [0.0; N_CHANNELS];
                        let mut s2_u = [0.0_f64; N_CHANNELS];
                        let mut s2_rho = 0.0_f64;
                        if has_shell2 {
                            for &(dx, dy, dz) in &SHELL2 {
                                let nx_p = (ox as isize + dx).clamp(0, (PSIDE - 1) as isize) as usize;
                                let ny_p = (oy as isize + dy).clamp(0, (PSIDE - 1) as isize) as usize;
                                let nz_p = (oz as isize + dz).clamp(0, (PSIDE - 1) as isize) as usize;
                                let nc = cells[p_idx(nx_p, ny_p, nz_p)];
                                for c in 0..N_CHANNELS {
                                    s2_u[c] += nc.channels[c] as f64 * inv_unit;
                                }
                            }
                            for c in 0..N_CHANNELS {
                                s2_u[c] /= 6.0;
                                s2_rho += s2_u[c];
                            }
                        }

                        let a_aniso = p.anisotropy_coeff.clamp(-0.9, 0.9);
                        let card_w = 1.0 + 0.4 * a_aniso;
                        let diag_w = 1.0 - 0.4 * a_aniso;

                        let lap_rho = nb_rho_sum - 6.0 * rho;
                        let d0 = rho - 0.10;
                        let d5 = rho - 0.50;
                        let bulk_tot = p.poly_tot[0] * d0
                            + p.poly_tot[1] * d5
                            + p.poly_tot[2] * d5 * d5
                            + p.poly_tot[3] * d0 * (rho - 0.90) * d5;
                        let shell_core = p.shell_core_repulsion * card_w * (nb_rho_sum / 6.0);
                        let shell_outer = p.shell_outer_ring * card_w * g_active * s2_rho;
                        let mu_tot = bulk_tot - stiff_tot * lap_rho + shell_core + shell_outer;
                        let pol_rad_sq = (0.15 * rho) * (0.15 * rho);

                        for c in 0..N_CHANNELS {
                            let lap_dev = nb_dev_sum[c] - 6.0 * dev[c];
                            let pol_well = p.poly_dev_lin[c] * dev[c]
                                + p.poly_dev_cub[c] * dev[c] * (dev[c] * dev[c] - pol_rad_sq);
                            let mut cross = 0.0_f64;
                            let mut s1_term = 0.0_f64;
                            for d in 0..N_CHANNELS {
                                cross += p.cross_potential[c][d] * dev[d];
                                s1_term += p.shell_mid_matrix[c][d] * s1_u[d];
                            }
                            let share = if rho > 1e-6 { u[c] / rho } else { 0.25 };
                            mu[i][c] = share * mu_tot
                                + pol_well
                                - stiff_dev[c] * lap_dev
                                + p.shell_outer_diag[c] * card_w * g_active * s2_u[c]
                                + g_active * (cross + diag_w * s1_term)
                                + p.admittance_coupling * phi_buf[i];
                        }

                        p_osm[i] = ((u[0] + u[2]) * (u[1] + u[3])
                            - p.osmotic_threshold * rho * rho)
                            .max(0.0)
                            * g_active;
                    }
                }
            }

            padded_cells.insert(key, cells);
            padded_mu.insert(key, mu);
            padded_posm.insert(key, p_osm);
            padded_phi.insert(key, phi_buf);
        }

        // Accumulate strictly antisymmetric integer face fluxes per brick.
        let mut deltas: HashMap<BrickKey, Vec<CellQuantaDelta>, MortonBuildHasher> =
            HashMap::with_hasher(MortonBuildHasher);
        for &key in &keys {
            deltas.insert(key, vec![CellQuantaDelta::default(); BRICK_CELLS]);
        }

        let mut mob_c = [0.0_f64; N_CHANNELS];
        for c in 0..N_CHANNELS {
            mob_c[c] = (dt_eff * p.mobility * p.channel_mobility_scale[c].max(0.0)).min(0.20);
        }
        let adv_k = dt_eff * p.advection_coupling;
        let tr = (dt_eff * p.transport_rate).min(0.12);
        let visc_damp = 1.0 / (1.0 + p.viscosity_coeff.max(0.0));
        let vac_en_norm = VAC_ENERGY_QUANTA_K0 as f64 / QUANTA_SCALE as f64;

        // Compute each oriented face `(a -> b)` once:
        // - interior faces & `+x/+y/+z` faces into another loaded brick at `layer`
        // - seam faces bordering an unrefined coarse cell at `layer + 1` (recorded in `record_fine_for_coarser`)
        // - outer frontier faces with neither loaded neighbor nor loaded parent get zero normal flux
        //   (strict conservation without losing quanta into unloaded void).
        for &key in &keys {
            let origin = key.world_cell_origin();
            let pcells = &padded_cells[&key];
            let pmu = &padded_mu[&key];
            let pposm = &padded_posm[&key];

            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let a_world = [
                            origin[0] + lx as i64,
                            origin[1] + ly as i64,
                            origin[2] + lz as i64,
                        ];
                        let a_local = Brick::cell_index(lx, ly, lz);
                        let a_pad = p_idx(lx + HALO, ly + HALO, lz + HALO);
                        let a_refined = self.is_cell_refined(layer, a_world);

                        // Evaluate +x, +y, +z faces starting from cell `a`, plus `-x/-y/-z` faces
                        // ONLY when the `-axis` neighbor is NOT a loaded brick at `layer` (coarse seam).
                        let a_aniso = p.anisotropy_coeff.clamp(-0.9, 0.9);
                        let axis_weights = [
                            1.0 + 0.5 * a_aniso,
                            1.0 - 0.25 * a_aniso,
                            1.0 - 0.25 * a_aniso,
                        ];
                        for axis in 0..3 {
                            // Trace-preserving directional rheology (`sum(axis_weights) == 3.0`).
                            let axis_scale = axis_weights[axis];

                            // +axis neighbor
                            let mut b_world = a_world;
                            b_world[axis] += 1;
                            let (b_key, [blx, bly, blz]) = BrickKey::from_cell(layer, b_world);
                            let b_loaded = self.bricks.contains_key(&b_key);
                            let b_pad = match axis {
                                0 => p_idx(lx + HALO + 1, ly + HALO, lz + HALO),
                                1 => p_idx(lx + HALO, ly + HALO + 1, lz + HALO),
                                _ => p_idx(lx + HALO, ly + HALO, lz + HALO + 1),
                            };

                            if b_loaded {
                                // Read neighbor potential from `b_key`'s own unclamped interior
                                // so `SHELL2` (`r^2 == 4`) stays exact across brick seams.
                                let (b_cell_ref, b_mu_ref, b_posm_val) = if b_key == key {
                                    (&pcells[b_pad], &pmu[b_pad], pposm[b_pad])
                                } else {
                                    let b_core_pad = p_idx(blx + HALO, bly + HALO, blz + HALO);
                                    (
                                        &padded_cells[&b_key][b_core_pad],
                                        &padded_mu[&b_key][b_core_pad],
                                        padded_posm[&b_key][b_core_pad],
                                    )
                                };
                                let flux = compute_face_flux_quanta(
                                    &pcells[a_pad],
                                    &pmu[a_pad],
                                    pposm[a_pad],
                                    b_cell_ref,
                                    b_mu_ref,
                                    b_posm_val,
                                    axis,
                                    &p,
                                    dt_eff,
                                    &mob_c,
                                    adv_k,
                                    tr,
                                    visc_damp * axis_scale,
                                    quanta_unit,
                                    inv_unit,
                                    vac_en_norm,
                                );
                                deltas.get_mut(&key).unwrap()[a_local].sub_assign(&flux);
                                deltas.get_mut(&b_key).unwrap()[Brick::cell_index(blx, bly, blz)]
                                    .add_assign(&flux);

                                // Record Berger-Colella coarse flux if exactly one side is refined by `layer - 1`.
                                if let Some(ref mut creg) = record_coarse_for_finer {
                                    let b_refined = self.is_cell_refined(layer, b_world);
                                    if a_refined && !b_refined {
                                        // Refined `a` sent `+flux` into unrefined `b` across `b`'s `-axis` face.
                                        creg.record_coarse(
                                            FluxRegisterKey {
                                                coarse_layer: layer,
                                                coarse_cell_xyz: b_world,
                                                face_axis_sign: (axis as u8) * 2,
                                            },
                                            &flux,
                                        );
                                    } else if !a_refined && b_refined {
                                        // Refined `b` sent `-flux` into unrefined `a` across `a`'s `+axis` face.
                                        let neg = negate_delta(&flux);
                                        creg.record_coarse(
                                            FluxRegisterKey {
                                                coarse_layer: layer,
                                                coarse_cell_xyz: a_world,
                                                face_axis_sign: (axis as u8) * 2 + 1,
                                            },
                                            &neg,
                                        );
                                    }
                                }
                            } else if !a_refined {
                                if let Some(ref mut freg) = record_fine_for_coarser {
                                    // Check if `b_world` belongs to a loaded unrefined coarse parent cell at `layer + 1`.
                                    let p_xyz = [
                                        b_world[0].div_euclid(2),
                                        b_world[1].div_euclid(2),
                                        b_world[2].div_euclid(2),
                                    ];
                                    let (p_key, _) = BrickKey::from_cell(layer + 1, p_xyz);
                                    if self.bricks.contains_key(&p_key)
                                        && !self.is_cell_refined(layer + 1, p_xyz)
                                    {
                                        let flux = compute_face_flux_quanta(
                                            &pcells[a_pad],
                                            &pmu[a_pad],
                                            pposm[a_pad],
                                            &pcells[b_pad],
                                            &pmu[b_pad],
                                            pposm[b_pad],
                                            axis,
                                            &p,
                                            dt_eff,
                                            &mob_c,
                                            adv_k,
                                            tr,
                                            visc_damp * axis_scale,
                                            quanta_unit,
                                            inv_unit,
                                            vac_en_norm,
                                        );
                                        deltas.get_mut(&key).unwrap()[a_local].sub_assign(&flux);
                                        // Fine cell `a` sent `+flux` into coarse cell `p_xyz` across `p_xyz`'s `-axis` face.
                                        freg.record_fine(
                                            FluxRegisterKey {
                                                coarse_layer: layer + 1,
                                                coarse_cell_xyz: p_xyz,
                                                face_axis_sign: (axis as u8) * 2,
                                            },
                                            &flux,
                                        );
                                    }
                                }
                            }

                            // Also handle `-axis` seam face when unrefined `a` is on the `-axis` edge of its brick
                            // and the `-axis` neighbor is NOT loaded at `layer`, but IS a loaded coarse cell.
                            let on_neg_edge = match axis {
                                0 => lx == 0,
                                1 => ly == 0,
                                _ => lz == 0,
                            };
                            if on_neg_edge && !a_refined {
                                if let Some(ref mut freg) = record_fine_for_coarser {
                                    let mut m_world = a_world;
                                    m_world[axis] -= 1;
                                    let (m_key, _) = BrickKey::from_cell(layer, m_world);
                                    if !self.bricks.contains_key(&m_key) {
                                        let p_xyz = [
                                            m_world[0].div_euclid(2),
                                            m_world[1].div_euclid(2),
                                            m_world[2].div_euclid(2),
                                        ];
                                        let (p_key, _) = BrickKey::from_cell(layer + 1, p_xyz);
                                        if self.bricks.contains_key(&p_key)
                                            && !self.is_cell_refined(layer + 1, p_xyz)
                                        {
                                            let m_pad = match axis {
                                                0 => p_idx(lx + HALO - 1, ly + HALO, lz + HALO),
                                                1 => p_idx(lx + HALO, ly + HALO - 1, lz + HALO),
                                                _ => p_idx(lx + HALO, ly + HALO, lz + HALO - 1),
                                            };
                                            let flux = compute_face_flux_quanta(
                                                &pcells[m_pad],
                                                &pmu[m_pad],
                                                pposm[m_pad],
                                                &pcells[a_pad],
                                                &pmu[a_pad],
                                                pposm[a_pad],
                                                axis,
                                                &p,
                                                dt_eff,
                                                &mob_c,
                                                adv_k,
                                                tr,
                                                visc_damp * axis_scale,
                                                quanta_unit,
                                                inv_unit,
                                                vac_en_norm,
                                            );
                                            // `flux` is from `m_world` (coarse) -> `a_world` (fine).
                                            deltas.get_mut(&key).unwrap()[a_local]
                                                .add_assign(&flux);
                                            let neg = negate_delta(&flux);
                                            // Fine cell `a` sent `-flux` into coarse `p_xyz` across `p_xyz`'s `+axis` face.
                                            freg.record_fine(
                                                FluxRegisterKey {
                                                    coarse_layer: layer + 1,
                                                    coarse_cell_xyz: p_xyz,
                                                    face_axis_sign: (axis as u8) * 2 + 1,
                                                },
                                                &neg,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Apply integer flux deltas, local mass-conserving stoichiometry, open free-energy
        // throughput (tracked in `self.ledger`), and synchronous Jacobi phase advance.
        let phase_scale = TAU / (u32::MAX as f64 + 1.0);
        let inv_phase_scale = (u32::MAX as f64 + 1.0) / TAU;
        let vac_en_cell_q =
            VAC_ENERGY_QUANTA_K0.saturating_mul(1_i64.checked_shl(3 * layer as u32).unwrap_or(1));
        let mut abs_mass_delta_sum = 0.0_f64;
        let mut stepped_cells = 0usize;

        for &key in &keys {
            let pcells = &padded_cells[&key];
            let dvec = &deltas[&key];
            let origin = key.world_cell_origin();

            // Precompute whether each cell in this brick is a leaf (only leaf cells touch ledger!).
            let mut is_leaf = [true; BRICK_CELLS];
            if layer > 0 {
                for lz in 0..BRICK_DIM {
                    for ly in 0..BRICK_DIM {
                        for lx in 0..BRICK_DIM {
                            let w = [
                                origin[0] + lx as i64,
                                origin[1] + ly as i64,
                                origin[2] + lz as i64,
                            ];
                            is_leaf[Brick::cell_index(lx, ly, lz)] =
                                !self.is_cell_refined(layer, w);
                        }
                    }
                }
            }

            let brick = self.bricks.get_mut(&key).expect("active brick");
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let lidx = Brick::cell_index(lx, ly, lz);
                        let d = &dvec[lidx];
                        let cell = &mut brick.cells[lidx];
                        let dm = d.channels[0] + d.channels[1] + d.channels[2] + d.channels[3];
                        abs_mass_delta_sum += (dm.abs() as f64) * inv_unit;
                        stepped_cells += 1;

                        for c in 0..N_CHANNELS {
                            cell.channels[c] += d.channels[c];
                        }
                        for a in 0..3 {
                            cell.momentum[a] += d.momentum[a];
                        }
                        cell.energy += d.energy;
                        cell.charge += d.charge;

                        // Synchronous mass-exact channel reaction table (`0_i64` drift across `0..MAX_REACTIONS`).
                        let rho_snap = cell.mass();
                        if rho_snap > 0 {
                            let ch_snap = cell.channels;
                            let inv_rho = 1.0 / rho_snap as f64;
                            let shares = [
                                ch_snap[0] as f64 * inv_rho,
                                ch_snap[1] as f64 * inv_rho,
                                ch_snap[2] as f64 * inv_rho,
                                ch_snap[3] as f64 * inv_rho,
                            ];
                            let ex_gate =
                                ((cell.energy - vac_en_cell_q) as f64 * inv_unit / 0.25)
                                    .clamp(0.0, 1.0);
                            let g_active_rxn = if p.phi_in_rate > 0.0 || p.dissipation_rate > 0.0 {
                                ex_gate
                            } else {
                                1.0
                            };

                            let mut q_transfer = [0_i64; MAX_REACTIONS];
                            let mut sum_out = [0_i64; N_CHANNELS];
                            let mut any_rxn = false;

                            for r_idx in 0..MAX_REACTIONS {
                                let rxn = p.reactions[r_idx];
                                if !rxn.is_active() {
                                    continue;
                                }
                                let src = rxn.src_ch as usize;
                                if ch_snap[src] <= 0 {
                                    continue;
                                }
                                if (rxn.catalyst_ch as usize) < N_CHANNELS
                                    && shares[rxn.catalyst_ch as usize] <= rxn.cat_threshold
                                {
                                    continue;
                                }
                                if (rxn.inhibitor_ch as usize) < N_CHANNELS
                                    && shares[rxn.inhibitor_ch as usize] >= rxn.inh_threshold
                                {
                                    continue;
                                }
                                let gate = match rxn.gate_mode {
                                    0 => 1.0,
                                    1 => g_active_rxn,
                                    _ => ex_gate,
                                };
                                let cap = if rxn.gate_mode == 2 { 0.08 } else { 0.45 };
                                let eff_r = (dt_eff * rxn.rate * gate).clamp(0.0, cap);
                                let q = ((ch_snap[src] as f64) * eff_r).floor() as i64;
                                if q > 0 {
                                    q_transfer[r_idx] = q;
                                    sum_out[src] = sum_out[src].saturating_add(q);
                                    any_rxn = true;
                                }
                            }

                            if any_rxn {
                                for r_idx in 0..MAX_REACTIONS {
                                    let mut q = q_transfer[r_idx];
                                    if q <= 0 {
                                        continue;
                                    }
                                    let src = p.reactions[r_idx].src_ch as usize;
                                    let dst = p.reactions[r_idx].dst_ch as usize;
                                    let max_out = ch_snap[src] / 2;
                                    if sum_out[src] > max_out && sum_out[src] > 0 {
                                        q = ((q as i128 * max_out as i128) / sum_out[src] as i128)
                                            as i64;
                                    }
                                    cell.channels[src] -= q;
                                    cell.channels[dst] += q;
                                }
                            }
                        }

                        // Open free-energy throughput (recorded strictly in `EnergyLedger` for leaves).
                        if is_leaf[lidx] && (p.phi_in_rate > 0.0 || p.dissipation_rate > 0.0) {
                            let d_in = (dt_eff * p.phi_in_rate * quanta_unit).round() as i64;
                            if d_in > 0 {
                                cell.energy += d_in;
                                self.ledger.injected += d_in as i128;
                            }
                            if p.dissipation_rate > 0.0 && cell.energy > vac_en_cell_q {
                                let excess = cell.energy - vac_en_cell_q;
                                let frac = (dt_eff * p.dissipation_rate).clamp(0.0, 0.5);
                                let d_diss = ((excess as f64) * frac).round() as i64;
                                let actual_diss = d_diss.min(excess).max(0);
                                cell.energy -= actual_diss;
                                self.ledger.radiated += actual_diss as i128;
                            }
                        }

                        // Synchronous Jacobi harmonic phase update.
                        let p_i = pcells[p_idx(lx + HALO, ly + HALO, lz + HALO)].phase_q as f64
                            * phase_scale;
                        let mut sin_sum = 0.0_f64;
                        let mut cos_sum = 0.0_f64;
                        let nbs = [
                            p_idx(lx + HALO - 1, ly + HALO, lz + HALO),
                            p_idx(lx + HALO + 1, ly + HALO, lz + HALO),
                            p_idx(lx + HALO, ly + HALO - 1, lz + HALO),
                            p_idx(lx + HALO, ly + HALO + 1, lz + HALO),
                            p_idx(lx + HALO, ly + HALO, lz + HALO - 1),
                            p_idx(lx + HALO, ly + HALO, lz + HALO + 1),
                        ];
                        for ni in nbs {
                            let diff = pcells[ni].phase_q as f64 * phase_scale - p_i;
                            sin_sum += diff.sin();
                            cos_sum += diff.cos();
                        }
                        let phase_pull = sin_sum.atan2(cos_sum + 6.0);
                        let rho_n = cell.mass() as f64 * inv_unit;
                        let en_n = cell.energy as f64 * inv_unit;
                        let omega = p.phase_coupling * (0.2 + en_n.abs() + rho_n);
                        let next_phase = (p_i + dt_eff * omega + 0.05 * phase_pull).rem_euclid(TAU);
                        cell.phase_q = (next_phase * inv_phase_scale).floor() as u32;
                    }
                }
            }
            brick.dirty = true;
        }
        if stepped_cells == 0 {
            0.0
        } else {
            abs_mass_delta_sum / stepped_cells as f64
        }
    }

    /// Berger-Colella reflux pass on `coarse_layer` after 2 fine substeps on `coarse_layer - 1`:
    /// 1. Overwrites every refined cell at `coarse_layer` by `graduate_octant` from `coarse_layer - 1`.
    /// 2. Adds `-delta` (`sum(F_fine) - F_coarse`) into unrefined seam cells with non-negative pushback
    ///    so every channel and energy stays `>= 0` with exact `0_i128` conservation error.
    fn reflux_from_finer(&mut self, coarse_layer: u8, reg: &FluxRegister) {
        let fine_layer = coarse_layer - 1;

        // 1. Synchronize refined coarse cells from fine octants.
        let fine_keys: Vec<BrickKey> = self
            .bricks
            .keys()
            .copied()
            .filter(|k| k.layer == fine_layer)
            .collect();
        for fkey in fine_keys {
            let pkey = fkey.parent();
            if !self.bricks.contains_key(&pkey) {
                continue;
            }
            let oct = fkey.child_octant_in_parent();
            let fine_cells = self.bricks[&fkey].cells.clone();
            let parent = self.bricks.get_mut(&pkey).expect("parent exists");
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
                        let (pcell, _sigma) = graduate_octant(&kids);
                        let pidx = Brick::cell_index(
                            oct[0] * 4 + px_off,
                            oct[1] * 4 + py_off,
                            oct[2] * 4 + pz_off,
                        );
                        parent.cells[pidx] = pcell;
                    }
                }
            }
        }

        // 2. Apply exact reflux correction `adj = -(F_coarse - sum F_fine)` to unrefined seam cells.
        for (rkey, delta) in reg.iter() {
            if rkey.coarse_layer != coarse_layer || delta.is_zero() {
                continue;
            }
            if self.is_cell_refined(coarse_layer, rkey.coarse_cell_xyz) {
                continue;
            }
            let (ckey, [clx, cly, clz]) = BrickKey::from_cell(coarse_layer, rkey.coarse_cell_xyz);
            let Some(cbrick) = self.bricks.get_mut(&ckey) else {
                continue;
            };
            let cidx = Brick::cell_index(clx, cly, clz);
            let cell = &mut cbrick.cells[cidx];

            // Signed fields (`momentum`, `charge`) apply directly without clamping.
            for a in 0..3 {
                cell.momentum[a] -= delta.momentum[a];
            }
            cell.charge -= delta.charge;

            // Non-negative fields (`channels`, `energy`): if reflux would dip below 0, clamp to 0
            // and push the exact integer remainder back to the adjacent fine seam cell so sum == 0.
            let mut pushback_ch = [0_i64; N_CHANNELS];
            for c in 0..N_CHANNELS {
                let adj = -delta.channels[c];
                if cell.channels[c] + adj >= 0 {
                    cell.channels[c] += adj;
                } else {
                    let applied = -cell.channels[c];
                    cell.channels[c] = 0;
                    pushback_ch[c] = adj - applied; // negative value to subtract from fine seam
                }
            }
            let mut pushback_en = 0_i64;
            let adj_e = -delta.energy;
            if cell.energy + adj_e >= 0 {
                cell.energy += adj_e;
            } else {
                let applied = -cell.energy;
                cell.energy = 0;
                pushback_en = adj_e - applied;
            }

            if pushback_ch != [0; N_CHANNELS] || pushback_en != 0 {
                // Locate the 4 fine seam cells bordering `rkey.coarse_cell_xyz` on `face_axis_sign`.
                let axis = (rkey.face_axis_sign / 2) as usize;
                let is_pos = (rkey.face_axis_sign & 1) == 1;
                let mut ref_coarse = rkey.coarse_cell_xyz;
                ref_coarse[axis] += if is_pos { 1 } else { -1 };
                let fine_base = [ref_coarse[0] * 2, ref_coarse[1] * 2, ref_coarse[2] * 2];
                let face_coord = if is_pos { 0_i64 } else { 1_i64 };

                let mut seam_fine = [[0_i64; 3]; 4];
                let mut s = 0usize;
                for u in 0..2_i64 {
                    for v in 0..2_i64 {
                        let mut fc = fine_base;
                        match axis {
                            0 => {
                                fc[0] += face_coord;
                                fc[1] += u;
                                fc[2] += v;
                            }
                            1 => {
                                fc[0] += u;
                                fc[1] += face_coord;
                                fc[2] += v;
                            }
                            _ => {
                                fc[0] += u;
                                fc[1] += v;
                                fc[2] += face_coord;
                            }
                        }
                        seam_fine[s] = fc;
                        s += 1;
                    }
                }

                // Distribute exact integer pushback across the 4 fine seam cells.
                for c in 0..N_CHANNELS {
                    let mut rem = pushback_ch[c];
                    for &fc in &seam_fine {
                        if rem == 0 {
                            break;
                        }
                        let (fk, [flx, fly, flz]) = BrickKey::from_cell(fine_layer, fc);
                        if let Some(fb) = self.bricks.get_mut(&fk) {
                            let fcell = &mut fb.cells[Brick::cell_index(flx, fly, flz)];
                            let take = if rem < 0 {
                                rem.max(-fcell.channels[c])
                            } else {
                                rem
                            };
                            fcell.channels[c] += take;
                            rem -= take;
                        }
                    }
                    if rem != 0 {
                        // Last-resort restore on coarse cell guarantees 0_i128 exact conservation.
                        if let Some(cb) = self.bricks.get_mut(&ckey) {
                            cb.cells[cidx].channels[c] += rem;
                        }
                    }
                }
                if pushback_en != 0 {
                    let mut rem = pushback_en;
                    for &fc in &seam_fine {
                        if rem == 0 {
                            break;
                        }
                        let (fk, [flx, fly, flz]) = BrickKey::from_cell(fine_layer, fc);
                        if let Some(fb) = self.bricks.get_mut(&fk) {
                            let fcell = &mut fb.cells[Brick::cell_index(flx, fly, flz)];
                            let take = if rem < 0 {
                                rem.max(-fcell.energy)
                            } else {
                                rem
                            };
                            fcell.energy += take;
                            rem -= take;
                        }
                    }
                    if rem != 0 {
                        if let Some(cb) = self.bricks.get_mut(&ckey) {
                            cb.cells[cidx].energy += rem;
                        }
                    }
                }
            }
        }
    }

    /// Populates a telescoping 3-octave (`k = 0, 1, 2`) multiscale field around `center` driven
    /// by `self.base_kernel` invariants with bottom-up exact Haar sync (`k = 0 -> 1 -> 2`).
    pub fn seed_multiscale(&mut self, center: [i64; 3], seed: u64) {
        crate::seeding::seed_multiscale_pyramid(self, center, seed);
    }
}

#[inline]
fn negate_delta(d: &CellQuantaDelta) -> CellQuantaDelta {
    CellQuantaDelta {
        channels: [
            -d.channels[0],
            -d.channels[1],
            -d.channels[2],
            -d.channels[3],
        ],
        momentum: [-d.momentum[0], -d.momentum[1], -d.momentum[2]],
        energy: -d.energy,
        charge: -d.charge,
    }
}

/// Computes exact integer antisymmetric flux across directed face `(ca -> cb)` along `axis`.
#[allow(clippy::too_many_arguments)]
fn compute_face_flux_quanta(
    ca: &CellQuanta,
    mu_a: &[f64; N_CHANNELS],
    p_a: f64,
    cb: &CellQuanta,
    mu_b: &[f64; N_CHANNELS],
    p_b: f64,
    axis: usize,
    p: &KernelProgram,
    dt_eff: f64,
    mob_c: &[f64; N_CHANNELS],
    adv_k: f64,
    tr: f64,
    mobility_factor: f64,
    quanta_unit: f64,
    inv_unit: f64,
    vac_en_norm: f64,
) -> CellQuantaDelta {
    let ua = [
        ca.channels[0] as f64 * inv_unit,
        ca.channels[1] as f64 * inv_unit,
        ca.channels[2] as f64 * inv_unit,
        ca.channels[3] as f64 * inv_unit,
    ];
    let ub = [
        cb.channels[0] as f64 * inv_unit,
        cb.channels[1] as f64 * inv_unit,
        cb.channels[2] as f64 * inv_unit,
        cb.channels[3] as f64 * inv_unit,
    ];

    let rho_avg = 0.5 * ((ca.mass() + cb.mass()) as f64 * inv_unit);
    let en_avg = 0.5 * ((ca.energy + cb.energy) as f64 * inv_unit);
    let q_avg = 0.5 * ((ca.charge.abs() + cb.charge.abs()) as f64 * inv_unit);

    // Visco-elastoplastic Bingham yield threshold: dense, low-energy regions lock rigidly
    // below yield stress (`tau_y`), while energized or dilute corridors flow smoothly.
    let tau_y = if p.yield_stress_coeff > 0.0 {
        let thermal_soften = 1.0 / (1.0 + 4.0 * (en_avg - vac_en_norm).max(0.0));
        p.yield_stress_coeff * (rho_avg - 0.35).max(0.0) * (1.0 + q_avg) * thermal_soften
    } else {
        0.0
    };

    let v_mom = 0.5 * ((ca.momentum[axis] + cb.momentum[axis]) as f64 * inv_unit);
    let mut delta = CellQuantaDelta::default();
    let mut fd_tot_q = 0_i64;

    for c in 0..N_CHANNELS {
        let mut v_pol = 0.0_f64;
        for d in 0..N_CHANNELS {
            v_pol += p.cross_advection[c][d] * (ua[c] * ub[d] - ub[c] * ua[d]);
        }
        let mut drive = (mu_a[c] - mu_b[c]) * mobility_factor;
        if tau_y > 0.0 {
            let mag = drive.abs();
            drive = if mag <= tau_y {
                0.0
            } else {
                drive.signum() * (mag - tau_y)
            };
        }

        let raw_fd = mob_c[c] * drive
            + adv_k * mobility_factor * v_mom * 0.5 * (ua[c] + ub[c])
            + dt_eff * mobility_factor * v_pol;
        let max_from_a = ca.channels[c] / 10;
        let max_from_b = cb.channels[c] / 10;
        let fd_q = (raw_fd * quanta_unit)
            .round()
            .clamp(-(max_from_b as f64), max_from_a as f64) as i64;
        delta.channels[c] = fd_q;
        fd_tot_q += fd_q;
    }

    // Energy transport (bounded so neither side goes negative).
    let raw_fe = (tr * mobility_factor * (ca.energy - cb.energy) as f64 + 0.15 * fd_tot_q as f64)
        .round() as i64;
    let fe_q = raw_fe.clamp(-(cb.energy / 10), ca.energy / 10);
    delta.energy = fe_q;

    // Charge transport (signed).
    delta.charge = (tr * mobility_factor * (ca.charge - cb.charge) as f64).round() as i64;

    // Momentum transport + active osmotic stress.
    for m_axis in 0..3 {
        let p_push = if m_axis == axis {
            dt_eff * p.active_stress * 0.5 * (p_a + p_b) * quanta_unit
        } else {
            0.0
        };
        let fm = tr * mobility_factor * (ca.momentum[m_axis] - cb.momentum[m_axis]) as f64 + p_push;
        delta.momentum[m_axis] = fm.round() as i64;
    }

    delta
}
