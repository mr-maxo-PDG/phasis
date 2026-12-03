// GPU-first auxiliary compute operations for Phasis:
// 1. restrict_child_to_parent: exact 2x2x2 -> 1 octave restriction matching CPU graduate_octant.
// 2. impulse_brick_weights + inject_impulse_phase: atomics-free exact zero-sum impulse/phase perturbation.
// 3. reduce_harmonic_bricks + finalize_harmonic_stats: 64-byte harmonic & activity telemetry reduction.

const TAU: f32 = 6.283185307179586;
const VAC_EN_NORM: f32 = 0.12;
const BRICK_CELLS: u32 = 512u;

struct GpuCell {
    channels: vec4<f32>,
    kinematics: vec4<f32>,       // x = energy, y = charge, z = phase, w = sigma
    momentum_density: vec4<f32>, // xyz = momentum, w = density
}

// =========================================================================
// 1. GPU Cross-Octave Restriction (child layer k -> parent layer k+1)
// =========================================================================
struct RestrictLink {
    child_brick: u32,
    parent_brick: u32,
    oct_x: u32,
    oct_yz: u32, // oct_y | (oct_z << 8)
}

@group(0) @binding(0) var<uniform> restrict_info: vec4<u32>; // x = num_links
@group(0) @binding(1) var<storage, read> restrict_links: array<RestrictLink>;
@group(0) @binding(2) var<storage, read> child_core: array<GpuCell>;
@group(0) @binding(3) var<storage, read_write> parent_core: array<GpuCell>;

fn r_core_idx(b: u32, lx: u32, ly: u32, lz: u32) -> u32 {
    return b * BRICK_CELLS + (lz * 8u + ly) * 8u + lx;
}

@compute @workgroup_size(4, 4, 4)
fn restrict_child_to_parent(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let link_idx = wid.z;
    if (link_idx >= restrict_info.x) {
        return;
    }
    let link = restrict_links[link_idx];
    let ox = link.oct_x;
    let oy = link.oct_yz & 255u;
    let oz = link.oct_yz >> 8u;

    let plx = ox * 4u + lid.x;
    let ply = oy * 4u + lid.y;
    let plz = oz * 4u + lid.z;

    let bx = lid.x * 2u;
    let by = lid.y * 2u;
    let bz = lid.z * 2u;
    let cb = link.child_brick;

    let c0 = child_core[r_core_idx(cb, bx,      by,      bz)];
    let c1 = child_core[r_core_idx(cb, bx + 1u, by,      bz)];
    let c2 = child_core[r_core_idx(cb, bx,      by + 1u, bz)];
    let c3 = child_core[r_core_idx(cb, bx + 1u, by + 1u, bz)];
    let c4 = child_core[r_core_idx(cb, bx,      by,      bz + 1u)];
    let c5 = child_core[r_core_idx(cb, bx + 1u, by,      bz + 1u)];
    let c6 = child_core[r_core_idx(cb, bx,      by + 1u, bz + 1u)];
    let c7 = child_core[r_core_idx(cb, bx + 1u, by + 1u, bz + 1u)];

    let p_ch = 0.125 * (c0.channels + c1.channels + c2.channels + c3.channels
        + c4.channels + c5.channels + c6.channels + c7.channels);
    let p_en = 0.125 * (c0.kinematics.x + c1.kinematics.x + c2.kinematics.x + c3.kinematics.x
        + c4.kinematics.x + c5.kinematics.x + c6.kinematics.x + c7.kinematics.x);
    let p_q = 0.125 * (c0.kinematics.y + c1.kinematics.y + c2.kinematics.y + c3.kinematics.y
        + c4.kinematics.y + c5.kinematics.y + c6.kinematics.y + c7.kinematics.y);
    let p_mom = 0.125 * (c0.momentum_density.xyz + c1.momentum_density.xyz + c2.momentum_density.xyz + c3.momentum_density.xyz
        + c4.momentum_density.xyz + c5.momentum_density.xyz + c6.momentum_density.xyz + c7.momentum_density.xyz);
    let p_rho = p_ch.x + p_ch.y + p_ch.z + p_ch.w;

    let sin_sum = sin(c0.kinematics.z) + sin(c1.kinematics.z) + sin(c2.kinematics.z) + sin(c3.kinematics.z)
        + sin(c4.kinematics.z) + sin(c5.kinematics.z) + sin(c6.kinematics.z) + sin(c7.kinematics.z);
    let cos_sum = cos(c0.kinematics.z) + cos(c1.kinematics.z) + cos(c2.kinematics.z) + cos(c3.kinematics.z)
        + cos(c4.kinematics.z) + cos(c5.kinematics.z) + cos(c6.kinematics.z) + cos(c7.kinematics.z);
    let raw_ang = atan2(sin_sum, cos_sum);
    var p_phase = raw_ang - TAU * floor(raw_ang / TAU);
    if (p_phase >= TAU || p_phase < 0.0) {
        p_phase = 0.0;
    }

    let ones4 = vec4<f32>(1.0);
    let ones3 = vec3<f32>(1.0);
    let l1_0 = dot(abs(c0.channels - p_ch), ones4) + dot(abs(c0.momentum_density.xyz - p_mom), ones3) + abs(c0.kinematics.x - p_en) + abs(c0.kinematics.y - p_q);
    let l1_1 = dot(abs(c1.channels - p_ch), ones4) + dot(abs(c1.momentum_density.xyz - p_mom), ones3) + abs(c1.kinematics.x - p_en) + abs(c1.kinematics.y - p_q);
    let l1_2 = dot(abs(c2.channels - p_ch), ones4) + dot(abs(c2.momentum_density.xyz - p_mom), ones3) + abs(c2.kinematics.x - p_en) + abs(c2.kinematics.y - p_q);
    let l1_3 = dot(abs(c3.channels - p_ch), ones4) + dot(abs(c3.momentum_density.xyz - p_mom), ones3) + abs(c3.kinematics.x - p_en) + abs(c3.kinematics.y - p_q);
    let l1_4 = dot(abs(c4.channels - p_ch), ones4) + dot(abs(c4.momentum_density.xyz - p_mom), ones3) + abs(c4.kinematics.x - p_en) + abs(c4.kinematics.y - p_q);
    let l1_5 = dot(abs(c5.channels - p_ch), ones4) + dot(abs(c5.momentum_density.xyz - p_mom), ones3) + abs(c5.kinematics.x - p_en) + abs(c5.kinematics.y - p_q);
    let l1_6 = dot(abs(c6.channels - p_ch), ones4) + dot(abs(c6.momentum_density.xyz - p_mom), ones3) + abs(c6.kinematics.x - p_en) + abs(c6.kinematics.y - p_q);
    let l1_7 = dot(abs(c7.channels - p_ch), ones4) + dot(abs(c7.momentum_density.xyz - p_mom), ones3) + abs(c7.kinematics.x - p_en) + abs(c7.kinematics.y - p_q);
    let p_sigma = 0.125 * (l1_0 + l1_1 + l1_2 + l1_3 + l1_4 + l1_5 + l1_6 + l1_7);

    parent_core[r_core_idx(link.parent_brick, plx, ply, plz)] = GpuCell(
        p_ch,
        vec4<f32>(p_en, p_q, p_phase, p_sigma),
        vec4<f32>(p_mom, p_rho),
    );
}

// =========================================================================
// 2. Atomics-Free Zero-Sum Impulse / Phase Injection
// =========================================================================
struct ImpulseUniforms {
    center_radius: vec4<f32>,    // xyz = world_center (layer cell coords), w = max(radius, 2.0)
    momentum_charge: vec4<f32>,  // xyz = momentum_impulse, w = charge_dipole
    phase_energy: vec4<f32>,     // x = phase_target, y = phase_strength, z = max(energy_delta, 0), w = 0
    counts: vec4<u32>,           // x = num_bricks
}

@group(0) @binding(0) var<uniform> imp_u: ImpulseUniforms;
@group(0) @binding(1) var<storage, read> imp_origins: array<vec4<i32>>; // xyz = world cell origin of brick
@group(0) @binding(2) var<storage, read> imp_leaf_bits: array<u32>;
@group(0) @binding(3) var<storage, read_write> imp_weights: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> imp_core: array<GpuCell>;
@group(0) @binding(5) var<storage, read_write> imp_ledger: array<f32>;

fn imp_is_leaf(b: u32, lidx: u32) -> bool {
    let word = imp_leaf_bits[b * 16u + (lidx >> 5u)];
    return ((word >> (lidx & 31u)) & 1u) != 0u;
}

var<workgroup> wg_imp: array<vec2<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn impulse_brick_weights(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let b = wid.x;
    if (b >= imp_u.counts.x) {
        return;
    }
    let orig = imp_origins[b].xyz;
    let center = imp_u.center_radius.xyz;
    let radius = max(imp_u.center_radius.w, 2.0);

    var local_sum = vec2<f32>(0.0);
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let lidx = lid.x + k * 64u;
        if (imp_is_leaf(b, lidx)) {
            let lx = lidx & 7u;
            let ly = (lidx >> 3u) & 7u;
            let lz = lidx >> 6u;
            let c_pos = vec3<f32>(
                f32(orig.x + i32(lx)) + 0.5,
                f32(orig.y + i32(ly)) + 0.5,
                f32(orig.z + i32(lz)) + 0.5,
            );
            let r = length(c_pos - center);
            if (r < radius) {
                let u = r / radius;
                let om = 1.0 - u * u;
                let env = om * om;
                if (u < 0.60) {
                    local_sum.x = local_sum.x + env;
                } else {
                    local_sum.y = local_sum.y + env;
                }
            }
        }
    }
    wg_imp[lid.x] = local_sum;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
        if (lid.x < stride) {
            wg_imp[lid.x] = wg_imp[lid.x] + wg_imp[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid.x == 0u) {
        imp_weights[b] = wg_imp[0];
    }
}

@compute @workgroup_size(4, 4, 4)
fn inject_impulse_phase(@builtin(global_invocation_id) gid: vec3<u32>) {
    let num_bricks = imp_u.counts.x;
    let b = gid.z / 8u;
    let lz = gid.z - b * 8u;
    let lx = gid.x;
    let ly = gid.y;
    if (b >= num_bricks || lx >= 8u || ly >= 8u) {
        return;
    }
    let lidx = (lz * 8u + ly) * 8u + lx;
    if (!imp_is_leaf(b, lidx)) {
        return;
    }
    let orig = imp_origins[b].xyz;
    let center = imp_u.center_radius.xyz;
    let radius = max(imp_u.center_radius.w, 2.0);
    let c_pos = vec3<f32>(
        f32(orig.x + i32(lx)) + 0.5,
        f32(orig.y + i32(ly)) + 0.5,
        f32(orig.z + i32(lz)) + 0.5,
    );
    let r = length(c_pos - center);
    if (r >= radius) {
        return;
    }

    var s_tot = vec2<f32>(0.0);
    for (var bi: u32 = 0u; bi < num_bricks; bi = bi + 1u) {
        s_tot = s_tot + imp_weights[bi];
    }

    let u = r / radius;
    let om = 1.0 - u * u;
    let env = om * om;
    var z_i: f32 = 0.0;
    if (s_tot.x > 1e-6 && s_tot.y > 1e-6) {
        if (u < 0.60) {
            z_i = env;
        } else {
            z_i = -(s_tot.x / s_tot.y) * env;
        }
    }

    let cidx = b * BRICK_CELLS + lidx;
    var cell = imp_core[cidx];
    cell.momentum_density = vec4<f32>(
        cell.momentum_density.xyz + imp_u.momentum_charge.xyz * z_i,
        cell.momentum_density.w,
    );
    let new_q = cell.kinematics.y + imp_u.momentum_charge.w * z_i;
    let de = max(imp_u.phase_energy.z, 0.0) * env;
    let new_en = cell.kinematics.x + de;
    if (de > 0.0) {
        imp_ledger[cidx] = imp_ledger[cidx] + de;
    }

    var new_phase = cell.kinematics.z;
    let p_str = clamp(imp_u.phase_energy.y, 0.0, 1.0);
    if (env > 0.0 && p_str > 0.0) {
        let a = p_str * env;
        let p_tgt = imp_u.phase_energy.x;
        let sb = (1.0 - a) * sin(new_phase) + a * sin(p_tgt);
        let cb = (1.0 - a) * cos(new_phase) + a * cos(p_tgt);
        let raw_p = select(atan2(sb, cb), p_tgt, abs(sb) < 1e-9 && abs(cb) < 1e-9);
        new_phase = raw_p - TAU * floor(raw_p / TAU);
        if (new_phase >= TAU || new_phase < 0.0) {
            new_phase = 0.0;
        }
    }

    cell.kinematics = vec4<f32>(new_en, new_q, new_phase, cell.kinematics.w);
    imp_core[cidx] = cell;
}

// =========================================================================
// 3. 64-Byte GPU Harmonic & Activity Telemetry Reduction
// =========================================================================
struct HarmonicUniforms {
    min_c_count: vec4<i32>, // xyz = min_c, w = num_bricks (i32)
    span_xyz: vec4<f32>,    // xyz = span (f32, >= 1.0), w = 0
}

// 80-byte per-brick partial reduction (5 x vec4<f32>)
struct BrickHarmonicPartial {
    s0: vec4<f32>, // mass, energy, rho_cos, rho_sin
    s1: vec4<f32>, // sigma, act_sq, max_rho, 0
    ch: vec4<f32>, // sum_ch[0..4]
    re: vec4<f32>, // re_b[0..4]
    im: vec4<f32>, // im_b[0..4]
}

// Exact 64-byte (16 x f32) HarmonicStats layout matching phasis::HarmonicStats
struct HarmonicStatsOut {
    v0: vec4<f32>, // total_mass, total_energy, mean_phase_cos, mean_phase_sin
    v1: vec4<f32>, // phase_coherence, mean_sigma, activity_rms, max_density
    ch: vec4<f32>, // channel_shares[0..4]
    hb: vec4<f32>, // harmonic_bands[0..4]
}

@group(0) @binding(0) var<uniform> harm_u: HarmonicUniforms;
@group(0) @binding(1) var<storage, read> harm_origins: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> harm_core: array<GpuCell>;
@group(0) @binding(3) var<storage, read_write> harm_partials: array<BrickHarmonicPartial>;
@group(0) @binding(4) var<storage, read_write> harm_out: array<HarmonicStatsOut>;

var<workgroup> wg_s0: array<vec4<f32>, 64>;
var<workgroup> wg_s1: array<vec4<f32>, 64>;
var<workgroup> wg_ch: array<vec4<f32>, 64>;
var<workgroup> wg_re: array<vec4<f32>, 64>;
var<workgroup> wg_im: array<vec4<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn reduce_harmonic_bricks(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let b = wid.x;
    if (i32(b) >= harm_u.min_c_count.w) {
        return;
    }
    let orig = harm_origins[b].xyz;
    let min_c = harm_u.min_c_count.xyz;
    let inv_span = vec3<f32>(
        1.0 / max(harm_u.span_xyz.x, 1.0),
        1.0 / max(harm_u.span_xyz.y, 1.0),
        1.0 / max(harm_u.span_xyz.z, 1.0),
    );

    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var ch_sum = vec4<f32>(0.0);
    var re_sum = vec4<f32>(0.0);
    var im_sum = vec4<f32>(0.0);

    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let lidx = lid.x + k * 64u;
        let lx = lidx & 7u;
        let ly = (lidx >> 3u) & 7u;
        let lz = lidx >> 6u;

        let cell = harm_core[b * BRICK_CELLS + lidx];
        let u = cell.channels;
        let rho = u.x + u.y + u.z + u.w;
        let en = cell.kinematics.x;
        let ph = cell.kinematics.z;
        let sig = cell.kinematics.w;
        let mom = cell.momentum_density.xyz;
        let ex_e = max(en - VAC_EN_NORM, 0.0);

        s0.x = s0.x + rho;
        s0.y = s0.y + en;
        s0.z = s0.z + rho * cos(ph);
        s0.w = s0.w + rho * sin(ph);
        s1.x = s1.x + sig;
        s1.y = s1.y + dot(mom, mom) + ex_e * ex_e;
        s1.z = max(s1.z, rho);
        ch_sum = ch_sum + u;

        let nx = f32(orig.x + i32(lx) - min_c.x) * inv_span.x;
        let ny = f32(orig.y + i32(ly) - min_c.y) * inv_span.y;
        let nz = f32(orig.z + i32(lz) - min_c.z) * inv_span.z;
        let coord_sum = TAU * (nx + ny + nz);
        let amp = rho + 1e-6;

        let t1 = coord_sum + ph;
        let t2 = 2.0 * coord_sum + ph;
        let t3 = 3.0 * coord_sum + ph;
        let t4 = 4.0 * coord_sum + ph;
        re_sum = re_sum + amp * vec4<f32>(cos(t1), cos(t2), cos(t3), cos(t4));
        im_sum = im_sum + amp * vec4<f32>(sin(t1), sin(t2), sin(t3), sin(t4));
    }

    wg_s0[lid.x] = s0;
    wg_s1[lid.x] = s1;
    wg_ch[lid.x] = ch_sum;
    wg_re[lid.x] = re_sum;
    wg_im[lid.x] = im_sum;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
        if (lid.x < stride) {
            wg_s0[lid.x] = wg_s0[lid.x] + wg_s0[lid.x + stride];
            let a1 = wg_s1[lid.x];
            let b1 = wg_s1[lid.x + stride];
            wg_s1[lid.x] = vec4<f32>(a1.x + b1.x, a1.y + b1.y, max(a1.z, b1.z), 0.0);
            wg_ch[lid.x] = wg_ch[lid.x] + wg_ch[lid.x + stride];
            wg_re[lid.x] = wg_re[lid.x] + wg_re[lid.x + stride];
            wg_im[lid.x] = wg_im[lid.x] + wg_im[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        harm_partials[b] = BrickHarmonicPartial(wg_s0[0], wg_s1[0], wg_ch[0], wg_re[0], wg_im[0]);
    }
}

@compute @workgroup_size(1, 1, 1)
fn finalize_harmonic_stats() {
    let n_bricks = u32(max(harm_u.min_c_count.w, 0));
    if (n_bricks == 0u) {
        harm_out[0] = HarmonicStatsOut(
            vec4<f32>(0.0),
            vec4<f32>(0.0),
            vec4<f32>(0.25),
            vec4<f32>(0.25),
        );
        return;
    }

    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var ch = vec4<f32>(0.0);
    var re = vec4<f32>(0.0);
    var im = vec4<f32>(0.0);

    for (var b: u32 = 0u; b < n_bricks; b = b + 1u) {
        let p = harm_partials[b];
        s0 = s0 + p.s0;
        s1 = vec4<f32>(s1.x + p.s1.x, s1.y + p.s1.y, max(s1.z, p.s1.z), 0.0);
        ch = ch + p.ch;
        re = re + p.re;
        im = im + p.im;
    }

    let n_cells = f32(n_bricks * BRICK_CELLS);
    let m_denom = max(s0.x, 1e-9);
    let m_cos = s0.z / m_denom;
    let m_sin = s0.w / m_denom;
    let coh = sqrt(m_cos * m_cos + m_sin * m_sin);
    let mean_sig = s1.x / max(n_cells, 1.0);
    let act_rms = sqrt(s1.y / max(n_cells, 1.0));
    let ch_shares = ch / m_denom;

    let mags = sqrt(re * re + im * im) + vec4<f32>(1e-9);
    let mag_sum = mags.x + mags.y + mags.z + mags.w;
    let bands = mags / max(mag_sum, 1e-9);

    harm_out[0] = HarmonicStatsOut(
        vec4<f32>(s0.x, s0.y, m_cos, m_sin),
        vec4<f32>(coh, mean_sig, act_rms, s1.z),
        ch_shares,
        bands,
    );
}
