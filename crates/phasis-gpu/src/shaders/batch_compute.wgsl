// Batched parallel GPU 2x2x2-brick candidate evaluator for Phasis MAP-Elites search.
// Steps B independent 2x2x2 (8-brick) candidates simultaneously in ONE GPU dispatch with strictly
// isolated per-candidate BrickMeta neighbor tables (zero cross-candidate bleed), plus a fast
// workgroup reduction returning 32 bytes (GpuCandidateSummary) per candidate.

const TAU: f32 = 6.283185307179586;
const VAC_EN_NORM: f32 = 0.12;
const BRICK_CELLS: u32 = 512u;
const PADDED_CELLS: u32 = 1728u;
const BRICKS_PER_CAND: u32 = 8u;
const CELLS_PER_CAND: u32 = 4096u;

struct GpuCell {
    channels: vec4<f32>,
    kinematics: vec4<f32>,
    momentum_density: vec4<f32>,
}

struct GpuPotential {
    mu: vec4<f32>,
    aux: vec4<f32>,
}

struct BrickMeta {
    nb0: vec4<i32>,
    nb1: vec4<i32>,
    nb2: vec4<i32>,
    nb3: vec4<i32>,
    nb4: vec4<i32>,
    nb5: vec4<i32>,
    nb6: vec4<i32>,
    meta_flags: vec4<u32>,
}

// Identical 688-byte (43 x vec4) layout to BrickSimParams in pyramid_compute.wgsl.
struct BrickSimParams {
    dims_tick: vec4<u32>,
    scalars0: vec4<f32>,
    scalars1: vec4<f32>,
    scalars2: vec4<f32>,
    ch_mob_scale: vec4<f32>,
    ch_cohesion: vec4<f32>,
    ch_stiff_scale: vec4<f32>,
    cross_pot_0: vec4<f32>,
    cross_pot_1: vec4<f32>,
    cross_pot_2: vec4<f32>,
    cross_pot_3: vec4<f32>,
    cross_adv_0: vec4<f32>,
    cross_adv_1: vec4<f32>,
    cross_adv_2: vec4<f32>,
    cross_adv_3: vec4<f32>,
    scalars3: vec4<f32>,
    scalars4: vec4<f32>,
    shell_mid_0: vec4<f32>,
    shell_mid_1: vec4<f32>,
    shell_mid_2: vec4<f32>,
    shell_mid_3: vec4<f32>,
    scalars5: vec4<f32>,
    poly_tot: vec4<f32>,
    poly_dev_lin: vec4<f32>,
    poly_dev_cub: vec4<f32>,
    shell_outer_diag: vec4<f32>,
    extra_scalars: vec4<f32>,
    rxn_meta_0: vec4<u32>,
    rxn_meta_1: vec4<u32>,
    rxn_meta_2: vec4<u32>,
    rxn_meta_3: vec4<u32>,
    rxn_meta_4: vec4<u32>,
    rxn_meta_5: vec4<u32>,
    rxn_meta_6: vec4<u32>,
    rxn_meta_7: vec4<u32>,
    rxn_vals_0: vec4<f32>,
    rxn_vals_1: vec4<f32>,
    rxn_vals_2: vec4<f32>,
    rxn_vals_3: vec4<f32>,
    rxn_vals_4: vec4<f32>,
    rxn_vals_5: vec4<f32>,
    rxn_vals_6: vec4<f32>,
    rxn_vals_7: vec4<f32>,
}

struct FaceFlux {
    d_ch: vec4<f32>,
    d_kin: vec4<f32>,
    d_md: vec4<f32>,
}

// 32-byte per-candidate reduction output.
struct CandidateSummary {
    s0: vec4<f32>, // x = mean_l1_conserved_flux (activity), y = density_variance, z = density_contrast (max-min), w = mean_sigma
    s1: vec4<f32>, // x = phase_coherence, y = mean_excess_energy, z = mean_rho, w = activity_rms
}

@group(0) @binding(0) var<storage, read> programs: array<BrickSimParams>;
@group(0) @binding(1) var<storage, read> brick_meta: array<BrickMeta>;
@group(0) @binding(2) var<storage, read> core_in: array<GpuCell>;
@group(0) @binding(3) var<storage, read_write> padded_pool: array<GpuCell>;
@group(0) @binding(4) var<storage, read_write> core_pot: array<GpuPotential>;
@group(0) @binding(5) var<storage, read_write> core_out: array<GpuCell>;
@group(0) @binding(6) var<storage, read_write> ledger_net: array<f32>;
@group(0) @binding(7) var<storage, read_write> summaries: array<CandidateSummary>;

fn core_idx(b: u32, lx: u32, ly: u32, lz: u32) -> u32 {
    return b * BRICK_CELLS + (lz * 8u + ly) * 8u + lx;
}

fn pad_idx(b: u32, ox: u32, oy: u32, oz: u32) -> u32 {
    return b * PADDED_CELLS + (oz * 12u + oy) * 12u + ox;
}

fn read_nb(m: BrickMeta, slot: u32) -> i32 {
    let v = slot >> 2u;
    let lane = slot & 3u;
    if (v == 0u) { return m.nb0[lane]; }
    if (v == 1u) { return m.nb1[lane]; }
    if (v == 2u) { return m.nb2[lane]; }
    if (v == 3u) { return m.nb3[lane]; }
    if (v == 4u) { return m.nb4[lane]; }
    if (v == 5u) { return m.nb5[lane]; }
    return m.nb6[lane];
}

fn read_lane(v: vec4<f32>, idx: u32) -> f32 {
    if (idx == 0u) { return v.x; }
    if (idx == 1u) { return v.y; }
    if (idx == 2u) { return v.z; }
    return v.w;
}

fn add_lane(v: vec4<f32>, idx: u32, delta: f32) -> vec4<f32> {
    return v + vec4<f32>(
        select(0.0, delta, idx == 0u),
        select(0.0, delta, idx == 1u),
        select(0.0, delta, idx == 2u),
        select(0.0, delta, idx == 3u),
    );
}

fn cross_pot_row(p: BrickSimParams, c: u32) -> vec4<f32> {
    if (c == 0u) { return p.cross_pot_0; }
    if (c == 1u) { return p.cross_pot_1; }
    if (c == 2u) { return p.cross_pot_2; }
    return p.cross_pot_3;
}

fn cross_adv_row(p: BrickSimParams, c: u32) -> vec4<f32> {
    if (c == 0u) { return p.cross_adv_0; }
    if (c == 1u) { return p.cross_adv_1; }
    if (c == 2u) { return p.cross_adv_2; }
    return p.cross_adv_3;
}

fn shell_mid_row(p: BrickSimParams, c: u32) -> vec4<f32> {
    if (c == 0u) { return p.shell_mid_0; }
    if (c == 1u) { return p.shell_mid_1; }
    if (c == 2u) { return p.shell_mid_2; }
    return p.shell_mid_3;
}

fn axis_weight(axis: u32, a_aniso: f32) -> f32 {
    if (axis == 0u) { return 1.0 + 0.5 * a_aniso; }
    return 1.0 - 0.25 * a_aniso;
}

fn eval_rxn_amount(rm: vec4<u32>, rv: vec4<f32>, ch_snap: vec4<f32>, s_snap: vec4<f32>, dt_eff: f32, g_act: f32, g_strict: f32) -> f32 {
    let src = rm.x; let dst = rm.y; let rate = rv.x;
    if (src >= 4u || dst >= 4u || src == dst || rate <= 0.0) { return 0.0; }
    let cat = rm.z; let inh = rm.w & 255u; let gmode = rm.w >> 8u;
    if (cat < 4u && read_lane(s_snap, cat) <= rv.z) { return 0.0; }
    if (inh < 4u && read_lane(s_snap, inh) >= rv.w) { return 0.0; }
    var gate: f32 = 1.0;
    if (gmode == 1u) { gate = g_act; } else if (gmode == 2u) { gate = g_strict; }
    let src_val = read_lane(ch_snap, src);
    return clamp(clamp(dt_eff * rate * gate, 0.0, select(0.45, 0.08, gmode == 2u)) * src_val, 0.0, src_val);
}

fn apply_rxn_transfer(ch: vec4<f32>, rm: vec4<u32>, q: f32, scale_out: vec4<f32>) -> vec4<f32> {
    if (q <= 0.0) { return ch; }
    let qs = q * read_lane(scale_out, rm.x);
    return add_lane(add_lane(ch, rm.x, -qs), rm.y, qs);
}

fn directed_face_flux(
    p: BrickSimParams,
    ca: GpuCell, mua: vec4<f32>, pa: f32,
    cb: GpuCell, mub: vec4<f32>, pb: f32,
    axis: u32, dt_eff: f32,
) -> FaceFlux {
    let mobility = p.scalars0.z;
    let transport_rate = p.scalars1.y;
    let advection_coupling = p.scalars2.x;
    let active_stress = p.scalars2.y;
    let yield_coeff = p.scalars3.x;
    let visc_coeff = max(p.scalars3.y, 0.0);
    let a_aniso = clamp(p.scalars3.z, -0.9, 0.9);

    let visc_damp = 1.0 / (1.0 + visc_coeff);
    let mob_factor = visc_damp * axis_weight(axis, a_aniso);
    let v_mom = 0.5 * (ca.momentum_density[axis] + cb.momentum_density[axis]);
    let adv_k = dt_eff * advection_coupling;

    let rho_a = ca.channels.x + ca.channels.y + ca.channels.z + ca.channels.w;
    let rho_b = cb.channels.x + cb.channels.y + cb.channels.z + cb.channels.w;
    var tau_y: f32 = 0.0;
    if (yield_coeff > 0.0) {
        let rho_avg = 0.5 * (rho_a + rho_b);
        let en_avg = 0.5 * (ca.kinematics.x + cb.kinematics.x);
        let q_avg = 0.5 * (abs(ca.kinematics.y) + abs(cb.kinematics.y));
        let thermal_soften = 1.0 / (1.0 + 4.0 * max(en_avg - VAC_EN_NORM, 0.0));
        tau_y = yield_coeff * max(rho_avg - 0.35, 0.0) * (1.0 + q_avg) * thermal_soften;
    }

    var fd = vec4<f32>(0.0);
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        let mob_c = min(dt_eff * mobility * max(p.ch_mob_scale[c], 0.0), 0.20);
        let pair_antisym = ca.channels[c] * cb.channels - cb.channels[c] * ca.channels;
        let v_pol = dot(cross_adv_row(p, c), pair_antisym);
        var drive = (mua[c] - mub[c]) * mob_factor;
        if (tau_y > 0.0) {
            let mag = abs(drive);
            drive = select(sign(drive) * (mag - tau_y), 0.0, mag <= tau_y);
        }
        let raw_fd = mob_c * drive
            + adv_k * mob_factor * v_mom * 0.5 * (ca.channels[c] + cb.channels[c])
            + dt_eff * mob_factor * v_pol;
        fd[c] = clamp(raw_fd, -0.10 * cb.channels[c], 0.10 * ca.channels[c]);
    }

    let fd_tot = fd.x + fd.y + fd.z + fd.w;
    let tr = min(dt_eff * transport_rate, 0.12);
    let fe = clamp(tr * mob_factor * (ca.kinematics.x - cb.kinematics.x) + 0.15 * fd_tot, -0.10 * cb.kinematics.x, 0.10 * ca.kinematics.x);
    let fq = tr * mob_factor * (ca.kinematics.y - cb.kinematics.y);
    let p_push = dt_eff * active_stress * 0.5 * (pa + pb);
    var fm = tr * mob_factor * (ca.momentum_density.xyz - cb.momentum_density.xyz);
    if (axis == 0u) { fm.x = fm.x + p_push; } else if (axis == 1u) { fm.y = fm.y + p_push; } else { fm.z = fm.z + p_push; }
    let fs = tr * mob_factor * (ca.kinematics.w - cb.kinematics.w);
    return FaceFlux(fd, vec4<f32>(fe, fq, 0.0, fs), vec4<f32>(fm, fd_tot));
}

@compute @workgroup_size(4, 4, 4)
fn fill_batch_halos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_bricks = arrayLength(&brick_meta);
    let b = gid.z / 12u;
    let oz = gid.z - b * 12u;
    let ox = gid.x;
    let oy = gid.y;
    if (b >= total_bricks || ox >= 12u || oy >= 12u) { return; }

    let lx_s = i32(ox) - 2;
    let ly_s = i32(oy) - 2;
    let lz_s = i32(oz) - 2;
    let dbx = select(select(0, 1, lx_s >= 8), -1, lx_s < 0);
    let dby = select(select(0, 1, ly_s >= 8), -1, ly_s < 0);
    let dbz = select(select(0, 1, lz_s >= 8), -1, lz_s < 0);
    let slot = u32((dbz + 1) * 9 + (dby + 1) * 3 + (dbx + 1));
    let nb = read_nb(brick_meta[b], slot);

    var sample_cell: GpuCell;
    if (nb >= 0) {
        sample_cell = core_in[core_idx(u32(nb), u32(lx_s - dbx * 8), u32(ly_s - dby * 8), u32(lz_s - dbz * 8))];
    } else if (brick_meta[b].meta_flags.y != 0u) {
        let clx = u32(clamp(lx_s, 0, 7));
        let cly = u32(clamp(ly_s, 0, 7));
        let clz = u32(clamp(lz_s, 0, 7));
        sample_cell = core_in[core_idx(b, clx, cly, clz)];
    } else {
        sample_cell = GpuCell(
            vec4<f32>(0.025, 0.025, 0.025, 0.025),
            vec4<f32>(VAC_EN_NORM, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 0.10),
        );
    }
    padded_pool[pad_idx(b, ox, oy, oz)] = sample_cell;
}

@compute @workgroup_size(4, 4, 4)
fn compute_batch_potentials(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_bricks = arrayLength(&brick_meta);
    let b = gid.z / 8u;
    let lz = gid.z - b * 8u;
    let lx = gid.x;
    let ly = gid.y;
    if (b >= total_bricks || lx >= 8u || ly >= 8u) { return; }

    let p = programs[b / BRICKS_PER_CAND];
    let ox = lx + 2u; let oy = ly + 2u; let oz = lz + 2u;
    let ci = padded_pool[pad_idx(b, ox, oy, oz)];
    let u = ci.channels;
    let rho = u.x + u.y + u.z + u.w;
    let dev = u - vec4<f32>(0.25 * rho);
    let g_active = select(1.0, clamp((ci.kinematics.x - VAC_EN_NORM) / 0.25, 0.0, 1.0), p.scalars5.y > 0.0 || p.scalars5.z > 0.0);

    let s0 = array<vec3<i32>, 6>(
        vec3<i32>(-1, 0, 0), vec3<i32>(1, 0, 0),
        vec3<i32>(0, -1, 0), vec3<i32>(0, 1, 0),
        vec3<i32>(0, 0, -1), vec3<i32>(0, 0, 1),
    );
    var nb_rho_sum: f32 = 0.0;
    var nb_dev_sum = vec4<f32>(0.0);
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let nu = padded_pool[pad_idx(b, u32(i32(ox) + s0[k].x), u32(i32(oy) + s0[k].y), u32(i32(oz) + s0[k].z))].channels;
        let nr = nu.x + nu.y + nu.z + nu.w;
        nb_rho_sum = nb_rho_sum + nr;
        nb_dev_sum = nb_dev_sum + (nu - vec4<f32>(0.25 * nr));
    }

    var s1_u = vec4<f32>(0.0);
    if (p.scalars4.z > 0.5) {
        let s1 = array<vec3<i32>, 12>(
            vec3<i32>(-1, -1, 0), vec3<i32>(-1, 1, 0), vec3<i32>(1, -1, 0), vec3<i32>(1, 1, 0),
            vec3<i32>(-1, 0, -1), vec3<i32>(-1, 0, 1), vec3<i32>(1, 0, -1), vec3<i32>(1, 0, 1),
            vec3<i32>(0, -1, -1), vec3<i32>(0, -1, 1), vec3<i32>(0, 1, -1), vec3<i32>(0, 1, 1),
        );
        for (var k: u32 = 0u; k < 12u; k = k + 1u) {
            s1_u = s1_u + padded_pool[pad_idx(b, u32(i32(ox) + s1[k].x), u32(i32(oy) + s1[k].y), u32(i32(oz) + s1[k].z))].channels;
        }
        s1_u = s1_u / 12.0;
    }

    var s2_u = vec4<f32>(0.0);
    var s2_rho: f32 = 0.0;
    let outer_ring = p.scalars4.y;
    let has_s2 = outer_ring != 0.0 || p.shell_outer_diag.x != 0.0 || p.shell_outer_diag.y != 0.0 || p.shell_outer_diag.z != 0.0 || p.shell_outer_diag.w != 0.0;
    if (has_s2) {
        let s2 = array<vec3<i32>, 6>(
            vec3<i32>(-2, 0, 0), vec3<i32>(2, 0, 0),
            vec3<i32>(0, -2, 0), vec3<i32>(0, 2, 0),
            vec3<i32>(0, 0, -2), vec3<i32>(0, 0, 2),
        );
        for (var k: u32 = 0u; k < 6u; k = k + 1u) {
            s2_u = s2_u + padded_pool[pad_idx(b, u32(i32(ox) + s2[k].x), u32(i32(oy) + s2[k].y), u32(i32(oz) + s2[k].z))].channels;
        }
        s2_u = s2_u / 6.0;
        s2_rho = s2_u.x + s2_u.y + s2_u.z + s2_u.w;
    }

    let a_aniso = clamp(p.scalars3.z, -0.9, 0.9);
    let card_w = 1.0 + 0.4 * a_aniso;
    let diag_w = 1.0 - 0.4 * a_aniso;
    let lap_rho = nb_rho_sum - 6.0 * rho;
    let stiff_tot = clamp(p.scalars1.x, 0.0, 0.06);
    let dr10 = rho - 0.10; let dr50 = rho - 0.50; let dr90 = rho - 0.90;
    let bulk_tot = p.poly_tot.x * dr10 + p.poly_tot.y * dr50 + p.poly_tot.z * dr50 * dr50 + p.poly_tot.w * dr10 * dr90 * dr50;
    let mu_tot = bulk_tot - stiff_tot * lap_rho + p.scalars4.x * card_w * (nb_rho_sum / 6.0) + outer_ring * card_w * g_active * s2_rho;
    let phi_k = rho + 0.5 * ci.kinematics.x;
    let adm_term = p.scalars5.w * phi_k;
    let r15_sq = (0.15 * rho) * (0.15 * rho);

    var mu = vec4<f32>(0.0);
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        let lap_dev = nb_dev_sum[c] - 6.0 * dev[c];
        let pol_well = p.poly_dev_lin[c] * dev[c] + p.poly_dev_cub[c] * dev[c] * (dev[c] * dev[c] - r15_sq);
        let stiff_dev = min(stiff_tot * max(p.ch_stiff_scale[c], 0.0), 0.025);
        let s2_diag = p.shell_outer_diag[c] * card_w * g_active * s2_u[c];
        let share = select(0.25, u[c] / rho, rho > 1e-6);
        mu[c] = share * mu_tot + pol_well - stiff_dev * lap_dev + g_active * (dot(cross_pot_row(p, c), dev) + diag_w * dot(shell_mid_row(p, c), s1_u)) + s2_diag + adm_term;
    }

    let p_osm = max((u.x + u.z) * (u.y + u.w) - p.extra_scalars.x * rho * rho, 0.0) * g_active;
    core_pot[core_idx(b, lx, ly, lz)] = GpuPotential(mu, vec4<f32>(p_osm, phi_k, 0.0, 0.0));
}

@compute @workgroup_size(4, 4, 4)
fn integrate_batch_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_bricks = arrayLength(&brick_meta);
    let b = gid.z / 8u;
    let lz = gid.z - b * 8u;
    let lx = gid.x;
    let ly = gid.y;
    if (b >= total_bricks || lx >= 8u || ly >= 8u) { return; }

    let p = programs[b / BRICKS_PER_CAND];
    let lidx = (lz * 8u + ly) * 8u + lx;
    let cidx = b * BRICK_CELLS + lidx;
    let ci = core_in[cidx];
    let dt_eff = max(p.scalars0.x, 0.0) * max(p.scalars0.y, 0.0);
    if (dt_eff == 0.0) { core_out[cidx] = ci; return; }

    let bmeta = brick_meta[b];
    let face_mask = bmeta.meta_flags.x;
    let pi = core_pot[cidx];
    var d_ch = vec4<f32>(0.0);
    var d_kin = vec4<f32>(0.0);
    var d_md = vec4<f32>(0.0);

    if (lx < 7u || (face_mask & 2u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 14u)), b, lx < 7u), select(0u, lx + 1u, lx < 7u), ly, lz);
        let fp = directed_face_flux(p, ci, pi.mu, pi.aux.x, core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, 0u, dt_eff);
        d_ch = d_ch - fp.d_ch; d_kin = d_kin - fp.d_kin; d_md = d_md - fp.d_md;
    }
    if (lx > 0u || (face_mask & 1u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 12u)), b, lx > 0u), select(7u, lx - 1u, lx > 0u), ly, lz);
        let fn_f = directed_face_flux(p, core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, ci, pi.mu, pi.aux.x, 0u, dt_eff);
        d_ch = d_ch + fn_f.d_ch; d_kin = d_kin + fn_f.d_kin; d_md = d_md + fn_f.d_md;
    }
    if (ly < 7u || (face_mask & 8u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 16u)), b, ly < 7u), lx, select(0u, ly + 1u, ly < 7u), lz);
        let fp = directed_face_flux(p, ci, pi.mu, pi.aux.x, core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, 1u, dt_eff);
        d_ch = d_ch - fp.d_ch; d_kin = d_kin - fp.d_kin; d_md = d_md - fp.d_md;
    }
    if (ly > 0u || (face_mask & 4u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 10u)), b, ly > 0u), lx, select(7u, ly - 1u, ly > 0u), lz);
        let fn_f = directed_face_flux(p, core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, ci, pi.mu, pi.aux.x, 1u, dt_eff);
        d_ch = d_ch + fn_f.d_ch; d_kin = d_kin + fn_f.d_kin; d_md = d_md + fn_f.d_md;
    }
    if (lz < 7u || (face_mask & 32u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 22u)), b, lz < 7u), lx, ly, select(0u, lz + 1u, lz < 7u));
        let fp = directed_face_flux(p, ci, pi.mu, pi.aux.x, core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, 2u, dt_eff);
        d_ch = d_ch - fp.d_ch; d_kin = d_kin - fp.d_kin; d_md = d_md - fp.d_md;
    }
    if (lz > 0u || (face_mask & 16u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 4u)), b, lz > 0u), lx, ly, select(7u, lz - 1u, lz > 0u));
        let fn_f = directed_face_flux(p, core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, ci, pi.mu, pi.aux.x, 2u, dt_eff);
        d_ch = d_ch + fn_f.d_ch; d_kin = d_kin + fn_f.d_kin; d_md = d_md + fn_f.d_md;
    }

    var new_ch = ci.channels + d_ch;
    var new_en = ci.kinematics.x + d_kin.x;
    let new_q = ci.kinematics.y + d_kin.y;
    let new_mom = ci.momentum_density.xyz + d_md.xyz;

    let phi_in = p.scalars5.y;
    let diss = p.scalars5.z;
    let ch_snap = new_ch;
    let rho_snap = ch_snap.x + ch_snap.y + ch_snap.z + ch_snap.w;
    if (rho_snap > 1e-9) {
        let s_snap = ch_snap / rho_snap;
        let g_act_rxn = select(1.0, clamp((new_en - VAC_EN_NORM) / 0.25, 0.0, 1.0), phi_in > 0.0 || diss > 0.0);
        let g_strict = select(0.0, clamp((new_en - VAC_EN_NORM) / 0.25, 0.0, 1.0), new_en > VAC_EN_NORM);

        let q0 = eval_rxn_amount(p.rxn_meta_0, p.rxn_vals_0, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q1 = eval_rxn_amount(p.rxn_meta_1, p.rxn_vals_1, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q2 = eval_rxn_amount(p.rxn_meta_2, p.rxn_vals_2, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q3 = eval_rxn_amount(p.rxn_meta_3, p.rxn_vals_3, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q4 = eval_rxn_amount(p.rxn_meta_4, p.rxn_vals_4, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q5 = eval_rxn_amount(p.rxn_meta_5, p.rxn_vals_5, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q6 = eval_rxn_amount(p.rxn_meta_6, p.rxn_vals_6, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q7 = eval_rxn_amount(p.rxn_meta_7, p.rxn_vals_7, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);

        var sum_out = vec4<f32>(0.0);
        sum_out = add_lane(sum_out, p.rxn_meta_0.x, q0);
        sum_out = add_lane(sum_out, p.rxn_meta_1.x, q1);
        sum_out = add_lane(sum_out, p.rxn_meta_2.x, q2);
        sum_out = add_lane(sum_out, p.rxn_meta_3.x, q3);
        sum_out = add_lane(sum_out, p.rxn_meta_4.x, q4);
        sum_out = add_lane(sum_out, p.rxn_meta_5.x, q5);
        sum_out = add_lane(sum_out, p.rxn_meta_6.x, q6);
        sum_out = add_lane(sum_out, p.rxn_meta_7.x, q7);

        let cap = 0.5 * ch_snap;
        let scale_out = vec4<f32>(
            select(1.0, cap.x / max(sum_out.x, 1e-12), sum_out.x > cap.x),
            select(1.0, cap.y / max(sum_out.y, 1e-12), sum_out.y > cap.y),
            select(1.0, cap.z / max(sum_out.z, 1e-12), sum_out.z > cap.z),
            select(1.0, cap.w / max(sum_out.w, 1e-12), sum_out.w > cap.w),
        );

        new_ch = apply_rxn_transfer(new_ch, p.rxn_meta_0, q0, scale_out);
        new_ch = apply_rxn_transfer(new_ch, p.rxn_meta_1, q1, scale_out);
        new_ch = apply_rxn_transfer(new_ch, p.rxn_meta_2, q2, scale_out);
        new_ch = apply_rxn_transfer(new_ch, p.rxn_meta_3, q3, scale_out);
        new_ch = apply_rxn_transfer(new_ch, p.rxn_meta_4, q4, scale_out);
        new_ch = apply_rxn_transfer(new_ch, p.rxn_meta_5, q5, scale_out);
        new_ch = apply_rxn_transfer(new_ch, p.rxn_meta_6, q6, scale_out);
        new_ch = apply_rxn_transfer(new_ch, p.rxn_meta_7, q7, scale_out);
    }

    if (phi_in > 0.0 || diss > 0.0) {
        var net_e: f32 = 0.0;
        let d_in = max(dt_eff * phi_in, 0.0);
        if (d_in > 0.0) { new_en = new_en + d_in; net_e = net_e + d_in; }
        if (diss > 0.0 && new_en > VAC_EN_NORM) {
            let excess = new_en - VAC_EN_NORM;
            let d_diss = clamp(excess * clamp(dt_eff * diss, 0.0, 0.5), 0.0, excess);
            new_en = new_en - d_diss; net_e = net_e - d_diss;
        }
        ledger_net[cidx] = ledger_net[cidx] + net_e;
    }

    let ox = lx + 2u; let oy = ly + 2u; let oz = lz + 2u;
    let p_i = ci.kinematics.z;
    let p_nbs = array<f32, 6>(
        padded_pool[pad_idx(b, ox - 1u, oy, oz)].kinematics.z,
        padded_pool[pad_idx(b, ox + 1u, oy, oz)].kinematics.z,
        padded_pool[pad_idx(b, ox, oy - 1u, oz)].kinematics.z,
        padded_pool[pad_idx(b, ox, oy + 1u, oz)].kinematics.z,
        padded_pool[pad_idx(b, ox, oy, oz - 1u)].kinematics.z,
        padded_pool[pad_idx(b, ox, oy, oz + 1u)].kinematics.z,
    );
    var sin_sum: f32 = 0.0; var cos_sum: f32 = 0.0;
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let diff = p_nbs[k] - p_i;
        sin_sum = sin_sum + sin(diff); cos_sum = cos_sum + cos(diff);
    }
    let phase_pull = atan2(sin_sum, cos_sum + 6.0);
    let new_rho = new_ch.x + new_ch.y + new_ch.z + new_ch.w;
    let omega = p.scalars1.z * (0.2 + abs(new_en) + new_rho);
    let raw_phase = p_i + dt_eff * omega + 0.05 * phase_pull;
    var new_phase = raw_phase - TAU * floor(raw_phase / TAU);
    if (new_phase >= TAU || new_phase < 0.0) { new_phase = 0.0; }

    core_out[cidx] = GpuCell(new_ch, vec4<f32>(new_en, new_q, new_phase, ci.kinematics.w), vec4<f32>(new_mom, new_rho));
}

// =========================================================================
// Batched Per-Candidate 32-Byte Summary Reduction
// Reads active state from `core_in` and previous-tick state from `core_out`.
// =========================================================================
var<workgroup> wg_r0: array<vec4<f32>, 64>; // sum_rho, sum_rho2, min_rho, max_rho
var<workgroup> wg_r1: array<vec4<f32>, 64>; // sum_l1_flux, sum_sigma, sum_ex_en, sum_act_sq
var<workgroup> wg_r2: array<vec2<f32>, 64>; // sum_rho_cos, sum_rho_sin

@compute @workgroup_size(64, 1, 1)
fn reduce_batch_candidates(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let cand = wid.x;
    let num_cands = arrayLength(&programs);
    if (cand >= num_cands) { return; }

    let base_cell = cand * CELLS_PER_CAND;
    var r0 = vec4<f32>(0.0, 0.0, 1e9, -1e9);
    var r1 = vec4<f32>(0.0);
    var r2 = vec2<f32>(0.0);

    for (var k: u32 = 0u; k < 64u; k = k + 1u) {
        let idx = base_cell + lid.x + k * 64u;
        let cur = core_in[idx];
        let prv = core_out[idx];
        let rho = cur.channels.x + cur.channels.y + cur.channels.z + cur.channels.w;
        let ex_e = max(cur.kinematics.x - VAC_EN_NORM, 0.0);
        let ph = cur.kinematics.z;
        let mom = cur.momentum_density.xyz;
        let l1_flux = dot(abs(cur.channels - prv.channels), vec4<f32>(1.0))
            + 0.5 * dot(abs(mom - prv.momentum_density.xyz), vec3<f32>(1.0))
            + 0.5 * abs(cur.kinematics.x - prv.kinematics.x);

        r0.x = r0.x + rho;
        r0.y = r0.y + rho * rho;
        r0.z = min(r0.z, rho);
        r0.w = max(r0.w, rho);
        r1.x = r1.x + l1_flux;
        r1.y = r1.y + cur.kinematics.w;
        r1.z = r1.z + ex_e;
        r1.w = r1.w + dot(mom, mom) + ex_e * ex_e;
        r2.x = r2.x + rho * cos(ph);
        r2.y = r2.y + rho * sin(ph);
    }

    wg_r0[lid.x] = r0;
    wg_r1[lid.x] = r1;
    wg_r2[lid.x] = r2;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
        if (lid.x < stride) {
            let a0 = wg_r0[lid.x]; let b0 = wg_r0[lid.x + stride];
            wg_r0[lid.x] = vec4<f32>(a0.x + b0.x, a0.y + b0.y, min(a0.z, b0.z), max(a0.w, b0.w));
            wg_r1[lid.x] = wg_r1[lid.x] + wg_r1[lid.x + stride];
            wg_r2[lid.x] = wg_r2[lid.x] + wg_r2[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        let inv_n = 1.0 / f32(CELLS_PER_CAND);
        let mean_rho = wg_r0[0].x * inv_n;
        let variance = max(wg_r0[0].y * inv_n - mean_rho * mean_rho, 0.0);
        let contrast = max(wg_r0[0].w - wg_r0[0].z, 0.0);
        let activity = wg_r1[0].x * inv_n;
        let mean_sig = wg_r1[0].y * inv_n;
        let mean_ex = wg_r1[0].z * inv_n;
        let act_rms = sqrt(wg_r1[0].w * inv_n);
        let m_denom = max(wg_r0[0].x, 1e-9);
        let coh = length(wg_r2[0] / m_denom);
        summaries[cand] = CandidateSummary(
            vec4<f32>(activity, variance, contrast, mean_sig),
            vec4<f32>(coh, mean_ex, mean_rho, act_rms),
        );
    }
}
