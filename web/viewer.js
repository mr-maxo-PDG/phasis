// Zero-build browser WebGPU unified sparse 8^3 brick-pyramid KernelProgram compute +
// C2 tricubic B-spline raymarcher for Phasis. Runs the exact 688-byte GpuKernelProgram
// (bulk/polarization polynomials, 3-shell couplings, 8-slot conserved StoichReaction table)
// across 3 nested octaves (k = 0, 1, 2), with PHASIS_CARTRIDGE_V3 load/export, continuous
// octave zoom, unbounded pan, and default-off sparse brick wireframe overlay.

const BRICK_DIM = 8;
const BRICK_CELLS = 512;
const PADDED_DIM = 12;
const PADDED_VOXELS = 1728;
const CELL_BYTES = 48;
const POTENTIAL_BYTES = 32;
const BRICK_VOXEL_BYTES = 32;
const BRICK_META_BYTES = 128;
const SLOT_META_BYTES = 48;
const SIM_PARAMS_BYTES = 688; // 43 x vec4 (GpuKernelProgram)
const VIEW_UNIFORM_BYTES = 112;
const MAX_REACTIONS = 8;
const NO_CHANNEL = 255;
const BRICKS_PER_OCT = 64; // 4x4x4 bricks per octave (bx, by, bz in -2..=1)
const NUM_OCTAVES = 3;
const TOTAL_BRICKS = BRICKS_PER_OCT * NUM_OCTAVES;
const TAU = Math.PI * 2;
const VAC_EN = 0.12;

const PRESETS = {
  activator_inhibitor: {
    propagation_speed: 0.5, mobility: 0.30, cohesion: 6.5, interface_stiffness: 0.05,
    transport_rate: 0.06, phase_coupling: 1.5, variance_dissipation: 0.01,
    advection_coupling: 0.0, active_stress: 0.0,
    ch_mob_scale: [1, 1, 1, 1], ch_cohesion: [10, 10, 10, 10], ch_stiff_scale: [0.22, 0.22, 0.22, 0.22],
    cross_pot: [
      [0.0, 0.24, -0.10, 0.0],
      [0.24, 0.0, 0.0, -0.10],
      [-0.10, 0.0, 0.0, 0.24],
      [0.0, -0.10, 0.24, 0.0],
    ],
    cross_adv: [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]],
    yield_stress_coeff: 0.0, viscosity_coeff: 0.0, anisotropy_coeff: 0.0, refractory_rate: 0.0,
    shell_core_repulsion: 0.35, shell_outer_ring: -0.45,
    shell_mid: [
      [-0.45, 0.15, 0.0, 0.0],
      [0.15, -0.45, 0.0, 0.0],
      [0.0, 0.0, -0.45, 0.15],
      [0.0, 0.0, 0.15, -0.45],
    ],
    stoichiometry_rate: 0.0, phi_in_rate: 0.0, dissipation_rate: 0.0, admittance_coupling: 0.0,
  },
  anisotropic_viscoplastic: {
    propagation_speed: 0.5, mobility: 0.26, cohesion: 8.5, interface_stiffness: 0.05,
    transport_rate: 0.04, phase_coupling: 1.4, variance_dissipation: 0.01,
    advection_coupling: 0.25, active_stress: 0.0,
    ch_mob_scale: [1, 1, 1, 1], ch_cohesion: [4.0, 4.0, 4.0, 4.0], ch_stiff_scale: [0.24, 0.24, 0.24, 0.24],
    cross_pot: [
      [0.0, 0.12, 0.0, 0.0],
      [0.12, 0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0, 0.12],
      [0.0, 0.0, 0.12, 0.0],
    ],
    cross_adv: [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]],
    yield_stress_coeff: 0.18, viscosity_coeff: 0.30, anisotropy_coeff: 0.65, refractory_rate: 0.0,
    shell_core_repulsion: 0.10, shell_outer_ring: 0.0,
    shell_mid: [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]],
    stoichiometry_rate: 0.0, phi_in_rate: 0.0, dissipation_rate: 0.0, admittance_coupling: 0.40,
  },
  excitable_wave: {
    propagation_speed: 0.5, mobility: 0.28, cohesion: 1.5, interface_stiffness: 0.04,
    transport_rate: 0.06, phase_coupling: 2.0, variance_dissipation: 0.01,
    advection_coupling: 0.0, active_stress: 0.0,
    ch_mob_scale: [1.1, 0.9, 1.0, 0.85], ch_cohesion: [1.2, 1.2, 1.2, 1.2], ch_stiff_scale: [0.18, 0.18, 0.18, 0.18],
    cross_pot: [
      [0.0, -0.25, 0.0, 0.20],
      [0.25, 0.0, -0.20, 0.0],
      [0.0, 0.20, 0.0, -0.25],
      [-0.20, 0.0, 0.25, 0.0],
    ],
    cross_adv: [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]],
    yield_stress_coeff: 0.0, viscosity_coeff: 0.0, anisotropy_coeff: 0.0, refractory_rate: 0.45,
    shell_core_repulsion: 0.0, shell_outer_ring: 0.35,
    shell_mid: [
      [-0.20, 0.0, 0.0, 0.18],
      [0.0, -0.15, 0.0, 0.0],
      [0.12, 0.0, -0.15, 0.0],
      [-0.18, 0.0, 0.10, -0.10],
    ],
    stoichiometry_rate: 0.0, phi_in_rate: 0.08, dissipation_rate: 0.04, admittance_coupling: 0.0,
  },
  glider_shell: {
    propagation_speed: 0.5, mobility: 0.32, cohesion: 8.5, interface_stiffness: 0.05,
    transport_rate: 0.02, phase_coupling: 1.6, variance_dissipation: 0.01,
    advection_coupling: 0.50, active_stress: 0.0,
    ch_mob_scale: [1, 1, 1, 1], ch_cohesion: [12, 12, 4, 4], ch_stiff_scale: [0.24, 0.24, 0.24, 0.24],
    cross_pot: [
      [0.0, 0.24, 0.0, 0.0],
      [0.24, 0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0, 0.12],
      [0.0, 0.0, 0.12, 0.0],
    ],
    cross_adv: [
      [0.0, 0.50, 0.0, 0.0],
      [-0.50, 0.0, 0.0, 0.0],
      [-0.22, 0.22, 0.0, 0.0],
      [-0.22, 0.22, 0.0, 0.0],
    ],
    yield_stress_coeff: 0.0, viscosity_coeff: 0.0, anisotropy_coeff: 0.0, refractory_rate: 0.0,
    shell_core_repulsion: 0.40, shell_outer_ring: 0.0,
    shell_mid: [
      [0.0, -0.45, 0.18, 0.0],
      [0.45, 0.0, 0.0, -0.18],
      [-0.18, 0.0, 0.0, 0.35],
      [0.0, 0.18, -0.35, 0.0],
    ],
    stoichiometry_rate: 0.04, phi_in_rate: 0.06, dissipation_rate: 0.03, admittance_coupling: 0.0,
  },
};

const PYRAMID_COMPUTE_WGSL = /* wgsl */ `
const TAU: f32 = 6.283185307179586;
const VAC_EN_NORM: f32 = 0.12;
const BRICK_CELLS: u32 = 512u;
const PADDED_CELLS: u32 = 1728u;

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

@group(0) @binding(0) var<uniform> params: BrickSimParams;
@group(0) @binding(1) var<storage, read> brick_meta: array<BrickMeta>;
@group(0) @binding(2) var<storage, read> core_in: array<GpuCell>;
@group(0) @binding(3) var<storage, read_write> padded_pool: array<GpuCell>;
@group(0) @binding(4) var<storage, read_write> core_pot: array<GpuPotential>;
@group(0) @binding(5) var<storage, read_write> core_out: array<GpuCell>;
@group(0) @binding(6) var<storage, read_write> ledger_net: array<f32>;
@group(0) @binding(7) var<storage, read> leaf_bits: array<u32>;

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

fn is_leaf_cell(b: u32, lidx: u32) -> bool {
    let word = leaf_bits[b * 16u + (lidx >> 5u)];
    return ((word >> (lidx & 31u)) & 1u) != 0u;
}

fn cross_pot_row(c: u32) -> vec4<f32> {
    if (c == 0u) { return params.cross_pot_0; }
    if (c == 1u) { return params.cross_pot_1; }
    if (c == 2u) { return params.cross_pot_2; }
    return params.cross_pot_3;
}

fn cross_adv_row(c: u32) -> vec4<f32> {
    if (c == 0u) { return params.cross_adv_0; }
    if (c == 1u) { return params.cross_adv_1; }
    if (c == 2u) { return params.cross_adv_2; }
    return params.cross_adv_3;
}

fn shell_mid_row(c: u32) -> vec4<f32> {
    if (c == 0u) { return params.shell_mid_0; }
    if (c == 1u) { return params.shell_mid_1; }
    if (c == 2u) { return params.shell_mid_2; }
    return params.shell_mid_3;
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

fn axis_weight(axis: u32, a_aniso: f32) -> f32 {
    if (axis == 0u) { return 1.0 + 0.5 * a_aniso; }
    return 1.0 - 0.25 * a_aniso;
}

fn directed_face_flux(
    ca: GpuCell, mua: vec4<f32>, pa: f32,
    cb: GpuCell, mub: vec4<f32>, pb: f32,
    axis: u32, dt_eff: f32,
) -> FaceFlux {
    let mobility = params.scalars0.z;
    let transport_rate = params.scalars1.y;
    let advection_coupling = params.scalars2.x;
    let active_stress = params.scalars2.y;
    let yield_coeff = params.scalars3.x;
    let visc_coeff = max(params.scalars3.y, 0.0);
    let a_aniso = clamp(params.scalars3.z, -0.9, 0.9);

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
        let mob_c = min(dt_eff * mobility * max(params.ch_mob_scale[c], 0.0), 0.20);
        let pair_antisym = ca.channels[c] * cb.channels - cb.channels[c] * ca.channels;
        let v_pol = dot(cross_adv_row(c), pair_antisym);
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
    let raw_fe = tr * mob_factor * (ca.kinematics.x - cb.kinematics.x) + 0.15 * fd_tot;
    let fe = clamp(raw_fe, -0.10 * cb.kinematics.x, 0.10 * ca.kinematics.x);
    let fq = tr * mob_factor * (ca.kinematics.y - cb.kinematics.y);

    let p_push = dt_eff * active_stress * 0.5 * (pa + pb);
    var fm = tr * mob_factor * (ca.momentum_density.xyz - cb.momentum_density.xyz);
    if (axis == 0u) { fm.x += p_push; } else if (axis == 1u) { fm.y += p_push; } else { fm.z += p_push; }

    let fs = tr * mob_factor * (ca.kinematics.w - cb.kinematics.w);
    return FaceFlux(fd, vec4<f32>(fe, fq, 0.0, fs), vec4<f32>(fm, fd_tot));
}

@compute @workgroup_size(4, 4, 4)
fn fill_brick_halos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let num_bricks = params.dims_tick.x;
    let b = gid.z / 12u;
    let oz = gid.z - b * 12u;
    let ox = gid.x;
    let oy = gid.y;
    if (b >= num_bricks || ox >= 12u || oy >= 12u) { return; }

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
fn compute_brick_potentials(@builtin(global_invocation_id) gid: vec3<u32>) {
    let num_bricks = params.dims_tick.x;
    let b = gid.z / 8u;
    let lz = gid.z - b * 8u;
    let lx = gid.x;
    let ly = gid.y;
    if (b >= num_bricks || lx >= 8u || ly >= 8u) { return; }

    let ox = lx + 2u; let oy = ly + 2u; let oz = lz + 2u;
    let ci = padded_pool[pad_idx(b, ox, oy, oz)];
    let u = ci.channels;
    let rho = u.x + u.y + u.z + u.w;
    let dev = u - vec4<f32>(0.25 * rho);
    let g_active = select(1.0, clamp((ci.kinematics.x - VAC_EN_NORM) / 0.25, 0.0, 1.0), params.scalars5.y > 0.0 || params.scalars5.z > 0.0);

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
        nb_rho_sum += nr;
        nb_dev_sum += nu - vec4<f32>(0.25 * nr);
    }

    var s1_u = vec4<f32>(0.0);
    if (params.scalars4.z > 0.5) {
        let s1 = array<vec3<i32>, 12>(
            vec3<i32>(-1, -1, 0), vec3<i32>(-1, 1, 0), vec3<i32>(1, -1, 0), vec3<i32>(1, 1, 0),
            vec3<i32>(-1, 0, -1), vec3<i32>(-1, 0, 1), vec3<i32>(1, 0, -1), vec3<i32>(1, 0, 1),
            vec3<i32>(0, -1, -1), vec3<i32>(0, -1, 1), vec3<i32>(0, 1, -1), vec3<i32>(0, 1, 1),
        );
        for (var k: u32 = 0u; k < 12u; k = k + 1u) {
            s1_u += padded_pool[pad_idx(b, u32(i32(ox) + s1[k].x), u32(i32(oy) + s1[k].y), u32(i32(oz) + s1[k].z))].channels;
        }
        s1_u /= 12.0;
    }

    var s2_u = vec4<f32>(0.0);
    var s2_rho: f32 = 0.0;
    let outer_ring = params.scalars4.y;
    let has_s2 = outer_ring != 0.0
        || params.shell_outer_diag.x != 0.0
        || params.shell_outer_diag.y != 0.0
        || params.shell_outer_diag.z != 0.0
        || params.shell_outer_diag.w != 0.0;
    if (has_s2) {
        let s2 = array<vec3<i32>, 6>(
            vec3<i32>(-2, 0, 0), vec3<i32>(2, 0, 0),
            vec3<i32>(0, -2, 0), vec3<i32>(0, 2, 0),
            vec3<i32>(0, 0, -2), vec3<i32>(0, 0, 2),
        );
        for (var k: u32 = 0u; k < 6u; k = k + 1u) {
            s2_u += padded_pool[pad_idx(b, u32(i32(ox) + s2[k].x), u32(i32(oy) + s2[k].y), u32(i32(oz) + s2[k].z))].channels;
        }
        s2_u /= 6.0;
        s2_rho = s2_u.x + s2_u.y + s2_u.z + s2_u.w;
    }

    let a_aniso = clamp(params.scalars3.z, -0.9, 0.9);
    let card_w = 1.0 + 0.4 * a_aniso;
    let diag_w = 1.0 - 0.4 * a_aniso;
    let lap_rho = nb_rho_sum - 6.0 * rho;
    let stiff_tot = clamp(params.scalars1.x, 0.0, 0.06);
    let dr10 = rho - 0.10;
    let dr50 = rho - 0.50;
    let dr90 = rho - 0.90;
    let bulk_tot = params.poly_tot.x * dr10 + params.poly_tot.y * dr50 + params.poly_tot.z * dr50 * dr50 + params.poly_tot.w * dr10 * dr90 * dr50;
    let mu_tot = bulk_tot - stiff_tot * lap_rho + params.scalars4.x * card_w * (nb_rho_sum / 6.0) + outer_ring * card_w * g_active * s2_rho;
    let phi_k = rho + 0.5 * ci.kinematics.x;
    let adm_term = params.scalars5.w * phi_k;
    let r15_sq = (0.15 * rho) * (0.15 * rho);

    var mu = vec4<f32>(0.0);
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        let lap_dev = nb_dev_sum[c] - 6.0 * dev[c];
        let pol_well = params.poly_dev_lin[c] * dev[c] + params.poly_dev_cub[c] * dev[c] * (dev[c] * dev[c] - r15_sq);
        let stiff_dev = min(stiff_tot * max(params.ch_stiff_scale[c], 0.0), 0.025);
        let s2_diag = params.shell_outer_diag[c] * card_w * g_active * s2_u[c];
        let share = select(0.25, u[c] / rho, rho > 1e-6);
        mu[c] = share * mu_tot + pol_well - stiff_dev * lap_dev + g_active * (dot(cross_pot_row(c), dev) + diag_w * dot(shell_mid_row(c), s1_u)) + s2_diag + adm_term;
    }

    let p_osm = max((u.x + u.z) * (u.y + u.w) - params.extra_scalars.x * rho * rho, 0.0) * g_active;
    core_pot[core_idx(b, lx, ly, lz)] = GpuPotential(mu, vec4<f32>(p_osm, phi_k, 0.0, 0.0));
}

@compute @workgroup_size(4, 4, 4)
fn integrate_brick_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let num_bricks = params.dims_tick.x;
    let b = gid.z / 8u;
    let lz = gid.z - b * 8u;
    let lx = gid.x;
    let ly = gid.y;
    if (b >= num_bricks || lx >= 8u || ly >= 8u) { return; }

    let lidx = (lz * 8u + ly) * 8u + lx;
    let cidx = b * BRICK_CELLS + lidx;
    let ci = core_in[cidx];
    let dt = max(params.scalars0.x, 0.0);
    let dt_eff = dt * max(params.scalars0.y, 0.0);
    if (dt_eff == 0.0) { core_out[cidx] = ci; return; }

    let bmeta = brick_meta[b];
    let face_mask = bmeta.meta_flags.x;
    let pi = core_pot[cidx];
    var d_ch = vec4<f32>(0.0);
    var d_kin = vec4<f32>(0.0);
    var d_md = vec4<f32>(0.0);

    if (lx < 7u || (face_mask & 2u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 14u)), b, lx < 7u), select(0u, lx + 1u, lx < 7u), ly, lz);
        let fp = directed_face_flux(ci, pi.mu, pi.aux.x, core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, 0u, dt_eff);
        d_ch -= fp.d_ch; d_kin -= fp.d_kin; d_md -= fp.d_md;
    }
    if (lx > 0u || (face_mask & 1u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 12u)), b, lx > 0u), select(7u, lx - 1u, lx > 0u), ly, lz);
        let fn_f = directed_face_flux(core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, ci, pi.mu, pi.aux.x, 0u, dt_eff);
        d_ch += fn_f.d_ch; d_kin += fn_f.d_kin; d_md += fn_f.d_md;
    }
    if (ly < 7u || (face_mask & 8u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 16u)), b, ly < 7u), lx, select(0u, ly + 1u, ly < 7u), lz);
        let fp = directed_face_flux(ci, pi.mu, pi.aux.x, core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, 1u, dt_eff);
        d_ch -= fp.d_ch; d_kin -= fp.d_kin; d_md -= fp.d_md;
    }
    if (ly > 0u || (face_mask & 4u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 10u)), b, ly > 0u), lx, select(7u, ly - 1u, ly > 0u), lz);
        let fn_f = directed_face_flux(core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, ci, pi.mu, pi.aux.x, 1u, dt_eff);
        d_ch += fn_f.d_ch; d_kin += fn_f.d_kin; d_md += fn_f.d_md;
    }
    if (lz < 7u || (face_mask & 32u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 22u)), b, lz < 7u), lx, ly, select(0u, lz + 1u, lz < 7u));
        let fp = directed_face_flux(ci, pi.mu, pi.aux.x, core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, 2u, dt_eff);
        d_ch -= fp.d_ch; d_kin -= fp.d_kin; d_md -= fp.d_md;
    }
    if (lz > 0u || (face_mask & 16u) != 0u) {
        let nidx = core_idx(select(u32(read_nb(bmeta, 4u)), b, lz > 0u), lx, ly, select(7u, lz - 1u, lz > 0u));
        let fn_f = directed_face_flux(core_in[nidx], core_pot[nidx].mu, core_pot[nidx].aux.x, ci, pi.mu, pi.aux.x, 2u, dt_eff);
        d_ch += fn_f.d_ch; d_kin += fn_f.d_kin; d_md += fn_f.d_md;
    }

    var new_ch = ci.channels + d_ch;
    var new_en = ci.kinematics.x + d_kin.x;
    let new_q = ci.kinematics.y + d_kin.y;
    let new_mom = ci.momentum_density.xyz + d_md.xyz;

    let phi_in = params.scalars5.y;
    let diss = params.scalars5.z;
    let ch_snap = new_ch;
    let rho_snap = ch_snap.x + ch_snap.y + ch_snap.z + ch_snap.w;
    if (rho_snap > 1e-9) {
        let s_snap = ch_snap / rho_snap;
        let g_act_rxn = select(1.0, clamp((new_en - VAC_EN_NORM) / 0.25, 0.0, 1.0), phi_in > 0.0 || diss > 0.0);
        let g_strict = select(0.0, clamp((new_en - VAC_EN_NORM) / 0.25, 0.0, 1.0), new_en > VAC_EN_NORM);
        let q0 = eval_rxn_amount(params.rxn_meta_0, params.rxn_vals_0, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q1 = eval_rxn_amount(params.rxn_meta_1, params.rxn_vals_1, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q2 = eval_rxn_amount(params.rxn_meta_2, params.rxn_vals_2, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q3 = eval_rxn_amount(params.rxn_meta_3, params.rxn_vals_3, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q4 = eval_rxn_amount(params.rxn_meta_4, params.rxn_vals_4, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q5 = eval_rxn_amount(params.rxn_meta_5, params.rxn_vals_5, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q6 = eval_rxn_amount(params.rxn_meta_6, params.rxn_vals_6, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        let q7 = eval_rxn_amount(params.rxn_meta_7, params.rxn_vals_7, ch_snap, s_snap, dt_eff, g_act_rxn, g_strict);
        var sum_out = vec4<f32>(0.0);
        sum_out = add_lane(sum_out, params.rxn_meta_0.x, q0);
        sum_out = add_lane(sum_out, params.rxn_meta_1.x, q1);
        sum_out = add_lane(sum_out, params.rxn_meta_2.x, q2);
        sum_out = add_lane(sum_out, params.rxn_meta_3.x, q3);
        sum_out = add_lane(sum_out, params.rxn_meta_4.x, q4);
        sum_out = add_lane(sum_out, params.rxn_meta_5.x, q5);
        sum_out = add_lane(sum_out, params.rxn_meta_6.x, q6);
        sum_out = add_lane(sum_out, params.rxn_meta_7.x, q7);
        let cap = 0.5 * ch_snap;
        let scale_out = vec4<f32>(
            select(1.0, cap.x / max(sum_out.x, 1e-12), sum_out.x > cap.x),
            select(1.0, cap.y / max(sum_out.y, 1e-12), sum_out.y > cap.y),
            select(1.0, cap.z / max(sum_out.z, 1e-12), sum_out.z > cap.z),
            select(1.0, cap.w / max(sum_out.w, 1e-12), sum_out.w > cap.w),
        );
        new_ch = apply_rxn_transfer(new_ch, params.rxn_meta_0, q0, scale_out);
        new_ch = apply_rxn_transfer(new_ch, params.rxn_meta_1, q1, scale_out);
        new_ch = apply_rxn_transfer(new_ch, params.rxn_meta_2, q2, scale_out);
        new_ch = apply_rxn_transfer(new_ch, params.rxn_meta_3, q3, scale_out);
        new_ch = apply_rxn_transfer(new_ch, params.rxn_meta_4, q4, scale_out);
        new_ch = apply_rxn_transfer(new_ch, params.rxn_meta_5, q5, scale_out);
        new_ch = apply_rxn_transfer(new_ch, params.rxn_meta_6, q6, scale_out);
        new_ch = apply_rxn_transfer(new_ch, params.rxn_meta_7, q7, scale_out);
    }

    if (is_leaf_cell(b, lidx) && (phi_in > 0.0 || diss > 0.0)) {
        var net_e: f32 = 0.0;
        let d_in = max(dt_eff * phi_in, 0.0);
        if (d_in > 0.0) { new_en += d_in; net_e += d_in; }
        if (diss > 0.0 && new_en > VAC_EN_NORM) {
            let excess = new_en - VAC_EN_NORM;
            let d_diss = clamp(excess * clamp(dt_eff * diss, 0.0, 0.5), 0.0, excess);
            new_en -= d_diss; net_e -= d_diss;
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
        sin_sum += sin(diff); cos_sum += cos(diff);
    }
    let phase_pull = atan2(sin_sum, cos_sum + 6.0);
    let new_rho = new_ch.x + new_ch.y + new_ch.z + new_ch.w;
    let raw_phase = p_i + dt_eff * params.scalars1.z * (0.2 + abs(new_en) + new_rho) + 0.05 * phase_pull;
    var new_phase = raw_phase - TAU * floor(raw_phase / TAU);
    if (new_phase >= TAU || new_phase < 0.0) { new_phase = 0.0; }

    core_out[cidx] = GpuCell(new_ch, vec4<f32>(new_en, new_q, new_phase, ci.kinematics.w), vec4<f32>(new_mom, new_rho));
}
`;

const PACK_ATLAS_WGSL = /* wgsl */ `
struct GpuCell {
    channels: vec4<f32>,
    kinematics: vec4<f32>,
    momentum_density: vec4<f32>,
}

struct BrickVoxel {
    channels: vec4<f32>,
    aux: vec4<f32>,
}

@group(0) @binding(0) var<uniform> pack_info: vec4<u32>;
@group(0) @binding(1) var<storage, read> padded_pool: array<GpuCell>;
@group(0) @binding(2) var<storage, read_write> atlas_pool: array<BrickVoxel>;

@compute @workgroup_size(64, 1, 1)
fn pack_atlas_voxels(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = pack_info.x * 1728u;
    if (gid.x >= total) { return; }
    let c = padded_pool[gid.x];
    atlas_pool[pack_info.y * 1728u + gid.x] = BrickVoxel(c.channels, c.kinematics);
}
`;

const PYRAMID_RAYMARCH_WGSL = /* wgsl */ `
const PADDED_DIM: u32 = 12u;
const BRICK_STRIDE: u32 = 1728u;

struct BrickVoxel {
    channels: vec4<f32>,
    aux: vec4<f32>,
}

struct BrickSlotMeta {
    world_min_voxel: vec4<f32>,
    world_max_oct: vec4<f32>,
    pool_flags: vec4<u32>,
}

struct PyramidViewUniforms {
    cam_pos_fov: vec4<f32>,
    cam_right_aspect: vec4<f32>,
    cam_up_zoom: vec4<f32>,
    cam_fwd_radius: vec4<f32>,
    counts: vec4<u32>,
    render_params: vec4<f32>,
    oct_offsets: vec4<u32>,
}

struct SampledBrick {
    channels: vec4<f32>,
    rho: f32,
    energy: f32,
    phase: f32,
    sigma: f32,
    octave: f32,
    hit: f32,
}

struct SampledWithGrad {
    site: SampledBrick,
    grad_rho: vec3<f32>,
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0) var<uniform> view: PyramidViewUniforms;
@group(0) @binding(1) var<storage, read> bricks: array<BrickSlotMeta>;
@group(0) @binding(2) var<storage, read> pool: array<BrickVoxel>;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -3.0), vec2<f32>(3.0, 1.0), vec2<f32>(-1.0, 1.0));
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn bspline_weights(t: f32) -> vec4<f32> {
    let t2 = t * t; let t3 = t2 * t; let om = 1.0 - t;
    return vec4<f32>((om * om * om) / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0, (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0);
}

fn bspline_deriv_weights(t: f32) -> vec4<f32> {
    let t2 = t * t; let om = 1.0 - t;
    return vec4<f32>(-0.5 * om * om, 1.5 * t2 - 2.0 * t, -1.5 * t2 + t + 0.5, 0.5 * t2);
}

fn fetch_voxel(pool_idx: u32, px: u32, py: u32, pz: u32) -> BrickVoxel {
    return pool[pool_idx * BRICK_STRIDE + (pz * PADDED_DIM + py) * PADDED_DIM + px];
}

fn sample_brick_tricubic(slot: BrickSlotMeta, p_world: vec3<f32>) -> SampledBrick {
    let voxel_size = max(slot.world_min_voxel.w, 1e-4);
    let s = (p_world - slot.world_min_voxel.xyz) / voxel_size - vec3<f32>(0.5);
    let base = floor(s); let f = s - base;
    let wx = bspline_weights(f.x); let wy = bspline_weights(f.y); let wz = bspline_weights(f.z);
    let bx = u32(clamp(i32(base.x) + 1, 0, 8));
    let by = u32(clamp(i32(base.y) + 1, 0, 8));
    let bz = u32(clamp(i32(base.z) + 1, 0, 8));
    let pidx = slot.pool_flags.x;
    var ch = vec4<f32>(0.0); var energy: f32 = 0.0; var sigma: f32 = 0.0; var ps: f32 = 0.0; var pc: f32 = 0.0;
    for (var dz: u32 = 0u; dz < 4u; dz = dz + 1u) {
        let wz_v = wz[dz]; let pz = bz + dz;
        for (var dy: u32 = 0u; dy < 4u; dy = dy + 1u) {
            let wyz = wz_v * wy[dy]; let py = by + dy;
            for (var dx: u32 = 0u; dx < 4u; dx = dx + 1u) {
                let w = wyz * wx[dx];
                let v = fetch_voxel(pidx, bx + dx, py, pz);
                ch += v.channels * w; energy += v.aux.x * w;
                ps += sin(v.aux.z) * w; pc += cos(v.aux.z) * w; sigma += v.aux.w * w;
            }
        }
    }
    let rho = max(ch.x + ch.y + ch.z + ch.w, 0.0);
    return SampledBrick(ch, rho, energy, atan2(ps, pc), max(sigma, 0.0), slot.world_max_oct.w, 1.0);
}

fn sample_brick_with_grad(slot: BrickSlotMeta, p_world: vec3<f32>) -> SampledWithGrad {
    let voxel_size = max(slot.world_min_voxel.w, 1e-4);
    let s = (p_world - slot.world_min_voxel.xyz) / voxel_size - vec3<f32>(0.5);
    let base = floor(s); let f = s - base;
    let wx = bspline_weights(f.x); let wy = bspline_weights(f.y); let wz = bspline_weights(f.z);
    let dwx = bspline_deriv_weights(f.x); let dwy = bspline_deriv_weights(f.y); let dwz = bspline_deriv_weights(f.z);
    let bx = u32(clamp(i32(base.x) + 1, 0, 8));
    let by = u32(clamp(i32(base.y) + 1, 0, 8));
    let bz = u32(clamp(i32(base.z) + 1, 0, 8));
    let pidx = slot.pool_flags.x;
    var ch = vec4<f32>(0.0); var energy: f32 = 0.0; var sigma: f32 = 0.0; var ps: f32 = 0.0; var pc: f32 = 0.0;
    var grad = vec3<f32>(0.0);
    for (var dz: u32 = 0u; dz < 4u; dz = dz + 1u) {
        let wz_v = wz[dz]; let dwz_v = dwz[dz]; let pz = bz + dz;
        for (var dy: u32 = 0u; dy < 4u; dy = dy + 1u) {
            let wy_v = wy[dy]; let dwy_v = dwy[dy]; let wyz = wz_v * wy_v; let py = by + dy;
            for (var dx: u32 = 0u; dx < 4u; dx = dx + 1u) {
                let wx_v = wx[dx]; let w = wyz * wx_v;
                let v = fetch_voxel(pidx, bx + dx, py, pz);
                let rv = v.channels.x + v.channels.y + v.channels.z + v.channels.w;
                ch += v.channels * w; energy += v.aux.x * w;
                ps += sin(v.aux.z) * w; pc += cos(v.aux.z) * w; sigma += v.aux.w * w;
                grad.x += rv * dwx[dx] * wy_v * wz_v;
                grad.y += rv * wx_v * dwy_v * wz_v;
                grad.z += rv * wx_v * wy_v * dwz_v;
            }
        }
    }
    let rho = max(ch.x + ch.y + ch.z + ch.w, 0.0);
    return SampledWithGrad(SampledBrick(ch, rho, energy, atan2(ps, pc), max(sigma, 0.0), slot.world_max_oct.w, 1.0), grad / voxel_size);
}

fn point_in_brick(p: vec3<f32>, b: BrickSlotMeta) -> bool {
    return p.x >= b.world_min_voxel.x && p.x < b.world_max_oct.x
        && p.y >= b.world_min_voxel.y && p.y < b.world_max_oct.y
        && p.z >= b.world_min_voxel.z && p.z < b.world_max_oct.z;
}

fn oct_range(oct: u32) -> vec2<u32> {
    if (oct == 0u) { return vec2<u32>(0u, view.oct_offsets.x); }
    if (oct == 1u) { return vec2<u32>(view.oct_offsets.x, view.oct_offsets.y); }
    if (oct == 2u) { return vec2<u32>(view.oct_offsets.y, view.oct_offsets.z); }
    return vec2<u32>(view.oct_offsets.z, view.oct_offsets.w);
}

fn find_brick_in_oct(p_world: vec3<f32>, oct: u32, cached: i32) -> i32 {
    if (cached >= 0 && u32(cached) < view.counts.x) {
        let cb = bricks[u32(cached)];
        if (cb.pool_flags.y == oct && point_in_brick(p_world, cb)) { return cached; }
    }
    let rng = oct_range(oct);
    for (var i: u32 = rng.x; i < rng.y; i = i + 1u) {
        if (point_in_brick(p_world, bricks[i])) { return i32(i); }
    }
    return -1;
}

fn find_finest_brick(p_world: vec3<f32>, min_oct: u32, cached: i32) -> i32 {
    let max_o = min(view.counts.y, 3u);
    if (cached >= 0 && u32(cached) < view.counts.x) {
        let cb = bricks[u32(cached)];
        if (cb.pool_flags.y == min_oct && point_in_brick(p_world, cb)) { return cached; }
    }
    for (var o: u32 = min_oct; o <= max_o; o = o + 1u) {
        let idx = find_brick_in_oct(p_world, o, cached);
        if (idx >= 0) { return idx; }
    }
    return -1;
}

fn mix_sampled(a: SampledBrick, b: SampledBrick, t: f32) -> SampledBrick {
    let ch = mix(a.channels, b.channels, t);
    return SampledBrick(
        ch, max(ch.x + ch.y + ch.z + ch.w, 0.0), mix(a.energy, b.energy, t),
        atan2(mix(sin(a.phase), sin(b.phase), t), mix(cos(a.phase), cos(b.phase), t)),
        mix(a.sigma, b.sigma, t), mix(a.octave, b.octave, t), 1.0,
    );
}

fn sample_at_min_oct(p_world: vec3<f32>, min_oct: u32, cache: ptr<function, i32>) -> SampledBrick {
    let idx = find_finest_brick(p_world, min_oct, *cache);
    if (idx < 0) { return SampledBrick(vec4<f32>(0.025), 0.10, 0.12, 0.0, 0.0, f32(min_oct), 0.0); }
    *cache = idx;
    let b = bricks[u32(idx)];
    let s = sample_brick_tricubic(b, p_world);
    let oct = b.pool_flags.y;
    let cheb = max(abs(p_world.x), max(abs(p_world.y), abs(p_world.z)));
    if (oct == 0u) {
        let f_edge = smoothstep(12.8, 15.6, cheb);
        if (f_edge > 0.001) {
            let p_idx = find_finest_brick(p_world, 1u, -1);
            if (p_idx >= 0) { return mix_sampled(s, sample_brick_tricubic(bricks[u32(p_idx)], p_world), f_edge); }
        }
    } else if (oct == 1u) {
        let f_edge = smoothstep(25.5, 31.2, cheb);
        if (f_edge > 0.001) {
            let p_idx = find_finest_brick(p_world, 2u, -1);
            if (p_idx >= 0) { return mix_sampled(s, sample_brick_tricubic(bricks[u32(p_idx)], p_world), f_edge); }
        }
    }
    return s;
}

fn sample_with_grad_at_min_oct(p_world: vec3<f32>, min_oct: u32, cache: i32) -> SampledWithGrad {
    let idx = find_finest_brick(p_world, min_oct, cache);
    if (idx < 0) { return SampledWithGrad(SampledBrick(vec4<f32>(0.025), 0.10, 0.12, 0.0, 0.0, f32(min_oct), 0.0), vec3<f32>(0.0, -1.0, 0.0)); }
    let b = bricks[u32(idx)];
    let g = sample_brick_with_grad(b, p_world);
    let oct = b.pool_flags.y;
    let cheb = max(abs(p_world.x), max(abs(p_world.y), abs(p_world.z)));
    if (oct == 0u) {
        let f_edge = smoothstep(12.8, 15.6, cheb);
        if (f_edge > 0.001) {
            let p_idx = find_finest_brick(p_world, 1u, -1);
            if (p_idx >= 0) {
                let gp = sample_brick_with_grad(bricks[u32(p_idx)], p_world);
                return SampledWithGrad(mix_sampled(g.site, gp.site, f_edge), mix(g.grad_rho, gp.grad_rho, f_edge));
            }
        }
    } else if (oct == 1u) {
        let f_edge = smoothstep(25.5, 31.2, cheb);
        if (f_edge > 0.001) {
            let p_idx = find_finest_brick(p_world, 2u, -1);
            if (p_idx >= 0) {
                let gp = sample_brick_with_grad(bricks[u32(p_idx)], p_world);
                return SampledWithGrad(mix_sampled(g.site, gp.site, f_edge), mix(g.grad_rho, gp.grad_rho, f_edge));
            }
        }
    }
    return g;
}

fn smooth_env_outer() -> f32 {
    return mix(15.6, 58.0, smoothstep(0.0, 0.22, max(view.cam_up_zoom.w, 0.0)));
}

fn eval_spherical_env(p_world: vec3<f32>) -> vec2<f32> {
    let r = length(p_world);
    let r1 = smooth_env_outer();
    let r0 = r1 * 0.78;
    let u = clamp((r - r0) / max(r1 - r0, 1e-4), 0.0, 1.0);
    let env = 1.0 - (u * u * (3.0 - 2.0 * u));
    let du_dr = select(0.0, 1.0 / max(r1 - r0, 1e-4), r > r0 && r < r1);
    return vec2<f32>(env, -(6.0 * u * (1.0 - u)) * du_dr);
}

fn apply_env_sample(s: SampledBrick, env: f32) -> SampledBrick {
    return SampledBrick(mix(vec4<f32>(0.025), s.channels, env), mix(0.10, s.rho, env), mix(0.12, s.energy, env), s.phase, s.sigma * env, s.octave, s.hit);
}

fn sample_pyramid_cached(p_world: vec3<f32>, cache_lo: ptr<function, i32>, cache_hi: ptr<function, i32>) -> SampledBrick {
    let env_info = eval_spherical_env(p_world);
    if (env_info.x <= 1e-4) { return SampledBrick(vec4<f32>(0.025), 0.10, 0.12, 0.0, 0.0, max(view.cam_up_zoom.w, 0.0), 0.0); }
    let z = max(view.cam_up_zoom.w, 0.0);
    let oct_lo = u32(floor(z)); let oct_hi = u32(ceil(z)); let blend = smoothstep(0.0, 1.0, fract(z));
    let s_lo = sample_at_min_oct(p_world, oct_lo, cache_lo);
    if (s_lo.hit < 0.5) { return s_lo; }
    var out = s_lo;
    if (oct_lo != oct_hi && blend > 0.001 && s_lo.octave < f32(oct_hi)) {
        let s_hi = sample_at_min_oct(p_world, oct_hi, cache_hi);
        if (s_hi.hit >= 0.5) { out = mix_sampled(s_lo, s_hi, blend); }
    }
    return apply_env_sample(out, env_info.x);
}

fn sample_pyramid_with_grad(p_world: vec3<f32>, cache_lo: i32, cache_hi: i32) -> SampledWithGrad {
    let env_info = eval_spherical_env(p_world);
    if (env_info.x <= 1e-4) { return SampledWithGrad(SampledBrick(vec4<f32>(0.025), 0.10, 0.12, 0.0, 0.0, max(view.cam_up_zoom.w, 0.0), 0.0), vec3<f32>(0.0, -1.0, 0.0)); }
    let z = max(view.cam_up_zoom.w, 0.0);
    let oct_lo = u32(floor(z)); let oct_hi = u32(ceil(z)); let blend = smoothstep(0.0, 1.0, fract(z));
    let g_lo = sample_with_grad_at_min_oct(p_world, oct_lo, cache_lo);
    if (g_lo.site.hit < 0.5) { return g_lo; }
    var site = g_lo.site; var grad = g_lo.grad_rho;
    if (oct_lo != oct_hi && blend > 0.001 && g_lo.site.octave < f32(oct_hi)) {
        let g_hi = sample_with_grad_at_min_oct(p_world, oct_hi, cache_hi);
        if (g_hi.site.hit >= 0.5) { site = mix_sampled(g_lo.site, g_hi.site, blend); grad = mix(g_lo.grad_rho, g_hi.grad_rho, blend); }
    }
    let r = max(length(p_world), 1e-4);
    let grad_env = grad * env_info.x + (site.rho - 0.10) * env_info.y * (p_world / r);
    return SampledWithGrad(apply_env_sample(site, env_info.x), grad_env);
}

fn channel_palette(s: SampledBrick) -> vec3<f32> {
    let c0 = vec3<f32>(0.02, 0.72, 1.00);
    let c1 = vec3<f32>(1.00, 0.36, 0.02);
    let c2 = vec3<f32>(0.96, 0.06, 0.42);
    let c3 = vec3<f32>(0.03, 0.84, 0.38);
    let shares = clamp(s.channels / max(s.rho, 1e-4), vec4<f32>(0.0), vec4<f32>(1.0));
    let excess = max(shares - vec4<f32>(0.19), vec4<f32>(0.0));
    let pw = pow(excess, vec4<f32>(2.4)) + vec4<f32>(1e-5);
    let w = pw / (pw.x + pw.y + pw.z + pw.w);
    let raw = w.x * c0 + w.y * c1 + w.z * c2 + w.w * c3;
    let max_s = max(max(shares.x, shares.y), max(shares.z, shares.w));
    let pol = smoothstep(0.28, 0.45, max_s);
    let tie = mix(c0, c3, smoothstep(-0.4, 0.4, sin(s.phase)));
    let chroma = mix(tie, raw, pol);
    let w1 = clamp(s.octave, 0.0, 1.0) * (1.0 - clamp(s.octave - 1.0, 0.0, 1.0));
    let w2 = clamp(s.octave - 1.0, 0.0, 1.0);
    let oct1_target = mix(vec3<f32>(0.04, 0.90, 0.44), vec3<f32>(0.88, 0.74, 0.06), shares.y + shares.z);
    let oct2_target = mix(vec3<f32>(1.00, 0.44, 0.02), vec3<f32>(1.00, 0.18, 0.04), clamp(shares.z * 2.2, 0.0, 1.0));
    let oct_col = mix(mix(chroma, oct1_target, 0.62 * w1), oct2_target, 0.92 * w2);
    return oct_col * (0.82 + 0.18 * cos(s.phase * 2.0));
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let t0 = (bmin - ro) * inv; let t1 = (bmax - ro) * inv;
    let tmin = min(t0, t1); let tmax = max(t0, t1);
    return vec2<f32>(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

fn intersect_sphere(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
    let b = dot(ro, rd); let c = dot(ro, ro) - radius * radius;
    let h = b * b - c;
    if (h <= 0.0) { return vec2<f32>(1.0, -1.0); }
    let s = sqrt(h);
    return vec2<f32>(-b - s, -b + s);
}

fn brick_wireframe_glow(ro: vec3<f32>, rd: vec3<f32>, t_limit: f32) -> vec4<f32> {
    if (view.counts.w == 0u) { return vec4<f32>(0.0); }
    let count = view.counts.x;
    var best_col = vec3<f32>(0.0); var best_a: f32 = 0.0;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let b = bricks[i];
        let hit = intersect_aabb(ro, rd, b.world_min_voxel.xyz, b.world_max_oct.xyz);
        if (hit.y <= max(hit.x, 0.0) || hit.x > t_limit) { continue; }
        let t = max(hit.x, 0.0);
        let p = ro + rd * t;
        let u = (p - b.world_min_voxel.xyz) / max(b.world_max_oct.xyz - b.world_min_voxel.xyz, vec3<f32>(1e-3));
        let d = min(u, vec3<f32>(1.0) - u);
        let line = 1.0 - smoothstep(0.002, 0.007, max(min(d.x, d.y), min(max(d.x, d.y), d.z)));
        if (line > 0.01) {
            let oct = b.pool_flags.y;
            var col = vec3<f32>(0.10, 0.78, 0.98);
            if (oct == 1u) { col = vec3<f32>(0.14, 0.90, 0.48); } else if (oct >= 2u) { col = vec3<f32>(1.00, 0.48, 0.10); }
            let a = line * smoothstep(8.0, 20.0, t) * select(0.18, 0.30, oct > 0u);
            if (a > best_a) { best_a = a; best_col = col; }
        }
    }
    return vec4<f32>(best_col, best_a);
}

fn draw_minimal_scale_bar(uv: vec2<f32>, bg: vec3<f32>) -> vec3<f32> {
    var col = bg;
    let bar_min = vec2<f32>(0.032, 0.958); let bar_max = vec2<f32>(0.185, 0.963);
    let max_oct = max(f32(view.counts.y), 1.0);
    let z_norm = clamp(view.cam_up_zoom.w / max_oct, 0.0, 1.0);
    if (uv.x >= bar_min.x && uv.x <= bar_max.x && uv.y >= bar_min.y && uv.y <= bar_max.y) {
        let t = (uv.x - bar_min.x) / (bar_max.x - bar_min.x);
        col = select(vec3<f32>(0.07, 0.10, 0.16), mix(vec3<f32>(0.04, 0.78, 1.00), vec3<f32>(1.00, 0.42, 0.04), t), t <= z_norm);
        if (abs(fract(t * max_oct + 0.5) - 0.5) < 0.010 && t > 0.02 && t < 0.98) { col = mix(col, vec3<f32>(0.88, 0.94, 1.0), 0.75); }
    }
    if (uv.y >= 0.943 && uv.y <= 0.950) {
        let palette = array<vec3<f32>, 4>(vec3<f32>(0.04, 0.78, 1.00), vec3<f32>(1.00, 0.42, 0.04), vec3<f32>(0.96, 0.08, 0.46), vec3<f32>(0.05, 0.88, 0.44));
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            let x0 = 0.032 + f32(c) * 0.011;
            if (uv.x >= x0 && uv.x <= x0 + 0.007) { col = palette[c]; }
        }
    }
    return col;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_pyramid(in: VsOut) -> @location(0) vec4<f32> {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let ro = view.cam_pos_fov.xyz;
    let rd = normalize(view.cam_fwd_radius.xyz + view.cam_right_aspect.xyz * (ndc.x * view.cam_right_aspect.w * view.cam_pos_fov.w) + view.cam_up_zoom.xyz * (ndc.y * view.cam_pos_fov.w));
    let bg = mix(vec3<f32>(0.007, 0.010, 0.020), vec3<f32>(0.0015, 0.0025, 0.006), clamp(length(ndc * vec2<f32>(view.cam_right_aspect.w * 0.58, 0.62)) * 1.15, 0.0, 1.0));

    let half_ext = vec3<f32>(view.render_params.z, view.render_params.w, view.render_params.z);
    let hit_box = intersect_aabb(ro, rd, -half_ext, half_ext);
    let hit_sph = intersect_sphere(ro, rd, smooth_env_outer() + 1.5);
    let hit = vec2<f32>(max(hit_box.x, hit_sph.x), min(hit_box.y, hit_sph.y));
    if (hit.y <= max(hit.x, 0.0)) {
        var out_bg = draw_minimal_scale_bar(in.uv, aces_tonemap(bg));
        if (view.counts.z > 0u) { out_bg = pow(out_bg, vec3<f32>(1.0 / 2.2)); }
        return vec4<f32>(out_bg, 1.0);
    }

    let t_start = max(hit.x, 0.0); let t_end = hit.y;
    let dt_fine = 0.28 * exp2(view.cam_up_zoom.w * 0.65);
    let dt_coarse = max(0.76, dt_fine * 2.4);
    let vol_ref = max(4.4 * exp2(view.cam_up_zoom.w * 0.65), 4.4);
    let probe_h = max(0.65 * exp2(view.cam_up_zoom.w * 0.85), 0.65);
    let iso_threshold = view.render_params.x; let density_gain = view.render_params.y;
    let key_dir = normalize(vec3<f32>(0.55, 0.80, 0.42));
    let rim_dir = normalize(vec3<f32>(-0.70, 0.35, -0.62));
    let fill_dir = normalize(vec3<f32>(-0.45, -0.55, 0.70));

    var accum = vec3<f32>(0.0); var trans: f32 = 1.0;
    var prev_rho: f32 = 0.10; var prev_hit: f32 = 0.0; var prev_t: f32 = t_start;
    var t: f32 = t_start + 0.5 * dt_fine;
    var iso_hits: u32 = 0u; var first_hit_t: f32 = t_end;
    var cache_lo: i32 = -1; var cache_hi: i32 = -1;

    for (var s: u32 = 0u; s < 360u; s = s + 1u) {
        if (trans < 0.02 || t >= t_end) { break; }
        let p = ro + rd * t;
        let samp = sample_pyramid_cached(p, &cache_lo, &cache_hi);
        let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
        let dt_step = select(dt_coarse, dt_fine, samp.hit > 0.5 && (cheb < 20.0 || samp.rho >= iso_threshold - 0.24 || samp.sigma >= 0.015));

        if (samp.hit < 0.5) { prev_rho = 0.10; prev_hit = 0.0; prev_t = t; t += dt_coarse; continue; }

        let base_col = channel_palette(samp);
        let corona = smoothstep(iso_threshold - 0.07, iso_threshold, samp.rho) * max(samp.energy - 0.34, 0.0);
        let sig_glow = samp.sigma * 1.15 * smoothstep(0.16, 0.46, samp.rho);
        let vol_step = (corona * 0.28 + sig_glow * 0.22) * density_gain * (max(t - prev_t, dt_fine) / vol_ref);
        if (vol_step > 1e-4) {
            let sig_tint = mix(vec3<f32>(0.10, 0.72, 1.00), vec3<f32>(1.00, 0.48, 0.08), clamp(samp.octave * 0.5, 0.0, 1.0));
            accum += trans * (base_col * (corona * 1.45) + sig_tint * (sig_glow * 1.25)) * vol_step;
            trans *= exp(-vol_step * 0.75);
        }

        if (s > 0u && prev_hit > 0.5 && prev_rho < iso_threshold && samp.rho >= iso_threshold && iso_hits < 2u) {
            var ta = prev_t; var tb = t;
            for (var bi: u32 = 0u; bi < 5u; bi = bi + 1u) {
                let tm = 0.5 * (ta + tb);
                if (sample_pyramid_cached(ro + rd * tm, &cache_lo, &cache_hi).rho >= iso_threshold) { tb = tm; } else { ta = tm; }
            }
            let t_iso = 0.5 * (ta + tb);
            first_hit_t = min(first_hit_t, t_iso);
            let p_iso = ro + rd * t_iso;
            let iso_g = sample_pyramid_with_grad(p_iso, cache_lo, cache_hi);
            let iso_s = iso_g.site;
            let glen = length(iso_g.grad_rho);
            let n = select(vec3<f32>(0.0, 1.0, 0.0), -iso_g.grad_rho / glen, glen > 1e-5);

            let ao_d = array<f32, 4>(0.6, 1.4, 3.0, 5.5);
            let ao_w = array<f32, 4>(0.36, 0.28, 0.22, 0.14);
            var occ: f32 = 0.0;
            for (var ai: u32 = 0u; ai < 4u; ai = ai + 1u) {
                occ += ao_w[ai] * smoothstep(iso_threshold * 0.52, iso_threshold * 1.32, sample_pyramid_cached(p_iso + n * (ao_d[ai] * probe_h), &cache_lo, &cache_hi).rho);
            }
            let ao = clamp(1.0 - 0.90 * occ, 0.10, 1.0);

            let sh_d = array<f32, 3>(1.5, 3.5, 6.5);
            var sh_occ: f32 = 0.0;
            for (var si: u32 = 0u; si < 3u; si = si + 1u) {
                sh_occ = max(sh_occ, smoothstep(iso_threshold * 0.76, iso_threshold * 1.32, sample_pyramid_cached(p_iso + key_dir * (sh_d[si] * probe_h), &cache_lo, &cache_hi).rho));
            }
            let shadow = 1.0 - 0.82 * sh_occ;
            let back_r = sample_pyramid_cached(p_iso + rd * (2.4 * probe_h), &cache_lo, &cache_hi).rho;
            let sss = (1.0 - smoothstep(iso_threshold * 0.75, iso_threshold * 1.55, back_r)) * pow(clamp(dot(-rd, key_dir) * 0.5 + 0.5, 0.0, 1.0), 2.4) * 0.26;

            let diff_key = max(dot(n, key_dir), 0.0) * shadow;
            let diff_rim = max(dot(n, rim_dir), 0.0) * 0.26;
            let diff_fill = max(dot(n, fill_dir), 0.0) * 0.12;
            let spec_k = pow(max(dot(n, normalize(key_dir - rd)), 0.0), 42.0) * shadow;
            let spec_r = pow(max(dot(n, normalize(rim_dir - rd)), 0.0), 24.0) * 0.22;
            let fresnel = pow(1.0 - abs(dot(n, -rd)), 3.4);

            let iso_col = channel_palette(iso_s);
            let vein_act = clamp((iso_s.energy - 0.36) * 1.6, 0.0, 1.0);
            let surf = iso_col * (0.065 * ao)
                + iso_col * (0.92 * diff_key + diff_rim + diff_fill) * (0.25 + 0.75 * ao)
                + iso_col * (sss * (0.45 + 0.55 * vein_act))
                + vec3<f32>(0.90, 0.95, 1.00) * (spec_k * 0.42 + spec_r * 0.16)
                + mix(iso_col, vec3<f32>(0.40, 0.84, 1.00), 0.35) * (fresnel * (0.30 * ao + 0.12))
                + iso_col * (vein_act * (0.50 + 0.50 * cos(iso_s.phase * 2.0)) * 0.26)
                + vec3<f32>(1.00, 0.56, 0.10) * (iso_s.sigma * 0.95 * fresnel);

            accum += trans * surf * 0.96;
            trans *= 0.04;
            iso_hits += 1u;
        }
        prev_rho = samp.rho; prev_hit = 1.0; prev_t = t; t += dt_step;
    }

    var lit = accum + trans * bg;
    let wire = brick_wireframe_glow(ro, rd, first_hit_t + 2.0);
    lit = mix(lit, wire.rgb, wire.a);
    var mapped = draw_minimal_scale_bar(in.uv, aces_tonemap(lit));
    if (view.counts.z > 0u) { mapped = pow(mapped, vec3<f32>(1.0 / 2.2)); }
    return vec4<f32>(mapped, 1.0);
}
`;

function makeRng(seed) {
  let s = BigInt(seed) & 0xffffffffffffffffn;
  return () => {
    s = (s + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
    let z = s;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
    z = z ^ (z >> 31n);
    return Number(z >> 11n) / 9007199254740992;
  };
}

function brickCoordKey(bx, by, bz) {
  return `${bx},${by},${bz}`;
}

function buildOctaveTopology() {
  const keys = [];
  const indexMap = new Map();
  for (let bz = -2; bz <= 1; bz++) {
    for (let by = -2; by <= 1; by++) {
      for (let bx = -2; bx <= 1; bx++) {
        indexMap.set(brickCoordKey(bx, by, bz), keys.length);
        keys.push([bx, by, bz]);
      }
    }
  }
  const metaBuf = new ArrayBuffer(keys.length * BRICK_META_BYTES);
  const i32 = new Int32Array(metaBuf);
  const u32 = new Uint32Array(metaBuf);
  for (let i = 0; i < keys.length; i++) {
    const [bx, by, bz] = keys[i];
    const base = i * 32;
    let faceMask = 0;
    for (let dbz = -1; dbz <= 1; dbz++) {
      for (let dby = -1; dby <= 1; dby++) {
        for (let dbx = -1; dbx <= 1; dbx++) {
          const slot = (dbz + 1) * 9 + (dby + 1) * 3 + (dbx + 1);
          const nb = indexMap.get(brickCoordKey(bx + dbx, by + dby, bz + dbz));
          i32[base + slot] = nb !== undefined ? nb : -1;
        }
      }
    }
    i32[base + 27] = 0;
    if (i32[base + 12] >= 0) faceMask |= 1;
    if (i32[base + 14] >= 0) faceMask |= 2;
    if (i32[base + 10] >= 0) faceMask |= 4;
    if (i32[base + 16] >= 0) faceMask |= 8;
    if (i32[base + 4] >= 0) faceMask |= 16;
    if (i32[base + 22] >= 0) faceMask |= 32;
    u32[base + 28] = faceMask;
    u32[base + 29] = 0;
    u32[base + 30] = 0;
    u32[base + 31] = 0;
  }
  return { keys, metaBytes: new Uint8Array(metaBuf) };
}

function buildLeafBits(keys, layer) {
  const words = new Uint32Array(keys.length * 16);
  for (let b = 0; b < keys.length; b++) {
    const [bx, by, bz] = keys[b];
    for (let lz = 0; lz < 8; lz++) {
      for (let ly = 0; ly < 8; ly++) {
        for (let lx = 0; lx < 8; lx++) {
          const cx = bx * 8 + lx;
          const cy = by * 8 + ly;
          const cz = bz * 8 + lz;
          const refined = layer > 0 && cx >= -8 && cx < 8 && cy >= -8 && cy < 8 && cz >= -8 && cz < 8;
          if (!refined) {
            const lidx = (lz * 8 + ly) * 8 + lx;
            words[b * 16 + (lidx >>> 5)] |= 1 << (lidx & 31);
          }
        }
      }
    }
  }
  return words;
}

function seedOctaveCore(presetName, keys, layer, seed) {
  const rng = makeRng(seed + layer * 997);
  const f32 = new Float32Array(keys.length * BRICK_CELLS * 12);
  const vs = 1 << layer;
  const maxR = 14.2 * vs;

  for (let b = 0; b < keys.length; b++) {
    const [bx, by, bz] = keys[b];
    for (let lz = 0; lz < 8; lz++) {
      for (let ly = 0; ly < 8; ly++) {
        for (let lx = 0; lx < 8; lx++) {
          const wx = (bx * 8 + lx + 0.5) * vs;
          const wy = (by * 8 + ly + 0.5) * vs;
          const wz = (bz * 8 + lz + 0.5) * vs;
          const r = Math.hypot(wx, wy, wz);
          const env = Math.max(0, 1.0 - Math.max(0, (r - maxR * 0.72) / (maxR * 0.28)));
          const noise = (rng() - 0.5) * 0.08;

          let ch = [0.025, 0.025, 0.025, 0.025];
          let en = VAC_EN;
          let q = 0.0;
          let mom = [0, 0, 0];
          let ph = ((0.18 * wx + 0.22 * wy + 0.14 * wz) % TAU + TAU) % TAU;
          let sig = layer > 0 ? 0.06 * env : 0.0;

          const sx = wx / vs; const sy = wy / vs; const sz = wz / vs;
          if (presetName === 'activator_inhibitor') {
            const k = 0.42;
            const g = Math.sin(sx * k) * Math.cos(sy * k) + Math.sin(sy * k) * Math.cos(sz * k) + Math.sin(sz * k) * Math.cos(sx * k);
            const wall = g > 0.12 && r < maxR ? env : 0.0;
            const rho = 0.10 + wall * (0.76 + noise);
            const pol = Math.sin(sx * 0.35 + sy * 0.25);
            ch = [
              rho * (0.34 + 0.20 * pol),
              rho * (0.28 - 0.16 * pol),
              rho * 0.20,
              Math.max(0.01, rho * 0.18),
            ];
            en = VAC_EN + 0.44 * wall;
            q = 0.18 * pol * wall;
          } else if (presetName === 'anisotropic_viscoplastic') {
            const arch = Math.abs(sy - 3.0 * Math.cos(sx * 0.22)) < 3.4 && Math.abs(sz) < 7.5 && Math.abs(sx) < 11.5 ? env : 0.0;
            const core = Math.hypot(sy + 1.5, sz) < 3.2 && Math.abs(sx) < 10.5 ? env : 0.0;
            const m = Math.max(arch, core);
            const rho = 0.10 + m * (0.80 + noise);
            if (sx < -1.0) ch = [rho * 0.62, rho * 0.10, rho * 0.12, rho * 0.16];
            else if (sx > 1.0) ch = [rho * 0.10, rho * 0.62, rho * 0.14, rho * 0.14];
            else ch = [rho * 0.18, rho * 0.18, rho * 0.14, rho * 0.50];
            en = VAC_EN + 0.42 * m;
            mom = [0.08 * core, 0.0, 0.0];
          } else if (presetName === 'excitable_wave') {
            const cut = sx > 1.0 && sy > 1.0 && sz > 1.0;
            const rad = Math.hypot(sx, sy, sz);
            const ang = Math.atan2(sy, sx);
            const wave = Math.sin(rad * 0.95 - ang * 2.0 + sz * 0.35);
            const m = !cut && rad < 13.5 && wave > -0.15 ? env : 0.0;
            const rho = 0.10 + m * (0.74 + noise);
            const w0 = 0.5 + 0.5 * wave;
            ch = [rho * (0.48 * w0 + 0.10), rho * 0.12, rho * (0.28 * (1 - w0) + 0.08), rho * (0.40 * (1 - w0 * 0.5))];
            en = VAC_EN + 0.52 * m;
            ph = ((rad * 0.7 - ang) % TAU + TAU) % TAU;
          } else {
            const centers = [
              [-5.5, 2.0, 1.5, 1], [5.0, -2.5, -1.5, -1], [0.5, 5.5, -3.5, 1],
              [-1.5, -5.0, 3.5, -1], [2.5, 1.0, 5.2, 1], [-4.2, -1.5, -4.8, -1],
            ];
            let best = 0.0; let dir = 1;
            for (const [cx, cy, cz, d] of centers) {
              const dist = Math.hypot(sx - cx, sy - cy, sz - cz);
              if (dist < 4.2) {
                const w = (1.0 - dist / 4.2) * env;
                if (w > best) { best = w; dir = d; }
              }
            }
            const rho = 0.10 + best * (0.86 + noise);
            const front = Math.sin(sx * 0.6 * dir + sy * 0.4) > 0;
            ch = front
              ? [rho * 0.58, rho * 0.14, rho * 0.16, rho * 0.12]
              : [rho * 0.14, rho * 0.18, rho * 0.54, rho * 0.14];
            en = VAC_EN + 0.55 * best;
            mom = [0.09 * dir * best, 0.04 * best, -0.05 * dir * best];
          }

          const rhoTot = ch[0] + ch[1] + ch[2] + ch[3];
          const lidx = (lz * 8 + ly) * 8 + lx;
          const off = (b * BRICK_CELLS + lidx) * 12;
          f32[off + 0] = ch[0]; f32[off + 1] = ch[1]; f32[off + 2] = ch[2]; f32[off + 3] = ch[3];
          f32[off + 4] = en; f32[off + 5] = q; f32[off + 6] = ph; f32[off + 7] = sig;
          f32[off + 8] = mom[0]; f32[off + 9] = mom[1]; f32[off + 10] = mom[2]; f32[off + 11] = rhoTot;
        }
      }
    }
  }
  return f32;
}

function inactiveReaction() {
  return { src_ch: 0, dst_ch: 0, catalyst_ch: NO_CHANNEL, inhibitor_ch: NO_CHANNEL, gate_mode: 0, rate: 0.0, cat_threshold: 0.0, inh_threshold: 1.0 };
}

function kernelToProgram(k) {
  const reactions = Array.from({ length: MAX_REACTIONS }, inactiveReaction);
  if (k.stoichiometry_rate > 0.0) {
    for (let c = 0; c < 4; c++) {
      reactions[c] = { src_ch: c, dst_ch: (c + 1) & 3, catalyst_ch: NO_CHANNEL, inhibitor_ch: NO_CHANNEL, gate_mode: 2, rate: k.stoichiometry_rate, cat_threshold: 0.0, inh_threshold: 1.0 };
    }
  }
  if (k.refractory_rate > 0.0) {
    const r = Math.min(Math.max(k.refractory_rate, 0.0), 2.0);
    reactions[4] = { src_ch: 2, dst_ch: 0, catalyst_ch: 0, inhibitor_ch: 3, gate_mode: 1, rate: 0.40 * r, cat_threshold: 0.26, inh_threshold: 0.24 };
    reactions[5] = { src_ch: 0, dst_ch: 3, catalyst_ch: NO_CHANNEL, inhibitor_ch: NO_CHANNEL, gate_mode: 0, rate: 0.22 * r, cat_threshold: 0.0, inh_threshold: 1.0 };
    reactions[6] = { src_ch: 3, dst_ch: 2, catalyst_ch: NO_CHANNEL, inhibitor_ch: NO_CHANNEL, gate_mode: 0, rate: 0.12 * r, cat_threshold: 0.0, inh_threshold: 1.0 };
  }
  return {
    poly_tot: k.cohesion > 0.0 ? [0.0, 0.0, 0.0, k.cohesion] : [1.0, 0.0, 0.0, 0.0],
    poly_dev_lin: k.ch_cohesion.map((sc) => (sc > 0.0 ? 0.0 : 0.25)),
    poly_dev_cub: k.ch_cohesion.map((sc) => Math.max(sc, 0.0)),
    stiff_tot: Math.min(Math.max(k.interface_stiffness, 0.0), 0.06),
    channel_stiffness_scale: [...k.ch_stiff_scale],
    shell_core_repulsion: k.shell_core_repulsion,
    cross_potential: k.cross_pot.map((r) => [...r]),
    shell_mid_matrix: k.shell_mid.map((r) => [...r]),
    shell_outer_ring: k.shell_outer_ring,
    shell_outer_diag: [0.0, 0.0, 0.0, 0.0],
    propagation_speed: k.propagation_speed,
    mobility: k.mobility,
    channel_mobility_scale: [...k.ch_mob_scale],
    advection_coupling: k.advection_coupling,
    cross_advection: k.cross_adv.map((r) => [...r]),
    active_stress: k.active_stress,
    osmotic_threshold: 0.045,
    yield_stress_coeff: k.yield_stress_coeff,
    viscosity_coeff: k.viscosity_coeff,
    anisotropy_coeff: k.anisotropy_coeff,
    admittance_coupling: k.admittance_coupling,
    transport_rate: k.transport_rate,
    phase_coupling: k.phase_coupling,
    variance_dissipation: k.variance_dissipation,
    phi_in_rate: k.phi_in_rate,
    dissipation_rate: k.dissipation_rate,
    reactions,
  };
}

function serializeProgramV3(title, p) {
  const v4 = (name, a) => `${name} = ${a.join(', ')}`;
  const lines = [
    `[${title}]`,
    v4('poly_tot', p.poly_tot),
    v4('poly_dev_lin', p.poly_dev_lin),
    v4('poly_dev_cub', p.poly_dev_cub),
    `stiff_tot = ${p.stiff_tot}`,
    v4('channel_stiffness_scale', p.channel_stiffness_scale),
    `shell_core_repulsion = ${p.shell_core_repulsion}`,
    ...p.cross_potential.map((r, i) => v4(`cross_potential_row${i}`, r)),
    ...p.shell_mid_matrix.map((r, i) => v4(`shell_mid_matrix_row${i}`, r)),
    `shell_outer_ring = ${p.shell_outer_ring}`,
    v4('shell_outer_diag', p.shell_outer_diag),
    `propagation_speed = ${p.propagation_speed}`,
    `mobility = ${p.mobility}`,
    v4('channel_mobility_scale', p.channel_mobility_scale),
    `advection_coupling = ${p.advection_coupling}`,
    ...p.cross_advection.map((r, i) => v4(`cross_advection_row${i}`, r)),
    `active_stress = ${p.active_stress}`,
    `osmotic_threshold = ${p.osmotic_threshold}`,
    `yield_stress_coeff = ${p.yield_stress_coeff}`,
    `viscosity_coeff = ${p.viscosity_coeff}`,
    `anisotropy_coeff = ${p.anisotropy_coeff}`,
    `admittance_coupling = ${p.admittance_coupling}`,
    `transport_rate = ${p.transport_rate}`,
    `phase_coupling = ${p.phase_coupling}`,
    `variance_dissipation = ${p.variance_dissipation}`,
    `phi_in_rate = ${p.phi_in_rate}`,
    `dissipation_rate = ${p.dissipation_rate}`,
    ...p.reactions.map((rxn, i) =>
      `reaction_${i} = ${rxn.src_ch}, ${rxn.dst_ch}, ${rxn.catalyst_ch}, ${rxn.inhibitor_ch}, ${rxn.gate_mode}, ${rxn.rate}, ${rxn.cat_threshold}, ${rxn.inh_threshold}`
    ),
  ];
  return lines.join('\n');
}

function serializeBaseKernelSection(p) {
  const v4 = (name, a) => `${name} = ${a.join(', ')}`;
  let stoichSum = 0.0; let stoichCnt = 0; let refractEst = 0.0;
  for (const rxn of p.reactions) {
    if (rxn.src_ch >= 4 || rxn.dst_ch >= 4 || rxn.src_ch === rxn.dst_ch || rxn.rate <= 0) continue;
    if (rxn.gate_mode === 2 && rxn.catalyst_ch === NO_CHANNEL && rxn.inhibitor_ch === NO_CHANNEL && ((rxn.src_ch + 1) & 3) === rxn.dst_ch) {
      stoichSum += rxn.rate; stoichCnt += 1;
    } else if (rxn.catalyst_ch < 4) {
      refractEst = Math.max(refractEst, Math.min(Math.max(rxn.rate / 0.40, 0.0), 2.0));
    }
  }
  const stoichRate = stoichCnt > 0 ? stoichSum / stoichCnt : 0.0;
  return [
    '[base_kernel]',
    `propagation_speed = ${p.propagation_speed}`,
    `mobility = ${p.mobility}`,
    `cohesion = ${Math.max(p.poly_tot[3], 0.0)}`,
    `interface_stiffness = ${p.stiff_tot}`,
    `transport_rate = ${p.transport_rate}`,
    `phase_coupling = ${p.phase_coupling}`,
    `variance_dissipation = ${p.variance_dissipation}`,
    `advection_coupling = ${p.advection_coupling}`,
    `active_stress = ${p.active_stress}`,
    v4('channel_mobility_scale', p.channel_mobility_scale),
    v4('channel_cohesion', p.poly_dev_cub),
    v4('channel_stiffness_scale', p.channel_stiffness_scale),
    ...p.cross_potential.map((r, i) => v4(`cross_potential_row${i}`, r)),
    ...p.cross_advection.map((r, i) => v4(`cross_advection_row${i}`, r)),
    `yield_stress_coeff = ${p.yield_stress_coeff}`,
    `viscosity_coeff = ${p.viscosity_coeff}`,
    `admittance_coupling = ${p.admittance_coupling}`,
    `shell_core_repulsion = ${p.shell_core_repulsion}`,
    ...p.shell_mid_matrix.map((r, i) => v4(`shell_mid_matrix_row${i}`, r)),
    `shell_outer_ring = ${p.shell_outer_ring}`,
    `stoichiometry_rate = ${stoichRate}`,
    `phi_in_rate = ${p.phi_in_rate}`,
    `dissipation_rate = ${p.dissipation_rate}`,
    `refractory_rate = ${refractEst}`,
    `anisotropy_coeff = ${p.anisotropy_coeff}`,
  ].join('\n');
}

function serializeCartridgeV3(programs, seed) {
  const head = [
    'PHASIS_CARTRIDGE_V3',
    `seed = ${seed}`,
    'coarse_factor = 2',
    'verified_persistence_ratio = 10.0',
    'verified_coarse_error = 0.05',
    'operator_divergence = 0.0',
    'active_term_count = 6',
    'layer_count = 0',
    `program_count = ${programs.length}`,
  ].join('\n');
  const baseKernel = serializeBaseKernelSection(programs[0]);
  return [head, baseKernel, ...programs.map((p, i) => serializeProgramV3(`program.${i}`, p))].join('\n\n');
}

function parseCartridgeV3(text) {
  const lines = text.split(/\r?\n/);
  let header = '';
  let seed = 42;
  let section = null;
  const programs = [];
  const defaultProg = () => kernelToProgram(PRESETS.activator_inhibitor);
  const parseV4 = (s) => {
    const parts = s.split(',').map((t) => parseFloat(t.trim()));
    if (parts.length !== 4 || parts.some((v) => !Number.isFinite(v))) throw new Error(`invalid vec4: ${s}`);
    return parts;
  };
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    if (!header) {
      if (line !== 'PHASIS_CARTRIDGE_V3' && line !== 'PHASIS_CARTRIDGE_V2' && line !== 'PHASIS_CARTRIDGE_V1') {
        throw new Error('expected PHASIS_CARTRIDGE_V3 header');
      }
      header = line;
      continue;
    }
    if (line.startsWith('[') && line.endsWith(']')) {
      const name = line.slice(1, -1);
      if (name.startsWith('program.')) {
        const idx = parseInt(name.slice(8), 10);
        if (!Number.isInteger(idx) || idx < 0) throw new Error(`bad section ${name}`);
        while (programs.length <= idx) programs.push(defaultProg());
        section = { kind: 'program', idx };
      } else {
        section = { kind: 'other', name };
      }
      continue;
    }
    const eq = line.indexOf('=');
    if (eq < 0) continue;
    const key = line.slice(0, eq).trim();
    const val = line.slice(eq + 1).trim();
    if (!section) {
      if (key === 'seed') {
        const n = parseInt(val, 10);
        if (Number.isFinite(n)) seed = n;
      }
      continue;
    }
    if (section.kind !== 'program') continue;
    const p = programs[section.idx];
    if (key === 'poly_tot') p.poly_tot = parseV4(val);
    else if (key === 'poly_dev_lin') p.poly_dev_lin = parseV4(val);
    else if (key === 'poly_dev_cub') p.poly_dev_cub = parseV4(val);
    else if (key === 'channel_stiffness_scale') p.channel_stiffness_scale = parseV4(val);
    else if (key === 'shell_outer_diag') p.shell_outer_diag = parseV4(val);
    else if (key === 'channel_mobility_scale') p.channel_mobility_scale = parseV4(val);
    else if (key.startsWith('cross_potential_row')) p.cross_potential[parseInt(key.slice(19), 10)] = parseV4(val);
    else if (key.startsWith('shell_mid_matrix_row')) p.shell_mid_matrix[parseInt(key.slice(20), 10)] = parseV4(val);
    else if (key.startsWith('cross_advection_row')) p.cross_advection[parseInt(key.slice(19), 10)] = parseV4(val);
    else if (key.startsWith('reaction_')) {
      const idx = parseInt(key.slice(9), 10);
      const parts = val.split(',').map((t) => t.trim());
      if (parts.length !== 8 || idx < 0 || idx >= MAX_REACTIONS) throw new Error(`bad ${key}`);
      p.reactions[idx] = {
        src_ch: parseInt(parts[0], 10), dst_ch: parseInt(parts[1], 10),
        catalyst_ch: parseInt(parts[2], 10), inhibitor_ch: parseInt(parts[3], 10),
        gate_mode: parseInt(parts[4], 10), rate: parseFloat(parts[5]),
        cat_threshold: parseFloat(parts[6]), inh_threshold: parseFloat(parts[7]),
      };
    } else if (key in p) {
      const num = parseFloat(val);
      if (Number.isFinite(num)) p[key] = num;
    }
  }
  if (programs.length === 0) throw new Error('no [program.0] section found in cartridge');
  return { seed, programs };
}

function packBrickSimParams(numBricks, layer, tick, dt, p) {
  const buf = new ArrayBuffer(SIM_PARAMS_BYTES);
  const u32Head = new Uint32Array(buf, 0, 4);
  u32Head[0] = numBricks; u32Head[1] = layer; u32Head[2] = 0; u32Head[3] = tick >>> 0;
  const f32 = new Float32Array(buf, 16, 26 * 4);
  const hasShell1 = p.shell_mid_matrix.some((row) => row.some((v) => v !== 0)) ? 1.0 : 0.0;
  const vals = [
    dt, p.propagation_speed, p.mobility, p.poly_tot[3],
    p.stiff_tot, p.transport_rate, p.phase_coupling, p.variance_dissipation,
    p.advection_coupling, p.active_stress, 1.0, 0.0,
    ...p.channel_mobility_scale,
    ...p.poly_dev_cub,
    ...p.channel_stiffness_scale,
    ...p.cross_potential[0], ...p.cross_potential[1], ...p.cross_potential[2], ...p.cross_potential[3],
    ...p.cross_advection[0], ...p.cross_advection[1], ...p.cross_advection[2], ...p.cross_advection[3],
    p.yield_stress_coeff, p.viscosity_coeff, p.anisotropy_coeff, 0.0,
    p.shell_core_repulsion, p.shell_outer_ring, hasShell1, 0.0,
    ...p.shell_mid_matrix[0], ...p.shell_mid_matrix[1], ...p.shell_mid_matrix[2], ...p.shell_mid_matrix[3],
    0.0, p.phi_in_rate, p.dissipation_rate, p.admittance_coupling,
    ...p.poly_tot,
    ...p.poly_dev_lin,
    ...p.poly_dev_cub,
    ...p.shell_outer_diag,
    p.osmotic_threshold, 0.0, 0.0, 0.0,
  ];
  f32.set(vals);
  const rxnMeta = new Uint32Array(buf, 27 * 16, MAX_REACTIONS * 4);
  const rxnVals = new Float32Array(buf, 35 * 16, MAX_REACTIONS * 4);
  for (let r = 0; r < MAX_REACTIONS; r++) {
    const rxn = p.reactions[r] || inactiveReaction();
    rxnMeta[r * 4 + 0] = rxn.src_ch >>> 0;
    rxnMeta[r * 4 + 1] = rxn.dst_ch >>> 0;
    rxnMeta[r * 4 + 2] = rxn.catalyst_ch >>> 0;
    rxnMeta[r * 4 + 3] = ((rxn.inhibitor_ch & 255) | ((rxn.gate_mode & 255) << 8)) >>> 0;
    rxnVals[r * 4 + 0] = rxn.rate;
    rxnVals[r * 4 + 1] = 0.0;
    rxnVals[r * 4 + 2] = rxn.cat_threshold;
    rxnVals[r * 4 + 3] = rxn.inh_threshold;
  }
  return new Uint8Array(buf);
}

function packAtlasSlotMeta(keys, origin) {
  const buf = new ArrayBuffer(TOTAL_BRICKS * SLOT_META_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  let slot = 0;
  for (let layer = 0; layer < NUM_OCTAVES; layer++) {
    const vs = 1 << layer;
    const span = BRICK_DIM * vs;
    for (let i = 0; i < keys.length; i++) {
      const [bx, by, bz] = keys[i];
      const base = slot * 12;
      const minX = bx * span - origin[0];
      const minY = by * span - origin[1];
      const minZ = bz * span - origin[2];
      f32[base + 0] = minX; f32[base + 1] = minY; f32[base + 2] = minZ; f32[base + 3] = vs;
      f32[base + 4] = minX + span; f32[base + 5] = minY + span; f32[base + 6] = minZ + span; f32[base + 7] = layer;
      u32[base + 8] = slot; u32[base + 9] = layer; u32[base + 10] = layer > 0 ? 1 : 0; u32[base + 11] = 0;
      slot++;
    }
  }
  return new Uint8Array(buf);
}

function normalize3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

async function main() {
  const canvas = document.getElementById('viewport');
  const statusEl = document.getElementById('status');
  const presetEl = document.getElementById('preset');
  const zoomEl = document.getElementById('zoom');
  const zoomValEl = document.getElementById('zoomVal');
  const isoEl = document.getElementById('iso');
  const isoValEl = document.getElementById('isoVal');
  const wireEl = document.getElementById('wireframe');
  const toggleBtn = document.getElementById('toggleRun');
  const reseedBtn = document.getElementById('reseed');
  const cartTextEl = document.getElementById('cartText');
  const loadCartBtn = document.getElementById('loadCart');
  const copyCartBtn = document.getElementById('copyCart');

  if (!navigator.gpu) {
    statusEl.textContent = 'WebGPU unavailable in this browser.';
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    statusEl.textContent = 'No WebGPU adapter found.';
    return;
  }
  const device = await adapter.requestDevice();
  const ctx = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const encodeSrgb = format.toLowerCase().includes('srgb') ? 0 : 1;
  ctx.configure({ device, format, alphaMode: 'opaque' });

  const computeModule = device.createShaderModule({ code: PYRAMID_COMPUTE_WGSL });
  const packModule = device.createShaderModule({ code: PACK_ATLAS_WGSL });
  const renderModule = device.createShaderModule({ code: PYRAMID_RAYMARCH_WGSL });

  const computeBgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
    ],
  });
  const computeLayout = device.createPipelineLayout({ bindGroupLayouts: [computeBgl] });
  const haloPipe = device.createComputePipeline({ layout: computeLayout, compute: { module: computeModule, entryPoint: 'fill_brick_halos' } });
  const potPipe = device.createComputePipeline({ layout: computeLayout, compute: { module: computeModule, entryPoint: 'compute_brick_potentials' } });
  const stepPipe = device.createComputePipeline({ layout: computeLayout, compute: { module: computeModule, entryPoint: 'integrate_brick_step' } });

  const packBgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const packPipe = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [packBgl] }),
    compute: { module: packModule, entryPoint: 'pack_atlas_voxels' },
  });

  const renderBgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
    ],
  });
  const renderPipe = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [renderBgl] }),
    vertex: { module: renderModule, entryPoint: 'vs_fullscreen' },
    fragment: { module: renderModule, entryPoint: 'fs_pyramid', targets: [{ format }] },
    primitive: { topology: 'triangle-list' },
  });

  const { keys, metaBytes } = buildOctaveTopology();
  const atlasMetaBuf = device.createBuffer({
    size: TOTAL_BRICKS * SLOT_META_BYTES,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const atlasPoolBuf = device.createBuffer({
    size: TOTAL_BRICKS * PADDED_VOXELS * BRICK_VOXEL_BYTES,
    usage: GPUBufferUsage.STORAGE,
  });
  const viewUniformBuf = device.createBuffer({
    size: VIEW_UNIFORM_BYTES,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const renderBg = device.createBindGroup({
    layout: renderBgl,
    entries: [
      { binding: 0, resource: { buffer: viewUniformBuf } },
      { binding: 1, resource: { buffer: atlasMetaBuf } },
      { binding: 2, resource: { buffer: atlasPoolBuf } },
    ],
  });

  const layers = [];
  for (let oct = 0; oct < NUM_OCTAVES; oct++) {
    const paramsBuf = device.createBuffer({ size: SIM_PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const metaBuf = device.createBuffer({ size: metaBytes.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(metaBuf, 0, metaBytes);

    const coreBytes = BRICKS_PER_OCT * BRICK_CELLS * CELL_BYTES;
    const coreA = device.createBuffer({ size: coreBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const coreB = device.createBuffer({ size: coreBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const paddedPool = device.createBuffer({ size: BRICKS_PER_OCT * PADDED_VOXELS * CELL_BYTES, usage: GPUBufferUsage.STORAGE });
    const corePot = device.createBuffer({ size: BRICKS_PER_OCT * BRICK_CELLS * POTENTIAL_BYTES, usage: GPUBufferUsage.STORAGE });
    const ledgerNet = device.createBuffer({ size: BRICKS_PER_OCT * BRICK_CELLS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const leafWords = buildLeafBits(keys, oct);
    const leafBuf = device.createBuffer({ size: leafWords.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(leafBuf, 0, leafWords);

    const mkBg = (src, dst) => device.createBindGroup({
      layout: computeBgl,
      entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: metaBuf } },
        { binding: 2, resource: { buffer: src } },
        { binding: 3, resource: { buffer: paddedPool } },
        { binding: 4, resource: { buffer: corePot } },
        { binding: 5, resource: { buffer: dst } },
        { binding: 6, resource: { buffer: ledgerNet } },
        { binding: 7, resource: { buffer: leafBuf } },
      ],
    });
    const packInfoBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(packInfoBuf, 0, new Uint32Array([BRICKS_PER_OCT, oct * BRICKS_PER_OCT, 0, 0]));
    const packBg = device.createBindGroup({
      layout: packBgl,
      entries: [
        { binding: 0, resource: { buffer: packInfoBuf } },
        { binding: 1, resource: { buffer: paddedPool } },
        { binding: 2, resource: { buffer: atlasPoolBuf } },
      ],
    });

    layers.push({
      oct, paramsBuf, coreA, coreB, paddedPool, ledgerNet,
      bgAB: mkBg(coreA, coreB), bgBA: mkBg(coreB, coreA), packBg,
      currentIsA: true, tick: 0,
    });
  }

  let seed = 42;
  let paused = false;
  let yaw = 0.62;
  let pitch = 0.36;
  let zoom = 0.0;
  let iso = 0.42;
  let showWire = false;
  let origin = [0.0, 0.0, 0.0];
  let dragging = false;
  let lastX = 0; let lastY = 0;
  let activeLabel = presetEl.value;
  let activePrograms = [kernelToProgram(PRESETS[presetEl.value])];

  function programForOctave(oct) {
    return activePrograms[Math.min(oct, activePrograms.length - 1)];
  }

  function syncAtlasMeta() {
    device.queue.writeBuffer(atlasMetaBuf, 0, packAtlasSlotMeta(keys, origin));
  }

  function stepLayer(l, dt) {
    const p = programForOctave(l.oct);
    device.queue.writeBuffer(l.paramsBuf, 0, packBrickSimParams(BRICKS_PER_OCT, l.oct, l.tick, dt, p));
    const enc = device.createCommandEncoder();
    const bg = l.currentIsA ? l.bgAB : l.bgBA;
    const p1 = enc.beginComputePass();
    p1.setPipeline(haloPipe); p1.setBindGroup(0, bg);
    p1.dispatchWorkgroups(3, 3, (BRICKS_PER_OCT * 12) / 4);
    p1.end();
    const p2 = enc.beginComputePass();
    p2.setPipeline(potPipe); p2.setBindGroup(0, bg);
    p2.dispatchWorkgroups(2, 2, (BRICKS_PER_OCT * 8) / 4);
    p2.end();
    const p3 = enc.beginComputePass();
    p3.setPipeline(stepPipe); p3.setBindGroup(0, bg);
    p3.dispatchWorkgroups(2, 2, (BRICKS_PER_OCT * 8) / 4);
    p3.end();
    l.currentIsA = !l.currentIsA;
    l.tick += 1;

    const bgPost = l.currentIsA ? l.bgAB : l.bgBA;
    const p4 = enc.beginComputePass();
    p4.setPipeline(haloPipe); p4.setBindGroup(0, bgPost);
    p4.dispatchWorkgroups(3, 3, (BRICKS_PER_OCT * 12) / 4);
    p4.end();
    const p5 = enc.beginComputePass();
    p5.setPipeline(packPipe); p5.setBindGroup(0, l.packBg);
    p5.dispatchWorkgroups(Math.ceil((BRICKS_PER_OCT * PADDED_VOXELS) / 64), 1, 1);
    p5.end();
    device.queue.submit([enc.finish()]);
  }

  function reseed(keepCustom = false) {
    if (!keepCustom) {
      activeLabel = presetEl.value;
      activePrograms = [kernelToProgram(PRESETS[presetEl.value])];
    }
    origin = [0.0, 0.0, 0.0];
    syncAtlasMeta();
    const zeros = new Uint8Array(BRICKS_PER_OCT * BRICK_CELLS * 4);
    for (const l of layers) {
      const data = seedOctaveCore(presetEl.value, keys, l.oct, seed);
      device.queue.writeBuffer(l.coreA, 0, data);
      device.queue.writeBuffer(l.coreB, 0, data);
      device.queue.writeBuffer(l.ledgerNet, 0, zeros);
      l.currentIsA = true; l.tick = 0;
      stepLayer(l, 0.35);
    }
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
    canvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
  }
  window.addEventListener('resize', resize);
  resize();

  presetEl.addEventListener('change', () => reseed(false));
  zoomEl.addEventListener('input', () => { zoom = parseFloat(zoomEl.value); zoomValEl.textContent = zoom.toFixed(2); });
  isoEl.addEventListener('input', () => { iso = parseFloat(isoEl.value); isoValEl.textContent = iso.toFixed(2); });
  wireEl.addEventListener('change', () => { showWire = wireEl.checked; });
  toggleBtn.addEventListener('click', () => { paused = !paused; toggleBtn.textContent = paused ? 'Resume' : 'Pause'; });
  reseedBtn.addEventListener('click', () => { seed += 17; reseed(activeLabel.startsWith('V3')); });
  loadCartBtn.addEventListener('click', () => {
    try {
      const parsed = parseCartridgeV3(cartTextEl.value);
      seed = parsed.seed;
      activePrograms = parsed.programs;
      activeLabel = `V3(${parsed.programs.length}L)`;
      reseed(true);
    } catch (err) {
      statusEl.textContent = `Cartridge error: ${err.message || err}`;
    }
  });
  copyCartBtn.addEventListener('click', () => {
    const txt = serializeCartridgeV3(activePrograms, seed);
    cartTextEl.value = txt;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).catch(() => {});
    }
  });

  canvas.addEventListener('pointerdown', (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointerup', () => { dragging = false; });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX; const dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (e.shiftKey) {
      origin[0] -= dx * 0.12; origin[2] -= dy * 0.12; syncAtlasMeta();
    } else {
      yaw -= dx * 0.008; pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.008));
    }
  });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    zoom = Math.max(0, Math.min(2, zoom + Math.sign(e.deltaY) * 0.08));
    zoomEl.value = zoom.toFixed(2); zoomValEl.textContent = zoom.toFixed(2);
  }, { passive: false });

  window.addEventListener('keydown', (e) => {
    if (document.activeElement === cartTextEl) return;
    if (e.code === 'Space') { e.preventDefault(); paused = !paused; toggleBtn.textContent = paused ? 'Resume' : 'Pause'; }
    else if (e.code === 'KeyW' || e.code === 'KeyB') { showWire = !showWire; wireEl.checked = showWire; }
    else if (e.code === 'KeyJ' || e.code === 'ArrowLeft') { origin[0] -= 2.0; syncAtlasMeta(); }
    else if (e.code === 'KeyL' || e.code === 'ArrowRight') { origin[0] += 2.0; syncAtlasMeta(); }
    else if (e.code === 'KeyI') { origin[2] -= 2.0; syncAtlasMeta(); }
    else if (e.code === 'KeyK') { origin[2] += 2.0; syncAtlasMeta(); }
    else if (e.code === 'KeyR') { seed += 17; reseed(activeLabel.startsWith('V3')); }
    else if (e.code === 'Digit1') { presetEl.value = 'activator_inhibitor'; reseed(false); }
    else if (e.code === 'Digit2') { presetEl.value = 'anisotropic_viscoplastic'; reseed(false); }
    else if (e.code === 'Digit3') { presetEl.value = 'excitable_wave'; reseed(false); }
    else if (e.code === 'Digit4') { presetEl.value = 'glider_shell'; reseed(false); }
  });

  reseed(false);

  function frame() {
    if (!paused) {
      stepLayer(layers[0], 0.35);
      if ((layers[0].tick & 1) === 0) stepLayer(layers[1], 0.35);
      if ((layers[0].tick & 3) === 0) stepLayer(layers[2], 0.35);
    }

    const dist = 50.0 * Math.pow(2.0, zoom * 0.85);
    const cp = Math.cos(pitch); const sp = Math.sin(pitch);
    const cy = Math.cos(yaw); const sy = Math.sin(yaw);
    const pos = [dist * cp * sy, dist * sp, dist * cp * cy];
    const fwd = normalize3([-pos[0], -pos[1], -pos[2]]);
    const right = normalize3(cross3(fwd, [0, 1, 0]));
    const up = cross3(right, fwd);
    const aspect = canvas.width / Math.max(canvas.height, 1);

    const uBuf = new ArrayBuffer(VIEW_UNIFORM_BYTES);
    const f32 = new Float32Array(uBuf);
    const u32 = new Uint32Array(uBuf);
    f32.set([
      pos[0], pos[1], pos[2], Math.tan(0.36),
      right[0], right[1], right[2], aspect,
      up[0], up[1], up[2], zoom,
      fwd[0], fwd[1], fwd[2], dist,
    ], 0);
    u32[16] = TOTAL_BRICKS; u32[17] = NUM_OCTAVES - 1; u32[18] = encodeSrgb; u32[19] = showWire ? 1 : 0;
    f32[20] = iso; f32[21] = 1.45; f32[22] = 68.0; f32[23] = 68.0;
    u32[24] = BRICKS_PER_OCT; u32[25] = BRICKS_PER_OCT * 2; u32[26] = TOTAL_BRICKS; u32[27] = TOTAL_BRICKS;
    device.queue.writeBuffer(viewUniformBuf, 0, uBuf);

    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: ctx.getCurrentTexture().createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(renderPipe);
    pass.setBindGroup(0, renderBg);
    pass.draw(3, 1, 0, 0);
    pass.end();
    device.queue.submit([enc.finish()]);

    statusEl.textContent = `${activeLabel} | ${TOTAL_BRICKS} sparse 8^3 bricks | zoom=${zoom.toFixed(2)} | tick=${layers[0].tick}${paused ? ' [PAUSED]' : ''}`;
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main().catch((err) => {
  const el = document.getElementById('status');
  if (el) el.textContent = `WebGPU init error: ${err.message || err}`;
});
