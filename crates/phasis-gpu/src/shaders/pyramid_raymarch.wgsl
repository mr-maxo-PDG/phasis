// Crack-free C2 tricubic B-spline multi-octave brick-pyramid raymarcher for Phasis.
// Analytical C2 B-spline surface normals, 4-tap volumetric AO, 3-tap key shadow, backlit subsurface
// translucency, phase-harmonic active veins, obsidian studio backdrop, default-off brick wireframes.
// Zero spatial wrap, zero macro nouns.

const PADDED_DIM: u32 = 12u;
const BRICK_STRIDE: u32 = 1728u; // 12 * 12 * 12

struct BrickVoxel {
    channels: vec4<f32>, // u0, u1, u2, u3 (normalized intensive)
    aux: vec4<f32>,      // x = energy, y = charge, z = phase_rad, w = sigma_norm
}

struct BrickSlotMeta {
    world_min_voxel: vec4<f32>, // xyz = world_min relative to view origin, w = voxel_size (2^k)
    world_max_oct: vec4<f32>,   // xyz = world_max relative to view origin, w = octave as f32
    pool_flags: vec4<u32>,      // x = pool_index, y = octave u32, z = has_wavelet_sigma (0/1), w = 0
}

struct PyramidViewUniforms {
    cam_pos_fov: vec4<f32>,      // xyz = camera position (relative to window center), w = tan(fov_y/2)
    cam_right_aspect: vec4<f32>, // xyz = camera right, w = aspect
    cam_up_zoom: vec4<f32>,      // xyz = camera up, w = continuous octave zoom
    cam_fwd_radius: vec4<f32>,   // xyz = camera forward, w = world bounding radius
    counts: vec4<u32>,           // x = brick_count, y = max_octave, z = encode_srgb, w = show_brick_bounds
    render_params: vec4<f32>,    // x = iso_threshold, y = density_gain, z = box_half_x, w = box_half_yz
    oct_offsets: vec4<u32>,      // x = end_oct0, y = end_oct1, z = end_oct2, w = total_bricks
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
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn bspline_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    let om = 1.0 - t;
    return vec4<f32>(
        (om * om * om) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    );
}

fn bspline_deriv_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let om = 1.0 - t;
    return vec4<f32>(
        -0.5 * om * om,
        1.5 * t2 - 2.0 * t,
        -1.5 * t2 + t + 0.5,
        0.5 * t2,
    );
}

fn fetch_voxel(pool_idx: u32, px: u32, py: u32, pz: u32) -> BrickVoxel {
    let off = pool_idx * BRICK_STRIDE + (pz * PADDED_DIM + py) * PADDED_DIM + px;
    return pool[off];
}

// Fast C2 tricubic B-spline value evaluation inside a halo=2 (12^3) brick.
fn sample_brick_tricubic(slot: BrickSlotMeta, p_world: vec3<f32>) -> SampledBrick {
    let voxel_size = max(slot.world_min_voxel.w, 1e-4);
    let local = (p_world - slot.world_min_voxel.xyz) / voxel_size;
    let s = local - vec3<f32>(0.5);
    let base = floor(s);
    let f = s - base;

    let wx = bspline_weights(f.x);
    let wy = bspline_weights(f.y);
    let wz = bspline_weights(f.z);

    let bx = u32(clamp(i32(base.x) + 1, 0, 8));
    let by = u32(clamp(i32(base.y) + 1, 0, 8));
    let bz = u32(clamp(i32(base.z) + 1, 0, 8));
    let pidx = slot.pool_flags.x;

    var ch = vec4<f32>(0.0);
    var energy: f32 = 0.0;
    var sigma: f32 = 0.0;
    var ps: f32 = 0.0;
    var pc: f32 = 0.0;

    for (var dz: u32 = 0u; dz < 4u; dz = dz + 1u) {
        let wz_v = wz[dz];
        let pz = bz + dz;
        for (var dy: u32 = 0u; dy < 4u; dy = dy + 1u) {
            let wyz = wz_v * wy[dy];
            let py = by + dy;
            for (var dx: u32 = 0u; dx < 4u; dx = dx + 1u) {
                let w = wyz * wx[dx];
                let v = fetch_voxel(pidx, bx + dx, py, pz);
                ch = ch + v.channels * w;
                energy = energy + v.aux.x * w;
                ps = ps + sin(v.aux.z) * w;
                pc = pc + cos(v.aux.z) * w;
                sigma = sigma + v.aux.w * w;
            }
        }
    }

    let rho = max(ch.x + ch.y + ch.z + ch.w, 0.0);
    return SampledBrick(ch, rho, energy, atan2(ps, pc), max(sigma, 0.0), slot.world_max_oct.w, 1.0);
}

// Single-pass analytical C2 B-spline density + gradient evaluation for crisp sculpted normals.
fn sample_brick_with_grad(slot: BrickSlotMeta, p_world: vec3<f32>) -> SampledWithGrad {
    let voxel_size = max(slot.world_min_voxel.w, 1e-4);
    let local = (p_world - slot.world_min_voxel.xyz) / voxel_size;
    let s = local - vec3<f32>(0.5);
    let base = floor(s);
    let f = s - base;

    let wx = bspline_weights(f.x);
    let wy = bspline_weights(f.y);
    let wz = bspline_weights(f.z);
    let dwx = bspline_deriv_weights(f.x);
    let dwy = bspline_deriv_weights(f.y);
    let dwz = bspline_deriv_weights(f.z);

    let bx = u32(clamp(i32(base.x) + 1, 0, 8));
    let by = u32(clamp(i32(base.y) + 1, 0, 8));
    let bz = u32(clamp(i32(base.z) + 1, 0, 8));
    let pidx = slot.pool_flags.x;

    var ch = vec4<f32>(0.0);
    var energy: f32 = 0.0;
    var sigma: f32 = 0.0;
    var ps: f32 = 0.0;
    var pc: f32 = 0.0;
    var grad = vec3<f32>(0.0);

    for (var dz: u32 = 0u; dz < 4u; dz = dz + 1u) {
        let wz_v = wz[dz];
        let dwz_v = dwz[dz];
        let pz = bz + dz;
        for (var dy: u32 = 0u; dy < 4u; dy = dy + 1u) {
            let wy_v = wy[dy];
            let dwy_v = dwy[dy];
            let wyz = wz_v * wy_v;
            let py = by + dy;
            for (var dx: u32 = 0u; dx < 4u; dx = dx + 1u) {
                let wx_v = wx[dx];
                let w = wyz * wx_v;
                let v = fetch_voxel(pidx, bx + dx, py, pz);
                let rv = v.channels.x + v.channels.y + v.channels.z + v.channels.w;
                ch = ch + v.channels * w;
                energy = energy + v.aux.x * w;
                ps = ps + sin(v.aux.z) * w;
                pc = pc + cos(v.aux.z) * w;
                sigma = sigma + v.aux.w * w;
                grad.x = grad.x + rv * dwx[dx] * wy_v * wz_v;
                grad.y = grad.y + rv * wx_v * dwy_v * wz_v;
                grad.z = grad.z + rv * wx_v * wy_v * dwz_v;
            }
        }
    }

    let rho = max(ch.x + ch.y + ch.z + ch.w, 0.0);
    let site = SampledBrick(ch, rho, energy, atan2(ps, pc), max(sigma, 0.0), slot.world_max_oct.w, 1.0);
    return SampledWithGrad(site, grad / voxel_size);
}

fn point_in_brick(p: vec3<f32>, b: BrickSlotMeta) -> bool {
    return p.x >= b.world_min_voxel.x && p.x < b.world_max_oct.x
        && p.y >= b.world_min_voxel.y && p.y < b.world_max_oct.y
        && p.z >= b.world_min_voxel.z && p.z < b.world_max_oct.z;
}

fn oct_range(oct: u32) -> vec2<u32> {
    if (oct == 0u) {
        return vec2<u32>(0u, view.oct_offsets.x);
    }
    if (oct == 1u) {
        return vec2<u32>(view.oct_offsets.x, view.oct_offsets.y);
    }
    if (oct == 2u) {
        return vec2<u32>(view.oct_offsets.y, view.oct_offsets.z);
    }
    return vec2<u32>(view.oct_offsets.z, view.oct_offsets.w);
}

fn find_brick_in_oct(p_world: vec3<f32>, oct: u32, cached: i32) -> i32 {
    if (cached >= 0 && u32(cached) < view.counts.x) {
        let cb = bricks[u32(cached)];
        if (cb.pool_flags.y == oct && point_in_brick(p_world, cb)) {
            return cached;
        }
    }
    let rng = oct_range(oct);
    for (var i: u32 = rng.x; i < rng.y; i = i + 1u) {
        if (point_in_brick(p_world, bricks[i])) {
            return i32(i);
        }
    }
    return -1;
}

// Finds the finest loaded brick at or above `min_oct` containing `p_world`.
fn find_finest_brick(p_world: vec3<f32>, min_oct: u32, cached: i32) -> i32 {
    let max_o = min(view.counts.y, 3u);
    if (cached >= 0 && u32(cached) < view.counts.x) {
        let cb = bricks[u32(cached)];
        if (cb.pool_flags.y == min_oct && point_in_brick(p_world, cb)) {
            return cached;
        }
    }
    for (var o: u32 = min_oct; o <= max_o; o = o + 1u) {
        let idx = find_brick_in_oct(p_world, o, cached);
        if (idx >= 0) {
            return idx;
        }
    }
    return -1;
}

fn mix_sampled(a: SampledBrick, b: SampledBrick, t: f32) -> SampledBrick {
    let ch = mix(a.channels, b.channels, t);
    let ps = mix(sin(a.phase), sin(b.phase), t);
    let pc = mix(cos(a.phase), cos(b.phase), t);
    return SampledBrick(
        ch,
        max(ch.x + ch.y + ch.z + ch.w, 0.0),
        mix(a.energy, b.energy, t),
        atan2(ps, pc),
        mix(a.sigma, b.sigma, t),
        mix(a.octave, b.octave, t),
        1.0,
    );
}

fn sample_at_min_oct(p_world: vec3<f32>, min_oct: u32, cache: ptr<function, i32>) -> SampledBrick {
    let idx = find_finest_brick(p_world, min_oct, *cache);
    if (idx < 0) {
        return SampledBrick(vec4<f32>(0.025), 0.10, 0.12, 0.0, 0.0, f32(min_oct), 0.0);
    }
    *cache = idx;
    let b = bricks[u32(idx)];
    let s = sample_brick_tricubic(b, p_world);
    let oct = b.pool_flags.y;
    let cheb = max(abs(p_world.x), max(abs(p_world.y), abs(p_world.z)));
    if (oct == 0u) {
        let f_edge = smoothstep(12.8, 15.6, cheb);
        if (f_edge > 0.001) {
            let p_idx = find_finest_brick(p_world, 1u, -1);
            if (p_idx >= 0) {
                return mix_sampled(s, sample_brick_tricubic(bricks[u32(p_idx)], p_world), f_edge);
            }
        }
    } else if (oct == 1u) {
        let f_edge = smoothstep(25.5, 31.2, cheb);
        if (f_edge > 0.001) {
            let p_idx = find_finest_brick(p_world, 2u, -1);
            if (p_idx >= 0) {
                return mix_sampled(s, sample_brick_tricubic(bricks[u32(p_idx)], p_world), f_edge);
            }
        }
    }
    return s;
}

fn sample_with_grad_at_min_oct(p_world: vec3<f32>, min_oct: u32, cache: i32) -> SampledWithGrad {
    let idx = find_finest_brick(p_world, min_oct, cache);
    if (idx < 0) {
        let empty = SampledBrick(vec4<f32>(0.025), 0.10, 0.12, 0.0, 0.0, f32(min_oct), 0.0);
        return SampledWithGrad(empty, vec3<f32>(0.0, -1.0, 0.0));
    }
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
                return SampledWithGrad(
                    mix_sampled(g.site, gp.site, f_edge),
                    mix(g.grad_rho, gp.grad_rho, f_edge),
                );
            }
        }
    } else if (oct == 1u) {
        let f_edge = smoothstep(25.5, 31.2, cheb);
        if (f_edge > 0.001) {
            let p_idx = find_finest_brick(p_world, 2u, -1);
            if (p_idx >= 0) {
                let gp = sample_brick_with_grad(bricks[u32(p_idx)], p_world);
                return SampledWithGrad(
                    mix_sampled(g.site, gp.site, f_edge),
                    mix(g.grad_rho, gp.grad_rho, f_edge),
                );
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
    let denv_dr = -(6.0 * u * (1.0 - u)) * du_dr;
    return vec2<f32>(env, denv_dr);
}

fn apply_env_sample(s: SampledBrick, env: f32) -> SampledBrick {
    let ch = mix(vec4<f32>(0.025), s.channels, env);
    return SampledBrick(
        ch,
        mix(0.10, s.rho, env),
        mix(0.12, s.energy, env),
        s.phase,
        s.sigma * env,
        s.octave,
        s.hit,
    );
}

fn sample_pyramid_cached(p_world: vec3<f32>, cache_lo: ptr<function, i32>, cache_hi: ptr<function, i32>) -> SampledBrick {
    let env_info = eval_spherical_env(p_world);
    if (env_info.x <= 1e-4) {
        return SampledBrick(vec4<f32>(0.025), 0.10, 0.12, 0.0, 0.0, max(view.cam_up_zoom.w, 0.0), 0.0);
    }

    let z = max(view.cam_up_zoom.w, 0.0);
    let oct_lo = u32(floor(z));
    let oct_hi = u32(ceil(z));
    let blend = smoothstep(0.0, 1.0, fract(z));

    let s_lo = sample_at_min_oct(p_world, oct_lo, cache_lo);
    if (s_lo.hit < 0.5) {
        return s_lo;
    }
    var out = s_lo;
    if (oct_lo != oct_hi && blend > 0.001 && s_lo.octave < f32(oct_hi)) {
        let s_hi = sample_at_min_oct(p_world, oct_hi, cache_hi);
        if (s_hi.hit >= 0.5) {
            out = mix_sampled(s_lo, s_hi, blend);
        }
    }
    return apply_env_sample(out, env_info.x);
}

fn sample_pyramid_with_grad(p_world: vec3<f32>, cache_lo: i32, cache_hi: i32) -> SampledWithGrad {
    let env_info = eval_spherical_env(p_world);
    if (env_info.x <= 1e-4) {
        let empty = SampledBrick(vec4<f32>(0.025), 0.10, 0.12, 0.0, 0.0, max(view.cam_up_zoom.w, 0.0), 0.0);
        return SampledWithGrad(empty, vec3<f32>(0.0, -1.0, 0.0));
    }

    let z = max(view.cam_up_zoom.w, 0.0);
    let oct_lo = u32(floor(z));
    let oct_hi = u32(ceil(z));
    let blend = smoothstep(0.0, 1.0, fract(z));

    let g_lo = sample_with_grad_at_min_oct(p_world, oct_lo, cache_lo);
    if (g_lo.site.hit < 0.5) {
        return g_lo;
    }
    var site = g_lo.site;
    var grad = g_lo.grad_rho;
    if (oct_lo != oct_hi && blend > 0.001 && g_lo.site.octave < f32(oct_hi)) {
        let g_hi = sample_with_grad_at_min_oct(p_world, oct_hi, cache_hi);
        if (g_hi.site.hit >= 0.5) {
            site = mix_sampled(g_lo.site, g_hi.site, blend);
            grad = mix(g_lo.grad_rho, g_hi.grad_rho, blend);
        }
    }
    let r = max(length(p_world), 1e-4);
    let grad_env = grad * env_info.x + (site.rho - 0.10) * env_info.y * (p_world / r);
    return SampledWithGrad(apply_env_sample(site, env_info.x), grad_env);
}

fn channel_palette(s: SampledBrick) -> vec3<f32> {
    // High-chroma jewel-tone anchors in linear RGB; break near-uniform 4-channel ties via adjacent
    // saturated hues (zero grey washout) and separate scale octaves cleanly (k=0 cyan/crimson,
    // k=1 viridian-emerald, k=2 molten copper-amber).
    let c0 = vec3<f32>(0.02, 0.72, 1.00); // Channel 0: electric cyan
    let c1 = vec3<f32>(1.00, 0.36, 0.02); // Channel 1: molten amber
    let c2 = vec3<f32>(0.96, 0.06, 0.42); // Channel 2: crimson-magenta
    let c3 = vec3<f32>(0.03, 0.84, 0.38); // Channel 3: viridian-emerald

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
    let oct_col = mix(
        mix(chroma, oct1_target, 0.62 * w1),
        oct2_target,
        0.92 * w2,
    );

    let harmonic = 0.82 + 0.18 * cos(s.phase * 2.0);
    return oct_col * harmonic;
}

fn intersect_sphere(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
    let b = dot(ro, rd);
    let c = dot(ro, ro) - radius * radius;
    let h = b * b - c;
    if (h <= 0.0) {
        return vec2<f32>(1.0, -1.0);
    }
    let s = sqrt(h);
    return vec2<f32>(-b - s, -b + s);
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    return vec2<f32>(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

fn brick_wireframe_glow(ro: vec3<f32>, rd: vec3<f32>, t_limit: f32) -> vec4<f32> {
    if (view.counts.w == 0u) {
        return vec4<f32>(0.0);
    }
    let count = view.counts.x;
    var best_col = vec3<f32>(0.0);
    var best_a: f32 = 0.0;

    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let b = bricks[i];
        let hit = intersect_aabb(ro, rd, b.world_min_voxel.xyz, b.world_max_oct.xyz);
        if (hit.y <= max(hit.x, 0.0) || hit.x > t_limit) {
            continue;
        }
        let t = max(hit.x, 0.0);
        let near_fade = smoothstep(8.0, 20.0, t);
        let p = ro + rd * t;
        let extent = max(b.world_max_oct.xyz - b.world_min_voxel.xyz, vec3<f32>(1e-3));
        let u = (p - b.world_min_voxel.xyz) / extent;
        let d = min(u, vec3<f32>(1.0) - u);
        let edge_dist = max(min(d.x, d.y), min(max(d.x, d.y), d.z));
        let line = 1.0 - smoothstep(0.002, 0.007, edge_dist);
        if (line > 0.01) {
            let oct = b.pool_flags.y;
            let has_sig = b.pool_flags.z;
            var col = vec3<f32>(0.10, 0.78, 0.98);
            if (oct == 1u) {
                col = select(vec3<f32>(0.98, 0.62, 0.14), vec3<f32>(1.00, 0.48, 0.10), has_sig > 0u);
            } else if (oct >= 2u) {
                col = vec3<f32>(0.82, 0.34, 0.96);
            }
            let a = line * near_fade * select(0.18, 0.30, oct > 0u);
            if (a > best_a) {
                best_a = a;
                best_col = col;
            }
        }
    }
    return vec4<f32>(best_col, best_a);
}

fn draw_minimal_scale_bar(uv: vec2<f32>, bg: vec3<f32>) -> vec3<f32> {
    var col = bg;
    // Bottom-left: octave-zoom bar (one tick per octave) and one colour swatch per channel u0..u3.
    let bar_min = vec2<f32>(0.032, 0.958);
    let bar_max = vec2<f32>(0.185, 0.963);
    let max_oct = max(f32(view.counts.y), 1.0);
    let z_norm = clamp(view.cam_up_zoom.w / max_oct, 0.0, 1.0);

    if (uv.x >= bar_min.x && uv.x <= bar_max.x && uv.y >= bar_min.y && uv.y <= bar_max.y) {
        let t = (uv.x - bar_min.x) / (bar_max.x - bar_min.x);
        let track = vec3<f32>(0.07, 0.10, 0.16);
        let fill = mix(vec3<f32>(0.04, 0.78, 1.00), vec3<f32>(1.00, 0.42, 0.04), t);
        col = select(track, fill, t <= z_norm);
        let tick_pos = abs(fract(t * max_oct + 0.5) - 0.5);
        if (tick_pos < 0.010 && t > 0.02 && t < 0.98) {
            col = mix(col, vec3<f32>(0.88, 0.94, 1.0), 0.75);
        }
    }

    let sw_y0 = 0.943;
    let sw_y1 = 0.950;
    if (uv.y >= sw_y0 && uv.y <= sw_y1) {
        let palette = array<vec3<f32>, 4>(
            vec3<f32>(0.04, 0.78, 1.00),
            vec3<f32>(1.00, 0.42, 0.04),
            vec3<f32>(0.96, 0.08, 0.46),
            vec3<f32>(0.05, 0.88, 0.44),
        );
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            let x0 = 0.032 + f32(c) * 0.011;
            let x1 = x0 + 0.007;
            if (uv.x >= x0 && uv.x <= x1) {
                col = palette[c];
            }
        }
    }
    return col;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    return clamp(
        (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

@fragment
fn fs_pyramid(in: VsOut) -> @location(0) vec4<f32> {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let ro = view.cam_pos_fov.xyz;
    let fov_tan = view.cam_pos_fov.w;
    let aspect = view.cam_right_aspect.w;
    let rd = normalize(
        view.cam_fwd_radius.xyz
            + view.cam_right_aspect.xyz * (ndc.x * aspect * fov_tan)
            + view.cam_up_zoom.xyz * (ndc.y * fov_tan),
    );

    // Deep obsidian editorial studio backdrop (zero milky haze).
    let rad = length(ndc * vec2<f32>(aspect * 0.58, 0.62));
    let bg = mix(
        vec3<f32>(0.007, 0.010, 0.020),
        vec3<f32>(0.0015, 0.0025, 0.006),
        clamp(rad * 1.15, 0.0, 1.0),
    );

    let half_ext = vec3<f32>(view.render_params.z, view.render_params.w, view.render_params.z);
    let hit_box = intersect_aabb(ro, rd, -half_ext, half_ext);
    let hit_sph = intersect_sphere(ro, rd, smooth_env_outer() + 1.5);
    let hit = vec2<f32>(max(hit_box.x, hit_sph.x), min(hit_box.y, hit_sph.y));
    if (hit.y <= max(hit.x, 0.0)) {
        var out_bg = draw_minimal_scale_bar(in.uv, aces_tonemap(bg));
        if (view.counts.z > 0u) {
            out_bg = pow(out_bg, vec3<f32>(1.0 / 2.2));
        }
        return vec4<f32>(out_bg, 1.0);
    }

    let t_start = max(hit.x, 0.0);
    let t_end = hit.y;
    let max_steps: u32 = 480u;
    let dt_fine = 0.24 * exp2(view.cam_up_zoom.w * 0.65);
    let dt_coarse = max(0.68, dt_fine * 2.4);
    let vol_ref = max(4.4 * exp2(view.cam_up_zoom.w * 0.65), 4.4);
    let probe_h = max(0.65 * exp2(view.cam_up_zoom.w * 0.85), 0.65);

    let iso_threshold = view.render_params.x;
    let density_gain = view.render_params.y;
    let key_dir = normalize(vec3<f32>(0.55, 0.80, 0.42));
    let rim_dir = normalize(vec3<f32>(-0.70, 0.35, -0.62));
    let fill_dir = normalize(vec3<f32>(-0.45, -0.55, 0.70));

    var accum = vec3<f32>(0.0);
    var trans: f32 = 1.0;
    var prev_rho: f32 = 0.10;
    var prev_hit: f32 = 0.0;
    var prev_t: f32 = t_start;
    var t: f32 = t_start + 0.5 * dt_fine;
    var iso_hits: u32 = 0u;
    var first_hit_t: f32 = t_end;
    var cache_lo: i32 = -1;
    var cache_hi: i32 = -1;

    for (var s: u32 = 0u; s < max_steps; s = s + 1u) {
        if (trans < 0.02 || t >= t_end) {
            break;
        }
        let p = ro + rd * t;
        let samp = sample_pyramid_cached(p, &cache_lo, &cache_hi);
        let cheb = max(abs(p.x), max(abs(p.y), abs(p.z)));
        let near_active = samp.hit > 0.5 && (cheb < 20.0 || samp.rho >= iso_threshold - 0.24 || samp.sigma >= 0.015);
        let dt_step = select(dt_coarse, dt_fine, near_active);

        if (samp.hit < 0.5) {
            prev_rho = 0.10;
            prev_hit = 0.0;
            prev_t = t;
            t = t + dt_coarse;
            continue;
        }

        // Crisp pre-iso active corona + coarse WaveletSigma subgrid luminescence (zero milky fog).
        let base_col = channel_palette(samp);
        let corona = smoothstep(iso_threshold - 0.07, iso_threshold, samp.rho)
            * max(samp.energy - 0.34, 0.0);
        let sig_glow = samp.sigma * 1.15 * smoothstep(0.16, 0.46, samp.rho);
        let step_len = max(t - prev_t, dt_fine);
        let vol_step = (corona * 0.28 + sig_glow * 0.22) * density_gain * (step_len / vol_ref);
        if (vol_step > 1e-4) {
            let sig_tint = mix(vec3<f32>(0.10, 0.72, 1.00), vec3<f32>(1.00, 0.48, 0.08), clamp(samp.octave * 0.5, 0.0, 1.0));
            let emit = (base_col * (corona * 1.45) + sig_tint * (sig_glow * 1.25)) * vol_step;
            accum = accum + trans * emit;
            trans = trans * exp(-vol_step * 0.75);
        }

        // Crisp iso-surface crossing refined with 6-step bisection + analytical C2 normal.
        // Require `prev_hit > 0.5` so entering a sparse brick boundary never creates flat cut artifacts.
        if (s > 0u && prev_hit > 0.5 && prev_rho < iso_threshold && samp.rho >= iso_threshold && iso_hits < 2u) {
            var ta = prev_t;
            var tb = t;
            for (var bi: u32 = 0u; bi < 6u; bi = bi + 1u) {
                let tm = 0.5 * (ta + tb);
                let rm = sample_pyramid_cached(ro + rd * tm, &cache_lo, &cache_hi).rho;
                if (rm >= iso_threshold) {
                    tb = tm;
                } else {
                    ta = tm;
                }
            }
            let t_iso = 0.5 * (ta + tb);
            first_hit_t = min(first_hit_t, t_iso);
            let p_iso = ro + rd * t_iso;
            let iso_g = sample_pyramid_with_grad(p_iso, cache_lo, cache_hi);
            let iso_s = iso_g.site;

            let glen = length(iso_g.grad_rho);
            let n = select(vec3<f32>(0.0, 1.0, 0.0), -iso_g.grad_rho / glen, glen > 1e-5);

            // 4-tap volumetric AO along outward normal N (darkens deep gyroid pores & crevices to 0.10).
            let ao_d = array<f32, 4>(0.6, 1.4, 3.0, 5.5);
            let ao_w = array<f32, 4>(0.36, 0.28, 0.22, 0.14);
            var occ: f32 = 0.0;
            for (var ai: u32 = 0u; ai < 4u; ai = ai + 1u) {
                let r_ao = sample_pyramid_cached(p_iso + n * (ao_d[ai] * probe_h), &cache_lo, &cache_hi).rho;
                occ = occ + ao_w[ai] * smoothstep(iso_threshold * 0.52, iso_threshold * 1.32, r_ao);
            }
            let ao = clamp(1.0 - 0.90 * occ, 0.10, 1.0);

            // 3-tap key-light self-shadow.
            let sh_d = array<f32, 3>(1.5, 3.5, 6.5);
            var sh_occ: f32 = 0.0;
            for (var si: u32 = 0u; si < 3u; si = si + 1u) {
                let r_sh = sample_pyramid_cached(p_iso + key_dir * (sh_d[si] * probe_h), &cache_lo, &cache_hi).rho;
                sh_occ = max(sh_occ, smoothstep(iso_threshold * 0.76, iso_threshold * 1.32, r_sh));
            }
            let shadow = 1.0 - 0.82 * sh_occ;

            // Subtle backlit subsurface translucency on thin shells and energized filaments.
            let back_r = sample_pyramid_cached(p_iso + rd * (2.4 * probe_h), &cache_lo, &cache_hi).rho;
            let thinness = 1.0 - smoothstep(iso_threshold * 0.75, iso_threshold * 1.55, back_r);
            let sss = thinness * pow(clamp(dot(-rd, key_dir) * 0.5 + 0.5, 0.0, 1.0), 2.4) * 0.26;

            let diff_key = max(dot(n, key_dir), 0.0) * shadow;
            let diff_rim = max(dot(n, rim_dir), 0.0) * 0.26;
            let diff_fill = max(dot(n, fill_dir), 0.0) * 0.12;
            let half_k = normalize(key_dir - rd);
            let half_r = normalize(rim_dir - rd);
            let spec_k = pow(max(dot(n, half_k), 0.0), 42.0) * shadow;
            let spec_r = pow(max(dot(n, half_r), 0.0), 24.0) * 0.22;
            let fresnel = pow(1.0 - abs(dot(n, -rd)), 3.4);

            let iso_col = channel_palette(iso_s);
            let vein_act = clamp((iso_s.energy - 0.36) * 1.6, 0.0, 1.0);
            let harmonic_vein = vein_act * (0.50 + 0.50 * cos(iso_s.phase * 2.0));
            let phase_contour = (1.0 - smoothstep(0.0, 0.09, abs(sin(iso_s.phase)))) * vein_act;

            // Cinema-calibrated linear exposure prevents ACES desaturation and keeps jewel chroma deep.
            let ambient = iso_col * (0.065 * ao);
            let direct = iso_col * (0.92 * diff_key + diff_rim + diff_fill) * (0.25 + 0.75 * ao);
            let subsurface = iso_col * (sss * (0.45 + 0.55 * vein_act));
            let specular = vec3<f32>(0.90, 0.95, 1.00) * (spec_k * 0.42 + spec_r * 0.16);
            let rim_glow = mix(iso_col, vec3<f32>(0.40, 0.84, 1.00), 0.35) * (fresnel * (0.30 * ao + 0.12));
            let veins = iso_col * (harmonic_vein * 0.26) + iso_col * (phase_contour * 0.22);
            let sig_rim = vec3<f32>(1.00, 0.56, 0.10) * (iso_s.sigma * 0.95 * fresnel);

            let surf = ambient + direct + subsurface + specular + rim_glow + veins + sig_rim;
            let iso_alpha: f32 = 0.96;
            accum = accum + trans * surf * iso_alpha;
            trans = trans * (1.0 - iso_alpha);
            iso_hits = iso_hits + 1u;
        }
        prev_rho = samp.rho;
        prev_hit = 1.0;
        prev_t = t;
        t = t + dt_step;
    }

    var lit = accum + trans * bg;
    let wire = brick_wireframe_glow(ro, rd, first_hit_t + 2.0);
    lit = mix(lit, wire.rgb, wire.a);

    var mapped = draw_minimal_scale_bar(in.uv, aces_tonemap(lit));
    if (view.counts.z > 0u) {
        mapped = pow(mapped, vec3<f32>(1.0 / 2.2));
    }
    return vec4<f32>(mapped, 1.0);
}
