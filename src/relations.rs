//! Zero-semantics topological, kinematic, conserved-flux, harmonic, and cross-octave mereological
//! relations evaluated over tracked [`StableConfig`] clusters on [`BrickPyramid`].
//!
//! All predicates are derived strictly from dimensionless geometry, velocity, antisymmetric
//! boundary flux, Kuramoto phase locking, and exact octant projection — zero hardcoded domain
//! heuristics and zero GPU hot-loop overhead.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::config::{StableConfig, StableConfigId};
use crate::primitive::LayerIndex;
use crate::pyramid::BrickPyramid;

/// Neutral structural, kinematic, conserved-transfer, and cross-octave relation predicates.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum RelationKind {
    InContact,
    Encloses,
    Approaching,
    Receding,
    CoMoving,
    Bonded,
    FluxExchange,
    PhaseLocked,
    PartOf,
}

impl RelationKind {
    /// Canonical lowercase snake_case predicate name for JSONL and Datalog formatting.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InContact => "in_contact",
            Self::Encloses => "encloses",
            Self::Approaching => "approaching",
            Self::Receding => "receding",
            Self::CoMoving => "co_moving",
            Self::Bonded => "bonded",
            Self::FluxExchange => "flux_exchange",
            Self::PhaseLocked => "phase_locked",
            Self::PartOf => "part_of",
        }
    }
}

/// Instantaneous grounded relation observation between two tracked configurations.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationObservation {
    pub kind: RelationKind,
    pub subject: StableConfigId,
    pub object: StableConfigId,
    pub octave: u8,
    pub strength: f64,
    pub support_count: u64,
}

/// Dimensionless thresholds and cost guards governing [`RelationAnalyzer`].
#[derive(Clone, Copy, Debug)]
pub struct RelationParams {
    pub min_enclosure_fraction: f64,
    pub max_enclosure_voxels: usize,
    pub max_interaction_gap: f64,
    pub min_radial_speed: f64,
    pub max_comoving_gap: f64,
    pub max_comoving_rel_speed: f64,
    pub min_comoving_ticks: u64,
    pub min_bonded_ticks: u64,
    pub min_flux_exchange: f64,
    pub phase_window_samples: usize,
    pub min_phase_samples: usize,
    pub min_phase_lock_coherence: f64,
    pub min_part_of_fraction: f64,
}

impl Default for RelationParams {
    fn default() -> Self {
        Self {
            min_enclosure_fraction: 0.65,
            max_enclosure_voxels: 32_768,
            max_interaction_gap: 12.0,
            min_radial_speed: 0.03,
            max_comoving_gap: 3.0,
            max_comoving_rel_speed: 0.08,
            min_comoving_ticks: 4,
            min_bonded_ticks: 6,
            min_flux_exchange: 1.0e-5,
            phase_window_samples: 12,
            min_phase_samples: 6,
            min_phase_lock_coherence: 0.85,
            min_part_of_fraction: 0.50,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct PairHistory {
    comoving_ticks: u64,
    bonded_ticks: u64,
    phase_diffs: VecDeque<f64>,
    last_seen_epoch: u64,
}

#[derive(Clone, Copy)]
struct ClusterAabb {
    min: [i64; 3],
    max: [i64; 3],
}

impl ClusterAabb {
    fn from_sites(sites: &[[i64; 3]]) -> Self {
        let mut min = [i64::MAX; 3];
        let mut max = [i64::MIN; 3];
        for s in sites {
            for a in 0..3 {
                min[a] = min[a].min(s[a]);
                max[a] = max[a].max(s[a]);
            }
        }
        Self { min, max }
    }

    #[inline]
    fn contains_point_f64(&self, p: [f64; 3]) -> bool {
        p[0] >= self.min[0] as f64
            && p[0] <= self.max[0] as f64
            && p[1] >= self.min[1] as f64
            && p[1] <= self.max[1] as f64
            && p[2] >= self.min[2] as f64
            && p[2] <= self.max[2] as f64
    }

    #[inline]
    fn contains_site(&self, p: [i64; 3]) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
            && p[2] >= self.min[2]
            && p[2] <= self.max[2]
    }
}

struct EnclosureGrid {
    origin: [i64; 3],
    scale: i64,
    dims: [usize; 3],
    /// `0` = sealed interior cavity, `1` = outer barrier, `2` = exterior-reachable open space.
    voxels: Vec<u8>,
}

impl EnclosureGrid {
    fn build(outer_sites: &[[i64; 3]], aabb: ClusterAabb, max_voxels: usize) -> Self {
        let cap = max_voxels.max(27);
        let raw_dims = [
            (aabb.max[0] - aabb.min[0] + 3).max(3) as u128,
            (aabb.max[1] - aabb.min[1] + 3).max(3) as u128,
            (aabb.max[2] - aabb.min[2] + 3).max(3) as u128,
        ];
        let raw_vol = raw_dims[0] * raw_dims[1] * raw_dims[2];
        let mut scale = if raw_vol > cap as u128 {
            (((raw_vol as f64) / (cap as f64)).cbrt().ceil() as i64).max(2)
        } else {
            1_i64
        };

        let compute_dims = |s: i64| -> [usize; 3] {
            [
                ((aabb.max[0] - aabb.min[0]).div_euclid(s) + 3) as usize,
                ((aabb.max[1] - aabb.min[1]).div_euclid(s) + 3) as usize,
                ((aabb.max[2] - aabb.min[2]).div_euclid(s) + 3) as usize,
            ]
        };

        let mut dims = compute_dims(scale);
        while dims[0]
            .saturating_mul(dims[1])
            .saturating_mul(dims[2])
            > cap
        {
            scale += 1;
            dims = compute_dims(scale);
        }

        let total = dims[0] * dims[1] * dims[2];
        let mut voxels = vec![0_u8; total];
        let idx = |x: usize, y: usize, z: usize| -> usize { (z * dims[1] + y) * dims[0] + x };

        for &s in outer_sites {
            let gx = ((s[0] - aabb.min[0]).div_euclid(scale) + 1) as usize;
            let gy = ((s[1] - aabb.min[1]).div_euclid(scale) + 1) as usize;
            let gz = ((s[2] - aabb.min[2]).div_euclid(scale) + 1) as usize;
            if gx < dims[0] && gy < dims[1] && gz < dims[2] {
                voxels[idx(gx, gy, gz)] = 1;
            }
        }

        // 6-connected exterior BFS from guaranteed empty corner `(0, 0, 0)`.
        let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();
        if voxels[0] == 0 {
            voxels[0] = 2;
            queue.push_back((0, 0, 0));
        }
        while let Some((x, y, z)) = queue.pop_front() {
            if x > 0 {
                let ni = idx(x - 1, y, z);
                if voxels[ni] == 0 {
                    voxels[ni] = 2;
                    queue.push_back((x - 1, y, z));
                }
            }
            if x + 1 < dims[0] {
                let ni = idx(x + 1, y, z);
                if voxels[ni] == 0 {
                    voxels[ni] = 2;
                    queue.push_back((x + 1, y, z));
                }
            }
            if y > 0 {
                let ni = idx(x, y - 1, z);
                if voxels[ni] == 0 {
                    voxels[ni] = 2;
                    queue.push_back((x, y - 1, z));
                }
            }
            if y + 1 < dims[1] {
                let ni = idx(x, y + 1, z);
                if voxels[ni] == 0 {
                    voxels[ni] = 2;
                    queue.push_back((x, y + 1, z));
                }
            }
            if z > 0 {
                let ni = idx(x, y, z - 1);
                if voxels[ni] == 0 {
                    voxels[ni] = 2;
                    queue.push_back((x, y, z - 1));
                }
            }
            if z + 1 < dims[2] {
                let ni = idx(x, y, z + 1);
                if voxels[ni] == 0 {
                    voxels[ni] = 2;
                    queue.push_back((x, y, z + 1));
                }
            }
        }

        Self {
            origin: aabb.min,
            scale,
            dims,
            voxels,
        }
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.dims[1] + y) * self.dims[0] + x
    }

    fn score_site(&self, site: [i64; 3]) -> f64 {
        let gx_i = (site[0] - self.origin[0]).div_euclid(self.scale) + 1;
        let gy_i = (site[1] - self.origin[1]).div_euclid(self.scale) + 1;
        let gz_i = (site[2] - self.origin[2]).div_euclid(self.scale) + 1;
        if gx_i < 0
            || gy_i < 0
            || gz_i < 0
            || gx_i as usize >= self.dims[0]
            || gy_i as usize >= self.dims[1]
            || gz_i as usize >= self.dims[2]
        {
            return 0.0;
        }
        let (gx, gy, gz) = (gx_i as usize, gy_i as usize, gz_i as usize);
        let state = self.voxels[self.idx(gx, gy, gz)];
        if state == 0 {
            return 1.0;
        }
        if state == 1 {
            // Only possible under coarsening (`scale > 1`) when an inner site shares a coarse
            // voxel with the outer shell; treat as enclosed only if adjacent to a sealed cavity.
            if self.scale > 1 {
                let adj_cavity = (gx > 0 && self.voxels[self.idx(gx - 1, gy, gz)] == 0)
                    || (gx + 1 < self.dims[0] && self.voxels[self.idx(gx + 1, gy, gz)] == 0)
                    || (gy > 0 && self.voxels[self.idx(gx, gy - 1, gz)] == 0)
                    || (gy + 1 < self.dims[1] && self.voxels[self.idx(gx, gy + 1, gz)] == 0)
                    || (gz > 0 && self.voxels[self.idx(gx, gy, gz - 1)] == 0)
                    || (gz + 1 < self.dims[2] && self.voxels[self.idx(gx, gy, gz + 1)] == 0);
                if adj_cavity {
                    return 1.0;
                }
            }
            return 0.0;
        }

        // Vented open interior (`state == 2`): cast 6 axial rays (`±x, ±y, ±z`).
        let mut blocked = 0usize;
        if (0..gx).rev().any(|x| self.voxels[self.idx(x, gy, gz)] == 1) {
            blocked += 1;
        }
        if ((gx + 1)..self.dims[0]).any(|x| self.voxels[self.idx(x, gy, gz)] == 1) {
            blocked += 1;
        }
        if (0..gy).rev().any(|y| self.voxels[self.idx(gx, y, gz)] == 1) {
            blocked += 1;
        }
        if ((gy + 1)..self.dims[1]).any(|y| self.voxels[self.idx(gx, y, gz)] == 1) {
            blocked += 1;
        }
        if (0..gz).rev().any(|z| self.voxels[self.idx(gx, gy, z)] == 1) {
            blocked += 1;
        }
        if ((gz + 1)..self.dims[2]).any(|z| self.voxels[self.idx(gx, gy, z)] == 1) {
            blocked += 1;
        }

        if blocked >= 5 {
            blocked as f64 / 6.0
        } else {
            0.0
        }
    }
}

/// Stateful per-octave evaluator computing pairwise topological, kinematic, conserved-flux, and
/// phase-locking relations across tracked [`StableConfig`] clusters.
#[derive(Clone, Debug)]
pub struct RelationAnalyzer {
    pub params: RelationParams,
    pair_history: HashMap<(u8, StableConfigId, StableConfigId), PairHistory>,
    epoch: u64,
}

impl Default for RelationAnalyzer {
    fn default() -> Self {
        Self::new(RelationParams::default())
    }
}

impl RelationAnalyzer {
    pub fn new(params: RelationParams) -> Self {
        Self {
            params,
            pair_history: HashMap::new(),
            epoch: 0,
        }
    }

    /// Evaluates all intra-octave relations for `configs` at `layer` on `pyramid`, returning a
    /// deterministically ordered vector of [`RelationObservation`]s.
    pub fn evaluate_layer(
        &mut self,
        pyramid: &BrickPyramid,
        layer: LayerIndex,
        configs: &[StableConfig],
        elapsed_ticks: u64,
        dt: f64,
    ) -> Vec<RelationObservation> {
        let layer_u8 = layer.0 as u8;
        let dt_ticks = elapsed_ticks.max(1);
        self.epoch = self.epoch.wrapping_add(1);
        let cur_epoch = self.epoch;

        let active_ids: HashSet<StableConfigId> = configs.iter().map(|c| c.id).collect();
        let mut out: Vec<RelationObservation> = Vec::new();

        if configs.len() < 2 {
            self.prune_inactive(layer_u8, &active_ids);
            return out;
        }

        // 1. InContact & FluxExchange in O(sum |sites|).
        let total_sites: usize = configs.iter().map(|c| c.sites.len()).sum();
        let mut site_owner: HashMap<[i64; 3], usize> = HashMap::with_capacity(total_sites);
        for (idx, cfg) in configs.iter().enumerate() {
            for &xyz in &cfg.sites {
                site_owner.insert(xyz, idx);
            }
        }

        // Map canonical ordered `(low_idx, high_idx)` (with `configs[low].id < configs[high].id`)
        // to `(contact_faces, net_flux_low_to_high)`.
        let mut contact_map: HashMap<(StableConfigId, StableConfigId), (u64, f64, usize, usize)> =
            HashMap::new();
        const POS_DIRS: [[i64; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

        for (i, cfg) in configs.iter().enumerate() {
            for &xyz in &cfg.sites {
                for d in POS_DIRS {
                    let nb = [xyz[0] + d[0], xyz[1] + d[1], xyz[2] + d[2]];
                    let Some(&j) = site_owner.get(&nb) else {
                        continue;
                    };
                    if j == i {
                        continue;
                    }
                    let id_i = configs[i].id;
                    let id_j = configs[j].id;
                    let (low_id, high_id, low_idx, high_idx, low_xyz, high_xyz) = if id_i < id_j {
                        (id_i, id_j, i, j, xyz, nb)
                    } else {
                        (id_j, id_i, j, i, nb, xyz)
                    };
                    let flux = pyramid.directed_boundary_flux(layer_u8, low_xyz, high_xyz, dt);
                    let entry = contact_map
                        .entry((low_id, high_id))
                        .or_insert((0, 0.0, low_idx, high_idx));
                    entry.0 += 1;
                    entry.1 += flux;
                }
            }
        }

        let mut contact_pairs: HashSet<(StableConfigId, StableConfigId)> = HashSet::new();
        for (&(low_id, high_id), &(faces, j_ab, low_idx, high_idx)) in &contact_map {
            if faces == 0 {
                continue;
            }
            contact_pairs.insert((low_id, high_id));
            let min_sites = configs[low_idx]
                .sites
                .len()
                .min(configs[high_idx].sites.len())
                .max(1) as f64;
            let strength = (faces as f64 / min_sites).min(1.0);
            out.push(RelationObservation {
                kind: RelationKind::InContact,
                subject: low_id,
                object: high_id,
                octave: layer_u8,
                strength,
                support_count: faces,
            });
            if j_ab.abs() >= self.params.min_flux_exchange {
                let (donor, receiver) = if j_ab > 0.0 {
                    (low_id, high_id)
                } else {
                    (high_id, low_id)
                };
                out.push(RelationObservation {
                    kind: RelationKind::FluxExchange,
                    subject: donor,
                    object: receiver,
                    octave: layer_u8,
                    strength: j_ab.abs(),
                    support_count: faces,
                });
            }
        }

        // 2. Encloses(outer, inner): 3D exterior flood-fill + 5-of-6 cavity rays + voxel budget.
        let aabbs: Vec<ClusterAabb> = configs
            .iter()
            .map(|c| ClusterAabb::from_sites(&c.sites))
            .collect();
        let mut grid_cache: HashMap<usize, EnclosureGrid> = HashMap::new();

        for (oi, outer) in configs.iter().enumerate() {
            if outer.sites.len() < 8 {
                continue;
            }
            let outer_bb = aabbs[oi];
            for (ii, inner) in configs.iter().enumerate() {
                if oi == ii || inner.sites.is_empty() {
                    continue;
                }
                if !outer_bb.contains_point_f64(inner.centroid) {
                    continue;
                }
                let inside_bb = inner
                    .sites
                    .iter()
                    .filter(|&&s| outer_bb.contains_site(s))
                    .count();
                if inside_bb * 2 < inner.sites.len() {
                    continue;
                }
                let grid = grid_cache.entry(oi).or_insert_with(|| {
                    EnclosureGrid::build(&outer.sites, outer_bb, self.params.max_enclosure_voxels)
                });
                let mut score_sum = 0.0_f64;
                let mut enclosed_cnt = 0_u64;
                for &s in &inner.sites {
                    let sc = grid.score_site(s);
                    if sc > 0.0 {
                        score_sum += sc;
                        enclosed_cnt += 1;
                    }
                }
                let frac = score_sum / inner.sites.len() as f64;
                if frac >= self.params.min_enclosure_fraction {
                    out.push(RelationObservation {
                        kind: RelationKind::Encloses,
                        subject: outer.id,
                        object: inner.id,
                        octave: layer_u8,
                        strength: frac.clamp(0.0, 1.0),
                        support_count: enclosed_cnt,
                    });
                }
            }
        }

        // Precompute instantaneous mean cluster phase from `pyramid` for PhaseLocked.
        let mean_phases: Vec<f64> = configs
            .iter()
            .map(|cfg| {
                let mut sx = 0.0_f64;
                let mut sy = 0.0_f64;
                for &site in &cfg.sites {
                    let p = pyramid.get_cell(layer_u8, site).phase_rad();
                    let (sp, cp) = p.sin_cos();
                    sx += cp;
                    sy += sp;
                }
                sy.atan2(sx)
            })
            .collect();

        // 3, 4, 5. Approaching / Receding, CoMoving / Bonded, and PhaseLocked over unordered pairs.
        for i in 0..configs.len() {
            for j in (i + 1)..configs.len() {
                let (a_idx, b_idx) = if configs[i].id < configs[j].id {
                    (i, j)
                } else {
                    (j, i)
                };
                let a = &configs[a_idx];
                let b = &configs[b_idx];
                let dx = b.centroid[0] - a.centroid[0];
                let dy = b.centroid[1] - a.centroid[1];
                let dz = b.centroid[2] - a.centroid[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let surface_gap = (dist - a.radius - b.radius).max(0.0);

                let dvx = b.centroid_velocity[0] - a.centroid_velocity[0];
                let dvy = b.centroid_velocity[1] - a.centroid_velocity[1];
                let dvz = b.centroid_velocity[2] - a.centroid_velocity[2];
                let rel_speed = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();

                // Approaching / Receding.
                if dist > 1e-6
                    && surface_gap <= self.params.max_interaction_gap
                    && (a.persistent_ticks >= 2 || b.persistent_ticks >= 2)
                {
                    let v_rad = (dvx * dx + dvy * dy + dvz * dz) / dist;
                    if v_rad <= -self.params.min_radial_speed {
                        out.push(RelationObservation {
                            kind: RelationKind::Approaching,
                            subject: a.id,
                            object: b.id,
                            octave: layer_u8,
                            strength: -v_rad,
                            support_count: 1,
                        });
                    } else if v_rad >= self.params.min_radial_speed {
                        out.push(RelationObservation {
                            kind: RelationKind::Receding,
                            subject: a.id,
                            object: b.id,
                            octave: layer_u8,
                            strength: v_rad,
                            support_count: 1,
                        });
                    }
                }

                // CoMoving / Bonded & PhaseLocked stateful pair history.
                let key = (layer_u8, a.id, b.id);
                let in_contact = contact_pairs.contains(&(a.id, b.id));
                let comoving_now = a.persistent_ticks >= 2
                    && b.persistent_ticks >= 2
                    && surface_gap <= self.params.max_comoving_gap
                    && rel_speed <= self.params.max_comoving_rel_speed;
                let phase_eligible = a.internal_cycle_ticks < 1.0e6
                    && b.internal_cycle_ticks < 1.0e6
                    && a.phase_coherence >= 0.25
                    && b.phase_coherence >= 0.25
                    && surface_gap <= self.params.max_interaction_gap;

                let hist = self.pair_history.entry(key).or_default();
                hist.last_seen_epoch = cur_epoch;

                if comoving_now {
                    hist.comoving_ticks = hist.comoving_ticks.saturating_add(dt_ticks);
                    if in_contact {
                        hist.bonded_ticks = hist.bonded_ticks.saturating_add(dt_ticks);
                    } else {
                        hist.bonded_ticks = 0;
                    }
                } else {
                    hist.comoving_ticks = 0;
                    hist.bonded_ticks = 0;
                }

                let w_vel =
                    (1.0 - rel_speed / self.params.max_comoving_rel_speed.max(1e-6)).clamp(0.0, 1.0);
                if hist.comoving_ticks >= self.params.min_comoving_ticks {
                    out.push(RelationObservation {
                        kind: RelationKind::CoMoving,
                        subject: a.id,
                        object: b.id,
                        octave: layer_u8,
                        strength: w_vel,
                        support_count: hist.comoving_ticks,
                    });
                }
                if hist.bonded_ticks >= self.params.min_bonded_ticks {
                    out.push(RelationObservation {
                        kind: RelationKind::Bonded,
                        subject: a.id,
                        object: b.id,
                        octave: layer_u8,
                        strength: w_vel,
                        support_count: hist.bonded_ticks,
                    });
                }

                if phase_eligible {
                    let delta_phi = mean_phases[a_idx] - mean_phases[b_idx];
                    hist.phase_diffs.push_back(delta_phi);
                    let cap = self.params.phase_window_samples.max(1);
                    while hist.phase_diffs.len() > cap {
                        hist.phase_diffs.pop_front();
                    }
                    if hist.phase_diffs.len() >= self.params.min_phase_samples {
                        let mut re = 0.0_f64;
                        let mut im = 0.0_f64;
                        for &dphi in &hist.phase_diffs {
                            let (sd, cd) = dphi.sin_cos();
                            re += cd;
                            im += sd;
                        }
                        let len = hist.phase_diffs.len();
                        let r_ab = (re.hypot(im) / len as f64).clamp(0.0, 1.0);
                        if r_ab >= self.params.min_phase_lock_coherence {
                            out.push(RelationObservation {
                                kind: RelationKind::PhaseLocked,
                                subject: a.id,
                                object: b.id,
                                octave: layer_u8,
                                strength: r_ab,
                                support_count: len as u64,
                            });
                        }
                    }
                } else {
                    hist.phase_diffs.clear();
                }
            }
        }

        self.prune_inactive(layer_u8, &active_ids);
        out.sort_by(|a, b| {
            (a.octave, a.kind, a.subject, a.object).cmp(&(b.octave, b.kind, b.subject, b.object))
        });
        out
    }

    fn prune_inactive(&mut self, layer_u8: u8, active_ids: &HashSet<StableConfigId>) {
        let cur = self.epoch;
        self.pair_history.retain(|&(oct, a, b), hist| {
            if oct != layer_u8 {
                return true;
            }
            hist.last_seen_epoch == cur || (active_ids.contains(&a) && active_ids.contains(&b))
        });
    }
}

/// Evaluates cross-octave mereological `PartOf(fine_id, coarse_id)` relations by exact octant
/// projection (`[x.div_euclid(2), y.div_euclid(2), z.div_euclid(2)]`) from octave `k` to `k + 1`.
pub fn evaluate_cross_octave_part_of(
    fine_configs: &[StableConfig],
    coarse_configs: &[StableConfig],
    min_fraction: f64,
) -> Vec<RelationObservation> {
    let mut out = Vec::new();
    if fine_configs.is_empty() || coarse_configs.is_empty() {
        return out;
    }

    let coarse_layer = coarse_configs[0].layer;
    let mut coarse_site_map: HashMap<[i64; 3], StableConfigId> = HashMap::new();
    for c in coarse_configs {
        if c.layer != coarse_layer {
            continue;
        }
        for &site in &c.sites {
            coarse_site_map.insert(site, c.id);
        }
    }

    for fine in fine_configs {
        if fine.layer.0 + 1 != coarse_layer.0 || fine.sites.is_empty() {
            continue;
        }
        let mut counts: HashMap<StableConfigId, u64> = HashMap::new();
        for &site in &fine.sites {
            let parent_xyz = [
                site[0].div_euclid(2),
                site[1].div_euclid(2),
                site[2].div_euclid(2),
            ];
            if let Some(&cid) = coarse_site_map.get(&parent_xyz) {
                *counts.entry(cid).or_insert(0) += 1;
            }
        }
        let denom = fine.sites.len() as f64;
        for (cid, hits) in counts {
            let frac = hits as f64 / denom;
            if frac >= min_fraction {
                out.push(RelationObservation {
                    kind: RelationKind::PartOf,
                    subject: fine.id,
                    object: cid,
                    octave: fine.layer.0 as u8,
                    strength: frac.clamp(0.0, 1.0),
                    support_count: hits,
                });
            }
        }
    }

    out.sort_by(|a, b| {
        (a.octave, a.kind, a.subject, a.object).cmp(&(b.octave, b.kind, b.subject, b.object))
    });
    out
}
