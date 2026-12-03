//! Hysteretic, delta-encoded symbolic [`FactStream`] grounding tracked entities, neutral
//! relations, identity lineage events, and fitted empirical coarse laws into deterministic
//! tick-stamped JSONL and Datalog streams.
//!
//! Zero external dependencies, 100% safe Rust, and `wasm32`-clean.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

use crate::config::{LineageEvent, StableConfig, StableConfigId};
use crate::graduation::GraduationMap;
use crate::program::KernelProgram;
use crate::relations::{RelationKind, RelationObservation};

/// Deadbands, hysteresis dwell times, and ring capacity governing [`FactStream`].
#[derive(Clone, Copy, Debug)]
pub struct HysteresisConfig {
    pub relation_enter_ticks: u64,
    pub relation_exit_ticks: u64,
    pub exit_strength_ratio: f64,
    pub entity_enter_ticks: u64,
    pub entity_pos_deadband: f64,
    pub entity_vel_deadband: f64,
    pub entity_mass_rel_deadband: f64,
    pub law_divergence_deadband: f64,
    pub max_ring_capacity: usize,
}

impl Default for HysteresisConfig {
    fn default() -> Self {
        Self {
            relation_enter_ticks: 2,
            relation_exit_ticks: 3,
            exit_strength_ratio: 0.75,
            entity_enter_ticks: 3,
            entity_pos_deadband: 0.50,
            entity_vel_deadband: 0.04,
            entity_mass_rel_deadband: 0.10,
            law_divergence_deadband: 0.02,
            max_ring_capacity: 4096,
        }
    }
}

/// One non-zero symbolic term extracted from a fitted coarse [`KernelProgram`].
#[derive(Clone, Debug, PartialEq)]
pub struct SparseLawTerm {
    pub term: String,
    pub coeff: f64,
}

/// One sequence- and tick-stamped record in [`FactStream`].
#[derive(Clone, Debug, PartialEq)]
pub struct FactRecord {
    pub seq: u64,
    pub tick: u64,
    pub payload: FactPayload,
}

/// Grounded symbolic fact payload emitted by [`FactStream`].
#[derive(Clone, Debug, PartialEq)]
pub enum FactPayload {
    EntityAssert {
        id: StableConfigId,
        octave: u8,
        centroid: [f64; 3],
        velocity: [f64; 3],
        mass: f64,
        radius: f64,
    },
    EntityUpdate {
        id: StableConfigId,
        octave: u8,
        centroid: [f64; 3],
        velocity: [f64; 3],
        mass: f64,
        radius: f64,
    },
    EntityRetract {
        id: StableConfigId,
        octave: u8,
    },
    RelationAssert {
        kind: RelationKind,
        subject: StableConfigId,
        object: StableConfigId,
        octave: u8,
        strength: f64,
    },
    RelationRetract {
        kind: RelationKind,
        subject: StableConfigId,
        object: StableConfigId,
        octave: u8,
    },
    Lineage(LineageEvent),
    LayerLawUpdated {
        octave: u8,
        active_term_count: usize,
        coarse_prediction_error: f64,
        operator_divergence: f64,
        terms: Vec<SparseLawTerm>,
    },
}

impl FactRecord {
    /// Formats this fact record as one deterministic JSONL line with fixed `%.6` floats
    /// (`-0.0` normalized to `0.000000`).
    pub fn to_json_line(&self) -> String {
        let mut s = String::new();
        let _ = write!(s, "{{\"seq\":{},\"tick\":{},", self.seq, self.tick);
        match &self.payload {
            FactPayload::EntityAssert {
                id,
                octave,
                centroid,
                velocity,
                mass,
                radius,
            } => {
                let _ = write!(
                    s,
                    "\"kind\":\"entity_assert\",\"octave\":{octave},\"id\":{},\"centroid\":[{},{},{}],\"velocity\":[{},{},{}],\"mass\":{},\"radius\":{}}}",
                    id.0,
                    fmt_f6(centroid[0]),
                    fmt_f6(centroid[1]),
                    fmt_f6(centroid[2]),
                    fmt_f6(velocity[0]),
                    fmt_f6(velocity[1]),
                    fmt_f6(velocity[2]),
                    fmt_f6(*mass),
                    fmt_f6(*radius),
                );
            }
            FactPayload::EntityUpdate {
                id,
                octave,
                centroid,
                velocity,
                mass,
                radius,
            } => {
                let _ = write!(
                    s,
                    "\"kind\":\"entity_update\",\"octave\":{octave},\"id\":{},\"centroid\":[{},{},{}],\"velocity\":[{},{},{}],\"mass\":{},\"radius\":{}}}",
                    id.0,
                    fmt_f6(centroid[0]),
                    fmt_f6(centroid[1]),
                    fmt_f6(centroid[2]),
                    fmt_f6(velocity[0]),
                    fmt_f6(velocity[1]),
                    fmt_f6(velocity[2]),
                    fmt_f6(*mass),
                    fmt_f6(*radius),
                );
            }
            FactPayload::EntityRetract { id, octave } => {
                let _ = write!(
                    s,
                    "\"kind\":\"entity_retract\",\"octave\":{octave},\"id\":{}}}",
                    id.0
                );
            }
            FactPayload::RelationAssert {
                kind,
                subject,
                object,
                octave,
                strength,
            } => {
                let _ = write!(
                    s,
                    "\"kind\":\"relation_assert\",\"rel\":\"{}\",\"octave\":{octave},\"subject\":{},\"object\":{},\"strength\":{}}}",
                    kind.as_str(),
                    subject.0,
                    object.0,
                    fmt_f6(*strength),
                );
            }
            FactPayload::RelationRetract {
                kind,
                subject,
                object,
                octave,
            } => {
                let _ = write!(
                    s,
                    "\"kind\":\"relation_retract\",\"rel\":\"{}\",\"octave\":{octave},\"subject\":{},\"object\":{}}}",
                    kind.as_str(),
                    subject.0,
                    object.0,
                );
            }
            FactPayload::Lineage(ev) => match ev {
                LineageEvent::Formed { id, octave } => {
                    let _ = write!(
                        s,
                        "\"kind\":\"lineage_formed\",\"octave\":{octave},\"id\":{}}}",
                        id.0
                    );
                }
                LineageEvent::Dissolved { id, octave } => {
                    let _ = write!(
                        s,
                        "\"kind\":\"lineage_dissolved\",\"octave\":{octave},\"id\":{}}}",
                        id.0
                    );
                }
                LineageEvent::Split {
                    parent,
                    children,
                    octave,
                } => {
                    let _ = write!(
                        s,
                        "\"kind\":\"lineage_split\",\"octave\":{octave},\"parent\":{},\"children\":[",
                        parent.0
                    );
                    write_id_list(&mut s, children);
                    s.push_str("]}");
                }
                LineageEvent::Merged {
                    parents,
                    child,
                    octave,
                } => {
                    let _ = write!(s, "\"kind\":\"lineage_merged\",\"octave\":{octave},\"parents\":[");
                    write_id_list(&mut s, parents);
                    let _ = write!(s, "],\"child\":{}}}", child.0);
                }
                LineageEvent::PerturbationResponse {
                    id,
                    octave,
                    recovered,
                    recovery_score,
                } => {
                    let _ = write!(
                        s,
                        "\"kind\":\"lineage_perturbation_response\",\"octave\":{octave},\"id\":{},\"recovered\":{recovered},\"recovery_score\":{}}}",
                        id.0,
                        fmt_f6(*recovery_score),
                    );
                }
            },
            FactPayload::LayerLawUpdated {
                octave,
                active_term_count,
                coarse_prediction_error,
                operator_divergence,
                terms,
            } => {
                let _ = write!(
                    s,
                    "\"kind\":\"layer_law_updated\",\"octave\":{octave},\"active_term_count\":{active_term_count},\"coarse_prediction_error\":{},\"operator_divergence\":{},\"terms\":[",
                    fmt_f6(*coarse_prediction_error),
                    fmt_f6(*operator_divergence),
                );
                for (idx, t) in terms.iter().enumerate() {
                    if idx > 0 {
                        s.push(',');
                    }
                    let _ = write!(
                        s,
                        "{{\"term\":\"{}\",\"coeff\":{}}}",
                        t.term,
                        fmt_f6(t.coeff)
                    );
                }
                s.push_str("]}");
            }
        }
        s
    }

    /// Formats this fact record as one deterministic lowercase snake_case Datalog atom ending in `.`.
    pub fn to_datalog_fact(&self) -> String {
        let mut s = String::new();
        match &self.payload {
            FactPayload::EntityAssert {
                id,
                octave,
                centroid,
                mass,
                ..
            } => {
                let _ = write!(
                    s,
                    "entity_assert({}, {octave}, {}, {}, {}, {}, {}).",
                    self.tick,
                    id.0,
                    fmt_f6(centroid[0]),
                    fmt_f6(centroid[1]),
                    fmt_f6(centroid[2]),
                    fmt_f6(*mass),
                );
            }
            FactPayload::EntityUpdate {
                id,
                octave,
                centroid,
                mass,
                ..
            } => {
                let _ = write!(
                    s,
                    "entity_update({}, {octave}, {}, {}, {}, {}, {}).",
                    self.tick,
                    id.0,
                    fmt_f6(centroid[0]),
                    fmt_f6(centroid[1]),
                    fmt_f6(centroid[2]),
                    fmt_f6(*mass),
                );
            }
            FactPayload::EntityRetract { id, octave } => {
                let _ = write!(s, "entity_retract({}, {octave}, {}).", self.tick, id.0);
            }
            FactPayload::RelationAssert {
                kind,
                subject,
                object,
                octave,
                strength,
            } => {
                let _ = write!(
                    s,
                    "relation_assert({}, {octave}, {}, {}, {}, {}).",
                    self.tick,
                    kind.as_str(),
                    subject.0,
                    object.0,
                    fmt_f6(*strength),
                );
            }
            FactPayload::RelationRetract {
                kind,
                subject,
                object,
                octave,
            } => {
                let _ = write!(
                    s,
                    "relation_retract({}, {octave}, {}, {}, {}).",
                    self.tick,
                    kind.as_str(),
                    subject.0,
                    object.0,
                );
            }
            FactPayload::Lineage(ev) => match ev {
                LineageEvent::Formed { id, octave } => {
                    let _ = write!(s, "lineage_formed({}, {octave}, {}).", self.tick, id.0);
                }
                LineageEvent::Dissolved { id, octave } => {
                    let _ = write!(s, "lineage_dissolved({}, {octave}, {}).", self.tick, id.0);
                }
                LineageEvent::Split {
                    parent,
                    children,
                    octave,
                } => {
                    let _ = write!(s, "lineage_split({}, {octave}, {}, [", self.tick, parent.0);
                    write_id_list_spaced(&mut s, children);
                    s.push_str("]).");
                }
                LineageEvent::Merged {
                    parents,
                    child,
                    octave,
                } => {
                    let _ = write!(s, "lineage_merged({}, {octave}, [", self.tick);
                    write_id_list_spaced(&mut s, parents);
                    let _ = write!(s, "], {}).", child.0);
                }
                LineageEvent::PerturbationResponse {
                    id,
                    octave,
                    recovered,
                    recovery_score,
                } => {
                    let _ = write!(
                        s,
                        "lineage_perturbation_response({}, {octave}, {}, {recovered}, {}).",
                        self.tick,
                        id.0,
                        fmt_f6(*recovery_score),
                    );
                }
            },
            FactPayload::LayerLawUpdated {
                octave,
                active_term_count,
                coarse_prediction_error,
                operator_divergence,
                ..
            } => {
                let _ = write!(
                    s,
                    "layer_law_updated({}, {octave}, {active_term_count}, {}, {}).",
                    self.tick,
                    fmt_f6(*coarse_prediction_error),
                    fmt_f6(*operator_divergence),
                );
            }
        }
        s
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
struct RelationKey {
    octave: u8,
    kind: RelationKind,
    subject: StableConfigId,
    object: StableConfigId,
}

#[derive(Clone, Copy, Debug)]
struct EntitySnapshot {
    centroid: [f64; 3],
    velocity: [f64; 3],
    mass: f64,
    radius: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct RelationGateState {
    active: bool,
    candidate_ticks: u64,
    missing_ticks: u64,
    assert_strength: f64,
}

/// Append-only, bounded, hysteretic symbolic fact stream.
#[derive(Clone, Debug)]
pub struct FactStream {
    pub config: HysteresisConfig,
    next_seq: u64,
    ring: VecDeque<FactRecord>,
    active_entities: HashMap<(u8, StableConfigId), EntitySnapshot>,
    relation_gates: HashMap<RelationKey, RelationGateState>,
    last_layer_laws: HashMap<u8, (KernelProgram, usize)>,
}

impl Default for FactStream {
    fn default() -> Self {
        Self::new(HysteresisConfig::default())
    }
}

impl FactStream {
    pub fn new(config: HysteresisConfig) -> Self {
        Self {
            config,
            next_seq: 1,
            ring: VecDeque::with_capacity(config.max_ring_capacity.min(4096)),
            active_entities: HashMap::new(),
            relation_gates: HashMap::new(),
            last_layer_laws: HashMap::new(),
        }
    }

    /// Returns a read-only view of buffered records in oldest-first sequence order.
    pub fn records(&self) -> &VecDeque<FactRecord> {
        &self.ring
    }

    /// Drains all buffered records in oldest-first sequence order.
    pub fn drain(&mut self) -> Vec<FactRecord> {
        self.ring.drain(..).collect()
    }

    /// Formats all currently buffered records as newline-delimited JSONL.
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for rec in &self.ring {
            out.push_str(&rec.to_json_line());
            out.push('\n');
        }
        out
    }

    /// Formats all currently buffered records as newline-delimited Datalog facts.
    pub fn to_datalog(&self) -> String {
        let mut out = String::new();
        for rec in &self.ring {
            out.push_str(&rec.to_datalog_fact());
            out.push('\n');
        }
        out
    }

    fn push_record(&mut self, tick: u64, payload: FactPayload) {
        let seq = self.next_seq;
        self.next_seq += 1;
        let cap = self.config.max_ring_capacity.max(1);
        while self.ring.len() >= cap {
            self.ring.pop_front();
        }
        self.ring.push_back(FactRecord { seq, tick, payload });
    }

    /// Ingests one observation tick for `octave`, applying entity deadbands, lineage retirement,
    /// and enter/exit relation hysteresis.
    pub fn ingest_step(
        &mut self,
        tick: u64,
        octave: u8,
        configs: &[StableConfig],
        lineage: &[LineageEvent],
        relations: &[RelationObservation],
        elapsed_ticks: u64,
    ) {
        let dt_ticks = elapsed_ticks.max(1);

        // 1. Process lineage events, tracking retired entities and inherited children.
        let mut retired: Vec<(u8, StableConfigId)> = Vec::new();
        let mut inherited_assert: HashSet<(u8, StableConfigId)> = HashSet::new();

        for ev in lineage {
            match ev {
                LineageEvent::Dissolved { id, octave: oct } => {
                    retired.push((*oct, *id));
                }
                LineageEvent::Split {
                    parent,
                    children,
                    octave: oct,
                } => {
                    if self.active_entities.contains_key(&(*oct, *parent)) {
                        for &ch in children {
                            inherited_assert.insert((*oct, ch));
                        }
                    }
                    retired.push((*oct, *parent));
                }
                LineageEvent::Merged {
                    parents,
                    child,
                    octave: oct,
                } => {
                    if parents
                        .iter()
                        .any(|p| self.active_entities.contains_key(&(*oct, *p)))
                    {
                        inherited_assert.insert((*oct, *child));
                    }
                    for &p in parents {
                        retired.push((*oct, p));
                    }
                }
                LineageEvent::Formed { .. } | LineageEvent::PerturbationResponse { .. } => {}
            }
            self.push_record(tick, FactPayload::Lineage(ev.clone()));
        }

        retired.sort_unstable();
        retired.dedup();
        let mut retired_set: HashSet<(u8, StableConfigId)> = HashSet::new();
        for (oct, id) in retired {
            retired_set.insert((oct, id));
            if self.active_entities.remove(&(oct, id)).is_some() {
                self.push_record(tick, FactPayload::EntityRetract { id, octave: oct });
            }
        }

        // Immediately retract any active relation referencing a retired endpoint.
        if !retired_set.is_empty() {
            let mut to_retract: Vec<RelationKey> = self
                .relation_gates
                .keys()
                .copied()
                .filter(|k| {
                    let subj_ret = retired_set.contains(&(k.octave, k.subject));
                    let obj_oct = if k.kind == RelationKind::PartOf {
                        k.octave.saturating_add(1)
                    } else {
                        k.octave
                    };
                    let obj_ret = retired_set.contains(&(obj_oct, k.object));
                    subj_ret || obj_ret
                })
                .collect();
            to_retract.sort_unstable();
            for key in to_retract {
                if let Some(gate) = self.relation_gates.remove(&key)
                    && gate.active
                {
                    self.push_record(
                        tick,
                        FactPayload::RelationRetract {
                            kind: key.kind,
                            subject: key.subject,
                            object: key.object,
                            octave: key.octave,
                        },
                    );
                }
            }
        }

        // 2. Assert or delta-update tracked entities.
        let mut sorted_cfgs: Vec<&StableConfig> = configs.iter().collect();
        sorted_cfgs.sort_by_key(|c| c.id.0);
        for cfg in sorted_cfgs {
            let ekey = (octave, cfg.id);
            let snap = EntitySnapshot {
                centroid: cfg.centroid,
                velocity: cfg.centroid_velocity,
                mass: cfg.totals.density,
                radius: cfg.radius,
            };
            if let Some(prev) = self.active_entities.get(&ekey).copied() {
                let pos_d = vec3_dist(snap.centroid, prev.centroid);
                let vel_d = vec3_dist(snap.velocity, prev.velocity);
                let mass_rel = (snap.mass - prev.mass).abs() / prev.mass.max(1e-6);
                if pos_d >= self.config.entity_pos_deadband
                    || vel_d >= self.config.entity_vel_deadband
                    || mass_rel >= self.config.entity_mass_rel_deadband
                {
                    self.active_entities.insert(ekey, snap);
                    self.push_record(
                        tick,
                        FactPayload::EntityUpdate {
                            id: cfg.id,
                            octave,
                            centroid: snap.centroid,
                            velocity: snap.velocity,
                            mass: snap.mass,
                            radius: snap.radius,
                        },
                    );
                }
            } else if cfg.persistent_ticks >= self.config.entity_enter_ticks
                || inherited_assert.contains(&ekey)
            {
                self.active_entities.insert(ekey, snap);
                self.push_record(
                    tick,
                    FactPayload::EntityAssert {
                        id: cfg.id,
                        octave,
                        centroid: snap.centroid,
                        velocity: snap.velocity,
                        mass: snap.mass,
                        radius: snap.radius,
                    },
                );
            }
        }

        // 3. Apply enter/exit hysteresis to intra-octave relations.
        let mut observed_map: HashMap<RelationKey, f64> = HashMap::new();
        for obs in relations {
            if obs.octave != octave || obs.kind == RelationKind::PartOf {
                continue;
            }
            let key = RelationKey {
                octave: obs.octave,
                kind: obs.kind,
                subject: obs.subject,
                object: obs.object,
            };
            observed_map
                .entry(key)
                .and_modify(|s| *s = s.max(obs.strength))
                .or_insert(obs.strength);
        }

        self.step_relation_hysteresis(
            tick,
            &observed_map,
            dt_ticks,
            |k| k.octave == octave && k.kind != RelationKind::PartOf,
        );
    }

    /// Ingests cross-octave `PartOf` observations with the same enter/exit hysteresis guarantees.
    pub fn ingest_cross_octave(
        &mut self,
        tick: u64,
        part_of: &[RelationObservation],
        elapsed_ticks: u64,
    ) {
        let dt_ticks = elapsed_ticks.max(1);
        let mut observed_map: HashMap<RelationKey, f64> = HashMap::new();
        for obs in part_of {
            if obs.kind != RelationKind::PartOf {
                continue;
            }
            let key = RelationKey {
                octave: obs.octave,
                kind: obs.kind,
                subject: obs.subject,
                object: obs.object,
            };
            observed_map
                .entry(key)
                .and_modify(|s| *s = s.max(obs.strength))
                .or_insert(obs.strength);
        }

        self.step_relation_hysteresis(
            tick,
            &observed_map,
            dt_ticks,
            |k| k.kind == RelationKind::PartOf,
        );
    }

    fn step_relation_hysteresis<F>(
        &mut self,
        tick: u64,
        observed_map: &HashMap<RelationKey, f64>,
        dt_ticks: u64,
        in_scope: F,
    ) where
        F: Fn(&RelationKey) -> bool,
    {
        let enter_req = self.config.relation_enter_ticks.max(1);
        let exit_req = self.config.relation_exit_ticks.max(1);
        let exit_ratio = self.config.exit_strength_ratio.clamp(0.0, 1.0);

        let mut obs_keys: Vec<RelationKey> = observed_map.keys().copied().collect();
        obs_keys.sort_unstable();
        for key in obs_keys {
            let strength = observed_map[&key];
            let mut retract_subband = false;
            {
                let gate = self.relation_gates.entry(key).or_default();
                if gate.active {
                    if strength >= gate.assert_strength * exit_ratio {
                        gate.missing_ticks = 0;
                    } else {
                        gate.missing_ticks = gate.missing_ticks.saturating_add(dt_ticks);
                        if gate.missing_ticks >= exit_req {
                            retract_subband = true;
                        }
                    }
                } else {
                    gate.candidate_ticks = gate.candidate_ticks.saturating_add(dt_ticks);
                    if gate.candidate_ticks >= enter_req {
                        gate.active = true;
                        gate.missing_ticks = 0;
                        gate.assert_strength = strength;
                        self.push_record(
                            tick,
                            FactPayload::RelationAssert {
                                kind: key.kind,
                                subject: key.subject,
                                object: key.object,
                                octave: key.octave,
                                strength,
                            },
                        );
                    }
                }
            }
            if retract_subband {
                self.relation_gates.remove(&key);
                self.push_record(
                    tick,
                    FactPayload::RelationRetract {
                        kind: key.kind,
                        subject: key.subject,
                        object: key.object,
                        octave: key.octave,
                    },
                );
            }
        }

        let mut absent_keys: Vec<RelationKey> = self
            .relation_gates
            .keys()
            .copied()
            .filter(|k| in_scope(k) && !observed_map.contains_key(k))
            .collect();
        absent_keys.sort_unstable();

        for key in absent_keys {
            let remove_and_retract = {
                let gate = self.relation_gates.get_mut(&key).expect("gate exists");
                if gate.active {
                    gate.missing_ticks = gate.missing_ticks.saturating_add(dt_ticks);
                    if gate.missing_ticks >= exit_req {
                        Some(true)
                    } else {
                        None
                    }
                } else {
                    // Candidate broke continuity: reset cleanly so alternating flicker never asserts.
                    Some(false)
                }
            };
            if let Some(was_active) = remove_and_retract {
                self.relation_gates.remove(&key);
                if was_active {
                    self.push_record(
                        tick,
                        FactPayload::RelationRetract {
                            kind: key.kind,
                            subject: key.subject,
                            object: key.object,
                            octave: key.octave,
                        },
                    );
                }
            }
        }
    }

    /// Emits `LayerLawUpdated` for a verified [`GraduationMap`] if its fitted coarse operator
    /// differs materially from the previously emitted law on `grad.target_layer`.
    pub fn notify_graduation(&mut self, tick: u64, grad: &GraduationMap) -> bool {
        self.notify_fitted_program(
            tick,
            grad.target_layer.0 as u8,
            &grad.derived_program,
            grad.coarse_prediction_error,
            grad.operator_divergence,
        )
    }

    /// Emits `LayerLawUpdated` for a fitted coarse [`KernelProgram`] on `octave`, suppressing
    /// duplicate notifications whose normalized operator delta is below `law_divergence_deadband`
    /// with identical `active_term_count`.
    pub fn notify_fitted_program(
        &mut self,
        tick: u64,
        octave: u8,
        program: &KernelProgram,
        coarse_prediction_error: f64,
        operator_divergence: f64,
    ) -> bool {
        let active_terms = program.active_term_count();
        if let Some((prev_prog, prev_count)) = self.last_layer_laws.get(&octave)
            && *prev_count == active_terms
            && program.operator_divergence(prev_prog) < self.config.law_divergence_deadband
        {
            return false;
        }

        let terms = extract_sparse_law_terms(program);
        self.last_layer_laws.insert(octave, (*program, active_terms));
        self.push_record(
            tick,
            FactPayload::LayerLawUpdated {
                octave,
                active_term_count: active_terms,
                coarse_prediction_error,
                operator_divergence,
                terms,
            },
        );
        true
    }
}

/// Extracts non-zero (`|coeff| > 1e-6`) named operator coefficients in fixed deterministic order.
fn extract_sparse_law_terms(p: &KernelProgram) -> Vec<SparseLawTerm> {
    const EPS: f64 = 1e-6;
    let mut terms = Vec::new();
    let mut push_if = |name: String, val: f64| {
        if val.abs() > EPS {
            terms.push(SparseLawTerm {
                term: name,
                coeff: val,
            });
        }
    };

    for (i, &v) in p.poly_tot.iter().enumerate() {
        push_if(format!("poly_tot_c{i}"), v);
    }
    for (c, &v) in p.poly_dev_lin.iter().enumerate() {
        push_if(format!("poly_dev_lin_{c}"), v);
    }
    for (c, &v) in p.poly_dev_cub.iter().enumerate() {
        push_if(format!("poly_dev_cub_{c}"), v);
    }
    push_if("stiff_tot".to_string(), p.stiff_tot);
    push_if("shell_core_repulsion".to_string(), p.shell_core_repulsion);
    push_if("shell_outer_ring".to_string(), p.shell_outer_ring);
    for (c, &v) in p.shell_outer_diag.iter().enumerate() {
        push_if(format!("shell_outer_diag_{c}"), v);
    }
    for (r, row) in p.cross_potential.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            push_if(format!("cross_potential_{r}_{c}"), val);
        }
    }
    for (r, row) in p.shell_mid_matrix.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            push_if(format!("shell_mid_{r}_{c}"), val);
        }
    }
    push_if("mobility".to_string(), p.mobility);
    push_if("propagation_speed".to_string(), p.propagation_speed);
    push_if("advection_coupling".to_string(), p.advection_coupling);
    for (r, row) in p.cross_advection.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            push_if(format!("cross_advection_{r}_{c}"), val);
        }
    }
    push_if("active_stress".to_string(), p.active_stress);
    push_if("yield_stress_coeff".to_string(), p.yield_stress_coeff);
    push_if("viscosity_coeff".to_string(), p.viscosity_coeff);
    push_if("anisotropy_coeff".to_string(), p.anisotropy_coeff);
    push_if("admittance_coupling".to_string(), p.admittance_coupling);
    push_if("transport_rate".to_string(), p.transport_rate);
    push_if("phase_coupling".to_string(), p.phase_coupling);
    push_if("phi_in_rate".to_string(), p.phi_in_rate);
    push_if("dissipation_rate".to_string(), p.dissipation_rate);

    for (slot, rxn) in p.reactions.iter().enumerate() {
        if rxn.is_active() {
            push_if(
                format!("rxn_{slot}_{}_to_{}", rxn.src_ch, rxn.dst_ch),
                rxn.rate,
            );
        }
    }

    terms
}

#[inline]
fn fmt_f6(v: f64) -> String {
    let clean = if !v.is_finite() || v.abs() < 0.5e-6 {
        0.0
    } else {
        v
    };
    format!("{clean:.6}")
}

fn write_id_list(out: &mut String, ids: &[StableConfigId]) {
    for (idx, id) in ids.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}", id.0);
    }
}

fn write_id_list_spaced(out: &mut String, ids: &[StableConfigId]) {
    for (idx, id) in ids.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{}", id.0);
    }
}

#[inline]
fn vec3_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}
