//! Phasis: zero-dependency, zero-semantics multi-scale substrate simulation engine.
//!
//! Core contract (unified around unbounded `Z^3` [`BrickPyramid`]):
//! - [`primitive`]: shared `N_CHANNELS`, `LayerIndex`, `ConservedTotals`, and scale-uniform `LocalKernel`.
//! - [`program`]: composable conserved `KernelProgram` operators and mass-exact `StoichReaction` tables.
//! - [`pyramid`]: unbounded `Z^3` sparse `8^3` brick pyramid with exact `i64` quanta, bit-exact
//!   integer Haar `WaveletSigma`, Berger-Colella `FluxRegister` subcycling, and padded GPU export.
//! - [`seeding`]: kernel-driven 3-octave (`k = 0, 1, 2`) multiscale pyramid seeding.
//! - [`config`]: unsupervised detection and persistence tracking of `StableConfig(k)` across bricks.
//! - [`fitter`]: empirical SINDy-style STLSQ system identification deriving coarse `KernelProgram`s.
//! - [`graduation`]: verified `GraduationMap` (`G_k: StableConfig(k) -> octave k+1`), emergent
//!   coarse-field renormalization, and exact `WaveletSigma` downward reification.
//! - [`conformal`]: involuntary scale-only conformal loop closure (`k_max -> 0`) carrying only
//!   dimensionless surviving harmonic ratios.
//! - [`lens`]: neutral moving `ObserverWindow`, conservation-safe `PerturbationPort`, and
//!   coherent-host `ActuationPort` on [`BrickPyramid`].
//! - [`cartridge`]: offline ruleset evaluation rejecting soup/freeze and `PHASIS_CARTRIDGE_V3`
//!   text serialization (backwards-compatible with `V1`/`V2`).
//! - [`search`]: local MAP-Elites quality-diversity rule search over [`KernelProgram`]s.
//! - [`telemetry`]: zero-sum `ImpulsePhaseSpec` injection oracle, conserved boundary flux, and 64-byte `HarmonicStats`.
//! - [`relations`]: zero-semantics topological, kinematic, flux, harmonic, and cross-octave `PartOf` relations.
//! - [`facts`]: hysteretic, delta-encoded `FactStream` with deterministic JSONL and Datalog formatting.

pub mod cartridge;
pub mod config;
pub mod conformal;
pub mod facts;
pub mod fitter;
pub mod graduation;
pub mod lens;
pub mod primitive;
pub mod program;
pub mod pyramid;
pub mod relations;
pub mod search;
pub mod seeding;
pub mod telemetry;

pub use cartridge::{
    evaluate_ruleset, evaluate_ruleset_program, CartridgeParseError, CartridgeRegime,
    RulesetCartridge, RulesetConstraint, RulesetEvaluation,
};
pub use config::{ConfigTracker, DetectionParams, LineageEvent, StableConfig, StableConfigId};
pub use conformal::{
    attempt_conformal_wrap, ConformalWrapError, ConformalWrapEvent, HarmonicSpectrum,
    HARMONIC_BANDS,
};
pub use facts::{FactPayload, FactRecord, FactStream, HysteresisConfig, SparseLawTerm};
pub use fitter::{fit_coarse_program, BASIS_COLS};
pub use graduation::{
    EffectivePrimitive, GraduationError, GraduationMap, CONSERVATION_EPS,
    MAX_COARSE_PREDICTION_ERROR, MIN_PERSISTENCE_RATIO,
};
pub use lens::{
    observe_window, ActuationPort, ActuationReceipt, ActuationVerb, LensError, ObserverWindow,
    PerturbationPort, PerturbationReceipt, ShedFragment, VariancePerturbation, WindowObservation,
    MAX_ATTENTION_SPAN_LAYERS, MAX_VARIANCE_TILT, MIN_ATTENTION_SPAN_LAYERS, MIN_HOST_COHERENCE,
};
pub use primitive::{ConservedTotals, LayerIndex, LocalKernel, N_CHANNELS};
pub use program::{KernelProgram, StoichReaction, MAX_REACTIONS, NO_CHANNEL};
pub use pyramid::{
    graduate_octant, morton_code_64, octant_baseline, reify_octant, vacuum_brick, vacuum_cell,
    Brick, BrickFrustumDescriptor, BrickKey, BrickPyramid, CellQuanta, CellQuantaDelta,
    EnergyLedger, FluxRegister, FluxRegisterKey, MortonBuildHasher, MortonHasher, WaveletSigma,
    WorldAnomaly, BRICK_CELLS, BRICK_DIM, QUANTA_SCALE, VAC_CH_QUANTA_K0, VAC_ENERGY_QUANTA_K0,
};
pub use relations::{
    evaluate_cross_octave_part_of, RelationAnalyzer, RelationKind, RelationObservation,
    RelationParams,
};
pub use search::{
    certify_dynamic_candidate, certify_tracked_candidate, default_seed_programs,
    evaluate_program_with_descriptors, extract_behavior_descriptors, measure_structural_complexity,
    run_map_elites, ArchiveEntry, BehaviorDescriptors, MapElitesArchive, ARCHIVE_COMPLEXITY_BINS,
    ARCHIVE_MOTILITY_BINS, ARCHIVE_MOTILITY_MAX,
};
pub use seeding::seed_multiscale_pyramid;
pub use telemetry::{
    verify_attractor_stability, AttractorStabilityReport, HarmonicStats, ImpulsePhaseSpec,
    HARMONIC_STATS_BYTES, MIN_ATTRACTOR_RECOVERY,
};
