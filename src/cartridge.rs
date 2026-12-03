//! Neutral ruleset-search and cartridge verification interface.
//!
//! External search engines evaluate candidate `LocalKernel` or composable `KernelProgram`
//! rulesets against objective dynamical constraints (rejecting uniform soup and static freeze)
//! and package verified multi-layer graduation ladders as data-only `RulesetCartridge`s with
//! zero-dependency deterministic text serialization (`PHASIS_CARTRIDGE_V3`, backwards-compatible
//! with `V2` and `V1`).

use std::fmt::{self, Write as _};

use crate::config::{ConfigTracker, DetectionParams};
use crate::graduation::{GraduationError, GraduationMap, MIN_PERSISTENCE_RATIO};
use crate::primitive::{LayerIndex, LocalKernel, N_CHANNELS};
use crate::program::{KernelProgram, StoichReaction, MAX_REACTIONS};
use crate::pyramid::BrickPyramid;

const CARTRIDGE_HEADER_V1: &str = "PHASIS_CARTRIDGE_V1";
const CARTRIDGE_HEADER_V2: &str = "PHASIS_CARTRIDGE_V2";
const CARTRIDGE_HEADER_V3: &str = "PHASIS_CARTRIDGE_V3";

/// Dynamical outcome classification for a candidate ruleset.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CartridgeRegime {
    UniformSoup,
    StaticFreeze,
    Graduable,
}

/// Constraints used by an offline ruleset oracle to screen candidate `P_0` / `K_0` rulesets on
/// [`BrickPyramid`].
#[derive(Clone, Copy, Debug)]
pub struct RulesetConstraint {
    /// Brick grid extent (`[2, 2, 2]` = `16^3` fine cells mapping 1-to-1 onto 1 parent brick).
    pub probe_brick_extent: [i64; 3],
    pub warmup_steps: usize,
    pub observe_steps: usize,
    pub verify_steps: usize,
    pub dt: f64,
    pub min_activity_delta: f64,
    pub min_density_variance: f64,
}

impl Default for RulesetConstraint {
    fn default() -> Self {
        Self {
            probe_brick_extent: [2, 2, 2],
            warmup_steps: 35,
            observe_steps: 150,
            verify_steps: 4,
            dt: 1.0,
            min_activity_delta: 1e-6,
            min_density_variance: 1e-3,
        }
    }
}

/// Quantitative report produced when screening a candidate ruleset.
#[derive(Clone, Debug)]
pub struct RulesetEvaluation {
    pub regime: CartridgeRegime,
    pub peak_activity: f64,
    pub final_variance: f64,
    pub stable_config_count: usize,
    pub graduation_result: Result<(f64, f64), GraduationError>,
}

/// Errors returned loudly when parsing a `RulesetCartridge` text document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CartridgeParseError {
    InvalidHeader,
    MalformedLine { line: usize },
    UnknownKey { line: usize, key: String },
    MissingField(&'static str),
    InvalidValue { line: usize, key: String },
    LayerCountMismatch { expected: usize, found: usize },
}

impl fmt::Display for CartridgeParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => {
                write!(
                    f,
                    "expected header `{CARTRIDGE_HEADER_V3}`, `{CARTRIDGE_HEADER_V2}`, or `{CARTRIDGE_HEADER_V1}`"
                )
            }
            Self::MalformedLine { line } => write!(f, "malformed line {line}"),
            Self::UnknownKey { line, key } => write!(f, "unknown key `{key}` at line {line}"),
            Self::MissingField(field) => write!(f, "missing required field `{field}`"),
            Self::InvalidValue { line, key } => {
                write!(f, "invalid value for `{key}` at line {line}")
            }
            Self::LayerCountMismatch { expected, found } => {
                write!(f, "layer count mismatch: expected {expected}, found {found}")
            }
        }
    }
}

impl std::error::Error for CartridgeParseError {}

/// Verified data cartridge packaging a screened base ruleset and its multi-layer graduation
/// programs and kernel summaries.
#[derive(Clone, Debug, PartialEq)]
pub struct RulesetCartridge {
    pub seed: u64,
    pub base_kernel: LocalKernel,
    pub layer_kernels: Vec<LocalKernel>,
    pub layer_programs: Vec<KernelProgram>,
    pub coarse_factor: usize,
    pub verified_persistence_ratio: f64,
    pub verified_coarse_error: f64,
    pub operator_divergence: f64,
    pub active_term_count: usize,
}

impl RulesetCartridge {
    /// Serializes the cartridge to deterministic `PHASIS_CARTRIDGE_V3` plain text with bit-exact
    /// floating-point round-trip (via Rust standard Display).
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "{CARTRIDGE_HEADER_V3}");
        let _ = writeln!(out, "seed = {}", self.seed);
        let _ = writeln!(out, "coarse_factor = {}", self.coarse_factor);
        let _ = writeln!(
            out,
            "verified_persistence_ratio = {}",
            self.verified_persistence_ratio
        );
        let _ = writeln!(
            out,
            "verified_coarse_error = {}",
            self.verified_coarse_error
        );
        let _ = writeln!(out, "operator_divergence = {}", self.operator_divergence);
        let _ = writeln!(out, "active_term_count = {}", self.active_term_count);
        let _ = writeln!(out, "layer_count = {}", self.layer_kernels.len());
        let _ = writeln!(out, "program_count = {}", self.layer_programs.len());
        let _ = writeln!(out);
        write_kernel_section(&mut out, "base_kernel", &self.base_kernel);
        for (idx, kernel) in self.layer_kernels.iter().enumerate() {
            let _ = writeln!(out);
            let title = format!("layer_kernel.{idx}");
            write_kernel_section(&mut out, &title, kernel);
        }
        for (idx, prog) in self.layer_programs.iter().enumerate() {
            let _ = writeln!(out);
            let title = format!("program.{idx}");
            write_program_section(&mut out, &title, prog);
        }
        out
    }

    /// Parses a cartridge from `PHASIS_CARTRIDGE_V3`, `PHASIS_CARTRIDGE_V2`, or
    /// `PHASIS_CARTRIDGE_V1` plain text.
    pub fn from_text(s: &str) -> Result<Self, CartridgeParseError> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Section {
            Top,
            BaseKernel,
            LayerKernel(usize),
            Program(usize),
        }

        let mut version: Option<u8> = None;
        let mut section = Section::Top;

        let mut seed: Option<u64> = None;
        let mut coarse_factor: Option<usize> = None;
        let mut verified_persistence_ratio: Option<f64> = None;
        let mut verified_coarse_error: Option<f64> = None;
        let mut operator_divergence: Option<f64> = None;
        let mut active_term_count: Option<usize> = None;
        let mut layer_count: Option<usize> = None;
        let mut program_count: Option<usize> = None;

        let mut base_builder: Option<KernelBuilder> = None;
        let mut layer_builders: Vec<(usize, KernelBuilder)> = Vec::new();
        let mut prog_builders: Vec<(usize, ProgramBuilder)> = Vec::new();

        for (raw_idx, raw_line) in s.lines().enumerate() {
            let line_no = raw_idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }

            if version.is_none() {
                if trimmed == CARTRIDGE_HEADER_V3 {
                    version = Some(3);
                    continue;
                } else if trimmed == CARTRIDGE_HEADER_V2 {
                    version = Some(2);
                    continue;
                } else if trimmed == CARTRIDGE_HEADER_V1 {
                    version = Some(1);
                    continue;
                } else {
                    return Err(CartridgeParseError::InvalidHeader);
                }
            }

            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                let name = &trimmed[1..trimmed.len() - 1];
                if name == "base_kernel" {
                    if base_builder.is_some() {
                        return Err(CartridgeParseError::MalformedLine { line: line_no });
                    }
                    base_builder = Some(KernelBuilder::default());
                    section = Section::BaseKernel;
                } else if let Some(rest) = name.strip_prefix("layer_kernel.") {
                    let idx: usize = rest
                        .parse()
                        .map_err(|_| CartridgeParseError::MalformedLine { line: line_no })?;
                    if layer_builders.iter().any(|(existing, _)| *existing == idx) {
                        return Err(CartridgeParseError::MalformedLine { line: line_no });
                    }
                    layer_builders.push((idx, KernelBuilder::default()));
                    section = Section::LayerKernel(layer_builders.len() - 1);
                } else if let Some(rest) = name.strip_prefix("program.") {
                    let idx: usize = rest
                        .parse()
                        .map_err(|_| CartridgeParseError::MalformedLine { line: line_no })?;
                    if prog_builders.iter().any(|(existing, _)| *existing == idx) {
                        return Err(CartridgeParseError::MalformedLine { line: line_no });
                    }
                    prog_builders.push((idx, ProgramBuilder::default()));
                    section = Section::Program(prog_builders.len() - 1);
                } else {
                    return Err(CartridgeParseError::MalformedLine { line: line_no });
                }
                continue;
            }

            let Some((raw_key, raw_val)) = trimmed.split_once('=') else {
                return Err(CartridgeParseError::MalformedLine { line: line_no });
            };
            let key = raw_key.trim();
            let val = raw_val.trim();
            if key.is_empty() || val.is_empty() {
                return Err(CartridgeParseError::MalformedLine { line: line_no });
            }

            match section {
                Section::Top => match key {
                    "seed" => {
                        seed = Some(val.parse::<u64>().map_err(|_| {
                            CartridgeParseError::InvalidValue {
                                line: line_no,
                                key: key.to_string(),
                            }
                        })?);
                    }
                    "coarse_factor" => {
                        coarse_factor = Some(val.parse::<usize>().map_err(|_| {
                            CartridgeParseError::InvalidValue {
                                line: line_no,
                                key: key.to_string(),
                            }
                        })?);
                    }
                    "verified_persistence_ratio" => {
                        verified_persistence_ratio = Some(parse_finite_f64(val, line_no, key)?);
                    }
                    "verified_coarse_error" => {
                        verified_coarse_error = Some(parse_finite_f64(val, line_no, key)?);
                    }
                    "operator_divergence" => {
                        operator_divergence = Some(parse_finite_f64(val, line_no, key)?);
                    }
                    "active_term_count" => {
                        active_term_count = Some(val.parse::<usize>().map_err(|_| {
                            CartridgeParseError::InvalidValue {
                                line: line_no,
                                key: key.to_string(),
                            }
                        })?);
                    }
                    "layer_count" => {
                        layer_count = Some(val.parse::<usize>().map_err(|_| {
                            CartridgeParseError::InvalidValue {
                                line: line_no,
                                key: key.to_string(),
                            }
                        })?);
                    }
                    "program_count" => {
                        program_count = Some(val.parse::<usize>().map_err(|_| {
                            CartridgeParseError::InvalidValue {
                                line: line_no,
                                key: key.to_string(),
                            }
                        })?);
                    }
                    _ => {
                        return Err(CartridgeParseError::UnknownKey {
                            line: line_no,
                            key: key.to_string(),
                        });
                    }
                },
                Section::BaseKernel => {
                    let builder = base_builder
                        .as_mut()
                        .expect("BaseKernel section always initializes builder");
                    builder.set_field(key, val, line_no)?;
                }
                Section::LayerKernel(slot) => {
                    layer_builders[slot].1.set_field(key, val, line_no)?;
                }
                Section::Program(slot) => {
                    prog_builders[slot].1.set_field(key, val, line_no)?;
                }
            }
        }

        let Some(ver) = version else {
            return Err(CartridgeParseError::InvalidHeader);
        };
        let require_v2 = ver >= 2;
        let require_v3 = ver >= 3;

        let seed = seed.ok_or(CartridgeParseError::MissingField("seed"))?;
        let coarse_factor =
            coarse_factor.ok_or(CartridgeParseError::MissingField("coarse_factor"))?;
        let verified_persistence_ratio = verified_persistence_ratio.ok_or(
            CartridgeParseError::MissingField("verified_persistence_ratio"),
        )?;
        let verified_coarse_error = verified_coarse_error
            .ok_or(CartridgeParseError::MissingField("verified_coarse_error"))?;
        let expected_layers =
            layer_count.ok_or(CartridgeParseError::MissingField("layer_count"))?;

        let base_kernel = base_builder
            .ok_or(CartridgeParseError::MissingField("base_kernel"))?
            .finish(require_v2)?;

        if layer_builders.len() != expected_layers {
            return Err(CartridgeParseError::LayerCountMismatch {
                expected: expected_layers,
                found: layer_builders.len(),
            });
        }

        layer_builders.sort_by_key(|(idx, _)| *idx);
        let mut layer_kernels = Vec::with_capacity(expected_layers);
        for (expected_idx, (actual_idx, builder)) in layer_builders.into_iter().enumerate() {
            if actual_idx != expected_idx {
                return Err(CartridgeParseError::LayerCountMismatch {
                    expected: expected_layers,
                    found: actual_idx,
                });
            }
            layer_kernels.push(builder.finish(require_v2)?);
        }

        let layer_programs = if require_v3 {
            let expected_progs =
                program_count.ok_or(CartridgeParseError::MissingField("program_count"))?;
            if prog_builders.len() != expected_progs {
                return Err(CartridgeParseError::LayerCountMismatch {
                    expected: expected_progs,
                    found: prog_builders.len(),
                });
            }
            prog_builders.sort_by_key(|(idx, _)| *idx);
            let mut progs = Vec::with_capacity(expected_progs);
            for (expected_idx, (actual_idx, builder)) in prog_builders.into_iter().enumerate() {
                if actual_idx != expected_idx {
                    return Err(CartridgeParseError::LayerCountMismatch {
                        expected: expected_progs,
                        found: actual_idx,
                    });
                }
                progs.push(builder.finish()?);
            }
            progs
        } else {
            layer_kernels
                .iter()
                .map(KernelProgram::from_kernel)
                .collect()
        };

        let operator_divergence = if require_v3 {
            operator_divergence.ok_or(CartridgeParseError::MissingField("operator_divergence"))?
        } else {
            0.0
        };
        let active_term_count = if require_v3 {
            active_term_count.ok_or(CartridgeParseError::MissingField("active_term_count"))?
        } else {
            layer_programs
                .last()
                .map_or(0, KernelProgram::active_term_count)
        };

        Ok(Self {
            seed,
            base_kernel,
            layer_kernels,
            layer_programs,
            coarse_factor,
            verified_persistence_ratio,
            verified_coarse_error,
            operator_divergence,
            active_term_count,
        })
    }
}

fn write_kernel_section(out: &mut String, title: &str, k: &LocalKernel) {
    let _ = writeln!(out, "[{title}]");
    let _ = writeln!(out, "propagation_speed = {}", k.propagation_speed);
    let _ = writeln!(out, "mobility = {}", k.mobility);
    let _ = writeln!(out, "cohesion = {}", k.cohesion);
    let _ = writeln!(out, "interface_stiffness = {}", k.interface_stiffness);
    let _ = writeln!(out, "transport_rate = {}", k.transport_rate);
    let _ = writeln!(out, "phase_coupling = {}", k.phase_coupling);
    let _ = writeln!(out, "variance_dissipation = {}", k.variance_dissipation);
    let _ = writeln!(out, "advection_coupling = {}", k.advection_coupling);
    let _ = writeln!(out, "active_stress = {}", k.active_stress);
    write_vec4(out, "channel_mobility_scale", &k.channel_mobility_scale);
    write_vec4(out, "channel_cohesion", &k.channel_cohesion);
    write_vec4(out, "channel_stiffness_scale", &k.channel_stiffness_scale);
    for r in 0..N_CHANNELS {
        let key = format!("cross_potential_row{r}");
        write_vec4(out, &key, &k.cross_potential[r]);
    }
    for r in 0..N_CHANNELS {
        let key = format!("cross_advection_row{r}");
        write_vec4(out, &key, &k.cross_advection[r]);
    }
    let _ = writeln!(out, "yield_stress_coeff = {}", k.yield_stress_coeff);
    let _ = writeln!(out, "viscosity_coeff = {}", k.viscosity_coeff);
    let _ = writeln!(out, "admittance_coupling = {}", k.admittance_coupling);
    let _ = writeln!(out, "shell_core_repulsion = {}", k.shell_core_repulsion);
    for r in 0..N_CHANNELS {
        let key = format!("shell_mid_matrix_row{r}");
        write_vec4(out, &key, &k.shell_mid_matrix[r]);
    }
    let _ = writeln!(out, "shell_outer_ring = {}", k.shell_outer_ring);
    let _ = writeln!(out, "stoichiometry_rate = {}", k.stoichiometry_rate);
    let _ = writeln!(out, "phi_in_rate = {}", k.phi_in_rate);
    let _ = writeln!(out, "dissipation_rate = {}", k.dissipation_rate);
    let _ = writeln!(out, "refractory_rate = {}", k.refractory_rate);
    let _ = writeln!(out, "anisotropy_coeff = {}", k.anisotropy_coeff);
}

fn write_program_section(out: &mut String, title: &str, p: &KernelProgram) {
    let _ = writeln!(out, "[{title}]");
    write_vec4(out, "poly_tot", &p.poly_tot);
    write_vec4(out, "poly_dev_lin", &p.poly_dev_lin);
    write_vec4(out, "poly_dev_cub", &p.poly_dev_cub);
    let _ = writeln!(out, "stiff_tot = {}", p.stiff_tot);
    write_vec4(out, "channel_stiffness_scale", &p.channel_stiffness_scale);
    let _ = writeln!(out, "shell_core_repulsion = {}", p.shell_core_repulsion);
    for r in 0..N_CHANNELS {
        let key = format!("cross_potential_row{r}");
        write_vec4(out, &key, &p.cross_potential[r]);
    }
    for r in 0..N_CHANNELS {
        let key = format!("shell_mid_matrix_row{r}");
        write_vec4(out, &key, &p.shell_mid_matrix[r]);
    }
    let _ = writeln!(out, "shell_outer_ring = {}", p.shell_outer_ring);
    write_vec4(out, "shell_outer_diag", &p.shell_outer_diag);
    let _ = writeln!(out, "propagation_speed = {}", p.propagation_speed);
    let _ = writeln!(out, "mobility = {}", p.mobility);
    write_vec4(out, "channel_mobility_scale", &p.channel_mobility_scale);
    let _ = writeln!(out, "advection_coupling = {}", p.advection_coupling);
    for r in 0..N_CHANNELS {
        let key = format!("cross_advection_row{r}");
        write_vec4(out, &key, &p.cross_advection[r]);
    }
    let _ = writeln!(out, "active_stress = {}", p.active_stress);
    let _ = writeln!(out, "osmotic_threshold = {}", p.osmotic_threshold);
    let _ = writeln!(out, "yield_stress_coeff = {}", p.yield_stress_coeff);
    let _ = writeln!(out, "viscosity_coeff = {}", p.viscosity_coeff);
    let _ = writeln!(out, "anisotropy_coeff = {}", p.anisotropy_coeff);
    let _ = writeln!(out, "admittance_coupling = {}", p.admittance_coupling);
    let _ = writeln!(out, "transport_rate = {}", p.transport_rate);
    let _ = writeln!(out, "phase_coupling = {}", p.phase_coupling);
    let _ = writeln!(out, "variance_dissipation = {}", p.variance_dissipation);
    let _ = writeln!(out, "phi_in_rate = {}", p.phi_in_rate);
    let _ = writeln!(out, "dissipation_rate = {}", p.dissipation_rate);
    for (idx, rxn) in p.reactions.iter().enumerate() {
        let _ = writeln!(
            out,
            "reaction_{idx} = {}, {}, {}, {}, {}, {}, {}, {}",
            rxn.src_ch,
            rxn.dst_ch,
            rxn.catalyst_ch,
            rxn.inhibitor_ch,
            rxn.gate_mode,
            rxn.rate,
            rxn.cat_threshold,
            rxn.inh_threshold
        );
    }
}

fn write_vec4(out: &mut String, key: &str, v: &[f64; N_CHANNELS]) {
    let _ = writeln!(out, "{key} = {}, {}, {}, {}", v[0], v[1], v[2], v[3]);
}

fn parse_finite_f64(raw: &str, line: usize, key: &str) -> Result<f64, CartridgeParseError> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| CartridgeParseError::InvalidValue {
            line,
            key: key.to_string(),
        })?;
    if !v.is_finite() {
        return Err(CartridgeParseError::InvalidValue {
            line,
            key: key.to_string(),
        });
    }
    Ok(v)
}

fn parse_u8(raw: &str, line: usize, key: &str) -> Result<u8, CartridgeParseError> {
    raw.parse::<u8>()
        .map_err(|_| CartridgeParseError::InvalidValue {
            line,
            key: key.to_string(),
        })
}

fn parse_vec4(raw: &str, line: usize, key: &str) -> Result<[f64; N_CHANNELS], CartridgeParseError> {
    let mut parts = raw.split(',');
    let mut out = [0.0_f64; N_CHANNELS];
    for slot in &mut out {
        let Some(tok) = parts.next() else {
            return Err(CartridgeParseError::InvalidValue {
                line,
                key: key.to_string(),
            });
        };
        *slot = parse_finite_f64(tok.trim(), line, key)?;
    }
    if parts.next().is_some() {
        return Err(CartridgeParseError::InvalidValue {
            line,
            key: key.to_string(),
        });
    }
    Ok(out)
}

fn parse_reaction(raw: &str, line: usize, key: &str) -> Result<StoichReaction, CartridgeParseError> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 8 {
        return Err(CartridgeParseError::InvalidValue {
            line,
            key: key.to_string(),
        });
    }
    Ok(StoichReaction {
        src_ch: parse_u8(parts[0], line, key)?,
        dst_ch: parse_u8(parts[1], line, key)?,
        catalyst_ch: parse_u8(parts[2], line, key)?,
        inhibitor_ch: parse_u8(parts[3], line, key)?,
        gate_mode: parse_u8(parts[4], line, key)?,
        rate: parse_finite_f64(parts[5], line, key)?,
        cat_threshold: parse_finite_f64(parts[6], line, key)?,
        inh_threshold: parse_finite_f64(parts[7], line, key)?,
    })
}

#[derive(Default)]
struct KernelBuilder {
    propagation_speed: Option<f64>,
    mobility: Option<f64>,
    cohesion: Option<f64>,
    interface_stiffness: Option<f64>,
    transport_rate: Option<f64>,
    phase_coupling: Option<f64>,
    variance_dissipation: Option<f64>,
    advection_coupling: Option<f64>,
    active_stress: Option<f64>,
    channel_mobility_scale: Option<[f64; N_CHANNELS]>,
    channel_cohesion: Option<[f64; N_CHANNELS]>,
    channel_stiffness_scale: Option<[f64; N_CHANNELS]>,
    cross_potential: [Option<[f64; N_CHANNELS]>; N_CHANNELS],
    cross_advection: [Option<[f64; N_CHANNELS]>; N_CHANNELS],
    yield_stress_coeff: Option<f64>,
    viscosity_coeff: Option<f64>,
    admittance_coupling: Option<f64>,
    shell_core_repulsion: Option<f64>,
    shell_mid_matrix: [Option<[f64; N_CHANNELS]>; N_CHANNELS],
    shell_outer_ring: Option<f64>,
    stoichiometry_rate: Option<f64>,
    phi_in_rate: Option<f64>,
    dissipation_rate: Option<f64>,
    refractory_rate: Option<f64>,
    anisotropy_coeff: Option<f64>,
}

impl KernelBuilder {
    fn set_field(&mut self, key: &str, val: &str, line: usize) -> Result<(), CartridgeParseError> {
        match key {
            "propagation_speed" => self.propagation_speed = Some(parse_finite_f64(val, line, key)?),
            "mobility" => self.mobility = Some(parse_finite_f64(val, line, key)?),
            "cohesion" => self.cohesion = Some(parse_finite_f64(val, line, key)?),
            "interface_stiffness" => {
                self.interface_stiffness = Some(parse_finite_f64(val, line, key)?)
            }
            "transport_rate" => self.transport_rate = Some(parse_finite_f64(val, line, key)?),
            "phase_coupling" => self.phase_coupling = Some(parse_finite_f64(val, line, key)?),
            "variance_dissipation" => {
                self.variance_dissipation = Some(parse_finite_f64(val, line, key)?)
            }
            "advection_coupling" => {
                self.advection_coupling = Some(parse_finite_f64(val, line, key)?)
            }
            "active_stress" => self.active_stress = Some(parse_finite_f64(val, line, key)?),
            "channel_mobility_scale" => {
                self.channel_mobility_scale = Some(parse_vec4(val, line, key)?)
            }
            "channel_cohesion" => self.channel_cohesion = Some(parse_vec4(val, line, key)?),
            "channel_stiffness_scale" => {
                self.channel_stiffness_scale = Some(parse_vec4(val, line, key)?)
            }
            "cross_potential_row0" => self.cross_potential[0] = Some(parse_vec4(val, line, key)?),
            "cross_potential_row1" => self.cross_potential[1] = Some(parse_vec4(val, line, key)?),
            "cross_potential_row2" => self.cross_potential[2] = Some(parse_vec4(val, line, key)?),
            "cross_potential_row3" => self.cross_potential[3] = Some(parse_vec4(val, line, key)?),
            "cross_advection_row0" => self.cross_advection[0] = Some(parse_vec4(val, line, key)?),
            "cross_advection_row1" => self.cross_advection[1] = Some(parse_vec4(val, line, key)?),
            "cross_advection_row2" => self.cross_advection[2] = Some(parse_vec4(val, line, key)?),
            "cross_advection_row3" => self.cross_advection[3] = Some(parse_vec4(val, line, key)?),
            "yield_stress_coeff" => {
                self.yield_stress_coeff = Some(parse_finite_f64(val, line, key)?)
            }
            "viscosity_coeff" => self.viscosity_coeff = Some(parse_finite_f64(val, line, key)?),
            "admittance_coupling" => {
                self.admittance_coupling = Some(parse_finite_f64(val, line, key)?)
            }
            "shell_core_repulsion" => {
                self.shell_core_repulsion = Some(parse_finite_f64(val, line, key)?)
            }
            "shell_mid_matrix_row0" => {
                self.shell_mid_matrix[0] = Some(parse_vec4(val, line, key)?)
            }
            "shell_mid_matrix_row1" => {
                self.shell_mid_matrix[1] = Some(parse_vec4(val, line, key)?)
            }
            "shell_mid_matrix_row2" => {
                self.shell_mid_matrix[2] = Some(parse_vec4(val, line, key)?)
            }
            "shell_mid_matrix_row3" => {
                self.shell_mid_matrix[3] = Some(parse_vec4(val, line, key)?)
            }
            "shell_outer_ring" => self.shell_outer_ring = Some(parse_finite_f64(val, line, key)?),
            "stoichiometry_rate" => {
                self.stoichiometry_rate = Some(parse_finite_f64(val, line, key)?)
            }
            "phi_in_rate" => self.phi_in_rate = Some(parse_finite_f64(val, line, key)?),
            "dissipation_rate" => self.dissipation_rate = Some(parse_finite_f64(val, line, key)?),
            "refractory_rate" => self.refractory_rate = Some(parse_finite_f64(val, line, key)?),
            "anisotropy_coeff" => self.anisotropy_coeff = Some(parse_finite_f64(val, line, key)?),
            _ => {
                return Err(CartridgeParseError::UnknownKey {
                    line,
                    key: key.to_string(),
                });
            }
        }
        Ok(())
    }

    fn finish(self, require_v2: bool) -> Result<LocalKernel, CartridgeParseError> {
        let mut cross_potential = [[0.0_f64; N_CHANNELS]; N_CHANNELS];
        let mut cross_advection = [[0.0_f64; N_CHANNELS]; N_CHANNELS];
        let mut shell_mid_matrix = [[0.0_f64; N_CHANNELS]; N_CHANNELS];
        const POT_KEYS: [&str; N_CHANNELS] = [
            "cross_potential_row0",
            "cross_potential_row1",
            "cross_potential_row2",
            "cross_potential_row3",
        ];
        const ADV_KEYS: [&str; N_CHANNELS] = [
            "cross_advection_row0",
            "cross_advection_row1",
            "cross_advection_row2",
            "cross_advection_row3",
        ];
        const MID_KEYS: [&str; N_CHANNELS] = [
            "shell_mid_matrix_row0",
            "shell_mid_matrix_row1",
            "shell_mid_matrix_row2",
            "shell_mid_matrix_row3",
        ];
        for r in 0..N_CHANNELS {
            cross_potential[r] = self.cross_potential[r]
                .ok_or(CartridgeParseError::MissingField(POT_KEYS[r]))?;
            cross_advection[r] = self.cross_advection[r]
                .ok_or(CartridgeParseError::MissingField(ADV_KEYS[r]))?;
            shell_mid_matrix[r] = match self.shell_mid_matrix[r] {
                Some(row) => row,
                None if !require_v2 => [0.0; N_CHANNELS],
                None => return Err(CartridgeParseError::MissingField(MID_KEYS[r])),
            };
        }

        let v2_opt = |opt: Option<f64>, name: &'static str| -> Result<f64, CartridgeParseError> {
            match opt {
                Some(v) => Ok(v),
                None if !require_v2 => Ok(0.0),
                None => Err(CartridgeParseError::MissingField(name)),
            }
        };

        Ok(LocalKernel {
            propagation_speed: self
                .propagation_speed
                .ok_or(CartridgeParseError::MissingField("propagation_speed"))?,
            mobility: self
                .mobility
                .ok_or(CartridgeParseError::MissingField("mobility"))?,
            cohesion: self
                .cohesion
                .ok_or(CartridgeParseError::MissingField("cohesion"))?,
            interface_stiffness: self
                .interface_stiffness
                .ok_or(CartridgeParseError::MissingField("interface_stiffness"))?,
            transport_rate: self
                .transport_rate
                .ok_or(CartridgeParseError::MissingField("transport_rate"))?,
            phase_coupling: self
                .phase_coupling
                .ok_or(CartridgeParseError::MissingField("phase_coupling"))?,
            variance_dissipation: self
                .variance_dissipation
                .ok_or(CartridgeParseError::MissingField("variance_dissipation"))?,
            advection_coupling: self
                .advection_coupling
                .ok_or(CartridgeParseError::MissingField("advection_coupling"))?,
            active_stress: self
                .active_stress
                .ok_or(CartridgeParseError::MissingField("active_stress"))?,
            channel_mobility_scale: self
                .channel_mobility_scale
                .ok_or(CartridgeParseError::MissingField("channel_mobility_scale"))?,
            channel_cohesion: self
                .channel_cohesion
                .ok_or(CartridgeParseError::MissingField("channel_cohesion"))?,
            channel_stiffness_scale: self
                .channel_stiffness_scale
                .ok_or(CartridgeParseError::MissingField("channel_stiffness_scale"))?,
            cross_potential,
            cross_advection,
            yield_stress_coeff: v2_opt(self.yield_stress_coeff, "yield_stress_coeff")?,
            viscosity_coeff: v2_opt(self.viscosity_coeff, "viscosity_coeff")?,
            admittance_coupling: v2_opt(self.admittance_coupling, "admittance_coupling")?,
            shell_core_repulsion: v2_opt(self.shell_core_repulsion, "shell_core_repulsion")?,
            shell_mid_matrix,
            shell_outer_ring: v2_opt(self.shell_outer_ring, "shell_outer_ring")?,
            stoichiometry_rate: v2_opt(self.stoichiometry_rate, "stoichiometry_rate")?,
            phi_in_rate: v2_opt(self.phi_in_rate, "phi_in_rate")?,
            dissipation_rate: v2_opt(self.dissipation_rate, "dissipation_rate")?,
            refractory_rate: v2_opt(self.refractory_rate, "refractory_rate")?,
            anisotropy_coeff: v2_opt(self.anisotropy_coeff, "anisotropy_coeff")?,
        })
    }
}

#[derive(Default)]
struct ProgramBuilder {
    poly_tot: Option<[f64; 4]>,
    poly_dev_lin: Option<[f64; N_CHANNELS]>,
    poly_dev_cub: Option<[f64; N_CHANNELS]>,
    stiff_tot: Option<f64>,
    channel_stiffness_scale: Option<[f64; N_CHANNELS]>,
    shell_core_repulsion: Option<f64>,
    cross_potential: [Option<[f64; N_CHANNELS]>; N_CHANNELS],
    shell_mid_matrix: [Option<[f64; N_CHANNELS]>; N_CHANNELS],
    shell_outer_ring: Option<f64>,
    shell_outer_diag: Option<[f64; N_CHANNELS]>,
    propagation_speed: Option<f64>,
    mobility: Option<f64>,
    channel_mobility_scale: Option<[f64; N_CHANNELS]>,
    advection_coupling: Option<f64>,
    cross_advection: [Option<[f64; N_CHANNELS]>; N_CHANNELS],
    active_stress: Option<f64>,
    osmotic_threshold: Option<f64>,
    yield_stress_coeff: Option<f64>,
    viscosity_coeff: Option<f64>,
    anisotropy_coeff: Option<f64>,
    admittance_coupling: Option<f64>,
    transport_rate: Option<f64>,
    phase_coupling: Option<f64>,
    variance_dissipation: Option<f64>,
    phi_in_rate: Option<f64>,
    dissipation_rate: Option<f64>,
    reactions: [Option<StoichReaction>; MAX_REACTIONS],
}

impl ProgramBuilder {
    fn set_field(&mut self, key: &str, val: &str, line: usize) -> Result<(), CartridgeParseError> {
        match key {
            "poly_tot" => self.poly_tot = Some(parse_vec4(val, line, key)?),
            "poly_dev_lin" => self.poly_dev_lin = Some(parse_vec4(val, line, key)?),
            "poly_dev_cub" => self.poly_dev_cub = Some(parse_vec4(val, line, key)?),
            "stiff_tot" => self.stiff_tot = Some(parse_finite_f64(val, line, key)?),
            "channel_stiffness_scale" => {
                self.channel_stiffness_scale = Some(parse_vec4(val, line, key)?)
            }
            "shell_core_repulsion" => {
                self.shell_core_repulsion = Some(parse_finite_f64(val, line, key)?)
            }
            "cross_potential_row0" => self.cross_potential[0] = Some(parse_vec4(val, line, key)?),
            "cross_potential_row1" => self.cross_potential[1] = Some(parse_vec4(val, line, key)?),
            "cross_potential_row2" => self.cross_potential[2] = Some(parse_vec4(val, line, key)?),
            "cross_potential_row3" => self.cross_potential[3] = Some(parse_vec4(val, line, key)?),
            "shell_mid_matrix_row0" => {
                self.shell_mid_matrix[0] = Some(parse_vec4(val, line, key)?)
            }
            "shell_mid_matrix_row1" => {
                self.shell_mid_matrix[1] = Some(parse_vec4(val, line, key)?)
            }
            "shell_mid_matrix_row2" => {
                self.shell_mid_matrix[2] = Some(parse_vec4(val, line, key)?)
            }
            "shell_mid_matrix_row3" => {
                self.shell_mid_matrix[3] = Some(parse_vec4(val, line, key)?)
            }
            "shell_outer_ring" => self.shell_outer_ring = Some(parse_finite_f64(val, line, key)?),
            "shell_outer_diag" => self.shell_outer_diag = Some(parse_vec4(val, line, key)?),
            "propagation_speed" => self.propagation_speed = Some(parse_finite_f64(val, line, key)?),
            "mobility" => self.mobility = Some(parse_finite_f64(val, line, key)?),
            "channel_mobility_scale" => {
                self.channel_mobility_scale = Some(parse_vec4(val, line, key)?)
            }
            "advection_coupling" => {
                self.advection_coupling = Some(parse_finite_f64(val, line, key)?)
            }
            "cross_advection_row0" => self.cross_advection[0] = Some(parse_vec4(val, line, key)?),
            "cross_advection_row1" => self.cross_advection[1] = Some(parse_vec4(val, line, key)?),
            "cross_advection_row2" => self.cross_advection[2] = Some(parse_vec4(val, line, key)?),
            "cross_advection_row3" => self.cross_advection[3] = Some(parse_vec4(val, line, key)?),
            "active_stress" => self.active_stress = Some(parse_finite_f64(val, line, key)?),
            "osmotic_threshold" => self.osmotic_threshold = Some(parse_finite_f64(val, line, key)?),
            "yield_stress_coeff" => {
                self.yield_stress_coeff = Some(parse_finite_f64(val, line, key)?)
            }
            "viscosity_coeff" => self.viscosity_coeff = Some(parse_finite_f64(val, line, key)?),
            "anisotropy_coeff" => self.anisotropy_coeff = Some(parse_finite_f64(val, line, key)?),
            "admittance_coupling" => {
                self.admittance_coupling = Some(parse_finite_f64(val, line, key)?)
            }
            "transport_rate" => self.transport_rate = Some(parse_finite_f64(val, line, key)?),
            "phase_coupling" => self.phase_coupling = Some(parse_finite_f64(val, line, key)?),
            "variance_dissipation" => {
                self.variance_dissipation = Some(parse_finite_f64(val, line, key)?)
            }
            "phi_in_rate" => self.phi_in_rate = Some(parse_finite_f64(val, line, key)?),
            "dissipation_rate" => self.dissipation_rate = Some(parse_finite_f64(val, line, key)?),
            _ => {
                if let Some(rest) = key.strip_prefix("reaction_") {
                    let slot = rest.parse::<usize>().map_err(|_| {
                        CartridgeParseError::UnknownKey {
                            line,
                            key: key.to_string(),
                        }
                    })?;
                    if slot >= MAX_REACTIONS {
                        return Err(CartridgeParseError::UnknownKey {
                            line,
                            key: key.to_string(),
                        });
                    }
                    self.reactions[slot] = Some(parse_reaction(val, line, key)?);
                } else {
                    return Err(CartridgeParseError::UnknownKey {
                        line,
                        key: key.to_string(),
                    });
                }
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<KernelProgram, CartridgeParseError> {
        const POT_KEYS: [&str; N_CHANNELS] = [
            "cross_potential_row0",
            "cross_potential_row1",
            "cross_potential_row2",
            "cross_potential_row3",
        ];
        const MID_KEYS: [&str; N_CHANNELS] = [
            "shell_mid_matrix_row0",
            "shell_mid_matrix_row1",
            "shell_mid_matrix_row2",
            "shell_mid_matrix_row3",
        ];
        const ADV_KEYS: [&str; N_CHANNELS] = [
            "cross_advection_row0",
            "cross_advection_row1",
            "cross_advection_row2",
            "cross_advection_row3",
        ];
        let mut cross_potential = [[0.0_f64; N_CHANNELS]; N_CHANNELS];
        let mut shell_mid_matrix = [[0.0_f64; N_CHANNELS]; N_CHANNELS];
        let mut cross_advection = [[0.0_f64; N_CHANNELS]; N_CHANNELS];
        for r in 0..N_CHANNELS {
            cross_potential[r] = self.cross_potential[r]
                .ok_or(CartridgeParseError::MissingField(POT_KEYS[r]))?;
            shell_mid_matrix[r] = self.shell_mid_matrix[r]
                .ok_or(CartridgeParseError::MissingField(MID_KEYS[r]))?;
            cross_advection[r] = self.cross_advection[r]
                .ok_or(CartridgeParseError::MissingField(ADV_KEYS[r]))?;
        }
        let mut reactions = [StoichReaction::inactive(); MAX_REACTIONS];
        for (slot, rxn) in self.reactions.into_iter().enumerate() {
            if let Some(r) = rxn {
                reactions[slot] = r;
            }
        }

        Ok(KernelProgram {
            poly_tot: self
                .poly_tot
                .ok_or(CartridgeParseError::MissingField("poly_tot"))?,
            poly_dev_lin: self
                .poly_dev_lin
                .ok_or(CartridgeParseError::MissingField("poly_dev_lin"))?,
            poly_dev_cub: self
                .poly_dev_cub
                .ok_or(CartridgeParseError::MissingField("poly_dev_cub"))?,
            stiff_tot: self
                .stiff_tot
                .ok_or(CartridgeParseError::MissingField("stiff_tot"))?,
            channel_stiffness_scale: self
                .channel_stiffness_scale
                .ok_or(CartridgeParseError::MissingField("channel_stiffness_scale"))?,
            shell_core_repulsion: self
                .shell_core_repulsion
                .ok_or(CartridgeParseError::MissingField("shell_core_repulsion"))?,
            cross_potential,
            shell_mid_matrix,
            shell_outer_ring: self
                .shell_outer_ring
                .ok_or(CartridgeParseError::MissingField("shell_outer_ring"))?,
            shell_outer_diag: self
                .shell_outer_diag
                .ok_or(CartridgeParseError::MissingField("shell_outer_diag"))?,
            propagation_speed: self
                .propagation_speed
                .ok_or(CartridgeParseError::MissingField("propagation_speed"))?,
            mobility: self
                .mobility
                .ok_or(CartridgeParseError::MissingField("mobility"))?,
            channel_mobility_scale: self
                .channel_mobility_scale
                .ok_or(CartridgeParseError::MissingField("channel_mobility_scale"))?,
            advection_coupling: self
                .advection_coupling
                .ok_or(CartridgeParseError::MissingField("advection_coupling"))?,
            cross_advection,
            active_stress: self
                .active_stress
                .ok_or(CartridgeParseError::MissingField("active_stress"))?,
            osmotic_threshold: self
                .osmotic_threshold
                .ok_or(CartridgeParseError::MissingField("osmotic_threshold"))?,
            yield_stress_coeff: self
                .yield_stress_coeff
                .ok_or(CartridgeParseError::MissingField("yield_stress_coeff"))?,
            viscosity_coeff: self
                .viscosity_coeff
                .ok_or(CartridgeParseError::MissingField("viscosity_coeff"))?,
            anisotropy_coeff: self
                .anisotropy_coeff
                .ok_or(CartridgeParseError::MissingField("anisotropy_coeff"))?,
            admittance_coupling: self
                .admittance_coupling
                .ok_or(CartridgeParseError::MissingField("admittance_coupling"))?,
            transport_rate: self
                .transport_rate
                .ok_or(CartridgeParseError::MissingField("transport_rate"))?,
            phase_coupling: self
                .phase_coupling
                .ok_or(CartridgeParseError::MissingField("phase_coupling"))?,
            variance_dissipation: self
                .variance_dissipation
                .ok_or(CartridgeParseError::MissingField("variance_dissipation"))?,
            phi_in_rate: self
                .phi_in_rate
                .ok_or(CartridgeParseError::MissingField("phi_in_rate"))?,
            dissipation_rate: self
                .dissipation_rate
                .ok_or(CartridgeParseError::MissingField("dissipation_rate"))?,
            reactions,
        })
    }
}

/// Evaluates a candidate `LocalKernel` against `constraint` directly on [`BrickPyramid`],
/// rejecting uniform soup and static freeze.
pub fn evaluate_ruleset(
    seed: u64,
    kernel: LocalKernel,
    constraint: RulesetConstraint,
    detection: DetectionParams,
) -> (RulesetEvaluation, Option<RulesetCartridge>) {
    let program = KernelProgram::from_kernel(&kernel);
    let (eval, mut cart) = evaluate_ruleset_program(seed, program, constraint, detection);
    if let Some(ref mut c) = cart {
        c.base_kernel = kernel;
        if let Some(first) = c.layer_kernels.first_mut() {
            *first = kernel;
        }
    }
    (eval, cart)
}

/// Evaluates a composable [`KernelProgram`] against `constraint` directly on [`BrickPyramid`],
/// rejecting static freezes (via both peak and tail-window multi-channel conserved flux) and
/// uniform soup, returning a verified `PHASIS_CARTRIDGE_V3` [`RulesetCartridge`] when graduable.
pub fn evaluate_ruleset_program(
    seed: u64,
    program: KernelProgram,
    constraint: RulesetConstraint,
    detection: DetectionParams,
) -> (RulesetEvaluation, Option<RulesetCartridge>) {
    let mut pyramid = BrickPyramid::with_program(seed, program, false);
    let bmax = [
        constraint.probe_brick_extent[0].max(1) - 1,
        constraint.probe_brick_extent[1].max(1) - 1,
        constraint.probe_brick_extent[2].max(1) - 1,
    ];
    pyramid.seed_noisy_bricks(0, [0, 0, 0], bmax, seed, 0.50, 0.16);

    let mut peak_activity = 0.0_f64;
    for _ in 0..constraint.warmup_steps {
        let prev = pyramid.clone();
        let mass_act = pyramid.step_layer_isolated(0, constraint.dt);
        let cons_flux = BrickPyramid::layer_conserved_flux_l1(&prev, &pyramid, 0, 1);
        peak_activity = peak_activity.max(mass_act.max(cons_flux));
    }

    let tail_steps = (constraint.observe_steps / 4)
        .max(8)
        .min(constraint.observe_steps.max(1));
    let mut tail_flux_sum = 0.0_f64;
    let mut tail_flux_cnt = 0usize;

    let mut tracker = ConfigTracker::new(detection);
    for step in 0..constraint.observe_steps {
        let prev = pyramid.clone();
        let mass_act = pyramid.step_layer_isolated(0, constraint.dt);
        let cons_flux = BrickPyramid::layer_conserved_flux_l1(&prev, &pyramid, 0, 1);
        peak_activity = peak_activity.max(mass_act.max(cons_flux));
        if step + tail_steps >= constraint.observe_steps {
            tail_flux_sum += cons_flux;
            tail_flux_cnt += 1;
        }
        tracker.observe(&pyramid, LayerIndex(0));
    }

    let tail_activity = if tail_flux_cnt > 0 {
        tail_flux_sum / tail_flux_cnt as f64
    } else {
        0.0
    };
    let min_tail_activity = if constraint.min_activity_delta > 0.0 {
        (constraint.min_activity_delta * 5.0).max(5.0e-6)
    } else {
        0.0
    };
    let final_variance = pyramid.layer_density_variance(0);

    if peak_activity < constraint.min_activity_delta || tail_activity < min_tail_activity {
        return (
            RulesetEvaluation {
                regime: CartridgeRegime::StaticFreeze,
                peak_activity,
                final_variance,
                stable_config_count: tracker.configs().len(),
                graduation_result: Err(GraduationError::EmptyConfiguration),
            },
            None,
        );
    }

    let persistent: Vec<_> = tracker
        .configs()
        .iter()
        .filter(|c| c.persistence_ratio() >= MIN_PERSISTENCE_RATIO)
        .cloned()
        .collect();

    let has_structure = final_variance >= constraint.min_density_variance
        || persistent.iter().any(|c| c.boundary_contrast >= detection.min_contrast);
    if !has_structure || persistent.is_empty() {
        return (
            RulesetEvaluation {
                regime: CartridgeRegime::UniformSoup,
                peak_activity,
                final_variance,
                stable_config_count: persistent.len(),
                graduation_result: Err(GraduationError::EmptyConfiguration),
            },
            None,
        );
    }

    match GraduationMap::build_and_verify(
        &pyramid,
        LayerIndex(0),
        &persistent,
        constraint.verify_steps,
        constraint.dt,
    ) {
        Ok(map) => {
            let cart = build_cartridge(seed, program, &map);
            let eval = RulesetEvaluation {
                regime: CartridgeRegime::Graduable,
                peak_activity,
                final_variance,
                stable_config_count: persistent.len(),
                graduation_result: Ok((map.persistence_ratio, map.coarse_prediction_error)),
            };
            (eval, Some(cart))
        }
        Err(err) => (
            RulesetEvaluation {
                regime: CartridgeRegime::UniformSoup,
                peak_activity,
                final_variance,
                stable_config_count: persistent.len(),
                graduation_result: Err(err),
            },
            None,
        ),
    }
}

fn build_cartridge(
    seed: u64,
    base_program: KernelProgram,
    map: &GraduationMap,
) -> RulesetCartridge {
    let base_kernel = base_program.to_approx_kernel();
    RulesetCartridge {
        seed,
        base_kernel,
        layer_kernels: vec![base_kernel, map.derived_kernel],
        layer_programs: vec![base_program, map.derived_program],
        coarse_factor: map.coarse_factor,
        verified_persistence_ratio: map.persistence_ratio,
        verified_coarse_error: map.coarse_prediction_error,
        operator_divergence: map.operator_divergence,
        active_term_count: map.active_term_count,
    }
}
