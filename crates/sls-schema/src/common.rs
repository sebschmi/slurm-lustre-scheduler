//! Building blocks shared by all formats: the format registry, the
//! `format`/`version` envelope, identifiers, errors and validation helpers.

use std::borrow::Cow;
use std::fmt;

use schemars::{json_schema, JsonSchema, Schema, SchemaGenerator};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Every format of slurm-lustre-scheduler. The name is the value of the
/// `format` field of a JSON document, or of the first line of a JSONL file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Format {
    /// `workers/<run-id>/<seq>/batch.json`
    Batch,
    /// `workers/<run-id>/<seq>/manifest.jsonl`
    Manifest,
    /// `runs/<run-id>.jsonl`
    RunIndex,
    /// `runs/active.jsonl`
    Active,
    /// `runs/<run-id>/<seq>.tasks.json`
    Tasks,
    /// `history/<rule>/<run-id>.jsonl` and the compacted history files
    History,
    /// `history/<rule>/compacted.json`
    HistoryCompacted,
    /// `history/<rule>/model.json`
    Model,
    /// Heartbeat-mode claim files: `runs/<dead-id>.recovering.<n>` and the
    /// compaction claim in `history/<rule>/`.
    Claim,
    /// The requests of the `plan --serve` protocol (stdin).
    PlanRequest,
    /// The replies of the `plan --serve` protocol (stdout).
    PlanReply,
}

/// How a format is laid out on disk or in a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One JSON document that carries `format` and `version`.
    Document,
    /// JSON lines: a header line with `format` and `version`, then event
    /// lines without them.
    JsonlWithHeader,
    /// JSON lines: every line carries `format` and `version`.
    JsonlSelfDescribing,
}

impl Format {
    /// All formats, in a fixed order.
    pub const ALL: [Format; 11] = [
        Format::Batch,
        Format::Manifest,
        Format::RunIndex,
        Format::Active,
        Format::Tasks,
        Format::History,
        Format::HistoryCompacted,
        Format::Model,
        Format::Claim,
        Format::PlanRequest,
        Format::PlanReply,
    ];

    /// The value of the `format` field.
    pub const fn name(self) -> &'static str {
        match self {
            Format::Batch => "sls-batch",
            Format::Manifest => "sls-manifest",
            Format::RunIndex => "sls-run-index",
            Format::Active => "sls-active",
            Format::Tasks => "sls-tasks",
            Format::History => "sls-history",
            Format::HistoryCompacted => "sls-history-compacted",
            Format::Model => "sls-model",
            Format::Claim => "sls-claim",
            Format::PlanRequest => "sls-plan-request",
            Format::PlanReply => "sls-plan-reply",
        }
    }

    /// The only version of this format that this build reads and writes.
    /// Each format has its own version; all are 1 so far.
    pub const fn version(self) -> u32 {
        match self {
            Format::Batch
            | Format::Manifest
            | Format::RunIndex
            | Format::Active
            | Format::Tasks
            | Format::History
            | Format::HistoryCompacted
            | Format::Model
            | Format::Claim
            | Format::PlanRequest
            | Format::PlanReply => 1,
        }
    }

    pub const fn layout(self) -> Layout {
        match self {
            Format::Batch
            | Format::Tasks
            | Format::HistoryCompacted
            | Format::Model
            | Format::Claim => Layout::Document,
            Format::Manifest | Format::RunIndex | Format::PlanRequest | Format::PlanReply => {
                Layout::JsonlWithHeader
            }
            Format::Active | Format::History => Layout::JsonlSelfDescribing,
        }
    }

    pub fn from_name(name: &str) -> Option<Format> {
        Format::ALL.into_iter().find(|f| f.name() == name)
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Whether a reader of this build understands `version` of `format`.
pub fn is_supported_version(format: Format, version: u64) -> bool {
    version == u64::from(format.version())
}

/// The kind of a reading error. The same kinds are used by the Python
/// mirror, and the invalid golden fixtures are named by them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The text is not JSON (and is not a torn line that may be skipped).
    Json,
    /// `format` is missing, not a string, unknown, or not the expected one.
    Format,
    /// `version` is missing, not an integer, or not supported.
    Version,
    /// The JSON does not match the format's structure (types, missing or
    /// unknown fields, enum values, identifier syntax).
    Schema,
    /// The structure is right but the content is inconsistent (cross-field
    /// rules such as "exactly one of args and script_file").
    Semantic,
    /// The file could not be read.
    Io,
}

impl ErrorKind {
    /// The name used in fixture file names and by the Python mirror.
    pub const fn name(self) -> &'static str {
        match self {
            ErrorKind::Json => "json",
            ErrorKind::Format => "format",
            ErrorKind::Version => "version",
            ErrorKind::Schema => "schema",
            ErrorKind::Semantic => "semantic",
            ErrorKind::Io => "io",
        }
    }
}

/// A reading or validation error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
    /// The 1-based line number, for JSONL files.
    pub line: Option<usize>,
}

impl Error {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Error {
            kind,
            message: message.into(),
            line: None,
        }
    }

    pub fn at_line(mut self, line: usize) -> Self {
        self.line = Some(line);
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(line) = self.line {
            write!(f, "line {line}: ")?;
        }
        write!(f, "{}: {}", self.kind.name(), self.message)
    }
}

impl std::error::Error for Error {}

/// Cross-field rules that the JSON Schema cannot express. Every type that
/// is read from disk or a stream implements it; `parse` functions call it.
pub trait Validate {
    fn validate(&self) -> Result<(), String>;
}

/// A type whose JSON form starts with `format` and `version`: a whole JSON
/// document, a JSONL header line, or a self-describing JSONL line.
pub trait Enveloped: Serialize + DeserializeOwned + JsonSchema + Validate {
    const FORMAT: Format;

    /// A check of the parsed value after the envelope, giving a better
    /// error than the structural one (the plan streams use it to say "the
    /// first line must be hello").
    fn check_header(_value: &serde_json::Value) -> Result<(), Error> {
        Ok(())
    }
}

/// An event line of a JSONL file with a header (no `format`/`version`).
pub trait Line: Serialize + DeserializeOwned + JsonSchema + Validate {}

/// Checks the `format` and `version` fields of a parsed JSON value.
pub fn check_envelope(value: &serde_json::Value, expected: Format) -> Result<(), Error> {
    let found = detect_format(value)?;
    if found != expected {
        return Err(Error::new(
            ErrorKind::Format,
            format!("expected format {expected}, found {found}"),
        ));
    }
    Ok(())
}

/// Reads and checks the envelope of a parsed JSON value: the format must be
/// known and the version supported.
pub fn detect_format(value: &serde_json::Value) -> Result<Format, Error> {
    let object = value
        .as_object()
        .ok_or_else(|| Error::new(ErrorKind::Format, "not a JSON object"))?;
    let name = match object.get("format") {
        None => return Err(Error::new(ErrorKind::Format, "no `format` field")),
        Some(serde_json::Value::String(name)) => name,
        Some(_) => return Err(Error::new(ErrorKind::Format, "`format` is not a string")),
    };
    let format = Format::from_name(name)
        .ok_or_else(|| Error::new(ErrorKind::Format, format!("unknown format {name:?}")))?;
    let version = match object.get("version") {
        None => return Err(Error::new(ErrorKind::Version, "no `version` field")),
        Some(v) => v.as_u64().ok_or_else(|| {
            Error::new(
                ErrorKind::Version,
                format!("`version` is not a non-negative integer: {v}"),
            )
        })?,
    };
    if !is_supported_version(format, version) {
        return Err(Error::new(
            ErrorKind::Version,
            format!(
                "{format} version {version} is not supported (this build reads version {})",
                format.version()
            ),
        ));
    }
    Ok(format)
}

/// Maps a serde error of a value whose envelope is already checked.
pub(crate) fn schema_error(error: serde_json::Error) -> Error {
    Error::new(ErrorKind::Schema, error.to_string())
}

/// The result of parsing one JSON text.
pub(crate) enum Parsed<T> {
    Ok(T),
    /// The text is not JSON at all (in a JSONL file: a torn line).
    NotJson(serde_json::Error),
    Invalid(Error),
}

/// Whether a text is JSON at all, by the rules of `serde_json::Value`: no
/// lone surrogates, numbers within the f64 range, nesting depth below 128.
/// (serde's error categories cannot tell "not JSON" from "wrong shape", and
/// `IgnoredAny` accepts all three of these.) The Python mirror applies the
/// same rules.
pub(crate) fn is_json(text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(text).is_ok()
}

/// Parses an enveloped value. The text is parsed straight into `T` (which
/// also rejects duplicate fields); only on failure is it parsed again
/// generically to tell a format or version error from a structural one.
pub(crate) fn parse_enveloped_text<T: Enveloped>(text: &str) -> Parsed<T> {
    match serde_json::from_str::<T>(text) {
        Ok(parsed) => match parsed.validate() {
            Ok(()) => Parsed::Ok(parsed),
            Err(m) => Parsed::Invalid(Error::new(ErrorKind::Semantic, m)),
        },
        Err(e) if !is_json(text) => Parsed::NotJson(e),
        Err(e) => {
            let envelope = serde_json::from_str::<serde_json::Value>(text)
                .map_err(|e| Error::new(ErrorKind::Json, e.to_string()))
                .and_then(|value| {
                    check_envelope(&value, T::FORMAT)?;
                    T::check_header(&value)
                });
            Parsed::Invalid(envelope.err().unwrap_or_else(|| schema_error(e)))
        }
    }
}

/// Parses an event line (no envelope).
pub(crate) fn parse_line_text<L: Line>(text: &str) -> Parsed<L> {
    match serde_json::from_str::<L>(text) {
        Ok(parsed) => match parsed.validate() {
            Ok(()) => Parsed::Ok(parsed),
            Err(m) => Parsed::Invalid(Error::new(ErrorKind::Semantic, m)),
        },
        Err(e) if !is_json(text) => Parsed::NotJson(e),
        Err(e) => Parsed::Invalid(schema_error(e)),
    }
}

/// Parses one enveloped JSON text: envelope, structure, then the semantic
/// rules.
pub fn parse_enveloped<T: Enveloped>(text: &str) -> Result<T, Error> {
    match parse_enveloped_text(text) {
        Parsed::Ok(parsed) => Ok(parsed),
        Parsed::NotJson(e) => Err(Error::new(ErrorKind::Json, e.to_string())),
        Parsed::Invalid(e) => Err(e),
    }
}

/// Parses one event line of a JSONL file with a header.
pub fn parse_line<L: Line>(text: &str) -> Result<L, Error> {
    match parse_line_text(text) {
        Parsed::Ok(parsed) => Ok(parsed),
        Parsed::NotJson(e) => Err(Error::new(ErrorKind::Json, e.to_string())),
        Parsed::Invalid(e) => Err(e),
    }
}

/// The canonical JSON text of a value: compact, fields in declaration
/// order, map keys sorted, no trailing newline. The Python mirror produces
/// the same bytes.
///
/// The value is validated first (writers never write what readers refuse):
/// a [`Validate`] failure is a `semantic` error.
pub fn to_canonical<T: Serialize + Validate>(value: &T) -> Result<String, Error> {
    value
        .validate()
        .map_err(|m| Error::new(ErrorKind::Semantic, m))?;
    serde_json::to_string(value).map_err(|e| Error::new(ErrorKind::Schema, e.to_string()))
}

// ---------------------------------------------------------------------------
// The `format` and `version` fields.

/// A zero-sized `format` field that only accepts one name.
macro_rules! format_tag {
    ($(#[$doc:meta])* $ty:ident, $format:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub struct $ty;

        impl $ty {
            pub const FORMAT: $crate::common::Format = $format;
        }

        impl serde::Serialize for $ty {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(Self::FORMAT.name())
            }
        }

        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let name = String::deserialize(d)?;
                if name == Self::FORMAT.name() {
                    Ok($ty)
                } else {
                    Err(serde::de::Error::custom(format!(
                        "expected format {:?}, found {:?}",
                        Self::FORMAT.name(),
                        name
                    )))
                }
            }
        }

        impl schemars::JsonSchema for $ty {
            fn inline_schema() -> bool {
                true
            }
            fn schema_name() -> std::borrow::Cow<'static, str> {
                stringify!($ty).into()
            }
            fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
                schemars::json_schema!({
                    "type": "string",
                    "const": Self::FORMAT.name(),
                })
            }
        }
    };
}
pub(crate) use format_tag;

/// A zero-sized `version` field that only accepts `N`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Version<const N: u32>;

/// Version 1, the version of every format so far.
pub type V1 = Version<1>;

impl<const N: u32> Serialize for Version<N> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u32(N)
    }
}

impl<'de, const N: u32> Deserialize<'de> for Version<N> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let version = u64::deserialize(d)?;
        if version == u64::from(N) {
            Ok(Version)
        } else {
            Err(serde::de::Error::custom(format!(
                "version {version} is not supported (expected {N})"
            )))
        }
    }
}

impl<const N: u32> JsonSchema for Version<N> {
    fn inline_schema() -> bool {
        true
    }
    fn schema_name() -> Cow<'static, str> {
        format!("Version{N}").into()
    }
    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({ "type": "integer", "const": N })
    }
}

// ---------------------------------------------------------------------------
// Identifiers.

/// Defines a `String` newtype whose syntax is checked on construction and
/// on deserialization, with a `pattern` in its JSON Schema.
macro_rules! checked_string {
    ($(#[$doc:meta])* $ty:ident, $pattern:expr, $check:expr, $what:literal) => {
        $(#[$doc])*
        #[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $ty(String);

        impl $ty {
            /// The JSON Schema pattern (anchored).
            pub const PATTERN: &'static str = $pattern;

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl TryFrom<String> for $ty {
            type Error = String;
            fn try_from(s: String) -> Result<Self, String> {
                let check: fn(&str) -> bool = $check;
                if check(&s) {
                    Ok($ty(s))
                } else {
                    Err(format!(concat!("invalid ", $what, ": {:?}"), s))
                }
            }
        }

        impl std::str::FromStr for $ty {
            type Err = String;
            fn from_str(s: &str) -> Result<Self, String> {
                $ty::try_from(s.to_owned())
            }
        }

        impl From<$ty> for String {
            fn from(id: $ty) -> String {
                id.0
            }
        }

        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl JsonSchema for $ty {
            fn schema_name() -> Cow<'static, str> {
                stringify!($ty).into()
            }
            fn json_schema(_: &mut SchemaGenerator) -> Schema {
                json_schema!({
                    "type": "string",
                    "pattern": Self::PATTERN,
                    "description": $what,
                })
            }
        }
    };
}

fn all_bytes(s: &str, ok: fn(u8) -> bool) -> bool {
    s.bytes().all(ok)
}

/// A decimal number without sign or leading zeros.
fn is_decimal(s: &str) -> bool {
    !s.is_empty() && all_bytes(s, |b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0'))
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len && all_bytes(s, |b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_run_id(s: &str) -> bool {
    // 20261201T143005Z-0123456789abcdef
    let b = s.as_bytes();
    b.len() == 33
        && b[..8].iter().all(u8::is_ascii_digit)
        && b[8] == b'T'
        && b[9..15].iter().all(u8::is_ascii_digit)
        && b[15] == b'Z'
        && b[16] == b'-'
        && is_lower_hex(&s[17..], 16)
}

fn is_worker_name(s: &str) -> bool {
    split_worker_name(s).is_some()
}

fn split_worker_name(s: &str) -> Option<(&str, &str)> {
    let rest = s.strip_prefix("sls-")?;
    if rest.len() < 35 || rest.as_bytes()[33] != b'-' {
        return None;
    }
    let (run_id, seq) = (&rest[..33], &rest[34..]);
    (is_run_id(run_id) && is_decimal(seq) && seq.parse::<u32>().is_ok()).then_some((run_id, seq))
}

fn is_task_id(s: &str) -> bool {
    match s.split_once('-') {
        Some((job, attempt)) => {
            is_decimal(job)
                && job.parse::<u64>().is_ok()
                && is_decimal(attempt)
                && attempt != "0"
                && attempt.parse::<u32>().is_ok()
        }
        None => false,
    }
}

checked_string!(
    /// The id of one run of the plugin (one Snakemake invocation): the UTC
    /// start time and 64 random bits in hex, e.g.
    /// `20261201T143005Z-0123456789abcdef` (W4). Globally unique.
    RunId,
    "^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{16}$",
    is_run_id,
    "run id (UTC timestamp YYYYMMDDTHHMMSSZ, '-', 16 lower-case hex digits)"
);

checked_string!(
    /// The name of a worker, which is also its Slurm job name:
    /// `sls-<run-id>-<seq>`.
    WorkerName,
    "^sls-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{16}-(0|[1-9][0-9]*)$",
    is_worker_name,
    "worker name (sls-<run-id>-<seq>)"
);

checked_string!(
    /// The id of a task: `<snakemake jobid>-<try>`. The try starts at 1 and
    /// is incremented only when the job is added to `plan` again after a
    /// worker that may have run it (e.g. re-held at collection). A task
    /// released after an abandoned worker keeps its id, since no task can
    /// have run there. Task ids are unique within a run, not across runs.
    TaskId,
    "^(0|[1-9][0-9]*)-[1-9][0-9]*$",
    is_task_id,
    "task id (<snakemake jobid>-<try>, try >= 1)"
);

checked_string!(
    /// A SHA-256 digest in lower-case hex.
    Sha256Hex,
    "^[0-9a-f]{64}$",
    |s| is_lower_hex(s, 64),
    "SHA-256 digest (64 lower-case hex digits)"
);

checked_string!(
    /// A Slurm job id as printed by `sbatch --parsable` (without a cluster).
    SlurmJobId,
    "^(0|[1-9][0-9]*)$",
    |s| is_decimal(s),
    "Slurm job id (decimal)"
);

impl RunId {
    /// Builds a run id from a Unix time (UTC, whole seconds) and 64 random
    /// bits. The caller supplies the randomness.
    pub fn from_parts(unix_seconds: u64, random: u64) -> RunId {
        let days = unix_seconds / 86_400;
        let secs = unix_seconds % 86_400;
        let (y, m, d) = civil_from_days(days);
        RunId(format!(
            "{y:04}{m:02}{d:02}T{:02}{:02}{:02}Z-{random:016x}",
            secs / 3600,
            secs / 60 % 60,
            secs % 60
        ))
    }
}

/// Days since 1970-01-01 → (year, month, day), proleptic Gregorian
/// (H. Hinnant's algorithm).
fn civil_from_days(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + u64::from(m <= 2);
    (y, m, d)
}

impl WorkerName {
    pub fn new(run_id: &RunId, seq: u32) -> WorkerName {
        WorkerName(format!("sls-{run_id}-{seq}"))
    }

    pub fn run_id(&self) -> RunId {
        let (run_id, _) = split_worker_name(&self.0).expect("checked on construction");
        RunId(run_id.to_owned())
    }

    pub fn seq(&self) -> u32 {
        let (_, seq) = split_worker_name(&self.0).expect("checked on construction");
        seq.parse().expect("checked on construction")
    }

    /// The prefix of all worker names of a run (`sls-<run-id>-`), used to
    /// filter `squeue`.
    pub fn prefix(run_id: &RunId) -> String {
        format!("sls-{run_id}-")
    }
}

impl TaskId {
    pub fn new(jobid: u64, attempt: u32) -> TaskId {
        assert!(attempt >= 1, "the try of a task id starts at 1");
        TaskId(format!("{jobid}-{attempt}"))
    }

    pub fn jobid(&self) -> u64 {
        let (job, _) = self.0.split_once('-').expect("checked on construction");
        job.parse().expect("checked on construction")
    }

    pub fn attempt(&self) -> u32 {
        let (_, attempt) = self.0.split_once('-').expect("checked on construction");
        attempt.parse().expect("checked on construction")
    }
}

// ---------------------------------------------------------------------------
// Validation helpers. Durations and time points are f64 seconds; time points
// are seconds since the Unix epoch (UTC).

pub(crate) fn check_seconds(name: &str, value: f64) -> Result<(), String> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(format!(
            "{name} must be a finite number of seconds >= 0, got {value}"
        ))
    }
}

pub(crate) fn check_positive_seconds(name: &str, value: f64) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(format!(
            "{name} must be a finite number of seconds > 0, got {value}"
        ))
    }
}

pub(crate) fn check_opt_seconds(name: &str, value: Option<f64>) -> Result<(), String> {
    value.map_or(Ok(()), |v| check_seconds(name, v))
}

pub(crate) fn check_whole_minutes(name: &str, value: f64) -> Result<(), String> {
    check_positive_seconds(name, value)?;
    if value.fract() == 0.0 && value % 60.0 == 0.0 {
        Ok(())
    } else {
        Err(format!(
            "{name} must be a whole number of minutes (in seconds), got {value}"
        ))
    }
}

/// Seconds that must be a whole number (e.g. the `--signal` grace).
pub(crate) fn check_whole_seconds(name: &str, value: f64) -> Result<(), String> {
    check_seconds(name, value)?;
    if value.fract() == 0.0 {
        Ok(())
    } else {
        Err(format!(
            "{name} must be a whole number of seconds, got {value}"
        ))
    }
}

pub(crate) const MIB: u64 = 1 << 20;

/// Memory that must be a whole number of MiB (Slurm's `--mem` unit and the
/// admission rounding of plan §4.2).
pub(crate) fn check_whole_mib(name: &str, value: u64) -> Result<(), String> {
    if value % MIB == 0 {
        Ok(())
    } else {
        Err(format!("{name} must be a whole number of MiB, got {value}"))
    }
}

/// Deserializes a string map and refuses duplicate keys (a plain
/// `BTreeMap` would silently keep the last one).
pub(crate) fn deserialize_unique_map<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<std::collections::BTreeMap<String, String>, D::Error> {
    struct UniqueMap;
    impl<'de> serde::de::Visitor<'de> for UniqueMap {
        type Value = std::collections::BTreeMap<String, String>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a map of strings")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut result = std::collections::BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, String>()? {
                if result.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!("duplicate key `{key}`")));
                }
                result.insert(key, value);
            }
            Ok(result)
        }
    }
    d.deserialize_map(UniqueMap)
}

pub(crate) fn check_nonempty(name: &str, value: &str) -> Result<(), String> {
    if value.is_empty() {
        Err(format!("{name} must not be empty"))
    } else {
        Ok(())
    }
}

/// A Slurm `--constraint` (the `constraint` resource): not empty, and
/// printable ASCII without spaces, so that it stays one `#SBATCH` option
/// and one command-line argument.
pub(crate) fn check_constraint(name: &str, value: &str) -> Result<(), String> {
    check_nonempty(name, value)?;
    match value.chars().find(|c| !c.is_ascii_graphic()) {
        Some(c) => Err(format!(
            "{name} {value:?} contains {c:?}; a constraint is printable ASCII without spaces"
        )),
        None => Ok(()),
    }
}

/// Strings passed to `exec`, used as paths or environment entries cannot
/// contain NUL bytes.
pub(crate) fn check_no_nul(name: &str, value: &str) -> Result<(), String> {
    if value.contains('\0') {
        Err(format!("{name} must not contain NUL bytes"))
    } else {
        Ok(())
    }
}

pub(crate) fn check_path(name: &str, value: &str) -> Result<(), String> {
    check_nonempty(name, value)?;
    check_no_nul(name, value)
}

pub(crate) fn check_absolute_path(name: &str, value: &str) -> Result<(), String> {
    check_path(name, value)?;
    if value.starts_with('/') {
        Ok(())
    } else {
        Err(format!("{name} must be an absolute path, got {value:?}"))
    }
}

/// Ordered (name, value) pairs: names non-empty and unique.
pub(crate) fn check_pairs(name: &str, pairs: &[(String, String)]) -> Result<(), String> {
    for (key, _) in pairs {
        check_nonempty(name, key)?;
    }
    check_unique(name, pairs.iter().map(|(k, _)| k))
}

pub(crate) fn check_unique<'a, T: Ord + fmt::Display + 'a>(
    name: &str,
    items: impl IntoIterator<Item = &'a T>,
) -> Result<(), String> {
    let mut seen = std::collections::BTreeSet::new();
    for item in items {
        if !seen.insert(item) {
            return Err(format!("duplicate {name} {item}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_current_version_is_supported() {
        for format in Format::ALL {
            assert!(is_supported_version(format, 1));
            assert!(!is_supported_version(format, 2));
            assert!(!is_supported_version(format, 0));
        }
    }

    #[test]
    fn format_names_round_trip() {
        for format in Format::ALL {
            assert_eq!(Format::from_name(format.name()), Some(format));
        }
        assert_eq!(Format::from_name("sls-nope"), None);
    }

    #[test]
    fn run_id_format() {
        let id = RunId::from_parts(1_764_599_405, 0x0123_4567_89ab_cdef);
        assert_eq!(id.as_str(), "20251201T143005Z-0123456789abcdef");
        assert_eq!(
            RunId::from_parts(0, u64::MAX).as_str(),
            "19700101T000000Z-ffffffffffffffff"
        );
        // A leap day.
        assert_eq!(
            &RunId::from_parts(951_782_400, 1).as_str()[..16],
            "20000229T000000Z"
        );
        assert!("20251201T143005Z-0123456789abcdef".parse::<RunId>().is_ok());
        for bad in [
            "",
            "20251201T143005Z-0123456789ABCDEF",
            "20251201T143005Z-0123456789abcde",
            "20251201T143005-0123456789abcdef0",
            "2025-12-01T14:30:05Z-0123456789abcdef",
            "20251201T143005Z_0123456789abcdef",
            "20251201T143005Z-0123456789abcdef\n",
        ] {
            assert!(bad.parse::<RunId>().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn worker_name_format() {
        let run: RunId = "20251201T143005Z-0123456789abcdef".parse().unwrap();
        let name = WorkerName::new(&run, 17);
        assert_eq!(name.as_str(), "sls-20251201T143005Z-0123456789abcdef-17");
        assert_eq!(name.run_id(), run);
        assert_eq!(name.seq(), 17);
        assert!(name.as_str().starts_with(&WorkerName::prefix(&run)));
        assert!("sls-20251201T143005Z-0123456789abcdef-0"
            .parse::<WorkerName>()
            .is_ok());
        for bad in [
            "sls-20251201T143005Z-0123456789abcdef-",
            "sls-20251201T143005Z-0123456789abcdef-01",
            "sls-20251201T143005Z-0123456789abcdef-4294967296",
            "sls-20251201T143005Z-0123456789abcdef",
            "x-20251201T143005Z-0123456789abcdef-1",
        ] {
            assert!(bad.parse::<WorkerName>().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn task_id_format() {
        let id = TaskId::new(42, 3);
        assert_eq!(id.as_str(), "42-3");
        assert_eq!((id.jobid(), id.attempt()), (42, 3));
        assert!("0-1".parse::<TaskId>().is_ok());
        for bad in ["42", "42-0", "042-1", "42-01", "-1", "a-1", "42-1-1", ""] {
            assert!(bad.parse::<TaskId>().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn envelope_errors_have_kinds() {
        let v = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        assert_eq!(
            detect_format(&v(r#"{"format":"sls-batch","version":1}"#)),
            Ok(Format::Batch)
        );
        let kind = |s: &str| detect_format(&v(s)).unwrap_err().kind;
        assert_eq!(kind(r#"[]"#), ErrorKind::Format);
        assert_eq!(kind(r#"{"version":1}"#), ErrorKind::Format);
        assert_eq!(
            kind(r#"{"format":"sls-nope","version":1}"#),
            ErrorKind::Format
        );
        assert_eq!(kind(r#"{"format":"sls-batch"}"#), ErrorKind::Version);
        assert_eq!(
            kind(r#"{"format":"sls-batch","version":2}"#),
            ErrorKind::Version
        );
        assert_eq!(
            kind(r#"{"format":"sls-batch","version":"1"}"#),
            ErrorKind::Version
        );
        assert_eq!(
            kind(r#"{"format":"sls-batch","version":1.0}"#),
            ErrorKind::Version
        );
    }
}
