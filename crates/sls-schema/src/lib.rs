//! Serde types of every file and stream format of slurm-lustre-scheduler
//! (plan §2, §3), their JSON Schema export, the tolerant JSONL reader and
//! the `check` subcommand. `docs/formats.md` describes the formats; the
//! generated files in `schemas/` are the source of truth.
//!
//! Conventions (the Python mirror `snakemake_executor_plugin_slurm_lustre.
//! formats` follows them exactly):
//! - Every JSON document, and the first line of every JSONL file, starts
//!   with `"format"` and `"version"`. Readers refuse unknown formats and
//!   versions (D17); each format has its own version, all 1 so far.
//! - Strict reading: unknown fields are errors (`deny_unknown_fields`). The
//!   plugin and the binary come from one wheel, so writer and reader always
//!   agree; any change of a format bumps its version. The only open object
//!   is the fitted model inside `model.json`, owned by `sls-predict`.
//! - Units: memory and sizes in bytes (`*_bytes`, u64); durations in
//!   seconds (`*_s`, f64); time points in seconds since the Unix epoch
//!   (`at`, `*_at`, f64, UTC). Counts are integers.
//! - Optional fields are omitted when absent (never written as `null`).
//! - Canonical form: compact JSON, fields in declaration order, map keys
//!   sorted; both languages produce the same bytes.

mod common;

pub mod batch;
pub mod check;
pub mod history;
pub mod index;
pub mod jsonl;
pub mod manifest;
pub mod protocol;
pub mod schema;

pub use common::{
    check_envelope, detect_format, is_supported_version, parse_enveloped, parse_line, to_canonical,
    Enveloped, Error, ErrorKind, Format, Layout, Line, RunId, Sha256Hex, SlurmJobId, TaskId,
    Validate, Version, WorkerName, V1,
};
