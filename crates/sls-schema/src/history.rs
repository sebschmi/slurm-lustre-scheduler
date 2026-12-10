//! The history store under `history/<rule>/` (plan §3.6, §5.3): history
//! records, the `compacted.json` pointer and the `model.json` snapshot.

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::common::{
    check_constraint, check_nonempty, check_pairs, check_positive_seconds, check_seconds,
    check_unique, format_tag, Enveloped, Format, RunId, SlurmJobId, TaskId, Validate, WorkerName,
    V1,
};

format_tag!(
    /// `"sls-history"`
    HistoryFormat,
    Format::History
);
format_tag!(
    /// `"sls-history-compacted"`
    HistoryCompactedFormat,
    Format::HistoryCompacted
);
format_tag!(
    /// `"sls-model"`
    ModelFormat,
    Format::Model
);

/// The outcome of a run as the history records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HistoryOutcome {
    Ok,
    TimeLimit,
    MemLimit,
    OomKilled,
    Interrupted,
    Error,
}

impl HistoryOutcome {
    /// Whether the measurements are censored ("usage > limit" or cut
    /// short) rather than exact.
    pub fn is_censored(self) -> bool {
        matches!(
            self,
            HistoryOutcome::TimeLimit
                | HistoryOutcome::MemLimit
                | HistoryOutcome::OomKilled
                | HistoryOutcome::Interrupted
        )
    }
}

/// One observation: a line of `history/<rule>/<run-id>.jsonl` or of a
/// compacted file. Every record carries `format` and `version`, so files
/// can be merged by concatenation. Readers deduplicate on
/// (`run_id`, `worker`, `task_id`, `worker_attempt`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-history: one history record")]
pub struct HistoryRecord {
    pub format: HistoryFormat,
    pub version: V1,
    /// When the record was written (Unix seconds).
    pub at: f64,
    /// The run the worker belongs to (equal to the worker name's run).
    pub run_id: RunId,
    pub worker: WorkerName,
    pub task_id: TaskId,
    pub rule: String,
    /// The rule's code version (`version_inputs`, plan §5.2).
    pub version_hash: String,
    /// When this version was first seen (Unix seconds); orders versions.
    pub version_first_seen: f64,
    /// `version_factor_by`; absent: one group per version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor_group: Option<String>,
    /// The non-input wildcards, in rule order, as (name, value).
    pub wildcards: Vec<(String, String)>,
    /// The params, as (name, value) strings.
    pub params: Vec<(String, String)>,
    pub threads: u32,
    /// The input key (`input_wildcards`); absent if the rule has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_key: Option<String>,
    /// Snakemake's attempt (≥ 1).
    pub attempt: u32,
    pub outcome: HistoryOutcome,
    pub wall_s: f64,
    pub overhead_s: f64,
    pub peak_rss_bytes: u64,
    /// The limits the run had.
    pub time_limit_s: f64,
    pub mem_limit_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slurm_job_id: Option<SlurmJobId>,
    /// The node the worker ran on.
    pub host: String,
    /// The run's Slurm `--constraint` (its `constraint` resource); absent:
    /// none (or written before constraints were recorded). Not a factor of
    /// the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<String>,
    /// The attempt within the worker (in-worker retries, Q9): 2 for the
    /// first retry; absent: 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_attempt: Option<u32>,
}

/// The deduplication key of a history record.
pub type HistoryKey = (RunId, WorkerName, TaskId, u32);

impl HistoryRecord {
    /// `worker_attempt`, 1 if absent.
    pub fn worker_attempt(&self) -> u32 {
        self.worker_attempt.unwrap_or(1)
    }

    pub fn key(&self) -> HistoryKey {
        (
            self.run_id.clone(),
            self.worker.clone(),
            self.task_id.clone(),
            self.worker_attempt(),
        )
    }
}

/// Keeps the first record per (`run_id`, `worker`, `task_id`,
/// `worker_attempt`), in order.
pub fn dedup_history(records: impl IntoIterator<Item = HistoryRecord>) -> Vec<HistoryRecord> {
    let mut seen = BTreeSet::new();
    records
        .into_iter()
        .filter(|r| seen.insert(r.key()))
        .collect()
}

impl Enveloped for HistoryRecord {
    const FORMAT: Format = Format::History;
}

impl Validate for HistoryRecord {
    fn validate(&self) -> Result<(), String> {
        check_seconds("at", self.at)?;
        if self.worker.run_id() != self.run_id {
            return Err(format!(
                "worker {} does not belong to run {}",
                self.worker, self.run_id
            ));
        }
        check_nonempty("rule", &self.rule)?;
        check_nonempty("version_hash", &self.version_hash)?;
        check_seconds("version_first_seen", self.version_first_seen)?;
        check_pairs("wildcard", &self.wildcards)?;
        check_pairs("param", &self.params)?;
        if self.threads == 0 {
            return Err("threads must be >= 1".into());
        }
        if self.attempt == 0 {
            return Err("attempt must be >= 1".into());
        }
        if self.worker_attempt == Some(0) {
            return Err("worker_attempt must be >= 1".into());
        }
        check_seconds("wall_s", self.wall_s)?;
        check_seconds("overhead_s", self.overhead_s)?;
        check_positive_seconds("time_limit_s", self.time_limit_s)?;
        check_nonempty("host", &self.host)?;
        if let Some(constraint) = &self.constraint {
            check_constraint("constraint", constraint)?;
        }
        Ok(())
    }
}

/// `history/<rule>/compacted.json`: names the current compacted file(s).
/// Replaced by write + rename.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-history-compacted: history/<rule>/compacted.json")]
pub struct HistoryCompacted {
    pub format: HistoryCompactedFormat,
    pub version: V1,
    pub rule: String,
    /// File names in `history/<rule>/` (no directories).
    pub files: Vec<String>,
    /// Earlier compacted files that the next compaction deletes (a reader
    /// holding the previous pointer may still read them).
    pub obsolete: Vec<String>,
    pub written_at: f64,
    pub written_by: RunId,
}

impl Enveloped for HistoryCompacted {
    const FORMAT: Format = Format::HistoryCompacted;
}

impl Validate for HistoryCompacted {
    fn validate(&self) -> Result<(), String> {
        check_nonempty("rule", &self.rule)?;
        for file in self.files.iter().chain(&self.obsolete) {
            if file.is_empty()
                || file.contains('/')
                || file.contains('\0')
                || file == "."
                || file == ".."
            {
                return Err(format!("invalid file name {file:?}"));
            }
        }
        check_unique("file", self.files.iter().chain(&self.obsolete))?;
        check_seconds("written_at", self.written_at)
    }
}

/// `history/<rule>/model.json`: the last fitted model of a rule, written
/// after each completed fit. The `model` object belongs to `sls-predict`
/// (P4) and is not checked here beyond being an object (its keys are
/// written sorted).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-model: history/<rule>/model.json")]
pub struct ModelSnapshot {
    pub format: ModelFormat,
    pub version: V1,
    pub rule: String,
    pub fitted_at: f64,
    /// The number of records the fit used.
    pub n_records: u64,
    /// Opaque; compared only for inequality.
    pub model_token: String,
    pub model: serde_json::Map<String, serde_json::Value>,
}

impl Enveloped for ModelSnapshot {
    const FORMAT: Format = Format::Model;
}

impl Validate for ModelSnapshot {
    fn validate(&self) -> Result<(), String> {
        check_nonempty("rule", &self.rule)?;
        check_seconds("fitted_at", self.fitted_at)
    }
}
