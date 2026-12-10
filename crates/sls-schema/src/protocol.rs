//! The `plan --serve` protocol (plan §3.5): JSON lines on stdin (requests)
//! and stdout (replies). Every request has an `id`; its reply carries the
//! same `id`. The first request is `hello` and carries `format` and
//! `version`, and so does its reply.
//!
//! Every request gets exactly one reply. Requests whose plan row lists no
//! reply content (`update`, `remove`, `observe`, `submitted`, `collected`,
//! `shutdown`, `calibration`) are answered with `ack`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::common::{
    check_absolute_path, check_constraint, check_nonempty, check_opt_seconds, check_pairs,
    check_positive_seconds, check_seconds, check_unique, check_whole_mib, check_whole_minutes,
    check_whole_seconds, format_tag, Enveloped, Error, ErrorKind, Format, Line, RunId, TaskId,
    Validate, V1,
};
use crate::history::HistoryRecord;

format_tag!(
    /// `"sls-plan-request"`
    PlanRequestFormat,
    Format::PlanRequest
);
format_tag!(
    /// `"sls-plan-reply"`
    PlanReplyFormat,
    Format::PlanReply
);

// ---------------------------------------------------------------------------
// Shared parts.

/// What the model predicts from (plan §5.1, §5.2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Features {
    pub rule: String,
    pub version_hash: String,
    /// When the version was first seen (Unix seconds).
    pub version_first_seen: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor_group: Option<String>,
    /// The non-input wildcards, in rule order, as (name, value).
    pub wildcards: Vec<(String, String)>,
    /// The params as (name, value) strings.
    pub params: Vec<(String, String)>,
    pub threads: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_key: Option<String>,
    /// Snakemake's resources of the job, used for cold-start predictions.
    pub resources: ColdStartResources,
    /// The job's Slurm `--constraint` (its `constraint` resource); absent:
    /// none. Tasks with different constraints never share a worker, and a
    /// task's limits are capped by its constraint's [`Pool`]. Recorded in
    /// the history; not a factor of the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<String>,
}

/// The job's own resources (`runtime`, `mem_mb`), if it declares them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ColdStartResources {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_bytes: Option<u64>,
}

/// Escalated kill limits (plan §5.4), and the floors of a re-held task (at
/// least the limits of its last attempt); each is absent if not set.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_limit_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_limit_bytes: Option<u64>,
    /// The bound the run is known to exceed after its last time-limit hit:
    /// max(the limit it hit, its wall time). Raises the planned time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_exceeded_s: Option<f64>,
    /// Likewise for memory: max(the limit it hit, its peak).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_exceeded_bytes: Option<u64>,
}

/// Flags of a held task, kept by the plugin.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TaskFlags {
    /// Blocked by a conflict (plan §4.3): not packable.
    pub blocked: bool,
    /// A fallback task: one per worker (Q6).
    pub fallback: bool,
    /// Interrupted twice: its own worker, sized to its kill limit.
    pub own_worker: bool,
}

/// Where a task is in the co-process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HeldState {
    #[default]
    Held,
    /// Returned by `pack`, not yet confirmed by `submitted` (T11).
    Submitting,
}

/// A task as `add` hands it to the co-process.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanTask {
    pub task_id: TaskId,
    /// `submitting` only when replaying after a co-process restart.
    pub state: HeldState,
    pub features: Features,
    pub flags: TaskFlags,
    /// Not packable before this time (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_before: Option<f64>,
    /// When the task became packable (Unix seconds), if it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packable_since: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalated: Option<Limits>,
}

/// A worker shape: the default size of a full worker.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkerShape {
    pub cores: u32,
    pub mem_bytes: u64,
}

/// The worker memory caps of the tasks of one Slurm constraint (`pools`):
/// they replace the settings' `max_worker_mem_bytes`,
/// `max_worker_overhead_bytes` and `shapes` for the tasks whose
/// `features.constraint` is `constraint`. Tasks of a constraint without a
/// pool, and tasks without a constraint, use the settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Pool {
    pub constraint: String,
    pub max_worker_mem_bytes: u64,
    pub max_worker_overhead_bytes: u64,
    pub shapes: Vec<WorkerShape>,
}

impl PlanSettings {
    /// The settings of the tasks of `pool`'s constraint.
    pub fn with_pool(&self, pool: &Pool) -> PlanSettings {
        PlanSettings {
            max_worker_mem_bytes: pool.max_worker_mem_bytes,
            max_worker_overhead_bytes: pool.max_worker_overhead_bytes,
            shapes: pool.shapes.clone(),
            ..self.clone()
        }
    }
}

/// The statistic of the predicted runtime used to fill workers (Q4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlanTimeStatistic {
    Mean,
    Median,
}

/// The memory per task used for admission (Q5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionMemory {
    Limit,
    Median,
}

/// The packing and prediction settings `hello` passes (plan §3.5, §4, §5).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanSettings {
    pub hold_time_s: f64,
    pub target_worker_time_s: f64,
    pub slack: f64,
    /// Added to the planned makespan (360 s = grace + 60 s).
    pub walltime_extra_s: f64,
    /// At least one shape.
    pub shapes: Vec<WorkerShape>,
    pub max_worker_cores: u32,
    pub max_worker_mem_bytes: u64,
    pub max_walltime_s: f64,
    pub max_tasks_per_worker: u32,
    /// Q6: fallback tasks per worker; 1 (the default) gives every fallback
    /// job its own worker, more batches them sequentially.
    pub fallback_tasks_per_worker: u32,
    pub grace_s: f64,
    pub term_lead_s: f64,
    pub worker_overhead_base_bytes: u64,
    pub max_worker_overhead_bytes: u64,
    pub io_buffer_bytes: u64,
    pub time_quantile: f64,
    pub mem_quantile: f64,
    pub time_floor_s: f64,
    pub mem_floor_bytes: u64,
    /// Rule 5 (Q3): 0 disables calibration.
    pub calibration_runs: u32,
    pub calibration_max_wait_s: f64,
    pub plan_time_statistic: PlanTimeStatistic,
    pub admission_memory: AdmissionMemory,
    pub cold_start_runtime_s: f64,
    /// Snakemake's default `mem_mb`, for jobs without memory.
    pub default_mem_bytes: u64,
    /// Limit hits at or above the declared value, per limit, after which a
    /// run is an error; 0 = unlimited (the plugin's default).
    pub max_limit_retries: u32,
}

/// Rule 5: the calibration state of one (rule, version, factor group).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibrationGroup {
    pub rule: String,
    pub version_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor_group: Option<String>,
    pub state: CalibrationState,
    /// The sampled tasks.
    pub sample: Vec<TaskId>,
    /// The sampled tasks not collected yet (see the `collected` request).
    pub outstanding: Vec<TaskId>,
    /// When the sample was drawn (Unix seconds).
    pub started_at: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationState {
    /// The sample runs; the rest of the group waits.
    Sampling,
    /// The sample was collected or `calibration_max_wait` passed.
    Done,
}

/// The plugin's workers that may still produce results (rule 3).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunningSummary {
    /// Submitted and pending in Slurm.
    pub pending: u32,
    pub running: u32,
}

/// A predicted distribution: mean and median on the natural scale
/// (seconds or bytes), `sd_log` on the log scale.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Distribution {
    pub mean: f64,
    pub median: f64,
    pub sd_log: f64,
}

/// A prediction for one task (plan §5.1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Prediction {
    pub time_limit_s: f64,
    pub mem_limit_bytes: u64,
    pub planned_time_s: f64,
    pub admission_mem_bytes: u64,
    pub time: Distribution,
    pub mem: Distribution,
    /// No history for the rule: from Snakemake's resources.
    pub cold_start: bool,
}

/// A sample task of an abnormally ended worker that did not run to an end,
/// and the id of its re-held task (`collected`, Sebastian 2026-12-08).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Resampled {
    pub old_task_id: TaskId,
    pub task_id: TaskId,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TaskPrediction {
    pub task_id: TaskId,
    pub prediction: Prediction,
}

/// Which holding rule produced a worker (plan §4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PackReason {
    Full,
    HoldTime,
    NothingMore,
    LongRun,
    Calibration,
}

/// A task in a planned worker; the values go into `batch.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PackedTask {
    pub task_id: TaskId,
    pub time_limit_s: f64,
    pub mem_limit_bytes: u64,
    pub admission_mem_bytes: u64,
    pub planned_time_s: f64,
    pub order: u32,
}

/// A planned worker (U7).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PackedWorker {
    pub cores: u32,
    /// `--mem`: the admission memory plus the worker overhead.
    pub mem_bytes: u64,
    pub admission_cores: u32,
    pub admission_mem_bytes: u64,
    /// A whole number of minutes, in seconds.
    pub walltime_s: f64,
    pub reason: PackReason,
    pub tasks: Vec<PackedTask>,
    /// The Slurm `--constraint` of the worker: that of all its tasks;
    /// absent: none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<String>,
}

/// A change of the co-process's state, reported by `pack` so that the
/// plugin can keep its replay mirror (the `calibration` request and the
/// `packable_since` of `add`) without re-implementing the holding rules.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "change", rename_all = "snake_case", deny_unknown_fields)]
pub enum StateChange {
    /// Rule 5 drew a calibration sample for a group.
    CalibrationSampled {
        rule: String,
        version_hash: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        factor_group: Option<String>,
        sample: Vec<TaskId>,
        started_at: f64,
    },
    /// The group's calibration completed (sample collected or max wait).
    CalibrationDone {
        rule: String,
        version_hash: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        factor_group: Option<String>,
        at: f64,
    },
    /// A held task became packable (`packable_since` set) or stopped being
    /// packable (absent).
    PackableSince {
        task_id: TaskId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        packable_since: Option<f64>,
    },
}

impl Validate for StateChange {
    fn validate(&self) -> Result<(), String> {
        match self {
            StateChange::CalibrationSampled {
                rule,
                version_hash,
                sample,
                started_at,
                ..
            } => {
                check_nonempty("rule", rule)?;
                check_nonempty("version_hash", version_hash)?;
                check_unique("sample task_id", sample)?;
                check_seconds("started_at", *started_at)
            }
            StateChange::CalibrationDone {
                rule,
                version_hash,
                at,
                ..
            } => {
                check_nonempty("rule", rule)?;
                check_nonempty("version_hash", version_hash)?;
                check_seconds("at", *at)
            }
            StateChange::PackableSince { packable_since, .. } => {
                check_opt_seconds("packable_since", *packable_since)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Requests.

/// The `op` field of `hello`: only `"hello"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HelloOp;

impl Serialize for HelloOp {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str("hello")
    }
}

impl<'de> Deserialize<'de> for HelloOp {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let op = String::deserialize(d)?;
        if op == "hello" {
            Ok(HelloOp)
        } else {
            Err(serde::de::Error::custom(format!(
                "expected op \"hello\", found {op:?}"
            )))
        }
    }
}

impl JsonSchema for HelloOp {
    fn inline_schema() -> bool {
        true
    }
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "HelloOp".into()
    }
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({ "type": "string", "const": "hello" })
    }
}

/// A stream's first line must be `hello`: otherwise a `format` error.
fn check_hello(value: &serde_json::Value) -> Result<(), Error> {
    if value.get("op").and_then(|op| op.as_str()) == Some("hello") {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::Format,
            "the first line of a plan stream must be hello",
        ))
    }
}

/// The first request of a stream (its header line); answered with
/// versions. It is not a [`PlanRequest`]: a later `hello` is an error.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-plan-request: the hello line (first line)")]
pub struct HelloRequest {
    pub op: HelloOp,
    pub format: PlanRequestFormat,
    pub version: V1,
    pub id: u64,
    pub plugin_version: String,
    /// The plugin's absolute state dir (`.snakemake/slurm-lustre/`), where
    /// the co-process finds `history/`.
    pub state_dir: String,
    /// The current run.
    pub run_id: RunId,
    pub settings: PlanSettings,
}

impl Enveloped for HelloRequest {
    const FORMAT: Format = Format::PlanRequest;
    fn check_header(value: &serde_json::Value) -> Result<(), Error> {
        check_hello(value)
    }
}

impl Validate for HelloRequest {
    fn validate(&self) -> Result<(), String> {
        check_nonempty("plugin_version", &self.plugin_version)?;
        check_absolute_path("state_dir", &self.state_dir)?;
        self.settings.validate()
    }
}

/// A request line after `hello` (plugin → `plan --serve`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
#[schemars(title = "sls-plan-request: a request line after hello")]
pub enum PlanRequest {
    /// New held tasks (or the replay of held and submitting tasks).
    Add {
        id: u64,
        tasks: Vec<PlanTask>,
    },
    /// Replaces the flags, `not_before` and escalated limits of a task.
    Update {
        id: u64,
        task_id: TaskId,
        flags: TaskFlags,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        not_before: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        escalated: Option<Limits>,
    },
    /// Forget tasks.
    Remove {
        id: u64,
        task_ids: Vec<TaskId>,
    },
    /// Clears the `blocked` flag of many held tasks at once (a released
    /// conflict); unknown ids are ignored. One line instead of one
    /// `update` per task (P7 review P7R4-2).
    Unblock {
        id: u64,
        task_ids: Vec<TaskId>,
    },
    /// New observations; the refit runs asynchronously.
    Observe {
        id: u64,
        records: Vec<HistoryRecord>,
    },
    /// The worker memory caps per Slurm constraint (sent before the first
    /// task of a constraint, and again after a co-process restart). A pool
    /// replaces an earlier one of the same constraint.
    Pools {
        id: u64,
        pools: Vec<Pool>,
    },
    /// Replays the calibration state after a co-process restart.
    Calibration {
        id: u64,
        groups: Vec<CalibrationGroup>,
    },
    /// The holding decision and packing.
    Pack {
        id: u64,
        now: f64,
        running: RunningSummary,
        /// No new jobs arrived from Snakemake (rule 3).
        inbox_quiet: bool,
        /// At most this many workers may be returned (the plugin's
        /// `max_workers` minus its workers queued or running, P10). Absent:
        /// no limit. With 0 no worker is packed and no calibration sample
        /// is drawn; ages and calibrations still advance.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_new_workers: Option<u32>,
    },
    /// These tasks' workers were submitted: they are done.
    Submitted {
        id: u64,
        task_ids: Vec<TaskId>,
    },
    /// These tasks were collected (whatever their outcome); rule 5 counts
    /// collected sample tasks. Sent for every collected task of this run
    /// only: orphans of dead runs are reported through `observe`, because
    /// task ids are not unique across runs.
    Collected {
        id: u64,
        task_ids: Vec<TaskId>,
        /// Sample tasks among `task_ids` that did not run to an end
        /// because their worker ended abnormally (Sebastian, 2026-12-08):
        /// they are not collected for rule 5; their re-held task (the new
        /// id, sent with `add` afterwards) takes their place in the sample.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resampled: Option<Vec<Resampled>>,
    },
    /// Back to held (the worker was abandoned).
    Release {
        id: u64,
        task_ids: Vec<TaskId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        not_before: Option<f64>,
    },
    /// A prediction outside the held set.
    Predict {
        id: u64,
        features: Features,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        escalated: Option<Limits>,
    },
    Shutdown {
        id: u64,
    },
}

impl PlanRequest {
    pub fn id(&self) -> u64 {
        match self {
            PlanRequest::Add { id, .. }
            | PlanRequest::Update { id, .. }
            | PlanRequest::Remove { id, .. }
            | PlanRequest::Unblock { id, .. }
            | PlanRequest::Observe { id, .. }
            | PlanRequest::Pools { id, .. }
            | PlanRequest::Calibration { id, .. }
            | PlanRequest::Pack { id, .. }
            | PlanRequest::Submitted { id, .. }
            | PlanRequest::Collected { id, .. }
            | PlanRequest::Release { id, .. }
            | PlanRequest::Predict { id, .. }
            | PlanRequest::Shutdown { id } => *id,
        }
    }
}

// ---------------------------------------------------------------------------
// Replies.

/// The reply to `hello` (the reply stream's header line).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-plan-reply: the hello line (first line)")]
pub struct HelloReply {
    pub op: HelloOp,
    pub format: PlanReplyFormat,
    pub version: V1,
    pub id: u64,
    pub binary_version: String,
}

impl Enveloped for HelloReply {
    const FORMAT: Format = Format::PlanReply;
    fn check_header(value: &serde_json::Value) -> Result<(), Error> {
        check_hello(value)
    }
}

impl Validate for HelloReply {
    fn validate(&self) -> Result<(), String> {
        check_nonempty("binary_version", &self.binary_version)
    }
}

/// A reply line after `hello` (`plan --serve` → plugin).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
#[schemars(title = "sls-plan-reply: a reply line after hello")]
pub enum PlanReply {
    /// The predictions of the added tasks.
    Add {
        id: u64,
        predictions: Vec<TaskPrediction>,
    },
    Pack {
        id: u64,
        workers: Vec<PackedWorker>,
        /// Held tasks whose prediction changed since it was last sent.
        changed_predictions: Vec<TaskPrediction>,
        /// Opaque; compared only for inequality.
        model_token: String,
        /// Changes of the co-process's state that the plugin mirrors for a
        /// replay (R14): calibration decisions and packable-since times.
        state_changes: Vec<StateChange>,
    },
    /// The ids the co-process did not know (the plugin sends `add`).
    Release {
        id: u64,
        unknown: Vec<TaskId>,
    },
    Predict {
        id: u64,
        prediction: Prediction,
    },
    Ack {
        id: u64,
    },
    /// The request failed; `id` is absent if the line was unreadable.
    Error {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<u64>,
        message: String,
    },
}

impl PlanReply {
    pub fn id(&self) -> Option<u64> {
        match self {
            PlanReply::Add { id, .. }
            | PlanReply::Pack { id, .. }
            | PlanReply::Release { id, .. }
            | PlanReply::Predict { id, .. }
            | PlanReply::Ack { id } => Some(*id),
            PlanReply::Error { id, .. } => *id,
        }
    }
}

// The protocol streams are read like JSONL files with a header: the first
// line is `hello` (it carries the envelope), the others are these lines.
impl Line for PlanRequest {}
impl Line for PlanReply {}

// ---------------------------------------------------------------------------
// Validation.

fn check_quantile(name: &str, q: f64) -> Result<(), String> {
    if q > 0.0 && q < 1.0 {
        Ok(())
    } else {
        Err(format!("{name} must be in (0, 1), got {q}"))
    }
}

impl Validate for Features {
    fn validate(&self) -> Result<(), String> {
        check_nonempty("rule", &self.rule)?;
        check_nonempty("version_hash", &self.version_hash)?;
        check_seconds("version_first_seen", self.version_first_seen)?;
        check_pairs("wildcard", &self.wildcards)?;
        check_pairs("param", &self.params)?;
        if self.threads == 0 {
            return Err("threads must be >= 1".into());
        }
        if let Some(runtime) = self.resources.runtime_s {
            check_positive_seconds("resources.runtime_s", runtime)?;
        }
        if let Some(constraint) = &self.constraint {
            check_constraint("constraint", constraint)?;
        }
        Ok(())
    }
}

impl Validate for Limits {
    fn validate(&self) -> Result<(), String> {
        if let Some(t) = self.time_limit_s {
            check_positive_seconds("time_limit_s", t)?;
        }
        if let Some(m) = self.mem_limit_bytes {
            check_whole_mib("mem_limit_bytes", m)?;
        }
        if let Some(t) = self.time_exceeded_s {
            check_positive_seconds("time_exceeded_s", t)?;
        }
        if self.mem_exceeded_bytes == Some(0) {
            return Err("mem_exceeded_bytes must be > 0".into());
        }
        Ok(())
    }
}

impl Validate for PlanTask {
    fn validate(&self) -> Result<(), String> {
        self.features.validate()?;
        check_opt_seconds("not_before", self.not_before)?;
        check_opt_seconds("packable_since", self.packable_since)?;
        if let Some(limits) = &self.escalated {
            limits.validate()?;
        }
        Ok(())
    }
}

impl Validate for PlanSettings {
    fn validate(&self) -> Result<(), String> {
        check_seconds("hold_time_s", self.hold_time_s)?;
        check_positive_seconds("target_worker_time_s", self.target_worker_time_s)?;
        if !(self.slack.is_finite() && self.slack >= 1.0) {
            return Err(format!("slack must be >= 1, got {}", self.slack));
        }
        check_seconds("walltime_extra_s", self.walltime_extra_s)?;
        if self.shapes.is_empty() {
            return Err("at least one worker shape".into());
        }
        for shape in &self.shapes {
            if shape.cores == 0 || shape.cores > self.max_worker_cores {
                return Err(format!(
                    "shape cores {} must be in 1..=max_worker_cores",
                    shape.cores
                ));
            }
            if shape.mem_bytes > self.max_worker_mem_bytes {
                return Err(format!(
                    "shape memory {} exceeds max_worker_mem_bytes",
                    shape.mem_bytes
                ));
            }
        }
        check_whole_minutes("max_walltime_s", self.max_walltime_s)?;
        if self.max_tasks_per_worker == 0 {
            return Err("max_tasks_per_worker must be >= 1".into());
        }
        if self.fallback_tasks_per_worker == 0 {
            return Err("fallback_tasks_per_worker must be >= 1".into());
        }
        check_whole_seconds("grace_s", self.grace_s)?;
        check_seconds("term_lead_s", self.term_lead_s)?;
        check_quantile("time_quantile", self.time_quantile)?;
        check_quantile("mem_quantile", self.mem_quantile)?;
        for shape in &self.shapes {
            check_whole_mib("shapes.mem_bytes", shape.mem_bytes)?;
        }
        check_whole_mib("max_worker_mem_bytes", self.max_worker_mem_bytes)?;
        check_whole_mib("mem_floor_bytes", self.mem_floor_bytes)?;
        check_whole_mib("default_mem_bytes", self.default_mem_bytes)?;
        check_seconds("time_floor_s", self.time_floor_s)?;
        check_seconds("calibration_max_wait_s", self.calibration_max_wait_s)?;
        check_positive_seconds("cold_start_runtime_s", self.cold_start_runtime_s)
    }
}

impl Validate for CalibrationGroup {
    fn validate(&self) -> Result<(), String> {
        check_nonempty("rule", &self.rule)?;
        check_nonempty("version_hash", &self.version_hash)?;
        check_unique("sample task_id", &self.sample)?;
        check_unique("outstanding task_id", &self.outstanding)?;
        if let Some(t) = self.outstanding.iter().find(|t| !self.sample.contains(t)) {
            return Err(format!("outstanding task {t} is not in the sample"));
        }
        check_seconds("started_at", self.started_at)
    }
}

impl Validate for Distribution {
    fn validate(&self) -> Result<(), String> {
        for (name, v) in [
            ("mean", self.mean),
            ("median", self.median),
            ("sd_log", self.sd_log),
        ] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("{name} must be finite and >= 0, got {v}"));
            }
        }
        Ok(())
    }
}

impl Validate for Prediction {
    fn validate(&self) -> Result<(), String> {
        check_positive_seconds("time_limit_s", self.time_limit_s)?;
        check_seconds("planned_time_s", self.planned_time_s)?;
        check_whole_mib("mem_limit_bytes", self.mem_limit_bytes)?;
        if self.admission_mem_bytes > self.mem_limit_bytes {
            return Err("admission_mem_bytes exceeds mem_limit_bytes".into());
        }
        self.time.validate()?;
        self.mem.validate()
    }
}

impl Validate for PackedWorker {
    fn validate(&self) -> Result<(), String> {
        if self.cores == 0 || self.admission_cores == 0 || self.admission_cores > self.cores {
            return Err(format!(
                "admission_cores {} must be in 1..=cores ({})",
                self.admission_cores, self.cores
            ));
        }
        if self.admission_mem_bytes > self.mem_bytes {
            return Err("admission_mem_bytes exceeds mem_bytes".into());
        }
        check_whole_mib("mem_bytes", self.mem_bytes)?;
        check_whole_mib("admission_mem_bytes", self.admission_mem_bytes)?;
        check_whole_minutes("walltime_s", self.walltime_s)?;
        if self.tasks.is_empty() {
            return Err("a worker has at least one task".into());
        }
        for task in &self.tasks {
            check_positive_seconds("time_limit_s", task.time_limit_s)?;
            check_seconds("planned_time_s", task.planned_time_s)?;
            check_whole_mib("mem_limit_bytes", task.mem_limit_bytes)?;
            check_whole_mib("admission_mem_bytes", task.admission_mem_bytes)?;
            if task.admission_mem_bytes > task.mem_limit_bytes
                || task.admission_mem_bytes > self.admission_mem_bytes
            {
                return Err(format!(
                    "task {}: admission_mem_bytes exceeds its limit or the worker's",
                    task.task_id
                ));
            }
        }
        check_unique("task_id", self.tasks.iter().map(|t| &t.task_id))?;
        check_unique("order", self.tasks.iter().map(|t| &t.order))?;
        if let Some(constraint) = &self.constraint {
            check_constraint("constraint", constraint)?;
        }
        Ok(())
    }
}

impl Validate for Pool {
    fn validate(&self) -> Result<(), String> {
        check_constraint("constraint", &self.constraint)?;
        if self.shapes.is_empty() {
            return Err("at least one worker shape".into());
        }
        for shape in &self.shapes {
            if shape.cores == 0 {
                return Err("shape cores must be >= 1".into());
            }
            if shape.mem_bytes > self.max_worker_mem_bytes {
                return Err(format!(
                    "shape memory {} exceeds max_worker_mem_bytes",
                    shape.mem_bytes
                ));
            }
            check_whole_mib("shapes.mem_bytes", shape.mem_bytes)?;
        }
        check_whole_mib("max_worker_mem_bytes", self.max_worker_mem_bytes)
    }
}

impl Validate for PlanRequest {
    fn validate(&self) -> Result<(), String> {
        match self {
            PlanRequest::Add { tasks, .. } => {
                for task in tasks {
                    task.validate()
                        .map_err(|e| format!("task {}: {e}", task.task_id))?;
                }
                check_unique("task_id", tasks.iter().map(|t| &t.task_id))
            }
            PlanRequest::Update {
                not_before,
                escalated,
                ..
            } => {
                check_opt_seconds("not_before", *not_before)?;
                escalated.as_ref().map_or(Ok(()), Validate::validate)
            }
            PlanRequest::Remove { task_ids, .. }
            | PlanRequest::Unblock { task_ids, .. }
            | PlanRequest::Submitted { task_ids, .. } => check_unique("task_id", task_ids),
            PlanRequest::Collected {
                task_ids,
                resampled,
                ..
            } => {
                check_unique("task_id", task_ids)?;
                let resampled: &[Resampled] = resampled.as_ref().map_or(&[], Vec::as_slice);
                if let Some(r) = resampled
                    .iter()
                    .find(|r| !task_ids.contains(&r.old_task_id))
                {
                    return Err(format!(
                        "resampled task {} is not among task_ids",
                        r.old_task_id
                    ));
                }
                check_unique(
                    "resampled old_task_id",
                    resampled.iter().map(|r| &r.old_task_id),
                )?;
                check_unique("resampled task_id", resampled.iter().map(|r| &r.task_id))
            }
            PlanRequest::Observe { records, .. } => records.iter().try_for_each(Validate::validate),
            PlanRequest::Pools { pools, .. } => {
                pools.iter().try_for_each(Validate::validate)?;
                check_unique("constraint", pools.iter().map(|p| &p.constraint))
            }
            PlanRequest::Calibration { groups, .. } => {
                groups.iter().try_for_each(Validate::validate)
            }
            PlanRequest::Pack { now, .. } => check_seconds("now", *now),
            PlanRequest::Release {
                task_ids,
                not_before,
                ..
            } => {
                check_unique("task_id", task_ids)?;
                check_opt_seconds("not_before", *not_before)
            }
            PlanRequest::Predict {
                features,
                escalated,
                ..
            } => {
                features.validate()?;
                escalated.as_ref().map_or(Ok(()), Validate::validate)
            }
            PlanRequest::Shutdown { .. } => Ok(()),
        }
    }
}

impl Validate for PlanReply {
    fn validate(&self) -> Result<(), String> {
        match self {
            PlanReply::Add { predictions, .. } => {
                for p in predictions {
                    p.prediction
                        .validate()
                        .map_err(|e| format!("task {}: {e}", p.task_id))?;
                }
                check_unique("task_id", predictions.iter().map(|p| &p.task_id))
            }
            PlanReply::Pack {
                workers,
                changed_predictions,
                state_changes,
                ..
            } => {
                state_changes.iter().try_for_each(Validate::validate)?;
                for w in workers {
                    w.validate()?;
                }
                check_unique(
                    "task_id",
                    workers
                        .iter()
                        .flat_map(|w| w.tasks.iter().map(|t| &t.task_id)),
                )?;
                for p in changed_predictions {
                    p.prediction
                        .validate()
                        .map_err(|e| format!("task {}: {e}", p.task_id))?;
                }
                Ok(())
            }
            PlanReply::Release { unknown, .. } => check_unique("task_id", unknown),
            PlanReply::Predict { prediction, .. } => prediction.validate(),
            PlanReply::Ack { .. } => Ok(()),
            PlanReply::Error { message, .. } => check_nonempty("message", message),
        }
    }
}
