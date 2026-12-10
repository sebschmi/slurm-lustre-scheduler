//! `workers/<run-id>/<seq>/batch.json`: what one worker runs (plan §3.1).
//! Written by the plugin before `sbatch`, read once by the worker.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::common::{
    check_absolute_path, check_no_nul, check_nonempty, check_opt_seconds, check_path,
    check_positive_seconds, check_seconds, check_unique, check_whole_mib, check_whole_minutes,
    check_whole_seconds, deserialize_unique_map, format_tag, Enveloped, Format, RunId, TaskId,
    Validate, WorkerName, V1,
};

format_tag!(
    /// `"sls-batch"`
    BatchFormat,
    Format::Batch
);

/// `batch.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-batch: batch.json of one worker")]
pub struct Batch {
    pub format: BatchFormat,
    pub version: V1,
    pub worker: WorkerSpec,
    /// At least one task. Their `order`s are distinct.
    pub tasks: Vec<Task>,
}

/// The worker as submitted (plan §3.1 `worker`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkerSpec {
    /// `sls-<run_id>-<seq>`, also the Slurm job name.
    pub name: WorkerName,
    pub seq: u32,
    pub run_id: RunId,
    /// `--cpus-per-task`.
    pub cores: u32,
    /// `--mem`, in bytes (a whole number of MiB).
    pub mem_bytes: u64,
    /// The cores the worker may hand out to tasks (the simulated peak,
    /// ≤ `cores`).
    pub admission_cores: u32,
    /// The memory the worker may hand out to tasks (the simulated peak,
    /// ≤ `mem_bytes`).
    pub admission_mem_bytes: u64,
    /// `--time`, in seconds: a whole number of minutes.
    pub walltime_s: f64,
    /// The `--signal=B:USR1@<grace>` lead time.
    pub grace_s: f64,
    /// The worker interrupts its tasks at walltime − `term_lead_s`.
    pub term_lead_s: f64,
    /// The version of the plugin that wrote the batch (= binary version).
    pub plugin_version: String,
    /// The period of the memory/time watchdog (0.5 s by default).
    pub watchdog_interval_s: f64,
    /// Override of the cgroup `memory.events` path (tests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_events_path: Option<String>,
    /// The manifest is fsynced at least this often.
    pub fsync_interval_s: f64,
    /// One TMPDIR per task instead of one per worker.
    pub per_task_tmpdir: bool,
    /// The bound of each per-task stdout/stderr buffer.
    pub io_buffer_bytes: u64,
    /// Delay between SIGTERM and SIGKILL at a task's time limit (default
    /// [`WorkerSpec::DEFAULT_KILL_DELAY_S`]; tests scale it down).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kill_delay_s: Option<f64>,
    /// Delay between SIGTERM and SIGKILL at walltime − `term_lead_s`
    /// (default [`WorkerSpec::DEFAULT_TERM_LEAD_KILL_DELAY_S`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub term_lead_kill_delay_s: Option<f64>,
    /// After a SIGTERM to the worker, how long it waits for its tasks before
    /// SIGKILL (default [`WorkerSpec::DEFAULT_SIGTERM_WAIT_S`], below Slurm's
    /// KillWait of 30 s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigterm_wait_s: Option<f64>,
    /// Which tasks get `tasks/<task_id>.out|.err` copied from the worker's
    /// output streams (Q8 (ii)); default `failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_output_files: Option<TaskOutputFiles>,
    /// In-worker retries after a time or memory limit hit (Q9, revisited
    /// 2026-12-10); absent: the worker never retries a task itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry: Option<WorkerRetry>,
}

/// The caps an in-worker retry's limits are clamped to (plan §4.2, §5.4):
/// the task time cap and the task memory cap of the workers' constraint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkerRetry {
    pub time_cap_s: f64,
    /// A whole number of MiB.
    pub mem_cap_bytes: u64,
}

/// What a task's in-worker retry needs of the plugin's escalation state
/// (plan §5.4): the declared values, from which limit hits are counted,
/// and how many such hits are still allowed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TaskRetry {
    /// The declared runtime (`runtime`, else `cold_start_runtime`).
    pub declared_time_s: f64,
    /// The declared memory (`mem_mib`/`mem_mb`, else Snakemake's default).
    pub declared_mem_bytes: u64,
    /// Time limit hits at or above `declared_time_s` still allowed
    /// (`max_limit_retries` minus those so far); absent: unlimited.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_retries_left: Option<u32>,
    /// Likewise for memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_retries_left: Option<u32>,
}

/// Which tasks get per-task output files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TaskOutputFiles {
    /// Tasks with any outcome other than `ok`.
    #[default]
    Failed,
    /// Every task.
    All,
}

impl WorkerSpec {
    /// Plan §3.3 step 6.
    pub const DEFAULT_KILL_DELAY_S: f64 = 10.0;
    /// Plan §3.3 step 9.
    pub const DEFAULT_TERM_LEAD_KILL_DELAY_S: f64 = 15.0;
    /// Plan §3.3 step 9.
    pub const DEFAULT_SIGTERM_WAIT_S: f64 = 20.0;

    /// `kill_delay_s` or its default.
    pub fn kill_delay(&self) -> f64 {
        self.kill_delay_s.unwrap_or(Self::DEFAULT_KILL_DELAY_S)
    }

    /// `term_lead_kill_delay_s` or its default.
    pub fn term_lead_kill_delay(&self) -> f64 {
        self.term_lead_kill_delay_s
            .unwrap_or(Self::DEFAULT_TERM_LEAD_KILL_DELAY_S)
    }

    /// `sigterm_wait_s` or its default.
    pub fn sigterm_wait(&self) -> f64 {
        self.sigterm_wait_s.unwrap_or(Self::DEFAULT_SIGTERM_WAIT_S)
    }

    /// `task_output_files` or its default.
    pub fn task_output_files(&self) -> TaskOutputFiles {
        self.task_output_files.unwrap_or_default()
    }
}

/// How a task's command was built (plan §3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    /// The rendered shell command of a `shell:` rule.
    Shell,
    /// A Snakemake call that runs this one job (`run:`, `script:`, …).
    Fallback,
}

/// A file or directory path of a task (outputs; inputs in `.tasks.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Output {
    /// Relative to the task's `workdir`, or absolute.
    pub path: String,
    /// A `directory()` output, deleted with `rm -rf`.
    pub is_directory: bool,
}

/// One task (plan §3.1 `tasks[]`). The worker runs `executable` with
/// `argv[0] = argv0` and either the arguments `args`, or the single
/// argument `script_file`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("oneOf" = [
    {"required": ["args"], "properties": {"args": {"type": "array"}}},
    {"required": ["script_file"], "properties": {"script_file": {"type": "string"}}},
]))]
pub struct Task {
    pub task_id: TaskId,
    pub rule: String,
    pub kind: TaskKind,
    /// The absolute working directory of the workflow.
    pub workdir: String,
    pub executable: String,
    pub argv0: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_file: Option<String>,
    /// Variables to set; values are literal. Duplicate keys are an error.
    #[serde(deserialize_with = "deserialize_unique_map")]
    pub env_set: BTreeMap<String, String>,
    /// Variables to remove.
    pub env_unset: Vec<String>,
    /// Variables to prefix, as a `:`-separated search path: the worker sets
    /// `NAME=<value>:<inherited value>`, or `NAME=<value>` if the variable is
    /// unset or empty in the worker's environment. Used for a conda env's
    /// `PATH` (`{"PATH": "<env>/bin"}`), whose inherited value is known only
    /// on the compute node. Values are literal.
    #[serde(
        default,
        deserialize_with = "deserialize_opt_unique_map",
        skip_serializing_if = "Option::is_none"
    )]
    pub env_prepend: Option<BTreeMap<String, String>>,
    pub outputs: Vec<Output>,
    pub logs: Vec<String>,
    pub threads: u32,
    /// The kill limit for the task's memory (RssAnon + RssShmem + VmSwap);
    /// a whole number of MiB (producers round up).
    pub mem_limit_bytes: u64,
    /// The memory admission reserves for the task (Q5: the kill limit by
    /// default; ≤ `mem_limit_bytes`).
    pub admission_mem_bytes: u64,
    /// The kill limit for the task's wall time.
    pub time_limit_s: f64,
    /// The planned (expected) wall time, used by admission.
    pub planned_time_s: f64,
    /// The admission order computed by `plan` (smaller first).
    pub order: u32,
    /// In-worker retries of this task (with the worker's `retry`); absent:
    /// none (e.g. a rule that renders `{resources}` or `{attempt}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry: Option<TaskRetry>,
}

impl Enveloped for Batch {
    const FORMAT: Format = Format::Batch;
}

impl Validate for WorkerSpec {
    fn validate(&self) -> Result<(), String> {
        let expected = WorkerName::new(&self.run_id, self.seq);
        if self.name != expected {
            return Err(format!(
                "worker name {} does not match run_id and seq ({expected})",
                self.name
            ));
        }
        if self.cores == 0 {
            return Err("cores must be >= 1".into());
        }
        if self.admission_cores == 0 || self.admission_cores > self.cores {
            return Err(format!(
                "admission_cores {} must be in 1..=cores ({})",
                self.admission_cores, self.cores
            ));
        }
        if self.admission_mem_bytes > self.mem_bytes {
            return Err(format!(
                "admission_mem_bytes {} exceeds mem_bytes {}",
                self.admission_mem_bytes, self.mem_bytes
            ));
        }
        check_whole_mib("mem_bytes", self.mem_bytes)?;
        check_whole_mib("admission_mem_bytes", self.admission_mem_bytes)?;
        check_whole_minutes("walltime_s", self.walltime_s)?;
        check_whole_seconds("grace_s", self.grace_s)?;
        check_seconds("term_lead_s", self.term_lead_s)?;
        if self.walltime_s <= self.grace_s + self.term_lead_s {
            return Err(format!(
                "walltime_s {} must exceed grace_s + term_lead_s ({})",
                self.walltime_s,
                self.grace_s + self.term_lead_s
            ));
        }
        check_nonempty("plugin_version", &self.plugin_version)?;
        check_positive_seconds("watchdog_interval_s", self.watchdog_interval_s)?;
        check_positive_seconds("fsync_interval_s", self.fsync_interval_s)?;
        if let Some(path) = &self.memory_events_path {
            check_path("memory_events_path", path)?;
        }
        if self.io_buffer_bytes == 0 {
            return Err("io_buffer_bytes must be >= 1".into());
        }
        check_opt_seconds("kill_delay_s", self.kill_delay_s)?;
        check_opt_seconds("term_lead_kill_delay_s", self.term_lead_kill_delay_s)?;
        check_opt_seconds("sigterm_wait_s", self.sigterm_wait_s)?;
        if let Some(retry) = &self.retry {
            check_positive_seconds("retry.time_cap_s", retry.time_cap_s)?;
            check_whole_mib("retry.mem_cap_bytes", retry.mem_cap_bytes)?;
            if retry.mem_cap_bytes == 0 {
                return Err("retry.mem_cap_bytes must be >= 1 MiB".into());
            }
        }
        Ok(())
    }
}

impl Task {
    fn validate_in(&self, worker: &WorkerSpec) -> Result<(), String> {
        check_nonempty("rule", &self.rule)?;
        check_absolute_path("workdir", &self.workdir)?;
        check_path("executable", &self.executable)?;
        check_no_nul("argv0", &self.argv0)?;
        match (&self.args, &self.script_file) {
            (Some(args), None) => {
                for arg in args {
                    check_no_nul("args", arg)?;
                }
            }
            (None, Some(script)) => check_path("script_file", script)?,
            _ => return Err("exactly one of args and script_file must be given".into()),
        }
        for (key, value) in &self.env_set {
            check_env_name(key)?;
            check_no_nul("env_set value", value)?;
        }
        for key in &self.env_unset {
            check_env_name(key)?;
            if self.env_set.contains_key(key) {
                return Err(format!("{key} is both in env_set and env_unset"));
            }
        }
        for (key, value) in self.env_prepend.iter().flatten() {
            check_env_name(key)?;
            check_no_nul("env_prepend value", value)?;
            if self.env_set.contains_key(key) || self.env_unset.contains(key) {
                return Err(format!(
                    "{key} is in env_prepend and in env_set or env_unset"
                ));
            }
        }
        for output in &self.outputs {
            check_path("outputs.path", &output.path)?;
        }
        for log in &self.logs {
            check_path("logs", log)?;
        }
        if self.threads == 0 || self.threads > worker.admission_cores {
            return Err(format!(
                "threads {} must be in 1..=admission_cores ({})",
                self.threads, worker.admission_cores
            ));
        }
        check_whole_mib("mem_limit_bytes", self.mem_limit_bytes)?;
        check_whole_mib("admission_mem_bytes", self.admission_mem_bytes)?;
        if self.admission_mem_bytes > self.mem_limit_bytes {
            return Err(format!(
                "admission_mem_bytes {} exceeds mem_limit_bytes {}",
                self.admission_mem_bytes, self.mem_limit_bytes
            ));
        }
        if self.admission_mem_bytes > worker.admission_mem_bytes {
            return Err(format!(
                "admission_mem_bytes {} exceeds the worker's {}",
                self.admission_mem_bytes, worker.admission_mem_bytes
            ));
        }
        check_positive_seconds("time_limit_s", self.time_limit_s)?;
        check_seconds("planned_time_s", self.planned_time_s)?;
        if let Some(retry) = &self.retry {
            check_positive_seconds("retry.declared_time_s", retry.declared_time_s)?;
        }
        Ok(())
    }
}

/// `deserialize_unique_map` for an optional map (`null` is `None`).
fn deserialize_opt_unique_map<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<BTreeMap<String, String>>, D::Error> {
    #[derive(Deserialize)]
    struct Unique(#[serde(deserialize_with = "deserialize_unique_map")] BTreeMap<String, String>);
    Ok(Option::<Unique>::deserialize(d)?.map(|u| u.0))
}

/// An environment variable name: not empty, no `=` and no NUL.
pub(crate) fn check_env_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.contains('=') || name.contains('\0') {
        Err(format!("invalid environment variable name {name:?}"))
    } else {
        Ok(())
    }
}

impl Validate for Batch {
    fn validate(&self) -> Result<(), String> {
        self.worker.validate().map_err(|e| format!("worker: {e}"))?;
        if self.tasks.is_empty() {
            return Err("a batch has at least one task".into());
        }
        for task in &self.tasks {
            task.validate_in(&self.worker)
                .map_err(|e| format!("task {}: {e}", task.task_id))?;
        }
        check_unique("task_id", self.tasks.iter().map(|t| &t.task_id))?;
        check_unique("order", self.tasks.iter().map(|t| &t.order))?;
        Ok(())
    }
}

impl Batch {
    /// The tasks in admission order.
    pub fn tasks_in_order(&self) -> Vec<&Task> {
        let mut tasks: Vec<&Task> = self.tasks.iter().collect();
        tasks.sort_by_key(|t| t.order);
        tasks
    }
}
