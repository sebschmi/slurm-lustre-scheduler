//! `workers/<run-id>/<seq>/batch.json`: what one worker runs (plan §3.1).
//! Written by the plugin before `sbatch`, read once by the worker.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::common::{
    check_absolute_path, check_no_nul, check_nonempty, check_path, check_positive_seconds,
    check_seconds, check_unique, check_whole_mib, check_whole_minutes, check_whole_seconds,
    deserialize_unique_map, format_tag, Enveloped, Format, RunId, TaskId, Validate, WorkerName, V1,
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
    /// Whether the worker creates the parent dirs of outputs and logs
    /// (Q1, provisional default false: the plugin creates them).
    pub worker_creates_dirs: bool,
    /// One TMPDIR per task instead of one per worker.
    pub per_task_tmpdir: bool,
    /// The bound of each per-task stdout/stderr buffer.
    pub io_buffer_bytes: u64,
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
        Ok(())
    }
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
