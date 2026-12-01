//! The run records under `runs/` (plan §2): `active.jsonl`, the run index
//! `<run-id>.jsonl`, and the per-worker `<run-id>/<seq>.tasks.json`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::batch::{Output, TaskKind};
use crate::common::{
    check_absolute_path, check_nonempty, check_seconds, check_unique, format_tag, Enveloped,
    Format, Line, RunId, Sha256Hex, SlurmJobId, TaskId, Validate, WorkerName, V1,
};

format_tag!(
    /// `"sls-active"`
    ActiveFormat,
    Format::Active
);
format_tag!(
    /// `"sls-run-index"`
    RunIndexFormat,
    Format::RunIndex
);
format_tag!(
    /// `"sls-tasks"`
    TasksFormat,
    Format::Tasks
);

// ---------------------------------------------------------------------------
// runs/active.jsonl

/// `start` or `end` of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ActiveEvent {
    Start,
    End,
}

/// One line of `runs/active.jsonl`. Every line carries `format` and
/// `version`, so the file needs no header and has no creation race. It is
/// never compacted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-active: line of runs/active.jsonl")]
pub struct ActiveLine {
    pub format: ActiveFormat,
    pub version: V1,
    pub event: ActiveEvent,
    pub run_id: RunId,
    pub at: f64,
    /// For `end` written by a recovering run: that run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<RunId>,
}

impl Enveloped for ActiveLine {
    const FORMAT: Format = Format::Active;
}

impl Validate for ActiveLine {
    fn validate(&self) -> Result<(), String> {
        check_seconds("at", self.at)?;
        if self.event == ActiveEvent::Start && self.by.is_some() {
            return Err("`by` is only allowed on end lines".into());
        }
        Ok(())
    }
}

/// The runs that have a `start` line and no `end` line, in the order of
/// their first `start`: the recovery candidates (plan §2 step 1).
pub fn open_runs<'a>(lines: impl IntoIterator<Item = &'a ActiveLine>) -> Vec<RunId> {
    let mut started: Vec<RunId> = Vec::new();
    let mut ended = std::collections::BTreeSet::new();
    for line in lines {
        match line.event {
            ActiveEvent::Start => {
                if !started.contains(&line.run_id) {
                    started.push(line.run_id.clone());
                }
            }
            ActiveEvent::End => {
                ended.insert(line.run_id.clone());
            }
        }
    }
    started.retain(|r| !ended.contains(r));
    started
}

// ---------------------------------------------------------------------------
// runs/<run-id>.jsonl

/// How other runs judge whether this run is alive (plan §1.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Liveness {
    /// The run holds `flock(LOCK_EX)` on its index; coherent across nodes.
    Flock,
    /// `alive` lines every 5 min (plus a best-effort flock).
    Heartbeat,
}

/// The header line of a run index, written and fsynced after the flock is
/// taken and before `start` is appended to `active.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-run-index: header line of runs/<run-id>.jsonl")]
pub struct RunIndexHeader {
    pub format: RunIndexFormat,
    pub version: V1,
    pub run_id: RunId,
    /// The host name of the main process.
    pub host: String,
    /// `/proc/sys/kernel/random/boot_id`, if readable: a pid check is only
    /// meaningful within one boot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boot_id: Option<String>,
    pub pid: u32,
    /// Field 22 (`starttime`, clock ticks since boot) of
    /// `/proc/<pid>/stat`: together with the pid it identifies the process.
    pub pid_start_ticks: u64,
    /// When the run started (Unix seconds).
    pub started_at: f64,
    pub plugin_version: String,
    pub snakemake_version: String,
    pub liveness: Liveness,
}

/// An event line of a run index. Each one is a single `write()` plus
/// `fsync`. `seq` names a worker of this run, unless a `run_id` is given.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
#[schemars(title = "sls-run-index: event line of runs/<run-id>.jsonl")]
pub enum RunIndexLine {
    /// Written before `sbatch`.
    Submitting { at: f64, seq: u32 },
    /// `sbatch` returned the id, or the existence check found the job.
    Submitted {
        at: f64,
        seq: u32,
        slurm_job_id: SlurmJobId,
    },
    /// The existence check found no job: its tasks are released.
    Abandoned { at: f64, seq: u32 },
    /// The worker's results were collected. `run_id` is given for a worker
    /// of another run that this run adopted.
    Collected {
        at: f64,
        seq: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        run_id: Option<RunId>,
    },
    /// The run was cancelled (Ctrl-C, `cancel_jobs`).
    Cancelled { at: f64 },
    /// This run adopted a worker of a dead run.
    Adopted {
        at: f64,
        run_id: RunId,
        seq: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slurm_job_id: Option<SlurmJobId>,
    },
    /// Heartbeat (heartbeat liveness only), every 5 min.
    Alive { at: f64 },
    /// The run ended; `recovered_by` when another run wrote it.
    Ended {
        at: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        recovered_by: Option<RunId>,
    },
}

impl Enveloped for RunIndexHeader {
    const FORMAT: Format = Format::RunIndex;
}

impl Line for RunIndexLine {}

impl Validate for RunIndexHeader {
    fn validate(&self) -> Result<(), String> {
        check_nonempty("host", &self.host)?;
        if let Some(boot_id) = &self.boot_id {
            check_nonempty("boot_id", boot_id)?;
        }
        check_seconds("started_at", self.started_at)?;
        check_nonempty("plugin_version", &self.plugin_version)?;
        check_nonempty("snakemake_version", &self.snakemake_version)
    }
}

impl RunIndexLine {
    pub fn at(&self) -> f64 {
        match self {
            RunIndexLine::Submitting { at, .. }
            | RunIndexLine::Submitted { at, .. }
            | RunIndexLine::Abandoned { at, .. }
            | RunIndexLine::Collected { at, .. }
            | RunIndexLine::Cancelled { at }
            | RunIndexLine::Adopted { at, .. }
            | RunIndexLine::Alive { at }
            | RunIndexLine::Ended { at, .. } => *at,
        }
    }
}

impl Validate for RunIndexLine {
    fn validate(&self) -> Result<(), String> {
        check_seconds("at", self.at())
    }
}

// ---------------------------------------------------------------------------
// runs/<run-id>/<seq>.tasks.json

/// `runs/<run-id>/<seq>.tasks.json`: the paths and command hash of every
/// task of a worker, written before `sbatch` and kept out of the index
/// (R18). Recovery uses it for the conflict map and the orphan match map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-tasks: runs/<run-id>/<seq>.tasks.json")]
pub struct WorkerTasks {
    pub format: TasksFormat,
    pub version: V1,
    pub run_id: RunId,
    pub seq: u32,
    pub worker: WorkerName,
    pub tasks: Vec<TaskPaths>,
}

/// The paths of one task, absolute and lexically normalized.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TaskPaths {
    pub task_id: TaskId,
    pub rule: String,
    pub kind: TaskKind,
    pub outputs: Vec<Output>,
    pub logs: Vec<String>,
    pub inputs: Vec<String>,
    /// `sha256(job.shellcmd)` as rendered in `run_jobs`; `shell` tasks only
    /// (fallback orphans are never reused).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shellcmd_sha256: Option<Sha256Hex>,
}

impl Enveloped for WorkerTasks {
    const FORMAT: Format = Format::Tasks;
}

impl Validate for WorkerTasks {
    fn validate(&self) -> Result<(), String> {
        let expected = WorkerName::new(&self.run_id, self.seq);
        if self.worker != expected {
            return Err(format!(
                "worker {} does not match run_id and seq ({expected})",
                self.worker
            ));
        }
        if self.tasks.is_empty() {
            return Err("a worker has at least one task".into());
        }
        check_unique("task_id", self.tasks.iter().map(|t| &t.task_id))?;
        for task in &self.tasks {
            let ctx = |e: String| format!("task {}: {e}", task.task_id);
            check_nonempty("rule", &task.rule).map_err(ctx)?;
            for output in &task.outputs {
                check_absolute_path("outputs.path", &output.path).map_err(ctx)?;
            }
            for path in task.logs.iter().chain(&task.inputs) {
                check_absolute_path("path", path).map_err(ctx)?;
            }
            match (task.kind, &task.shellcmd_sha256) {
                (TaskKind::Shell, None) => {
                    return Err(ctx("a shell task needs shellcmd_sha256".into()))
                }
                (TaskKind::Fallback, Some(_)) => {
                    return Err(ctx("a fallback task has no shellcmd_sha256".into()))
                }
                _ => {}
            }
        }
        Ok(())
    }
}
