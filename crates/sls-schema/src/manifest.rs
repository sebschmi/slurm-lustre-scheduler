//! `workers/<run-id>/<seq>/manifest.jsonl`: the worker's append-only result
//! log (plan §3.3 step 8). A header line, then one line per event; the last
//! line per task wins and a torn last line is ignored.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::common::{
    check_nonempty, check_positive_seconds, check_seconds, check_whole_mib, format_tag, Enveloped,
    Format, Line, RunId, SlurmJobId, TaskId, Validate, WorkerName, V1,
};

format_tag!(
    /// `"sls-manifest"`
    ManifestFormat,
    Format::Manifest
);

/// The first line, written and fsynced before the first task starts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "sls-manifest: header line of manifest.jsonl")]
pub struct ManifestHeader {
    pub format: ManifestFormat,
    pub version: V1,
    pub worker: WorkerName,
    pub run_id: RunId,
    pub seq: u32,
    /// `SLURM_JOB_ID`, if set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slurm_job_id: Option<SlurmJobId>,
    pub host: String,
    pub pid: u32,
    /// When the worker started (Unix seconds).
    pub started_at: f64,
    /// The version of the binary that runs the worker.
    pub plugin_version: String,
}

/// How a task ended (plan §3.3 step 7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// Exit status 0.
    Ok,
    /// The worker killed the task at its time limit.
    TimeLimit,
    /// The worker killed the task at its memory limit.
    MemLimit,
    /// The kernel's OOM killer killed it (memory.events oom_kill rose).
    OomKilled,
    /// The worker was terminating, or a non-zero exit was followed by a
    /// SIGTERM to the worker within 2 s.
    Interrupted,
    /// Any other failure.
    Error,
    /// Killed by a SIGKILL the worker did not send, without an OOM kill.
    ErrorSigkill,
}

impl Outcome {
    /// Whether a run with this outcome is a censored observation.
    pub fn is_censored(self) -> bool {
        matches!(
            self,
            Outcome::TimeLimit | Outcome::MemLimit | Outcome::OomKilled | Outcome::Interrupted
        )
    }
}

/// Why a task was not started.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NotStartedReason {
    /// It can never fit the worker's cores or memory.
    DoesNotFit,
    /// Not enough walltime left for its planned time.
    Walltime,
    /// The worker stopped admitting (USR1, term lead or SIGTERM).
    Stopping,
}

/// Why the worker stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkerDoneReason {
    /// Every task finished or was not started.
    Completed,
    /// It reached walltime − term_lead and interrupted its tasks.
    TermLead,
    /// It received SIGTERM.
    Sigterm,
}

/// An event line after the header.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
#[schemars(title = "sls-manifest: event line of manifest.jsonl")]
pub enum ManifestLine {
    /// The task was spawned.
    Started { task_id: TaskId, at: f64, pid: u32 },
    /// The task ended. `exit_code` for a normal exit, `signal` for a death
    /// by signal, neither if it never ran (e.g. its preparation failed).
    Finished {
        task_id: TaskId,
        at: f64,
        /// When the task was spawned (Unix seconds), derived as
        /// `at − wall_s` (`wall_s` from a monotonic clock).
        started_at: f64,
        outcome: Outcome,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signal: Option<i32>,
        wall_s: f64,
        cpu_s: f64,
        /// The sampled peak of an estimate of the memory the worker enforces
        /// the limit on: the proportional `Pss_Anon + Pss_Shmem + SwapPss`
        /// sum of the last read plus the growth of the status sum
        /// `RssAnon + RssShmem + VmSwap` since then (never above the status
        /// sum; the status sum before any read). 0 if the task ended before
        /// the first sample.
        peak_rss_bytes: u64,
        /// The largest `ru_maxrss` of the task's processes the worker reaped
        /// (its main process includes its waited-for descendants): resident
        /// memory including file pages, of one process. Not sampled, so
        /// also known for short tasks.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        maxrss_bytes: Option<u64>,
        /// Preparation time (deleting old outputs, creating dirs), not part
        /// of `wall_s`.
        overhead_s: f64,
        /// Where the task's stdout is in the worker's `output.out`:
        /// `[offset, length]` pairs, ascending, adjacent ones merged
        /// (Q8 (ii)).
        stdout_extents: Vec<(u64, u64)>,
        /// Likewise in `output.err`.
        stderr_extents: Vec<(u64, u64)>,
        /// The extents cover all of the task's output. `false` only if the
        /// line had to be written before its output was flushed (a hard
        /// deadline, a SIGTERM, a pipe held open by an escaped process);
        /// the listed extents are exact either way.
        output_complete: bool,
    },
    /// The task was never started.
    NotStarted {
        task_id: TaskId,
        at: f64,
        reason: NotStartedReason,
    },
    /// The task was running when the worker began to terminate; the
    /// measurements so far.
    Interrupted {
        task_id: TaskId,
        at: f64,
        started_at: f64,
        wall_s: f64,
        cpu_s: f64,
        peak_rss_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        maxrss_bytes: Option<u64>,
        overhead_s: f64,
        stdout_extents: Vec<(u64, u64)>,
        stderr_extents: Vec<(u64, u64)>,
        /// Always `false` for a running task's measurements so far, unless
        /// its output ended already.
        output_complete: bool,
    },
    /// The worker runs the task again, after the `finished` line before
    /// this one hit its time or memory limit, with only that limit doubled
    /// (in-worker retry, Q9). The lines after it belong to the new attempt.
    Retried {
        task_id: TaskId,
        at: f64,
        /// The new attempt in this worker (2 for the first retry).
        attempt: u32,
        /// The new attempt's limits.
        time_limit_s: f64,
        mem_limit_bytes: u64,
        admission_mem_bytes: u64,
        planned_time_s: f64,
    },
    /// The worker is done (the last line of a complete manifest).
    WorkerDone { at: f64, reason: WorkerDoneReason },
}

impl Enveloped for ManifestHeader {
    const FORMAT: Format = Format::Manifest;
}

impl Line for ManifestLine {}

impl Validate for ManifestHeader {
    fn validate(&self) -> Result<(), String> {
        let expected = WorkerName::new(&self.run_id, self.seq);
        if self.worker != expected {
            return Err(format!(
                "worker {} does not match run_id and seq ({expected})",
                self.worker
            ));
        }
        check_nonempty("host", &self.host)?;
        check_seconds("started_at", self.started_at)?;
        check_nonempty("plugin_version", &self.plugin_version)
    }
}

impl Validate for ManifestLine {
    fn validate(&self) -> Result<(), String> {
        match self {
            ManifestLine::Started { at, .. }
            | ManifestLine::NotStarted { at, .. }
            | ManifestLine::WorkerDone { at, .. } => check_seconds("at", *at),
            ManifestLine::Retried {
                at,
                attempt,
                time_limit_s,
                mem_limit_bytes,
                admission_mem_bytes,
                planned_time_s,
                ..
            } => {
                check_seconds("at", *at)?;
                if *attempt < 2 {
                    return Err(format!("retried attempt {attempt} must be >= 2"));
                }
                check_positive_seconds("time_limit_s", *time_limit_s)?;
                check_seconds("planned_time_s", *planned_time_s)?;
                check_whole_mib("mem_limit_bytes", *mem_limit_bytes)?;
                check_whole_mib("admission_mem_bytes", *admission_mem_bytes)?;
                if admission_mem_bytes > mem_limit_bytes {
                    return Err("admission_mem_bytes exceeds mem_limit_bytes".into());
                }
                Ok(())
            }
            ManifestLine::Finished {
                at,
                started_at,
                outcome,
                exit_code,
                signal,
                wall_s,
                cpu_s,
                overhead_s,
                stdout_extents,
                stderr_extents,
                ..
            } => {
                check_seconds("at", *at)?;
                check_started_at(*started_at, *at)?;
                check_seconds("wall_s", *wall_s)?;
                check_seconds("cpu_s", *cpu_s)?;
                check_seconds("overhead_s", *overhead_s)?;
                check_extents("stdout_extents", stdout_extents)?;
                check_extents("stderr_extents", stderr_extents)?;
                if exit_code.is_some() && signal.is_some() {
                    return Err("at most one of exit_code and signal".into());
                }
                if *outcome == Outcome::Ok && *exit_code != Some(0) {
                    return Err("outcome ok requires exit_code 0".into());
                }
                if *outcome != Outcome::Ok && *exit_code == Some(0) {
                    return Err(format!("exit_code 0 with outcome {outcome:?}"));
                }
                Ok(())
            }
            ManifestLine::Interrupted {
                at,
                started_at,
                wall_s,
                cpu_s,
                overhead_s,
                stdout_extents,
                stderr_extents,
                ..
            } => {
                check_seconds("at", *at)?;
                check_started_at(*started_at, *at)?;
                check_seconds("wall_s", *wall_s)?;
                check_seconds("cpu_s", *cpu_s)?;
                check_seconds("overhead_s", *overhead_s)?;
                check_extents("stdout_extents", stdout_extents)?;
                check_extents("stderr_extents", stderr_extents)
            }
        }
    }
}

/// Extents: each `[offset, length]` with length ≥ 1, ascending and not
/// overlapping, adjacent ones merged (so each starts after the previous one
/// ends), and the end within u64.
fn check_extents(name: &str, extents: &[(u64, u64)]) -> Result<(), String> {
    let mut previous_end: Option<u64> = None;
    for &(offset, length) in extents {
        if length == 0 {
            return Err(format!("{name}: extent at {offset} has length 0"));
        }
        let end = offset
            .checked_add(length)
            .ok_or_else(|| format!("{name}: extent at {offset} overflows"))?;
        if previous_end.is_some_and(|p| offset <= p) {
            return Err(format!(
                "{name}: extents must ascend without overlap or adjacency, got {offset} after \
                 an extent ending at {}",
                previous_end.unwrap_or(0)
            ));
        }
        previous_end = Some(end);
    }
    Ok(())
}

/// `started_at` is derived by the worker as `at − wall_s`, with `wall_s`
/// measured on a monotonic clock, so a wall-clock step may put it anywhere;
/// it is not compared with `at`.
fn check_started_at(started_at: f64, _at: f64) -> Result<(), String> {
    check_seconds("started_at", started_at)
}

impl ManifestLine {
    /// The task the line is about (`None` for `worker_done`).
    pub fn task_id(&self) -> Option<&TaskId> {
        match self {
            ManifestLine::Started { task_id, .. }
            | ManifestLine::Finished { task_id, .. }
            | ManifestLine::NotStarted { task_id, .. }
            | ManifestLine::Interrupted { task_id, .. }
            | ManifestLine::Retried { task_id, .. } => Some(task_id),
            ManifestLine::WorkerDone { .. } => None,
        }
    }
}

/// The state of a worker as its manifest records it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ManifestSummary {
    /// The last line per task (last line wins).
    pub tasks: BTreeMap<TaskId, ManifestLine>,
    /// The last `worker_done` line.
    pub worker_done: Option<ManifestLine>,
}

impl ManifestSummary {
    pub fn from_lines<'a>(lines: impl IntoIterator<Item = &'a ManifestLine>) -> Self {
        let mut summary = ManifestSummary::default();
        for line in lines {
            match line.task_id() {
                Some(task_id) => {
                    summary.tasks.insert(task_id.clone(), line.clone());
                }
                None => summary.worker_done = Some(line.clone()),
            }
        }
        summary
    }
}
