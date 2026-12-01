//! The worker behind `slurm-lustre-scheduler run <worker-dir>`: it runs the
//! tasks of one batch inside one Slurm job, enforces per-task time and memory
//! limits and writes the result manifest (plan §1.3, §3.3).
//!
//! Linux only: it uses `/proc`, `signalfd`, `epoll`, pidfds and
//! `PR_SET_CHILD_SUBREAPER`.

mod io;
mod manifest;
mod outcome;
mod procfs;
mod sys;
mod task;
mod track;
mod worker;

use std::time::Duration;

pub use worker::{run, ExitStatus};

/// Name of the file the worker reads its batch from, inside its directory.
pub const BATCH_FILE_NAME: &str = "batch.json";

/// Name of the append-only result manifest, inside the worker directory.
pub const MANIFEST_FILE_NAME: &str = "manifest.jsonl";

/// The worker's stdout stream, shared by all its tasks (Q8 (ii)).
pub const OUTPUT_OUT_NAME: &str = "output.out";

/// The worker's stderr stream, shared by all its tasks.
pub const OUTPUT_ERR_NAME: &str = "output.err";

/// The directory of the per-task stdout/stderr files (`<task_id>.out|.err`),
/// copied from the streams for failed tasks (or all, `task_output_files`).
pub const TASKS_DIR_NAME: &str = "tasks";

/// The worker's temporary directory (one per task inside it with
/// `per_task_tmpdir`); emptied at exit.
pub const TMP_DIR_NAME: &str = "tmp";

/// The environment variable that tags every process of a task.
pub const TASK_ID_ENV: &str = "SLS_TASK_ID";

/// A non-zero exit followed by a SIGTERM to the worker within this window
/// counts as `interrupted` (R16).
pub const INTERRUPT_WINDOW: Duration = Duration::from_secs(2);

/// Test hook: milliseconds the output writer sleeps after each write,
/// emulating a slow file system.
pub const TEST_WRITE_DELAY_ENV: &str = "SLS_WORKER_TEST_WRITE_DELAY_MS";

/// Test hook: milliseconds the PSS helper sleeps before each
/// `smaps_rollup` read, emulating a large process (R1).
pub const TEST_PSS_DELAY_ENV: &str = "SLS_WORKER_TEST_PSS_DELAY_MS";

/// Test hook: the hard deadline, in seconds after the worker's start,
/// instead of the walltime's end (a walltime cannot be shorter than the
/// 60 s admission margin).
pub const TEST_HARD_DEADLINE_ENV: &str = "SLS_WORKER_TEST_HARD_DEADLINE_S";

/// Test hook: the n-th chunk write (1-based) to the output streams fails.
pub const TEST_FAIL_WRITE_ENV: &str = "SLS_WORKER_TEST_FAIL_WRITE";

/// The current Unix time in seconds.
pub(crate) fn now_unix() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// A line in the worker log (stderr, i.e. Slurm's `slurm-<id>.out`).
pub(crate) fn log(message: &str) {
    eprintln!("[sls-worker {:.3}] {message}", now_unix());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_are_distinct_plain_names() {
        let names = [
            BATCH_FILE_NAME,
            MANIFEST_FILE_NAME,
            TASKS_DIR_NAME,
            TMP_DIR_NAME,
        ];
        for (i, a) in names.iter().enumerate() {
            assert!(!a.contains('/'));
            for b in &names[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}
