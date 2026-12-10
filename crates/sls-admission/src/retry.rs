//! In-worker retries after a limit hit (Q9, revisited 2026-12-10; plan
//! §3.3 step 8a, §5.4).
//!
//! When a task's run ends with `time_limit` or `mem_limit`, the worker may
//! run it again at once with only that limit doubled, exactly as the plugin
//! would escalate it (plan §5.4, `sls_predict::limits::Escalation`):
//! 2 × max(limit, measured), clamped to the cap, never a jump to the
//! declared value; hits below the declared value are never limited, hits
//! at or above it only if `max_limit_retries` is set (the plugin sends what
//! is left of it). The worker does this only if the retry fits the worker:
//! its admission memory (what `--mem` leaves after the worker overhead,
//! which also holds the watchdog headroom) and cores, and the remaining
//! walltime ([`crate::time_budget`]). Otherwise, and for every other
//! outcome (a kernel OOM kill among them), the run goes back to the plugin,
//! which re-plans it as before.
//!
//! The retry then waits for admission like any other task, so it never
//! overcommits the memory the tasks next to it were admitted with.

use sls_schema::batch::{Task, WorkerRetry};

use crate::Capacity;

const MIB: u64 = 1 << 20;

/// The limit a run hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    Time,
    Mem,
}

/// The limits of an in-worker retry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetryLimits {
    pub time_limit_s: f64,
    pub mem_limit_bytes: u64,
    pub admission_mem_bytes: u64,
    pub planned_time_s: f64,
    /// The hit was at or above the declared value: it uses up one of the
    /// task's `*_retries_left`, if those are limited.
    pub counted: bool,
}

/// Why a run is handed back to the plugin instead of being retried here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandBack {
    /// The batch allows no in-worker retry of this task.
    NotEnabled,
    /// The limit was hit at its cap: the plugin reports an error.
    AtCap,
    /// `max_limit_retries` hits at or above the declared value: the plugin
    /// reports an error.
    TooManyRetries,
    /// The doubled memory exceeds the worker's admission memory.
    MemoryDoesNotFit,
    /// The retry's planned time exceeds the remaining walltime budget.
    TimeDoesNotFit,
}

impl std::fmt::Display for HandBack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HandBack::NotEnabled => "no in-worker retries for this task",
            HandBack::AtCap => "the limit was hit at its cap",
            HandBack::TooManyRetries => "max_limit_retries hits above the declared value",
            HandBack::MemoryDoesNotFit => "the doubled memory limit does not fit the worker",
            HandBack::TimeDoesNotFit => "the retry does not fit the remaining walltime",
        })
    }
}

/// 2 × max(old, measured, 1), clamped to the cap; `None` for a hit at the
/// cap. The same rule as `sls_predict::limits::escalate`.
pub fn double_limit(old: f64, measured: f64, cap: f64) -> Option<f64> {
    if old >= cap {
        return None;
    }
    Some((2.0 * old.max(measured).max(1.0)).min(cap))
}

/// A memory limit in whole MiB: rounded up (0.5 byte slack for float
/// noise), within [1 MiB, the cap rounded down]. The same rule as
/// `sls_predict::limits::limit_bytes`.
pub fn whole_mib_limit(x: f64, cap: u64) -> u64 {
    let cap_mib = (cap / MIB).max(1);
    let mib = ((x - 0.5) / MIB as f64).ceil().max(0.0) as u64;
    mib.clamp(1, cap_mib) * MIB
}

/// The in-worker retry of `task` (with its current limits) after a hit of
/// `hit`; `measured` is the run's wall time (time) or peak (memory);
/// `time_budget_s` is the worker's remaining time budget now.
pub fn retry_limits(
    task: &Task,
    caps: Option<&WorkerRetry>,
    capacity: Capacity,
    hit: Hit,
    measured: f64,
    time_budget_s: f64,
) -> Result<RetryLimits, HandBack> {
    let (Some(caps), Some(retry)) = (caps, task.retry.as_ref()) else {
        return Err(HandBack::NotEnabled);
    };
    let mut next = RetryLimits {
        time_limit_s: task.time_limit_s,
        mem_limit_bytes: task.mem_limit_bytes,
        admission_mem_bytes: task.admission_mem_bytes,
        planned_time_s: task.planned_time_s,
        counted: false,
    };
    match hit {
        Hit::Time => {
            let old = task.time_limit_s;
            let new = double_limit(old, measured, caps.time_cap_s).ok_or(HandBack::AtCap)?;
            next.counted = old >= retry.declared_time_s;
            if next.counted && retry.time_retries_left == Some(0) {
                return Err(HandBack::TooManyRetries);
            }
            next.time_limit_s = new;
            // The run is known to take longer than the old limit: plan
            // with the whole new limit.
            next.planned_time_s = new;
        }
        Hit::Mem => {
            let cap = (caps.mem_cap_bytes / MIB).max(1) * MIB;
            let old = task.mem_limit_bytes as f64;
            let new = double_limit(old, measured, cap as f64).ok_or(HandBack::AtCap)?;
            next.counted = task.mem_limit_bytes >= retry.declared_mem_bytes;
            if next.counted && retry.mem_retries_left == Some(0) {
                return Err(HandBack::TooManyRetries);
            }
            next.mem_limit_bytes = whole_mib_limit(new, cap);
            // Admission keeps its distance below the limit (Q5: equal by
            // default), so it grows by as much as the limit.
            next.admission_mem_bytes = task.admission_mem_bytes
                + (next.mem_limit_bytes.saturating_sub(task.mem_limit_bytes));
        }
    }
    if next.admission_mem_bytes > capacity.mem_bytes || task.threads > capacity.cores {
        return Err(HandBack::MemoryDoesNotFit);
    }
    // A non-finite planned time or budget never fits.
    if !next.planned_time_s.is_finite()
        || !time_budget_s.is_finite()
        || next.planned_time_s > time_budget_s
    {
        return Err(HandBack::TimeDoesNotFit);
    }
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sls_schema::batch::{TaskKind, TaskRetry};
    use std::collections::BTreeMap;

    const GIB: u64 = 1 << 30;

    fn task(time: f64, mem: u64, retry: Option<TaskRetry>) -> Task {
        Task {
            task_id: sls_schema::TaskId::new(1, 1),
            rule: "r".into(),
            kind: TaskKind::Shell,
            workdir: "/w".into(),
            executable: "/bin/true".into(),
            argv0: "true".into(),
            args: Some(vec![]),
            script_file: None,
            env_set: BTreeMap::new(),
            env_unset: vec![],
            env_prepend: None,
            outputs: vec![],
            logs: vec![],
            threads: 1,
            mem_limit_bytes: mem,
            admission_mem_bytes: mem,
            time_limit_s: time,
            planned_time_s: time / 2.0,
            order: 0,
            retry,
        }
    }

    fn unlimited() -> Option<TaskRetry> {
        Some(TaskRetry {
            declared_time_s: 3600.0,
            declared_mem_bytes: 400_000 * MIB,
            time_retries_left: None,
            mem_retries_left: None,
        })
    }

    const CAPS: WorkerRetry = WorkerRetry {
        time_cap_s: 40_995.0,
        mem_cap_bytes: 481 * GIB,
    };
    const BIG: Capacity = Capacity {
        cores: 16,
        mem_bytes: 64 * GIB,
    };

    #[test]
    fn memory_doubles_the_larger_of_limit_and_peak() {
        let t = task(60.0, 256 * MIB, unlimited());
        let r = retry_limits(&t, Some(&CAPS), BIG, Hit::Mem, 363.5 * MIB as f64, 3000.0).unwrap();
        assert_eq!(r.mem_limit_bytes, 727 * MIB);
        assert_eq!(r.admission_mem_bytes, 727 * MIB);
        assert_eq!(r.time_limit_s, 60.0);
        assert!(!r.counted);
    }

    #[test]
    fn time_doubles_and_plans_with_the_new_limit() {
        let t = task(60.0, GIB, unlimited());
        let r = retry_limits(&t, Some(&CAPS), BIG, Hit::Time, 61.0, 3000.0).unwrap();
        assert_eq!((r.time_limit_s, r.planned_time_s), (122.0, 122.0));
        assert_eq!(r.mem_limit_bytes, GIB);
    }

    #[test]
    fn hands_back_what_does_not_fit_or_is_not_enabled() {
        let t = task(60.0, 40 * GIB, unlimited());
        assert_eq!(
            retry_limits(&t, Some(&CAPS), BIG, Hit::Mem, 0.0, 3000.0),
            Err(HandBack::MemoryDoesNotFit)
        );
        let t = task(2000.0, GIB, unlimited());
        assert_eq!(
            retry_limits(&t, Some(&CAPS), BIG, Hit::Time, 2000.0, 3000.0),
            Err(HandBack::TimeDoesNotFit)
        );
        let t = task(60.0, GIB, None);
        assert_eq!(
            retry_limits(&t, Some(&CAPS), BIG, Hit::Time, 61.0, 3000.0),
            Err(HandBack::NotEnabled)
        );
        let t = task(60.0, GIB, unlimited());
        assert_eq!(
            retry_limits(&t, None, BIG, Hit::Time, 61.0, 3000.0),
            Err(HandBack::NotEnabled)
        );
    }

    #[test]
    fn clamped_to_the_cap_and_a_hit_at_the_cap_goes_back() {
        let caps = WorkerRetry {
            time_cap_s: 100.0,
            mem_cap_bytes: 3 * GIB,
        };
        let t = task(60.0, 2 * GIB, unlimited());
        let r = retry_limits(&t, Some(&caps), BIG, Hit::Time, 61.0, 3000.0).unwrap();
        assert_eq!(r.time_limit_s, 100.0);
        let r = retry_limits(&t, Some(&caps), BIG, Hit::Mem, 0.0, 3000.0).unwrap();
        assert_eq!(r.mem_limit_bytes, 3 * GIB);
        let t = task(100.0, 3 * GIB, unlimited());
        assert_eq!(
            retry_limits(&t, Some(&caps), BIG, Hit::Time, 100.0, 3000.0),
            Err(HandBack::AtCap)
        );
        assert_eq!(
            retry_limits(&t, Some(&caps), BIG, Hit::Mem, 0.0, 3000.0),
            Err(HandBack::AtCap)
        );
    }

    #[test]
    fn only_hits_at_or_above_the_declared_value_are_counted() {
        let retry = Some(TaskRetry {
            declared_time_s: 100.0,
            declared_mem_bytes: GIB,
            time_retries_left: Some(0),
            mem_retries_left: Some(1),
        });
        // Below the declared value: not counted, even with nothing left.
        let t = task(60.0, 512 * MIB, retry.clone());
        let r = retry_limits(&t, Some(&CAPS), BIG, Hit::Time, 61.0, 3000.0).unwrap();
        assert!(!r.counted);
        let r = retry_limits(&t, Some(&CAPS), BIG, Hit::Mem, 0.0, 3000.0).unwrap();
        assert!(!r.counted);
        // At or above it: counted, and refused when nothing is left.
        let t = task(100.0, GIB, retry);
        assert_eq!(
            retry_limits(&t, Some(&CAPS), BIG, Hit::Time, 100.0, 3000.0),
            Err(HandBack::TooManyRetries)
        );
        let r = retry_limits(&t, Some(&CAPS), BIG, Hit::Mem, 0.0, 3000.0).unwrap();
        assert!(r.counted);
    }

    #[test]
    fn admission_keeps_its_distance_below_the_limit() {
        let mut t = task(60.0, GIB, unlimited());
        t.admission_mem_bytes = 512 * MIB;
        let r = retry_limits(&t, Some(&CAPS), BIG, Hit::Mem, 0.0, 3000.0).unwrap();
        assert_eq!(r.mem_limit_bytes, 2 * GIB);
        assert_eq!(r.admission_mem_bytes, 1536 * MIB);
    }
}
