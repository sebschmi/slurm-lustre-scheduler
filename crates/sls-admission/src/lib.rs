//! The admission rule of slurm-lustre-scheduler: which waiting tasks a
//! worker starts. One function, [`admit`], shared by the worker
//! (`sls-worker`) and the packing simulation (`sls-pack`, through
//! [`simulate`]), so that the simulated concurrency equals the worker's
//! (plan §3.3 step 1, §4.2; S19, R5, R15).
//!
//! The rule: go through the waiting tasks in `order` and start each one that
//! fits (skip-ahead first fit). A task fits when
//! - free cores ≥ its `threads`,
//! - free memory ≥ its `admission_mem_bytes`,
//! - remaining walltime − grace − 60 s ≥ its `planned_time_s` (D3, R6).
//!
//! The capacity is the worker's explicit `admission_cores` and
//! `admission_mem_bytes` from `batch.json` (T4, U2), never derived from
//! `--mem`. A task that can never start (it exceeds the capacity, or the
//! remaining time, which only shrinks) is `not_started`.

use sls_schema::batch::{Task, WorkerSpec};
use sls_schema::manifest::NotStartedReason;

/// The safety margin of the walltime rule, in seconds (plan §3.3 step 1).
pub const WALLTIME_MARGIN_S: f64 = 60.0;

/// Free resources of a worker at one moment. Seconds are f64, as in all
/// formats (`sls-schema`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Free {
    pub cores: u32,
    pub mem_bytes: u64,
    /// Remaining walltime − grace − 60 s, in seconds ([`time_budget`]).
    pub time_s: f64,
}

/// What a task needs to be admitted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Need {
    pub threads: u32,
    pub admission_mem_bytes: u64,
    pub planned_time_s: f64,
}

impl Need {
    /// The admission needs of a task of `batch.json`.
    pub fn of(task: &Task) -> Need {
        Need {
            threads: task.threads,
            admission_mem_bytes: task.admission_mem_bytes,
            planned_time_s: task.planned_time_s,
        }
    }
}

/// What the worker may hand out in total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub cores: u32,
    pub mem_bytes: u64,
}

impl Capacity {
    /// The worker's `admission_cores` and `admission_mem_bytes` (T4).
    pub fn of(worker: &WorkerSpec) -> Capacity {
        Capacity {
            cores: worker.admission_cores,
            mem_bytes: worker.admission_mem_bytes,
        }
    }
}

/// The time a task may still plan to use: remaining walltime − grace − 60 s.
pub fn time_budget(remaining_walltime_s: f64, grace_s: f64) -> f64 {
    remaining_walltime_s - grace_s - WALLTIME_MARGIN_S
}

/// Whether a task fits the free resources (plan §3.3 step 1).
pub fn fits(free: Free, need: Need) -> bool {
    free.cores >= need.threads
        && free.mem_bytes >= need.admission_mem_bytes
        && free.time_s >= need.planned_time_s
}

/// The decision for one waiting task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Start it now; its resources have been taken from `free`.
    Start,
    /// It does not fit now but may later.
    Wait,
    /// It can never start.
    Never(NotStartedReason),
}

/// One admission pass. `waiting` must be in `order` (smaller first). Returns
/// one verdict per waiting task; the resources of the started ones are
/// subtracted from `free`. Skip-ahead: a task that does not fit does not
/// block the tasks after it.
pub fn admit(free: &mut Free, capacity: Capacity, waiting: &[Need]) -> Vec<Verdict> {
    waiting
        .iter()
        .map(|&need| {
            if need.threads > capacity.cores || need.admission_mem_bytes > capacity.mem_bytes {
                Verdict::Never(NotStartedReason::DoesNotFit)
            } else if need.planned_time_s > free.time_s {
                // The remaining time only shrinks.
                Verdict::Never(NotStartedReason::Walltime)
            } else if fits(*free, need) {
                free.cores -= need.threads;
                free.mem_bytes -= need.admission_mem_bytes;
                Verdict::Start
            } else {
                Verdict::Wait
            }
        })
        .collect()
}

/// A task of the packing simulation: its needs and its (planned) duration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimTask {
    pub need: Need,
    pub duration_s: f64,
}

/// The result of [`simulate`].
#[derive(Clone, Debug, PartialEq)]
pub struct Simulation {
    /// Per task (in the input order): its start time, or why it never
    /// started.
    pub starts: Vec<Result<f64, NotStartedReason>>,
    /// When the last started task ends (0 if none started).
    pub makespan_s: f64,
    /// The largest number of cores in use at once.
    pub peak_cores: u32,
    /// The largest admission memory in use at once.
    pub peak_mem_bytes: u64,
}

/// Simulates a worker that runs `tasks` (in `order`) with [`admit`]: one
/// admission pass at time 0 and whenever tasks end. `time_budget_s` is the
/// worker's [`time_budget`] at time 0; it shrinks as simulated time passes.
pub fn simulate(capacity: Capacity, time_budget_s: f64, tasks: &[SimTask]) -> Simulation {
    let mut starts: Vec<Option<Result<f64, NotStartedReason>>> = vec![None; tasks.len()];
    let mut waiting: Vec<usize> = (0..tasks.len()).collect();
    // (end time, index) of the running tasks.
    let mut running: Vec<(f64, usize)> = Vec::new();
    let mut free = Free {
        cores: capacity.cores,
        mem_bytes: capacity.mem_bytes,
        time_s: time_budget_s,
    };
    let (mut peak_cores, mut peak_mem_bytes, mut makespan_s) = (0u32, 0u64, 0.0f64);
    let mut now = 0.0f64;
    loop {
        free.time_s = time_budget_s - now;
        let needs: Vec<Need> = waiting.iter().map(|&i| tasks[i].need).collect();
        let verdicts = admit(&mut free, capacity, &needs);
        let mut still = Vec::new();
        for (&i, verdict) in waiting.iter().zip(verdicts) {
            match verdict {
                Verdict::Start => {
                    starts[i] = Some(Ok(now));
                    let end = now + tasks[i].duration_s;
                    makespan_s = makespan_s.max(end);
                    running.push((end, i));
                }
                Verdict::Never(reason) => starts[i] = Some(Err(reason)),
                Verdict::Wait => still.push(i),
            }
        }
        waiting = still;
        peak_cores = peak_cores.max(capacity.cores - free.cores);
        peak_mem_bytes = peak_mem_bytes.max(capacity.mem_bytes - free.mem_bytes);
        // Advance to the next end; all tasks ending then release at once.
        let Some(next) = running.iter().map(|&(end, _)| end).reduce(f64::min) else {
            // Nothing runs, so the worker is empty: every waiting task
            // either started or is `Never`.
            debug_assert!(waiting.is_empty());
            break;
        };
        now = next;
        running.retain(|&(end, i)| {
            if end <= now {
                free.cores += tasks[i].need.threads;
                free.mem_bytes += tasks[i].need.admission_mem_bytes;
                false
            } else {
                true
            }
        });
    }
    Simulation {
        starts: starts
            .into_iter()
            .map(|s| s.unwrap_or(Err(NotStartedReason::DoesNotFit)))
            .collect(),
        makespan_s,
        peak_cores,
        peak_mem_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn need(threads: u32, mem: u64, planned: f64) -> Need {
        Need {
            threads,
            admission_mem_bytes: mem,
            planned_time_s: planned,
        }
    }

    const CAP: Capacity = Capacity {
        cores: 4,
        mem_bytes: 1000,
    };

    fn full(time_s: f64) -> Free {
        Free {
            cores: CAP.cores,
            mem_bytes: CAP.mem_bytes,
            time_s,
        }
    }

    #[test]
    fn a_task_fits_only_if_cores_memory_and_time_suffice() {
        let free = Free {
            cores: 4,
            mem_bytes: 1000,
            time_s: 600.0,
        };
        let need = need(4, 1000, 600.0);
        assert!(fits(free, need));
        assert!(!fits(free, Need { threads: 5, ..need }));
        assert!(!fits(
            free,
            Need {
                admission_mem_bytes: 1001,
                ..need
            }
        ));
        assert!(!fits(
            free,
            Need {
                planned_time_s: 601.0,
                ..need
            }
        ));
    }

    #[test]
    fn admission_skip_ahead_first_fit() {
        // 3 cores free: the 4-thread task waits, the later ones that fit
        // start in order, and the last no longer fits.
        let mut free = Free {
            cores: 3,
            ..full(1e6)
        };
        let verdicts = admit(
            &mut free,
            CAP,
            &[
                need(4, 10, 1.0),
                need(2, 10, 1.0),
                need(1, 10, 1.0),
                need(1, 10, 1.0),
            ],
        );
        assert_eq!(
            verdicts,
            [Verdict::Wait, Verdict::Start, Verdict::Start, Verdict::Wait]
        );
        assert_eq!(free.cores, 0);
        assert_eq!(free.mem_bytes, 980);
        // Memory blocks too, and is skipped over.
        let mut free = full(1e6);
        let verdicts = admit(
            &mut free,
            CAP,
            &[need(1, 600, 1.0), need(1, 600, 1.0), need(1, 400, 1.0)],
        );
        assert_eq!(verdicts, [Verdict::Start, Verdict::Wait, Verdict::Start]);
        assert_eq!(free.mem_bytes, 0);
    }

    #[test]
    fn never_fitting_task_is_not_started() {
        let mut free = full(1e6);
        let verdicts = admit(
            &mut free,
            CAP,
            &[need(5, 1, 1.0), need(1, 1001, 1.0), need(1, 1000, 1.0)],
        );
        assert_eq!(
            verdicts,
            [
                Verdict::Never(NotStartedReason::DoesNotFit),
                Verdict::Never(NotStartedReason::DoesNotFit),
                Verdict::Start
            ]
        );
    }

    #[test]
    fn admission_respects_remaining_walltime() {
        assert_eq!(time_budget(1000.0, 300.0), 640.0);
        let mut free = full(time_budget(1000.0, 300.0));
        let verdicts = admit(&mut free, CAP, &[need(1, 1, 641.0), need(1, 1, 640.0)]);
        assert_eq!(
            verdicts,
            [Verdict::Never(NotStartedReason::Walltime), Verdict::Start]
        );
    }

    #[test]
    fn admission_uses_batch_capacity() {
        let text = include_str!("../../../schemas/fixtures/valid/sls-batch.json");
        let batch: sls_schema::batch::Batch = sls_schema::parse_enveloped(text).unwrap();
        let cap = Capacity::of(&batch.worker);
        assert_eq!(cap.cores, batch.worker.admission_cores);
        assert_ne!(cap.cores, batch.worker.cores);
        assert_eq!(cap.mem_bytes, batch.worker.admission_mem_bytes);
        assert_ne!(cap.mem_bytes, batch.worker.mem_bytes);
        let task = batch.tasks_in_order()[0];
        let need = Need::of(task);
        assert_eq!(need.admission_mem_bytes, task.admission_mem_bytes);
        assert_ne!(need.admission_mem_bytes, task.mem_limit_bytes);
        assert_eq!(need.threads, task.threads);
        assert_eq!(need.planned_time_s, task.planned_time_s);
    }

    #[test]
    fn simulation_uses_the_same_rule() {
        let t = |threads, mem, d| SimTask {
            need: need(threads, mem, d),
            duration_s: d,
        };
        // 2 + 2 use all 4 cores; at t=10 both end, the 4 starts, and the 1
        // (after it in order) waits until t=30.
        let sim = simulate(
            CAP,
            1e6,
            &[
                t(2, 100, 10.0),
                t(2, 100, 10.0),
                t(4, 100, 20.0),
                t(1, 100, 5.0),
            ],
        );
        assert_eq!(sim.starts, [Ok(0.0), Ok(0.0), Ok(10.0), Ok(30.0)]);
        assert_eq!(sim.makespan_s, 35.0);
        assert_eq!(sim.peak_cores, 4);
        assert_eq!(sim.peak_mem_bytes, 200);
        // Skip-ahead: the 1 starts next to the 3, before the 4.
        let sim = simulate(
            CAP,
            1e6,
            &[t(3, 100, 10.0), t(4, 100, 10.0), t(1, 100, 10.0)],
        );
        assert_eq!(sim.starts, [Ok(0.0), Ok(10.0), Ok(0.0)]);
        // The time budget shrinks with simulated time.
        let sim = simulate(CAP, 25.0, &[t(4, 1, 20.0), t(4, 1, 10.0)]);
        assert_eq!(sim.starts, [Ok(0.0), Err(NotStartedReason::Walltime)]);
        let sim = simulate(CAP, 30.0, &[t(4, 1, 20.0), t(4, 1, 10.0), t(5, 1, 1.0)]);
        assert_eq!(
            sim.starts,
            [Ok(0.0), Ok(20.0), Err(NotStartedReason::DoesNotFit)]
        );
        assert_eq!(sim.makespan_s, 30.0);
    }
}
