//! The adapter to the shared admission rule (`sls-admission`, P2): the
//! only place where `sls-pack` depends on how the worker admits tasks.
//!
//! [`simulate`] is an event-driven simulation that gives exactly the result
//! of [`sls_admission::simulate`] (same starts, makespan and peaks; a
//! property test compares them bit for bit), but in O(n log n) for the
//! usual case instead of O(n²): an admission pass stops as soon as no
//! waiting task can fit the free resources. The decisions themselves are
//! made by [`sls_admission::admit`]'s rule, through [`sls_admission::fits`]
//! and the same order of checks. When the admission rule changes in P2,
//! only this module changes.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

pub use sls_admission::{Capacity, Need, SimTask, Simulation};
use sls_schema::manifest::NotStartedReason;

/// The start margin of the packing simulation: it plans with 30 s less time
/// than the worker admits with, so a worker that starts its first admission
/// up to 30 s late still admits everything that was planned (P2 review:
/// `sls_admission::START_MARGIN_S`; this copy goes when the revised P2 is
/// merged).
pub const START_MARGIN_S: f64 = 30.0;

/// The packing simulation's budget for a worker of `walltime_s`:
/// [`time_budget`] − [`START_MARGIN_S`] (P2's `plan_time_budget`).
pub fn plan_time_budget(walltime_s: f64, grace_s: f64) -> f64 {
    time_budget(walltime_s, grace_s) - START_MARGIN_S
}

/// The time a task may still plan to use in a worker with `walltime_s`
/// left (the worker's rule, [`sls_admission::time_budget`]).
pub fn time_budget(walltime_s: f64, grace_s: f64) -> f64 {
    sls_admission::time_budget(walltime_s, grace_s)
}

/// The smallest walltime whose [`time_budget`] is at least `budget_s`
/// (its exact inverse; add [`START_MARGIN_S`] to `budget_s` for a plan).
pub fn walltime_for_budget(budget_s: f64, grace_s: f64) -> f64 {
    budget_s + grace_s + sls_admission::WALLTIME_MARGIN_S
}

/// The reference simulation of P2 (for tests and checks).
pub fn simulate_reference(capacity: Capacity, time_budget_s: f64, tasks: &[SimTask]) -> Simulation {
    sls_admission::simulate(capacity, time_budget_s, tasks)
}

/// An f64 end time with a total order (no NaN: durations are finite).
#[derive(Clone, Copy, Debug, PartialEq)]
struct End(f64);

impl Eq for End {}

impl PartialOrd for End {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for End {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// The result of [`sls_admission::simulate`], computed faster.
///
/// Equivalence: the reference runs one admission pass over all waiting
/// tasks at time 0 and whenever tasks end. A task that exceeds the capacity
/// is never started (checked once here, it does not depend on time). A
/// pass here stops early once the free cores or memory are below the
/// smallest need of any task: no later task could start, and the only other
/// outcome the reference could give such a task in that pass, "never" for
/// the walltime, is given here at a later pass instead (the remaining time
/// only shrinks, so the outcome is the same and the task never holds
/// resources). With nothing running the pass is complete, as in the
/// reference.
pub fn simulate(capacity: Capacity, time_budget_s: f64, tasks: &[SimTask]) -> Simulation {
    let n = tasks.len();
    let mut starts: Vec<Option<Result<f64, NotStartedReason>>> = vec![None; n];
    let mut waiting: Vec<usize> = Vec::with_capacity(n);
    let (mut min_threads, mut min_mem) = (u32::MAX, u64::MAX);
    for (i, t) in tasks.iter().enumerate() {
        if t.need.threads > capacity.cores || t.need.admission_mem_bytes > capacity.mem_bytes {
            starts[i] = Some(Err(NotStartedReason::DoesNotFit));
        } else {
            waiting.push(i);
            min_threads = min_threads.min(t.need.threads);
            min_mem = min_mem.min(t.need.admission_mem_bytes);
        }
    }
    let mut free = sls_admission::Free {
        cores: capacity.cores,
        mem_bytes: capacity.mem_bytes,
        time_s: time_budget_s,
    };
    let mut running: BinaryHeap<Reverse<(End, usize)>> = BinaryHeap::new();
    let (mut peak_cores, mut peak_mem_bytes, mut makespan_s) = (0u32, 0u64, 0.0f64);
    let mut now = 0.0f64;
    loop {
        free.time_s = time_budget_s - now;
        if !waiting.is_empty() && free.cores >= min_threads && free.mem_bytes >= min_mem {
            let mut kept = 0;
            let mut j = 0;
            while j < waiting.len() {
                if free.cores < min_threads || free.mem_bytes < min_mem {
                    break;
                }
                let i = waiting[j];
                let need = tasks[i].need;
                j += 1;
                if need.planned_time_s > free.time_s {
                    starts[i] = Some(Err(NotStartedReason::Walltime));
                } else if sls_admission::fits(free, need) {
                    free.cores -= need.threads;
                    free.mem_bytes -= need.admission_mem_bytes;
                    starts[i] = Some(Ok(now));
                    let end = now + tasks[i].duration_s;
                    makespan_s = makespan_s.max(end);
                    running.push(Reverse((End(end), i)));
                } else {
                    waiting[kept] = i;
                    kept += 1;
                }
            }
            // Keep the unvisited rest, in order.
            waiting.copy_within(j.., kept);
            let rest = waiting.len() - j;
            waiting.truncate(kept + rest);
            peak_cores = peak_cores.max(capacity.cores - free.cores);
            peak_mem_bytes = peak_mem_bytes.max(capacity.mem_bytes - free.mem_bytes);
        }
        let Some(&Reverse((End(next), _))) = running.peek() else {
            break;
        };
        now = next;
        while let Some(&Reverse((End(end), i))) = running.peek() {
            if end > now {
                break;
            }
            running.pop();
            free.cores += tasks[i].need.threads;
            free.mem_bytes += tasks[i].need.admission_mem_bytes;
        }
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
    use proptest::prelude::*;

    fn task(threads: u32, mem: u64, planned: f64, duration: f64) -> SimTask {
        SimTask {
            need: Need {
                threads,
                admission_mem_bytes: mem,
                planned_time_s: planned,
            },
            duration_s: duration,
        }
    }

    #[test]
    fn matches_the_reference_on_the_p2_examples() {
        let cap = Capacity {
            cores: 4,
            mem_bytes: 1000,
        };
        let t = |threads, mem, d| task(threads, mem, d, d);
        let cases: Vec<(f64, Vec<SimTask>)> = vec![
            (
                1e6,
                vec![
                    t(2, 100, 10.0),
                    t(2, 100, 10.0),
                    t(4, 100, 20.0),
                    t(1, 100, 5.0),
                ],
            ),
            (1e6, vec![t(3, 100, 10.0), t(4, 100, 10.0), t(1, 100, 10.0)]),
            (25.0, vec![t(4, 1, 20.0), t(4, 1, 10.0)]),
            (30.0, vec![t(4, 1, 20.0), t(4, 1, 10.0), t(5, 1, 1.0)]),
            (1e6, vec![]),
        ];
        for (budget, tasks) in cases {
            assert_eq!(
                simulate(cap, budget, &tasks),
                simulate_reference(cap, budget, &tasks)
            );
        }
    }

    #[test]
    fn walltime_for_budget_inverts_time_budget() {
        assert_eq!(
            time_budget(walltime_for_budget(1234.5, 300.0), 300.0),
            1234.5
        );
    }

    fn arb_task() -> impl Strategy<Value = SimTask> {
        (
            1u32..=6,
            0u64..=12,
            prop_oneof![Just(1.0), Just(2.0), 0.0f64..50.0],
            0.0f64..60.0,
        )
            .prop_map(|(threads, mem, duration, planned_extra)| {
                // Planned times are usually the durations, sometimes not.
                task(threads, mem * 100, duration + planned_extra * 0.1, duration)
            })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]
        /// The fast simulation equals the reference (P2) exactly.
        #[test]
        fn fast_simulation_equals_the_reference(
            cores in 1u32..=8,
            mem in 0u64..=12,
            budget in prop_oneof![Just(1e9), 0.0f64..200.0],
            tasks in proptest::collection::vec(arb_task(), 0..40),
        ) {
            let cap = Capacity { cores, mem_bytes: mem * 100 };
            prop_assert_eq!(
                simulate(cap, budget, &tasks),
                simulate_reference(cap, budget, &tasks)
            );
        }
    }
}
