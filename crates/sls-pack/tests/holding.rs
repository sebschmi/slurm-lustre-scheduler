//! The holding rules (plan §4.1), calibration (rule 5), the incremental
//! protocol state and the replay after a co-process restart (R14).

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::{id, prediction, settings, task, GIB, MIB};
use proptest::prelude::*;
use sls_pack::planner::{CalibrationOracle, FixedOracle, GroupKey, Level, PackOutcome, Planner};
use sls_schema::protocol::{
    CalibrationGroup, CalibrationState, HeldState, PackReason, PlanSettings, PlanTask, Prediction,
    RunningSummary, StateChange, TaskFlags,
};
use sls_schema::TaskId;

const T0: f64 = 1.8e9;
const BUSY: RunningSummary = RunningSummary {
    pending: 1,
    running: 0,
};
const IDLE: RunningSummary = RunningSummary {
    pending: 0,
    running: 0,
};
const NO_CAL: FixedOracle = FixedOracle(Some(false));
const CAL: FixedOracle = FixedOracle(Some(true));

fn planner_with(f: impl FnOnce(&mut PlanSettings)) -> Planner {
    let mut s = settings();
    f(&mut s);
    Planner::new(&s)
}

fn planner() -> Planner {
    planner_with(|_| {})
}

fn add(p: &mut Planner, n: u64, threads: u32, planned: f64) {
    p.add(task(n, "align", threads), prediction(planned, 100 * MIB));
}

fn packed_ids(out: &PackOutcome) -> BTreeSet<TaskId> {
    out.workers
        .iter()
        .flat_map(|w| w.tasks.iter().map(|t| t.task_id.clone()))
        .collect()
}

fn reasons(out: &PackOutcome) -> Vec<PackReason> {
    out.workers.iter().map(|w| w.reason).collect()
}

#[test]
fn held_jobs_not_packed_before_a_rule_fires() {
    let mut p = planner();
    for n in 0..10 {
        add(&mut p, n, 1, 60.0);
    }
    // Not full, younger than the hold time, workers running.
    for dt in [0.0, 10.0, 29.0] {
        let out = p.pack(T0 + dt, &BUSY, true, &NO_CAL);
        assert!(out.workers.is_empty(), "at +{dt}");
    }
    assert_eq!(p.ids(HeldState::Held).len(), 10);
    // Rule 3 does not fire while Snakemake may still add jobs.
    assert!(p.pack(T0 + 29.5, &IDLE, false, &NO_CAL).workers.is_empty());
}

#[test]
fn hold_rule_full_worker() {
    let mut p = planner();
    // 16 cores × 2492 s ≈ 39 900 core-s per worker: 50 tasks of 1000 s fill
    // one worker (32 fit) and leave 18.
    for n in 0..50 {
        add(&mut p, n, 1, 1000.0);
    }
    let out = p.pack(T0, &BUSY, false, &NO_CAL);
    assert_eq!(out.workers.len(), 2);
    assert_eq!(reasons(&out), [PackReason::Full, PackReason::Full]);
    assert_eq!(out.workers[0].tasks.len(), 32);
    // I1: rule 1 packs all packable jobs, including the partial worker.
    assert_eq!(packed_ids(&out).len(), 50);
    assert!(p.ids(HeldState::Held).is_empty());
    assert_eq!(p.ids(HeldState::Submitting).len(), 50);
}

#[test]
fn hold_rule_task_cap() {
    let mut p = planner_with(|s| s.max_tasks_per_worker = 5);
    for n in 0..4 {
        add(&mut p, n, 1, 1.0);
    }
    assert!(p.pack(T0, &BUSY, false, &NO_CAL).workers.is_empty());
    add(&mut p, 4, 1, 1.0);
    let out = p.pack(T0 + 1.0, &BUSY, false, &NO_CAL);
    assert_eq!(reasons(&out), [PackReason::Full]);
    assert_eq!(out.workers[0].tasks.len(), 5);
}

#[test]
fn hold_rule_hold_time_uses_packable_age() {
    let mut p = planner();
    // Blocked from T0 to T0 + 70: its age counts from the first pack that
    // sees it packable.
    let mut t = task(1, "align", 1);
    t.flags.blocked = true;
    p.add(t, prediction(60.0, MIB));
    // not_before in the future: not packable until then.
    let mut t = task(2, "align", 1);
    t.not_before = Some(T0 + 50.0);
    p.add(t, prediction(60.0, MIB));
    assert!(p.pack(T0, &BUSY, false, &NO_CAL).workers.is_empty());
    let out = p.pack(T0 + 60.0, &BUSY, false, &NO_CAL);
    assert!(out.workers.is_empty());
    assert_eq!(p.packable_since(&id(2)), Some(T0 + 60.0));
    assert_eq!(p.packable_since(&id(1)), None);
    assert!(out.state_changes.contains(&StateChange::PackableSince {
        task_id: id(2),
        packable_since: Some(T0 + 60.0)
    }));
    p.update(
        &id(1),
        TaskFlags::default(),
        None,
        None,
        prediction(60.0, MIB),
    );
    assert!(p.pack(T0 + 70.0, &BUSY, false, &NO_CAL).workers.is_empty());
    assert_eq!(p.packable_since(&id(1)), Some(T0 + 70.0));
    assert!(p.pack(T0 + 89.5, &BUSY, false, &NO_CAL).workers.is_empty());
    // Task 2 is 30 s packable at T0 + 90 → rule 2 packs both.
    let out = p.pack(T0 + 90.0, &BUSY, false, &NO_CAL);
    assert_eq!(reasons(&out), [PackReason::HoldTime]);
    assert_eq!(packed_ids(&out), [id(1), id(2)].into());
}

#[test]
fn hold_rule_nothing_more_can_arrive() {
    let mut p = planner();
    add(&mut p, 1, 1, 60.0);
    // Workers still queued or running: no.
    assert!(p.pack(T0, &BUSY, true, &NO_CAL).workers.is_empty());
    let out = p.pack(T0 + 1.0, &IDLE, true, &NO_CAL);
    assert_eq!(reasons(&out), [PackReason::NothingMore]);
    // A blocked task is never packed by it.
    let mut t = task(2, "align", 1);
    t.flags.blocked = true;
    p.add(t, prediction(60.0, MIB));
    assert!(p.pack(T0 + 2.0, &IDLE, true, &NO_CAL).workers.is_empty());
}

#[test]
fn hold_rule_long_run_own_worker() {
    let mut p = planner();
    add(&mut p, 1, 1, 60.0);
    let mut long = prediction(3000.0, 2 * GIB);
    long.time_limit_s = 9000.0;
    p.add(task(2, "align", 4), long);
    // At once, and only the long run (I1); calibration is bypassed.
    let out = p.pack(T0, &BUSY, false, &CAL);
    assert_eq!(reasons(&out), [PackReason::LongRun]);
    assert_eq!(packed_ids(&out), [id(2)].into());
    let w = &out.workers[0];
    assert_eq!(w.cores, 4);
    assert_eq!(w.walltime_s, 9360.0);
    assert_eq!(p.state(&id(1)), Some(HeldState::Held));
}

#[test]
fn own_worker_sized_to_kill_limit() {
    let mut p =
        planner_with(|s| s.admission_memory = sls_schema::protocol::AdmissionMemory::Median);
    let mut t = task(1, "align", 2);
    t.flags.own_worker = true;
    let mut pred = prediction(100.0, 8 * GIB);
    pred.admission_mem_bytes = GIB;
    pred.time_limit_s = 1200.0;
    p.add(t, pred);
    let out = p.pack(T0, &BUSY, false, &CAL);
    assert_eq!(out.workers.len(), 1);
    let w = &out.workers[0];
    // Own workers carry the long-run reason (their own worker).
    assert_eq!(w.reason, PackReason::LongRun);
    assert_eq!(w.admission_mem_bytes, 8 * GIB);
    assert_eq!(w.tasks[0].admission_mem_bytes, 8 * GIB);
    assert_eq!(w.walltime_s, 1560.0);
}

#[test]
fn fallback_gets_own_worker() {
    let mut p = planner();
    for n in 0..3 {
        add(&mut p, n, 1, 60.0);
    }
    for n in 10..12 {
        let mut t = task(n, "report", 2);
        t.flags.fallback = true;
        p.add(t, prediction(60.0, MIB));
    }
    // Each fallback task fills a worker of its own (Q6 default): packed at
    // once, without flushing the shell tasks.
    let out = p.pack(T0, &BUSY, false, &NO_CAL);
    assert_eq!(out.workers.len(), 2);
    assert!(out.workers.iter().all(|w| w.tasks.len() == 1));
    assert_eq!(packed_ids(&out), [id(10), id(11)].into());
    assert_eq!(p.ids(HeldState::Held).len(), 3);
}

#[test]
fn fallback_sequential_batching() {
    let mut p = planner_with(|s| s.fallback_tasks_per_worker = 3);
    for n in 0..5 {
        let mut t = task(n, "report", 2);
        t.flags.fallback = true;
        p.add(t, prediction(60.0, MIB));
    }
    let out = p.pack(T0, &BUSY, false, &NO_CAL);
    // One full batch of 3 → rule 1 for the fallback tasks: all are packed.
    assert_eq!(out.workers.len(), 2);
    let w = &out.workers[0];
    assert_eq!(w.tasks.len(), 3);
    assert_eq!(w.reason, PackReason::Full);
    // One at a time: cores = admission cores = the threads.
    assert_eq!((w.cores, w.admission_cores), (2, 2));
}

fn group(rule: &str) -> GroupKey {
    (rule.into(), "v1".into(), None)
}

#[test]
fn calibration_sample_submitted_first() {
    let mut p = planner_with(|s| s.calibration_runs = 5);
    for n in 0..12 {
        add(&mut p, n, 1, 60.0);
    }
    // Pending: packable, but no rule packs them before the sample.
    let out = p.pack(T0, &BUSY, false, &CAL);
    assert!(out.workers.is_empty());
    assert_eq!(p.packable_since(&id(0)), Some(T0));
    // After the group's first hold time: the sample, alone, in short
    // workers.
    let out = p.pack(T0 + 30.0, &BUSY, false, &CAL);
    assert!(!out.workers.is_empty());
    assert!(out
        .workers
        .iter()
        .all(|w| w.reason == PackReason::Calibration));
    let sample = packed_ids(&out);
    assert_eq!(sample.len(), 5);
    let sampled = out
        .state_changes
        .iter()
        .find_map(|c| match c {
            StateChange::CalibrationSampled {
                sample, started_at, ..
            } => Some((sample.clone(), *started_at)),
            _ => None,
        })
        .unwrap();
    assert_eq!(sampled.0.iter().cloned().collect::<BTreeSet<_>>(), sample);
    assert_eq!(sampled.1, T0 + 30.0);
    // The rest waits: not packable any more.
    for n in 0..12 {
        if !sample.contains(&id(n)) {
            assert_eq!(p.packable_since(&id(n)), None);
            assert!(out.state_changes.contains(&StateChange::PackableSince {
                task_id: id(n),
                packable_since: None
            }));
        }
    }
    assert!(p.pack(T0 + 1000.0, &IDLE, true, &CAL).workers.is_empty());
}

#[test]
fn calibration_rest_waits_until_collected_or_timeout() {
    let mut p = planner_with(|s| s.calibration_runs = 3);
    for n in 0..6 {
        add(&mut p, n, 1, 60.0);
    }
    p.pack(T0, &BUSY, false, &CAL);
    let sample: Vec<TaskId> = packed_ids(&p.pack(T0 + 30.0, &BUSY, false, &CAL))
        .into_iter()
        .collect();
    p.submitted(&sample);
    // Two of three collected: still waiting.
    p.collected(&sample[..2]);
    let out = p.pack(T0 + 100.0, &IDLE, true, &CAL);
    assert!(out.workers.is_empty());
    // A collected result of any outcome counts: the third.
    p.collected(&sample[2..]);
    let out = p.pack(T0 + 200.0, &BUSY, false, &CAL);
    assert!(out.state_changes.iter().any(|c| matches!(
        c,
        StateChange::CalibrationDone { at, .. } if *at == T0 + 200.0
    )));
    assert_eq!(
        out.messages
            .iter()
            .filter(|(l, _)| *l == Level::Info)
            .count(),
        1,
        "one info message per calibration done"
    );
    // The rest becomes packable now and is held as usual.
    assert!(out.workers.is_empty());
    assert_eq!(p.packable_since(&id(5)).is_some(), !sample.contains(&id(5)));
    let out = p.pack(T0 + 230.0, &BUSY, false, &CAL);
    assert_eq!(packed_ids(&out).len(), 3);

    // Timeout: calibration_max_wait (1200 s) after the sample was drawn.
    let mut p = planner_with(|s| s.calibration_runs = 2);
    for n in 0..4 {
        add(&mut p, n, 1, 60.0);
    }
    p.pack(T0, &BUSY, false, &CAL);
    let out = p.pack(T0 + 30.0, &BUSY, false, &CAL);
    assert_eq!(packed_ids(&out).len(), 2);
    assert!(p
        .pack(T0 + 30.0 + 1199.0, &BUSY, false, &CAL)
        .state_changes
        .iter()
        .all(|c| !matches!(c, StateChange::CalibrationDone { .. })));
    let out = p.pack(T0 + 30.0 + 1200.0, &IDLE, true, &CAL);
    assert!(out
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationDone { .. })));
    // Rule 3 holds: the rest goes at once.
    assert_eq!(packed_ids(&out).len(), 2);
}

/// Pilot S6: a collected sample completes the calibration only once a
/// fit has taken it in; the max wait still bounds that.
#[test]
fn collected_calibration_waits_for_the_refit() {
    struct Stale(std::cell::Cell<bool>);
    impl CalibrationOracle for Stale {
        fn needs_calibration(&self, _: &GroupKey, _: u32) -> Option<bool> {
            // The collected sample reached the history.
            Some(false)
        }
        fn awaits_fit(&self, _: &GroupKey) -> bool {
            self.0.get()
        }
    }
    let done = |out: &PackOutcome| {
        out.state_changes
            .iter()
            .any(|c| matches!(c, StateChange::CalibrationDone { .. }))
    };
    let mut p = planner_with(|s| s.calibration_runs = 3);
    for n in 0..6 {
        add(&mut p, n, 1, 60.0);
    }
    p.pack(T0, &BUSY, false, &CAL);
    let sample: Vec<TaskId> = packed_ids(&p.pack(T0 + 30.0, &BUSY, false, &CAL))
        .into_iter()
        .collect();
    p.submitted(&sample);
    p.collected(&sample);
    let oracle = Stale(std::cell::Cell::new(true));
    let out = p.pack(T0 + 100.0, &IDLE, true, &oracle);
    assert!(!done(&out));
    assert!(out.workers.is_empty(), "the rest waits for the refit");
    oracle.0.set(false);
    let out = p.pack(T0 + 110.0, &IDLE, true, &oracle);
    assert!(done(&out));
    assert_eq!(packed_ids(&out).len(), 3);

    // A refit that never comes: the max wait ends it.
    let mut p = planner_with(|s| s.calibration_runs = 2);
    for n in 0..4 {
        add(&mut p, n, 1, 60.0);
    }
    p.pack(T0, &BUSY, false, &CAL);
    let sample: Vec<TaskId> = packed_ids(&p.pack(T0 + 30.0, &BUSY, false, &CAL))
        .into_iter()
        .collect();
    p.submitted(&sample);
    p.collected(&sample);
    let oracle = Stale(std::cell::Cell::new(true));
    assert!(!done(&p.pack(T0 + 1229.0, &BUSY, false, &oracle)));
    assert!(done(&p.pack(T0 + 1230.0, &BUSY, false, &oracle)));
}

/// Sebastian (2026-12-08): a sample task whose worker ended abnormally
/// before it ran to an end is not collected; its re-held task takes its
/// place in the sample, is packed as a sample task again, and the group
/// keeps waiting for it (bounded by the max wait).
#[test]
fn resampled_task_keeps_the_calibration_waiting() {
    use sls_schema::protocol::Resampled;
    let mut p = planner_with(|s| s.calibration_runs = 3);
    for n in 0..6 {
        add(&mut p, n, 1, 60.0);
    }
    p.pack(T0, &BUSY, false, &CAL);
    let sample: Vec<TaskId> = packed_ids(&p.pack(T0 + 30.0, &BUSY, false, &CAL))
        .into_iter()
        .collect();
    p.submitted(&sample);
    // The worker crashed: one run finished ok before, two did not.
    let again = TaskId::new(sample[1].jobid(), 2);
    let again2 = TaskId::new(sample[2].jobid(), 2);
    p.collected_resampled(
        &sample,
        &[
            Resampled {
                old_task_id: sample[1].clone(),
                task_id: again.clone(),
            },
            Resampled {
                old_task_id: sample[2].clone(),
                task_id: again2.clone(),
            },
        ],
    );
    let groups = p.calibration_groups();
    assert_eq!(groups[0].outstanding, [again.clone(), again2.clone()]);
    assert!(groups[0].sample.contains(&again) && !groups[0].sample.contains(&sample[1]));
    // The re-held tasks come back with `add`; they are packed as samples
    // at once, the rest keeps waiting.
    let mut t = task(sample[1].jobid(), "align", 1);
    t.task_id = again.clone();
    p.add(t, prediction(60.0, 100 * MIB));
    let mut t = task(sample[2].jobid(), "align", 1);
    t.task_id = again2.clone();
    p.add(t, prediction(60.0, 100 * MIB));
    // The crashed attempts are in the history (censored): even if it now
    // shows enough runs, the re-sampled tasks are waited for.
    let out = p.pack(T0 + 100.0, &IDLE, true, &NO_CAL);
    assert!(!out
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationDone { .. })));
    assert_eq!(reasons(&out), [PackReason::Calibration]);
    assert_eq!(
        packed_ids(&out),
        [again.clone(), again2.clone()].into_iter().collect()
    );
    p.submitted(&[again.clone(), again2.clone()]);
    p.collected(&[again, again2]);
    let out = p.pack(T0 + 110.0, &IDLE, true, &CAL);
    assert!(out
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationDone { .. })));
    assert_eq!(packed_ids(&out).len(), 3);
}

#[test]
fn calibration_once_per_run_and_disabled_with_zero() {
    let mut p = planner_with(|s| s.calibration_runs = 2);
    for n in 0..2 {
        add(&mut p, n, 1, 60.0);
    }
    // Rule 3 draws a pending sample at once (one short worker).
    let out = p.pack(T0, &IDLE, true, &CAL);
    assert_eq!(reasons(&out), [PackReason::Calibration]);
    assert_eq!(packed_ids(&out).len(), 2);
    p.collected(&[id(0), id(1)]);
    p.pack(T0 + 1.0, &BUSY, false, &CAL);
    // Done: later tasks of the group are not sampled again, even if the
    // oracle still says the group has too few observations.
    for n in 10..12 {
        add(&mut p, n, 1, 60.0);
    }
    let out = p.pack(T0 + 2.0, &IDLE, true, &CAL);
    assert_eq!(reasons(&out), [PackReason::NothingMore]);

    let mut p = planner_with(|s| s.calibration_runs = 0);
    add(&mut p, 1, 1, 60.0);
    let out = p.pack(T0, &IDLE, true, &CAL);
    assert_eq!(reasons(&out), [PackReason::NothingMore]);
}

#[test]
fn calibration_waits_while_the_history_is_read() {
    let mut p = planner();
    add(&mut p, 1, 1, 60.0);
    let unknown = FixedOracle(None);
    // Not yet known: pending, even under rule 3.
    assert!(p.pack(T0, &IDLE, true, &unknown).workers.is_empty());
    assert!(p.pack(T0 + 29.0, &IDLE, true, &unknown).workers.is_empty());
    // Known in time: enough observations → normal.
    let out = p.pack(T0 + 29.5, &IDLE, true, &NO_CAL);
    assert_eq!(reasons(&out), [PackReason::NothingMore]);
}

/// P5-1: a group whose history is never read does not wait without bound:
/// after the hold time it is assumed to need calibration (one warning).
#[test]
fn unknown_calibration_need_is_assumed_after_the_hold_time() {
    let mut p = planner_with(|s| s.calibration_runs = 2);
    for n in 0..4 {
        add(&mut p, n, 1, 60.0);
    }
    let unknown = FixedOracle(None);
    assert!(p.pack(T0, &BUSY, false, &unknown).workers.is_empty());
    let out = p.pack(T0 + 30.0, &BUSY, false, &unknown);
    assert_eq!(reasons(&out), [PackReason::Calibration]);
    assert_eq!(packed_ids(&out).len(), 2);
    let warnings: Vec<_> = out
        .messages
        .iter()
        .filter(|(l, _)| *l == Level::Warning)
        .collect();
    assert_eq!(warnings.len(), 1);
    // Drawn once: no further warning.
    let out = p.pack(T0 + 60.0, &BUSY, false, &unknown);
    assert!(out.messages.iter().all(|(l, _)| *l != Level::Warning));
}

/// P5-11: a sample task that is blocked, or whose `not_before` is far
/// away, counts as collected for its group.
#[test]
fn stalled_sample_task_counts_as_collected() {
    let mut p = planner_with(|s| s.calibration_runs = 1);
    for n in 0..3 {
        add(&mut p, n, 1, 60.0);
    }
    p.pack(T0, &BUSY, false, &CAL);
    let out = p.pack(T0 + 30.0, &BUSY, false, &CAL);
    let sample: Vec<TaskId> = packed_ids(&out).into_iter().collect();
    // The worker was abandoned: released with a short backoff → still
    // outstanding; then blocked → collected.
    p.release(&sample, Some(T0 + 40.0));
    let out = p.pack(T0 + 31.0, &BUSY, false, &CAL);
    assert!(!out
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationDone { .. })));
    let t = p.task(&sample[0]).unwrap().clone();
    let mut flags = t.flags.clone();
    flags.blocked = true;
    p.update(
        &sample[0],
        flags,
        t.not_before,
        None,
        prediction(60.0, 100 * MIB),
    );
    let out = p.pack(T0 + 32.0, &BUSY, false, &CAL);
    assert!(out
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationDone { .. })));
    // A far not_before counts too.
    let mut p = planner_with(|s| s.calibration_runs = 1);
    add(&mut p, 0, 1, 60.0);
    add(&mut p, 1, 1, 60.0);
    p.pack(T0, &BUSY, false, &CAL);
    let sample: Vec<TaskId> = packed_ids(&p.pack(T0 + 30.0, &BUSY, false, &CAL))
        .into_iter()
        .collect();
    p.release(&sample, Some(T0 + 300.0));
    let out = p.pack(T0 + 31.0, &BUSY, false, &CAL);
    assert!(out
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationDone { .. })));
}

/// P5-6: an invalid worker is never handed out; its tasks stay held.
#[test]
fn invalid_worker_is_dropped_and_its_tasks_stay_held() {
    let mut p = planner();
    let mut bad = prediction(60.0, 100 * MIB);
    bad.admission_mem_bytes = 2 * bad.mem_limit_bytes;
    p.add(task(1, "align", 1), bad);
    // A task with an invalid prediction is never packed (the worker
    // validation behind it is a second guard); other tasks still go.
    add(&mut p, 2, 1, 60.0);
    let out = p.pack(T0, &IDLE, true, &NO_CAL);
    assert_eq!(packed_ids(&out), [id(2)].into());
    assert_eq!(p.state(&id(1)), Some(HeldState::Held));
}

/// P5-5: a reply that could not be delivered is undone and its changes
/// are sent again.
#[test]
fn requeued_pack_reply_is_sent_again() {
    let mut p = planner_with(|s| s.calibration_runs = 1);
    add(&mut p, 1, 1, 60.0);
    add(&mut p, 2, 1, 60.0);
    p.pack(T0, &BUSY, false, &CAL);
    let out = p.pack(T0 + 30.0, &BUSY, false, &CAL);
    assert_eq!(out.workers.len(), 1);
    let changes = out.state_changes.clone();
    p.requeue(out.clone());
    assert!(p.ids(HeldState::Submitting).is_empty());
    let again = p.pack(T0 + 31.0, &BUSY, false, &CAL);
    assert_eq!(again.workers, out.workers);
    assert!(again.state_changes.starts_with(&changes));
}

#[test]
fn calibration_groups_by_rule_version_and_factor_group() {
    struct Only(GroupKey);
    impl CalibrationOracle for Only {
        fn needs_calibration(&self, key: &GroupKey, _: u32) -> Option<bool> {
            Some(*key == self.0)
        }
    }
    let mut p = planner_with(|s| s.calibration_runs = 1);
    add(&mut p, 1, 1, 60.0);
    p.add(task(2, "other", 1), prediction(60.0, MIB));
    let out = p.pack(T0, &IDLE, true, &Only(group("other")));
    assert_eq!(
        reasons(&out),
        [PackReason::Calibration, PackReason::NothingMore]
    );
    assert_eq!(out.workers[0].tasks[0].task_id, id(2));
}

#[test]
fn what_is_packed_per_rule() {
    // Rule 4: only the long run. Rule 5: only the sample. Rules 1–3: all
    // packable jobs.
    let mut p = planner_with(|s| s.calibration_runs = 1);
    add(&mut p, 1, 1, 60.0);
    p.add(task(2, "other", 1), prediction(3000.0, MIB));
    let out = p.pack(T0, &BUSY, false, &CAL);
    assert_eq!(reasons(&out), [PackReason::LongRun]);
    assert_eq!(packed_ids(&out), [id(2)].into());
    add(&mut p, 3, 1, 60.0);
    let out = p.pack(T0 + 30.0, &BUSY, false, &CAL);
    assert_eq!(reasons(&out), [PackReason::Calibration]);
    assert_eq!(out.workers[0].tasks.len(), 1);
    let sample: Vec<TaskId> = packed_ids(&out).into_iter().collect();
    p.collected(&sample);
    let out = p.pack(T0 + 31.0, &IDLE, true, &CAL);
    assert_eq!(reasons(&out), [PackReason::NothingMore]);
    assert_eq!(packed_ids(&out).len(), 1);
}

#[test]
fn incremental_protocol() {
    let mut p = planner();
    for n in 0..3 {
        add(&mut p, n, 1, 60.0);
    }
    let out = p.pack(T0, &IDLE, true, &NO_CAL);
    assert_eq!(packed_ids(&out).len(), 3);
    // Submitting tasks are never packed again.
    assert!(p.pack(T0 + 100.0, &IDLE, true, &NO_CAL).workers.is_empty());
    // submitted: done; release: back to held with a not_before; unknown
    // ids are reported.
    p.submitted(&[id(0)]);
    assert!(!p.contains(&id(0)));
    let unknown = p.release(&[id(1), id(0)], Some(T0 + 200.0));
    assert_eq!(unknown, [id(0)]);
    assert_eq!(p.state(&id(1)), Some(HeldState::Held));
    assert!(p.pack(T0 + 150.0, &IDLE, true, &NO_CAL).workers.is_empty());
    let out = p.pack(T0 + 200.0, &IDLE, true, &NO_CAL);
    assert_eq!(packed_ids(&out), [id(1)].into());
    // remove forgets.
    p.remove(&[id(1), id(2)]);
    assert!(p.is_empty());
    // update of an unknown task fails.
    assert!(!p.update(
        &id(9),
        TaskFlags::default(),
        None,
        None,
        prediction(1.0, MIB)
    ));
}

#[test]
fn pack_returns_changed_predictions() {
    let mut p = planner();
    add(&mut p, 1, 1, 60.0);
    add(&mut p, 2, 1, 60.0);
    let out = p.pack(T0, &BUSY, false, &NO_CAL);
    assert!(out.changed_predictions.is_empty());
    p.repredict(|t| (t.task_id == id(2)).then(|| prediction(90.0, MIB)));
    let out = p.pack(T0 + 1.0, &BUSY, false, &NO_CAL);
    assert_eq!(out.changed_predictions.len(), 1);
    assert_eq!(out.changed_predictions[0].task_id, id(2));
    assert_eq!(out.changed_predictions[0].prediction.planned_time_s, 90.0);
    // Sent once.
    assert!(p
        .pack(T0 + 2.0, &BUSY, false, &NO_CAL)
        .changed_predictions
        .is_empty());
    // An update's new prediction too.
    p.update(
        &id(1),
        TaskFlags::default(),
        None,
        None,
        prediction(70.0, MIB),
    );
    let out = p.pack(T0 + 3.0, &BUSY, false, &NO_CAL);
    assert_eq!(out.changed_predictions[0].task_id, id(1));
}

// ---------------------------------------------------------------------------
// The plugin side: a mirror like the Python `ReplayMirror` (P1), and the
// plugin's own held/submitting bookkeeping.

#[derive(Default, Clone, Debug)]
struct Mirror {
    groups: BTreeMap<GroupKey, CalibrationGroup>,
    packable_since: BTreeMap<TaskId, f64>,
    /// The plugin's tasks: (task as added, state, latest not_before).
    tasks: BTreeMap<TaskId, (PlanTask, HeldState)>,
}

impl Mirror {
    fn apply(&mut self, out: &PackOutcome) {
        for change in &out.state_changes {
            match change {
                StateChange::CalibrationSampled {
                    rule,
                    version_hash,
                    factor_group,
                    sample,
                    started_at,
                } => {
                    let key = (rule.clone(), version_hash.clone(), factor_group.clone());
                    self.groups.insert(
                        key,
                        CalibrationGroup {
                            rule: rule.clone(),
                            version_hash: version_hash.clone(),
                            factor_group: factor_group.clone(),
                            state: CalibrationState::Sampling,
                            sample: sample.clone(),
                            outstanding: sample.clone(),
                            started_at: *started_at,
                        },
                    );
                }
                StateChange::CalibrationDone {
                    rule,
                    version_hash,
                    factor_group,
                    at,
                } => {
                    let key = (rule.clone(), version_hash.clone(), factor_group.clone());
                    let g = self.groups.entry(key).or_insert(CalibrationGroup {
                        rule: rule.clone(),
                        version_hash: version_hash.clone(),
                        factor_group: factor_group.clone(),
                        state: CalibrationState::Done,
                        sample: vec![],
                        outstanding: vec![],
                        started_at: *at,
                    });
                    g.state = CalibrationState::Done;
                }
                StateChange::PackableSince {
                    task_id,
                    packable_since,
                } => match packable_since {
                    Some(t) => {
                        self.packable_since.insert(task_id.clone(), *t);
                    }
                    None => {
                        self.packable_since.remove(task_id);
                    }
                },
            }
        }
        for w in &out.workers {
            for t in &w.tasks {
                self.tasks.get_mut(&t.task_id).unwrap().1 = HeldState::Submitting;
            }
        }
    }

    fn collected(&mut self, ids: &[TaskId]) {
        for g in self.groups.values_mut() {
            g.outstanding.retain(|t| !ids.contains(t));
        }
        for i in ids {
            self.packable_since.remove(i);
        }
    }

    fn forget(&mut self, ids: &[TaskId]) {
        for i in ids {
            self.packable_since.remove(i);
            self.tasks.remove(i);
        }
    }

    /// The replay after a restart: hello (a new planner), add of all held
    /// and submitting tasks, then the calibration state.
    fn replay(&self, s: &PlanSettings, predict: &dyn Fn(&PlanTask) -> Prediction) -> Planner {
        let mut p = Planner::new(s);
        for (task, state) in self.tasks.values() {
            let mut t = task.clone();
            t.state = *state;
            t.packable_since = self.packable_since.get(&t.task_id).copied();
            let pred = predict(&t);
            p.add(t, pred);
        }
        p.calibration(&self.groups.values().cloned().collect::<Vec<_>>());
        p
    }
}

#[derive(Clone, Debug)]
enum Op {
    Add {
        n: u64,
        threads: u32,
        planned: f64,
        blocked: bool,
        fallback: bool,
        rule: u8,
    },
    Unblock(usize),
    Pack {
        dt: f64,
        idle: bool,
        quiet: bool,
        cap: Option<usize>,
    },
    Submit(usize),
    Release(usize),
    Rehold(usize),
    Remove(usize),
}

fn arb_op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (0u64..60, 1u32..=8, prop_oneof![1.0f64..300.0, 2400.0f64..4000.0], any::<bool>(), proptest::bool::weighted(0.1), 0u8..3)
            .prop_map(|(n, threads, planned, blocked, fallback, rule)| Op::Add { n, threads, planned, blocked, fallback, rule }),
        1 => any::<usize>().prop_map(Op::Unblock),
        3 => (0.0f64..40.0, any::<bool>(), any::<bool>(), prop_oneof![Just(None), (0usize..3).prop_map(Some)])
            .prop_map(|(dt, idle, quiet, cap)| Op::Pack { dt, idle, quiet, cap }),
        2 => any::<usize>().prop_map(Op::Submit),
        1 => any::<usize>().prop_map(Op::Release),
        2 => any::<usize>().prop_map(Op::Rehold),
        1 => any::<usize>().prop_map(Op::Remove),
    ]
}

/// Oracle: rule "r0" needs calibration, the others do not.
struct R0;
impl CalibrationOracle for R0 {
    fn needs_calibration(&self, key: &GroupKey, _: u32) -> Option<bool> {
        Some(key.0 == "r0")
    }
}

fn pick(
    set: &BTreeMap<TaskId, (PlanTask, HeldState)>,
    state: HeldState,
    k: usize,
) -> Option<TaskId> {
    let ids: Vec<&TaskId> = set
        .iter()
        .filter(|(_, v)| v.1 == state)
        .map(|(i, _)| i)
        .collect();
    (!ids.is_empty()).then(|| ids[k % ids.len()].clone())
}

fn predict(t: &PlanTask) -> Prediction {
    let planned = t.features.params[0].1.parse::<f64>().unwrap();
    prediction(planned, u64::from(t.features.threads) * 512 * MIB)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    /// No task is lost or duplicated across add / pack / submitted /
    /// release / collected / remove; the co-process state always equals
    /// the plugin's view; packing is deterministic; and a co-process
    /// restarted from the plugin's mirror at any point behaves exactly like
    /// the original from then on.
    #[test]
    fn no_task_lost_or_duplicated_and_replay_is_exact(
        ops in proptest::collection::vec(arb_op(), 1..80),
        restart_at in 0usize..80,
    ) {
        let s = {
            let mut s = settings();
            s.calibration_runs = 3;
            s.max_tasks_per_worker = 7;
            s
        };
        let mut p = Planner::new(&s);
        let mut twin = Planner::new(&s);
        let mut mirror = Mirror::default();
        let mut now = T0;
        let mut ever_added: BTreeSet<TaskId> = BTreeSet::new();
        let mut done: Vec<PlanTask> = Vec::new();
        for (k, op) in ops.iter().enumerate() {
            if k == restart_at {
                // The co-process restarts: the plugin replays its mirror.
                p = mirror.replay(&s, &predict);
            }
            match op {
                Op::Add { n, threads, planned, blocked, fallback, rule } => {
                    let tid = id(*n);
                    if mirror.tasks.contains_key(&tid) || ever_added.contains(&tid) {
                        continue;
                    }
                    let mut t = task(*n, &format!("r{rule}"), *threads);
                    t.features.params = vec![("planned".into(), planned.to_string())];
                    t.flags.blocked = *blocked;
                    t.flags.fallback = *fallback;
                    ever_added.insert(tid.clone());
                    mirror.tasks.insert(tid, (t.clone(), HeldState::Held));
                    p.add(t.clone(), predict(&t));
                    twin.add(t.clone(), predict(&t));
                }
                Op::Unblock(k) => {
                    if let Some(tid) = pick(&mirror.tasks, HeldState::Held, *k) {
                        let entry = mirror.tasks.get_mut(&tid).unwrap();
                        entry.0.flags.blocked = false;
                        let t = entry.0.clone();
                        prop_assert!(p.update(&tid, t.flags.clone(), t.not_before, None, predict(&t)));
                        twin.update(&tid, t.flags.clone(), t.not_before, None, predict(&t));
                    }
                }
                Op::Pack { dt, idle, quiet, cap } => {
                    now += dt;
                    let running = if *idle { IDLE } else { BUSY };
                    let out = p.pack_capped(now, &running, *quiet, *cap, &R0);
                    let out2 = twin.pack_capped(now, &running, *quiet, *cap, &R0);
                    if let Some(cap) = cap {
                        prop_assert!(out.workers.len() <= *cap, "the worker cap (P10)");
                    }
                    prop_assert_eq!(&out.workers, &out2.workers, "deterministic / replay-exact");
                    prop_assert_eq!(&out.state_changes, &out2.state_changes);
                    let mut seen = BTreeSet::new();
                    for w in &out.workers {
                        prop_assert!(sls_schema::Validate::validate(w).is_ok(), "{:?}", sls_schema::Validate::validate(w));
                        prop_assert!(w.walltime_s <= s.max_walltime_s);
                        for t in &w.tasks {
                            prop_assert!(seen.insert(t.task_id.clone()), "duplicated");
                            prop_assert_eq!(mirror.tasks.get(&t.task_id).map(|v| v.1), Some(HeldState::Held));
                        }
                    }
                    mirror.apply(&out);
                }
                Op::Submit(k) => {
                    if let Some(tid) = pick(&mirror.tasks, HeldState::Submitting, *k) {
                        let mut t = mirror.tasks[&tid].0.clone();
                        t.not_before = None;
                        done.push(t);
                        p.submitted(std::slice::from_ref(&tid));
                        twin.submitted(std::slice::from_ref(&tid));
                        mirror.forget(std::slice::from_ref(&tid));
                        // Later collected (counts for calibration).
                        p.collected(std::slice::from_ref(&tid));
                        twin.collected(std::slice::from_ref(&tid));
                        mirror.collected(std::slice::from_ref(&tid));
                    }
                }
                Op::Release(k) => {
                    if let Some(tid) = pick(&mirror.tasks, HeldState::Submitting, *k) {
                        let nb = Some(now + 5.0);
                        prop_assert!(p.release(std::slice::from_ref(&tid), nb).is_empty());
                        twin.release(std::slice::from_ref(&tid), nb);
                        let e = mirror.tasks.get_mut(&tid).unwrap();
                        e.1 = HeldState::Held;
                        e.0.not_before = nb;
                    }
                }
                Op::Rehold(k) => {
                    // A collected task that is held again (interrupted):
                    // the plugin adds it again under the same id.
                    if !done.is_empty() {
                        let t: PlanTask = done.remove(*k % done.len());
                        mirror.tasks.insert(t.task_id.clone(), (t.clone(), HeldState::Held));
                        p.add(t.clone(), predict(&t));
                        twin.add(t.clone(), predict(&t));
                    }
                }
                Op::Remove(k) => {
                    if let Some(tid) = pick(&mirror.tasks, HeldState::Held, *k) {
                        p.remove(std::slice::from_ref(&tid));
                        twin.remove(std::slice::from_ref(&tid));
                        mirror.forget(std::slice::from_ref(&tid));
                        mirror.collected(std::slice::from_ref(&tid));
                    }
                }
            }
            // The co-process holds exactly the plugin's tasks, in the same
            // states.
            for state in [HeldState::Held, HeldState::Submitting] {
                let mine: Vec<TaskId> = mirror.tasks.iter().filter(|(_, v)| v.1 == state).map(|(i, _)| i.clone()).collect();
                prop_assert_eq!(p.ids(state), mine);
            }
            prop_assert_eq!(p.len(), mirror.tasks.len());
        }
    }
}

#[test]
fn replay_after_restart_restores_state() {
    let s = {
        let mut s = settings();
        s.calibration_runs = 2;
        s
    };
    let mut p = Planner::new(&s);
    let mut mirror = Mirror::default();
    let tasks: Vec<PlanTask> = (0..6)
        .map(|n| {
            let mut t = task(n, "r0", 1);
            t.features.params = vec![("planned".into(), "60".into())];
            t
        })
        .collect();
    for t in &tasks {
        mirror
            .tasks
            .insert(t.task_id.clone(), (t.clone(), HeldState::Held));
        p.add(t.clone(), predict(t));
    }
    let out = p.pack(T0, &BUSY, false, &R0);
    mirror.apply(&out);
    let out = p.pack(T0 + 30.0, &BUSY, false, &R0);
    mirror.apply(&out);
    let sample: Vec<TaskId> = packed_ids(&out).into_iter().collect();
    assert_eq!(sample.len(), 2);
    p.submitted(&sample[..1]);
    mirror.forget(&sample[..1]);
    p.collected(&sample[..1]);
    mirror.collected(&sample[..1]);
    // Restart: the replayed co-process has the same tasks, states,
    // calibration and packable ages.
    let mut q = mirror.replay(&s, &predict);
    assert_eq!(q.calibration_groups(), p.calibration_groups());
    for state in [HeldState::Held, HeldState::Submitting] {
        assert_eq!(q.ids(state), p.ids(state));
    }
    // The other sample task is still submitting; released, it goes out as
    // a calibration worker again in both.
    p.release(&sample[1..], None);
    q.release(&sample[1..], None);
    let a = p.pack(T0 + 40.0, &BUSY, false, &R0);
    let b = q.pack(T0 + 40.0, &BUSY, false, &R0);
    assert_eq!(a.workers, b.workers);
    assert_eq!(reasons(&a), [PackReason::Calibration]);
    p.collected(&sample[1..]);
    q.collected(&sample[1..]);
    let a = p.pack(T0 + 50.0, &IDLE, true, &R0);
    let b = q.pack(T0 + 50.0, &IDLE, true, &R0);
    assert_eq!(a, b);
    assert_eq!(packed_ids(&a).len(), 4);
}

/// R2-3: a sample drawn on an assumed need ends as soon as the history
/// shows the group needs no calibration.
#[test]
fn assumed_calibration_ends_when_the_history_says_none_is_needed() {
    let mut p = planner_with(|s| s.calibration_runs = 2);
    for n in 0..4 {
        add(&mut p, n, 1, 60.0);
    }
    let unknown = FixedOracle(None);
    p.pack(T0, &BUSY, false, &unknown);
    let out = p.pack(T0 + 30.0, &BUSY, false, &unknown);
    assert_eq!(packed_ids(&out).len(), 2);
    assert!(out
        .messages
        .iter()
        .any(|(l, m)| *l == Level::Warning && m.contains("version v1")));
    // Still unknown: the rest waits.
    assert!(p.pack(T0 + 31.0, &IDLE, true, &unknown).workers.is_empty());
    // Known now, enough runs: done at once, the rest goes.
    let out = p.pack(T0 + 32.0, &IDLE, true, &NO_CAL);
    assert!(out
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationDone { .. })));
    // Any sampling group ends that way (also one drawn on a known need).
    let mut p = planner_with(|s| s.calibration_runs = 2);
    for n in 0..4 {
        add(&mut p, n, 1, 60.0);
    }
    p.pack(T0, &BUSY, false, &CAL);
    p.pack(T0 + 30.0, &BUSY, false, &CAL);
    let out = p.pack(T0 + 31.0, &IDLE, true, &NO_CAL);
    assert!(out
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationDone { .. })));
}

/// N3-1: a sample drawn on an assumed need, replayed into a fresh
/// co-process, ends the same way as in the original.
#[test]
fn assumed_sample_replays_exactly() {
    let s = {
        let mut s = settings();
        s.calibration_runs = 2;
        s
    };
    let mut p = Planner::new(&s);
    let mut mirror = Mirror::default();
    for n in 0..5 {
        let mut t = task(n, "r0", 1);
        t.features.params = vec![("planned".into(), "60".into())];
        mirror
            .tasks
            .insert(t.task_id.clone(), (t.clone(), HeldState::Held));
        p.add(t.clone(), predict(&t));
    }
    let unknown = FixedOracle(None);
    mirror.apply(&p.pack(T0, &BUSY, false, &unknown));
    let out = p.pack(T0 + 30.0, &BUSY, false, &unknown);
    assert_eq!(reasons(&out), [PackReason::Calibration]);
    mirror.apply(&out);
    let mut q = mirror.replay(&s, &predict);
    assert_eq!(q.calibration_groups(), p.calibration_groups());
    let a = p.pack(T0 + 31.0, &IDLE, true, &NO_CAL);
    let b = q.pack(T0 + 31.0, &IDLE, true, &NO_CAL);
    assert_eq!(a.workers, b.workers);
    assert_eq!(a.state_changes, b.state_changes);
    assert!(a
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationDone { .. })));
    assert_eq!(packed_ids(&a).len(), 3);
}

/// N3-2: fallback sample tasks go one per worker, whatever
/// `fallback_tasks_per_worker` says.
#[test]
fn fallback_sample_tasks_one_per_worker() {
    let mut p = planner_with(|s| {
        s.calibration_runs = 3;
        s.fallback_tasks_per_worker = 5;
    });
    for n in 0..3 {
        let mut t = task(n, "report", 1);
        t.flags.fallback = true;
        p.add(t, prediction(60.0, MIB));
    }
    p.pack(T0, &BUSY, false, &CAL);
    let out = p.pack(T0 + 30.0, &BUSY, false, &CAL);
    assert_eq!(out.workers.len(), 3);
    assert!(out
        .workers
        .iter()
        .all(|w| w.tasks.len() == 1 && w.reason == PackReason::Calibration));
}

/// R2-1: the sample worker is short: one wave, all sample tasks at once.
#[test]
fn calibration_sample_worker_is_one_wave() {
    let mut p = planner_with(|s| s.calibration_runs = 20);
    for n in 0..30 {
        p.add(task(n, "align", 4), prediction(600.0, GIB));
    }
    p.pack(T0, &BUSY, false, &CAL);
    let out = p.pack(T0 + 30.0, &BUSY, false, &CAL);
    // At most the normal shape (16 cores, Sebastian 2026-12-08): 20 x 4
    // threads make 5 one-wave workers of 4 runs.
    assert_eq!(reasons(&out), [PackReason::Calibration; 5]);
    for w in &out.workers {
        assert_eq!(w.tasks.len(), 4);
        assert_eq!((w.cores, w.admission_cores), (16, 16));
        assert!(w.walltime_s <= 600.0 * 1.3 + 360.0 + 60.0);
    }
}

/// Sebastian (2026-12-08): a one-wave calibration worker is at most the
/// normal shape in memory too; a single task larger than the shape still
/// gets a worker big enough for it.
#[test]
fn calibration_sample_workers_fit_the_normal_shape() {
    let mut p = planner_with(|s| s.calibration_runs = 6);
    for n in 0..6 {
        p.add(task(n, "align", 1), prediction(600.0, 30 * GIB));
    }
    p.add(task(6, "big", 1), prediction(600.0, 100 * GIB));
    p.pack(T0, &BUSY, false, &CAL);
    let out = p.pack(T0 + 30.0, &BUSY, false, &CAL);
    let shape_mem = settings().shapes[0].mem_bytes;
    let mut runs = 0;
    for w in &out.workers {
        assert_eq!(w.reason, PackReason::Calibration);
        runs += w.tasks.len();
        if w.tasks.iter().any(|t| t.task_id == id(6)) {
            assert_eq!(w.tasks.len(), 1);
            assert!(w.admission_mem_bytes >= 100 * GIB);
        } else {
            assert!(w.admission_mem_bytes <= shape_mem, "{w:?}");
            assert!(w.tasks.len() <= 2);
        }
    }
    assert_eq!(runs, 7);
}

/// R2-4: an escalated run is ordered by at least the bound it exceeded.
#[test]
fn escalated_runs_order_by_the_exceeded_bound() {
    let mut p = planner();
    p.add(task(1, "align", 1), prediction(100.0, MIB));
    let mut t = task(2, "align", 1);
    t.escalated = Some(sls_schema::protocol::Limits {
        time_exceeded_s: Some(500.0),
        ..Default::default()
    });
    p.add(t, prediction(50.0, MIB));
    let out = p.pack(T0, &IDLE, true, &NO_CAL);
    let ids: Vec<TaskId> = out.workers[0]
        .tasks
        .iter()
        .map(|t| t.task_id.clone())
        .collect();
    assert_eq!(ids, [id(2), id(1)]);
}

/// R2-2: an invalid changed prediction is dropped alone, with an error, and
/// does not stall packing.
#[test]
fn invalid_changed_prediction_is_dropped_alone() {
    let mut p = planner();
    add(&mut p, 1, 1, 60.0);
    add(&mut p, 2, 1, 60.0);
    p.repredict(|t| {
        let mut q = prediction(70.0, MIB);
        if t.task_id == id(1) {
            q.time_limit_s = f64::NAN;
        }
        Some(q)
    });
    let out = p.pack(T0, &BUSY, false, &NO_CAL);
    assert_eq!(out.changed_predictions.len(), 1);
    assert_eq!(out.changed_predictions[0].task_id, id(2));
    assert!(out
        .messages
        .iter()
        .any(|(l, m)| *l == Level::Error && m.contains("1-1")));
    // Not retried.
    assert!(p.pack(T0 + 1.0, &BUSY, false, &NO_CAL).messages.is_empty());
}

/// R2-5: requeued state changes of tasks that are gone are not resent.
#[test]
fn requeued_changes_of_removed_tasks_are_dropped() {
    let mut p = planner();
    add(&mut p, 1, 1, 60.0);
    let out = p.pack(T0, &BUSY, false, &NO_CAL);
    assert_eq!(out.state_changes.len(), 1);
    p.requeue(out);
    p.remove(&[id(1)]);
    assert!(p
        .pack(T0 + 1.0, &BUSY, false, &NO_CAL)
        .state_changes
        .is_empty());
}

// --- The worker cap (P10) ---------------------------------------------------

#[test]
fn cap_zero_packs_nothing_but_ages_advance() {
    let mut p = planner_with(|s| s.max_tasks_per_worker = 5);
    for n in 0..20 {
        add(&mut p, n, 1, 1.0);
    }
    // Full workers are due (rule 1), but no slot is free.
    let out = p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    assert!(out.workers.is_empty());
    assert_eq!(p.ids(HeldState::Held).len(), 20);
    // The tasks' ages count from now, also while at the cap.
    assert_eq!(p.packable_since(&id(7)), Some(T0));
    assert!(out.state_changes.contains(&StateChange::PackableSince {
        task_id: id(7),
        packable_since: Some(T0)
    }));
    // A slot frees: the oldest go, the ages were kept.
    let out = p.pack_capped(T0 + 100.0, &BUSY, false, Some(1), &NO_CAL);
    assert_eq!(out.workers.len(), 1);
    assert_eq!(reasons(&out), [PackReason::Full]);
    assert_eq!(out.workers[0].tasks.len(), 5);
    assert_eq!(p.ids(HeldState::Held).len(), 15);
}

#[test]
fn cap_limits_the_workers_and_the_rest_stays_held() {
    let mut p = planner_with(|s| s.max_tasks_per_worker = 4);
    for n in 0..20 {
        add(&mut p, n, 1, 1.0);
    }
    let out = p.pack_capped(T0, &BUSY, false, Some(2), &NO_CAL);
    assert_eq!(out.workers.len(), 2);
    assert!(out.workers.iter().all(|w| w.tasks.len() == 4));
    assert_eq!(p.ids(HeldState::Submitting).len(), 8);
    assert_eq!(p.ids(HeldState::Held).len(), 12);
    // The rest goes out as slots free, without waiting for a hold time
    // (rule 1 still fires).
    let out = p.pack_capped(T0 + 1.0, &BUSY, false, Some(3), &NO_CAL);
    assert_eq!(out.workers.len(), 3);
    assert_eq!(p.ids(HeldState::Held).len(), 0);
    // Unlimited is the same as `pack`.
    let mut q = planner_with(|s| s.max_tasks_per_worker = 4);
    let mut r = planner_with(|s| s.max_tasks_per_worker = 4);
    for n in 0..20 {
        add(&mut q, n, 1, 1.0);
        add(&mut r, n, 1, 1.0);
    }
    assert_eq!(
        q.pack(T0, &BUSY, false, &NO_CAL),
        r.pack_capped(T0, &BUSY, false, None, &NO_CAL)
    );
}

#[test]
fn cap_takes_the_oldest_tasks_first() {
    let mut p = planner_with(|s| s.max_tasks_per_worker = 4);
    // Old small tasks, then younger large ones: largest-first packing
    // alone would always put the old small ones last.
    for n in 0..4 {
        add(&mut p, n, 1, 1.0);
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    for n in 10..30 {
        add(&mut p, n, 1, 100.0);
    }
    let out = p.pack_capped(T0 + 10.0, &BUSY, false, Some(1), &NO_CAL);
    assert_eq!(out.workers.len(), 1);
    assert_eq!(
        packed_ids(&out),
        (0..4).map(id).collect::<BTreeSet<_>>(),
        "the oldest tasks go first"
    );
}

#[test]
fn cap_pool_is_bounded_by_the_slots() {
    // With a cap, only the oldest slots x max_tasks_per_worker tasks are
    // packed: a younger task never displaces an older one.
    let mut p = planner_with(|s| s.max_tasks_per_worker = 3);
    for n in 0..5 {
        add(&mut p, n, 1, 1.0);
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    for n in 5..9 {
        add(&mut p, n, 1, 50.0);
    }
    let out = p.pack_capped(T0 + 1.0, &BUSY, false, Some(1), &NO_CAL);
    assert_eq!(out.workers.len(), 1);
    let ids = packed_ids(&out);
    assert_eq!(ids.len(), 3);
    assert!(ids.iter().all(|t| *t < id(5)), "{ids:?}");
}

#[test]
fn cap_calibration_worker_goes_first_and_no_sample_at_the_cap() {
    let mut p = planner_with(|s| {
        s.calibration_runs = 3;
        s.max_tasks_per_worker = 4;
    });
    // A rule without history, and one with enough history.
    for n in 0..10 {
        p.add(task(n, "new", 1), prediction(60.0, 100 * MIB));
    }
    for n in 100..120 {
        p.add(task(n, "old", 1), prediction(1.0, 100 * MIB));
    }
    struct Oracle;
    impl CalibrationOracle for Oracle {
        fn needs_calibration(&self, key: &GroupKey, _: u32) -> Option<bool> {
            Some(key.0 == "new")
        }
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &Oracle);
    // Due, but at the cap: no sample is drawn (its max wait would run).
    let out = p.pack_capped(T0 + 100.0, &BUSY, false, Some(0), &Oracle);
    assert!(out.workers.is_empty());
    assert!(!out
        .state_changes
        .iter()
        .any(|c| matches!(c, StateChange::CalibrationSampled { .. })));
    // One slot: the sample's worker takes it, before the older full
    // workers of "old".
    let out = p.pack_capped(T0 + 101.0, &BUSY, false, Some(1), &Oracle);
    assert_eq!(reasons(&out), [PackReason::Calibration]);
    assert_eq!(packed_ids(&out).len(), 3);
}

#[test]
fn cap_draws_at_most_one_sample_per_slot() {
    let mut p = planner_with(|s| s.calibration_runs = 2);
    for (k, rule) in ["a", "b", "c"].iter().enumerate() {
        for n in 0..5 {
            p.add(
                task(k as u64 * 100 + n, rule, 1),
                prediction(60.0, 100 * MIB),
            );
        }
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &CAL);
    let out = p.pack_capped(T0 + 100.0, &BUSY, false, Some(2), &CAL);
    let sampled = out
        .state_changes
        .iter()
        .filter(|c| matches!(c, StateChange::CalibrationSampled { .. }))
        .count();
    assert_eq!(sampled, 2);
    // Both samples share one short worker (one wave).
    assert_eq!(reasons(&out), [PackReason::Calibration]);
    assert_eq!(packed_ids(&out).len(), 4);
    // The third group's sample comes with the next free slot.
    let out = p.pack_capped(T0 + 101.0, &BUSY, false, Some(1), &CAL);
    assert_eq!(reasons(&out), [PackReason::Calibration]);
}

#[test]
fn cap_long_runs_and_fallback_jobs_are_workers_too() {
    let mut p = planner();
    for n in 0..3 {
        add(&mut p, n, 1, 5000.0); // long runs
    }
    for n in 10..13 {
        let mut t = task(n, "fb", 1);
        t.flags.fallback = true;
        p.add(t, prediction(10.0, 100 * MIB));
    }
    let out = p.pack_capped(T0, &BUSY, false, Some(4), &NO_CAL);
    assert_eq!(out.workers.len(), 4);
    let out = p.pack_capped(T0 + 1.0, &BUSY, false, Some(4), &NO_CAL);
    assert_eq!(out.workers.len(), 2);
    assert!(p.ids(HeldState::Held).is_empty());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// No deadlock with a cap of 1 (P10): whatever was held, blocked,
    /// waiting for calibration or delayed, every task is packed after
    /// finitely many packs once its blocks are gone, one worker at a time.
    #[test]
    fn cap_one_drains_everything(
        tasks in proptest::collection::vec((1u32..=8, prop_oneof![1.0f64..300.0, 2400.0f64..4000.0], proptest::bool::weighted(0.1), 0u8..3, any::<bool>()), 1..60),
    ) {
        let s = {
            let mut s = settings();
            s.calibration_runs = 3;
            s.max_tasks_per_worker = 7;
            s
        };
        let mut p = Planner::new(&s);
        let mut now = T0;
        for (n, (threads, planned, fallback, rule, blocked)) in tasks.iter().enumerate() {
            let mut t = task(n as u64, &format!("r{rule}"), *threads);
            t.features.params = vec![("planned".into(), planned.to_string())];
            t.flags.fallback = *fallback;
            t.flags.blocked = *blocked;
            p.add(t.clone(), predict(&t));
        }
        // A few packs at the cap, then the blocks go away.
        for _ in 0..3 {
            now += 40.0;
            prop_assert!(p.pack_capped(now, &BUSY, false, Some(0), &R0).workers.is_empty());
        }
        let blocked: Vec<TaskId> = p.ids(HeldState::Held);
        p.unblock(&blocked);
        let mut rounds = 0;
        while !p.is_empty() {
            rounds += 1;
            // A calibration sample that needs more workers than the cap
            // waits up to hold_time + calibration_max_wait (P10R1-2).
            let wait = ((s.hold_time_s + s.calibration_max_wait_s) / 40.0).ceil() as usize;
            prop_assert!(rounds <= 4 * tasks.len() + 10 + wait, "not drained: {:?}", p.ids(HeldState::Held));
            now += 40.0;
            let out = p.pack_capped(now, &BUSY, false, Some(1), &R0);
            prop_assert!(out.workers.len() <= 1);
            for w in &out.workers {
                let ids: Vec<TaskId> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
                p.submitted(&ids);
                p.collected(&ids);
            }
        }
    }
}

#[test]
fn cap_full_workers_first_until_the_oldest_task_is_overdue() {
    // P10R1-1, P10R4-1: under the cap the full workers of the normal
    // (largest first) packing go first; the old small tasks, left to the
    // partial last worker, go once the oldest of them has been packable
    // for hold_time + target_worker_time.
    let s = settings();
    let mut p = Planner::new(&s);
    for n in 0..3 {
        p.add(task(n, "small", 1), prediction(10.0, 100 * MIB));
    }
    let mut now = T0;
    p.pack_capped(now, &BUSY, false, Some(0), &NO_CAL);
    let overdue_at = T0 + s.hold_time_s + s.target_worker_time_s;
    let mut next = 1000;
    let mut small_out = None;
    for round in 0..200 {
        for _ in 0..40 {
            p.add(task(next, "big", 1), prediction(1000.0, 100 * MIB));
            next += 1;
        }
        now += 60.0;
        let out = p.pack_capped(now, &BUSY, false, Some(1), &NO_CAL);
        assert_eq!(out.workers.len(), 1);
        let ids: Vec<TaskId> = out.workers[0]
            .tasks
            .iter()
            .map(|t| t.task_id.clone())
            .collect();
        if ids.contains(&id(0)) {
            small_out = Some((round, now));
            break;
        }
        // A full worker of big tasks.
        assert!(ids.len() >= 30, "round {round}: {} tasks", ids.len());
        assert!(now < overdue_at, "overdue but not handed out");
        p.submitted(&ids);
    }
    let (_, at) = small_out.expect("the small tasks never went");
    assert!(
        at >= overdue_at && at < overdue_at + 60.0,
        "{at} vs {overdue_at}"
    );
}

#[test]
fn cap_pool_bounds_are_applied() {
    // P10R2-4: with k free slots at most k x max_tasks_per_worker shell
    // tasks, k x fallback_tasks_per_worker fallback tasks and k long runs
    // and own-worker tasks are packed, however many are held.
    use sls_pack::planner::PoolSizes;
    let mut p = planner_with(|s| s.max_tasks_per_worker = 5);
    for n in 0..1000 {
        add(&mut p, n, 1, 1.0);
    }
    for n in 1000..1100 {
        let mut t = task(n, "fb", 1);
        t.flags.fallback = true;
        p.add(t, prediction(10.0, 100 * MIB));
    }
    for n in 2000..2100 {
        add(&mut p, n, 1, 5000.0); // long runs
    }
    for n in 3000..3100 {
        let mut t = task(n, "own", 1);
        t.flags.own_worker = true;
        p.add(t, prediction(10.0, 100 * MIB));
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    assert_eq!(p.last_pool, PoolSizes::default());
    p.pack_capped(T0 + 100.0, &BUSY, false, Some(2), &NO_CAL);
    assert_eq!(
        p.last_pool,
        PoolSizes {
            long: 2,
            own: 2,
            shell: 10,
            fallback: 2
        }
    );
    // Without a cap: everything.
    let mut q = planner_with(|s| s.max_tasks_per_worker = 5);
    for n in 0..1000 {
        add(&mut q, n, 1, 1.0);
    }
    q.pack(T0, &BUSY, false, &NO_CAL);
    assert_eq!(q.last_pool.shell, 1000);
}

#[test]
fn cap_no_new_sample_while_an_earlier_one_waits_for_slots() {
    // P10R2-5 (review P10R3-3): a fallback sample of 3 needs 3 workers; with
    // one slot per pack it goes out over 3 packs, and another due group is
    // not drawn before it is out.
    let mut p = planner_with(|s| s.calibration_runs = 3);
    for n in 0..10 {
        let mut t = task(n, "fb", 1);
        t.flags.fallback = true;
        p.add(t, prediction(60.0, 100 * MIB));
    }
    let mut now = T0;
    p.pack_capped(now, &BUSY, false, Some(0), &CAL);
    // Due past hold_time + calibration_max_wait: drawn although it needs
    // more workers than the one free slot.
    now += 30.0 + 1200.0 + 1.0;
    let out = p.pack_capped(now, &BUSY, false, Some(1), &CAL);
    assert_eq!(reasons(&out), [PackReason::Calibration]);
    let sampled = |out: &PackOutcome, rule: &str| {
        out.state_changes
            .iter()
            .any(|c| matches!(c, StateChange::CalibrationSampled { rule: r, .. } if r == rule))
    };
    assert!(sampled(&out, "fb"));
    for w in &out.workers {
        let ids: Vec<TaskId> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
        p.submitted(&ids);
    }
    // Another group, due long ago.
    for n in 100..110 {
        add(&mut p, n, 1, 60.0);
    }
    p.pack_capped(now, &BUSY, false, Some(0), &CAL);
    for _ in 0..2 {
        // Due (past hold_time) but not overdue.
        now += 60.0;
        let out = p.pack_capped(now, &BUSY, false, Some(1), &CAL);
        assert!(!sampled(&out, "align"), "drawn behind the waiting sample");
        assert_eq!(reasons(&out), [PackReason::Calibration]);
        for w in &out.workers {
            let ids: Vec<TaskId> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
            p.submitted(&ids);
        }
    }
    // The fb sample is out: now the other group's sample.
    now += 10.0;
    let out = p.pack_capped(now, &BUSY, false, Some(1), &CAL);
    assert!(sampled(&out, "align"));
}

/// A random mix: widths 1/4/16, memory, times, and runs of identical
/// "blockers" (16 threads, nearly a whole worker) of up to thousands.
fn random_mix(seed: u64, n: usize) -> Vec<(u32, f64, u64)> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let r = next() % 10;
        if r == 0 {
            // A run of identical blockers.
            let k = (next() % 3000) as usize + 1;
            for _ in 0..k.min(n - out.len()) {
                out.push((16, 2450.0, GIB));
            }
        } else {
            let threads = [1, 1, 1, 4, 16][(next() % 5) as usize];
            let time = [10.0, 60.0, 300.0, 1000.0][(next() % 4) as usize];
            let mem = [100 * MIB, GIB, 8 * GIB, 30 * GIB][(next() % 4) as usize];
            out.push((threads, time, mem));
        }
    }
    out
}

proptest! {
    // PROPTEST_CASES (if set) overrides the 10 cases, for long local runs.
    #![proptest_config(ProptestConfig::with_cases(
        std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(10)
    ))]

    /// P10R4-1, P10R5-1: tasks arrive in batches (distinct packable-since
    /// times), one slot per pack, until all have left. Mixes: random
    /// (widths 1/4/16, memory, times, runs of up to 3000 identical
    /// blockers) or adversarial "oldest = smallest" (each batch larger
    /// than the one before). No starvation: once the globally oldest
    /// packable time is overdue, a task with that time goes out in that
    /// pack. No degeneration: the workers handed out are about as many as
    /// without a cap (+10 % without overdue tasks, +25 % with, where
    /// partial workers of overdue tasks go out), measured against the
    /// uncapped planner on the same arrivals or all tasks packed at once,
    /// whichever made more workers.
    #[test]
    fn cap_one_slot_neither_degenerates_nor_starves(
        seed in 0u64..1_000_000,
        n in 200usize..2500,
        dt in prop_oneof![Just(1.0f64), Just(300.0f64)],
        smallest_first in any::<bool>(),
    ) {
        let mix: Vec<(u32, f64, u64)> = if smallest_first {
            (0..n).map(|k| ([1u32, 1, 4, 16][k % 4], 10.0 + k as f64 * 0.5, GIB)).collect()
        } else {
            random_mix(seed, n)
        };
        let s = settings();
        let starve_after = s.hold_time_s + s.target_worker_time_s;
        let mut u = Planner::new(&s);
        for (k, (threads, time, mem)) in mix.iter().enumerate() {
            u.add(task(k as u64, "mix", *threads), prediction(*time, *mem));
        }
        let uncapped = u.pack(T0, &BUSY, false, &NO_CAL).workers.len();
        let batch = (n / 20).max(1);
        // The same arrivals without a cap: with dt past the hold time each
        // batch's tasks are due (rule 2) at the next pack and go out in
        // partial workers whether there is a cap or not (CI found n 200,
        // dt 300: 10 workers capped, 10 uncapped on the stream, 2 when all
        // 200 are packed at once).
        let streamed = {
            let mut r = Planner::new(&s);
            let (mut now, mut added, mut workers) = (T0, 0usize, 0usize);
            while added < n || !r.ids(HeldState::Held).is_empty() {
                for (k, (threads, time, mem)) in mix.iter().enumerate().skip(added).take(batch) {
                    r.add(task(k as u64, "mix", *threads), prediction(*time, *mem));
                }
                added = (added + batch).min(n);
                now += dt;
                let out = r.pack(now, &BUSY, false, &NO_CAL);
                for w in &out.workers {
                    workers += 1;
                    let ids: Vec<TaskId> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
                    r.submitted(&ids);
                }
            }
            workers
        };
        let reference = uncapped.max(streamed);
        let mut p = Planner::new(&s);
        let mut now = T0;
        let mut added = 0usize;
        let mut handed = 0usize;
        let mut packs = 0usize;
        let mut overdue_packs = 0usize;
        while added < n || !p.ids(HeldState::Held).is_empty() {
            packs += 1;
            prop_assert!(packs <= 4 * reference + 40, "not drained");
            for (k, (threads, time, mem)) in mix.iter().enumerate().skip(added).take(batch) {
                p.add(task(k as u64, "mix", *threads), prediction(*time, *mem));
            }
            added = (added + batch).min(n);
            now += dt;
            // Packable-since times as the pack will see them (new tasks
            // become packable now).
            let since: BTreeMap<TaskId, f64> = p
                .ids(HeldState::Held)
                .into_iter()
                .map(|t| {
                    let x = p.packable_since(&t).unwrap_or(now);
                    (t, x)
                })
                .collect();
            let oldest = since.values().copied().fold(f64::INFINITY, f64::min);
            let out = p.pack_capped(now, &BUSY, false, Some(1), &NO_CAL);
            prop_assert!(out.workers.len() <= 1);
            if now - oldest >= starve_after {
                overdue_packs += 1;
                let w = out.workers.first();
                prop_assert!(
                    w.is_some_and(|w| w.tasks.iter().any(|t| since.get(&t.task_id) == Some(&oldest))),
                    "an overdue oldest task was passed over"
                );
            }
            for w in &out.workers {
                handed += 1;
                let ids: Vec<TaskId> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
                p.submitted(&ids);
            }
        }
        // The reference: the uncapped planner on the same arrivals, or all
        // tasks packed at once, whichever made more workers.
        let bound = if overdue_packs == 0 {
            reference + reference / 10 + 3
        } else {
            reference + reference / 4 + 5
        };
        prop_assert!(
            handed <= bound,
            "{handed} workers vs {reference} uncapped ({uncapped} at once, {streamed} streamed; {overdue_packs} overdue packs)"
        );
    }
}

#[test]
fn cap_one_slot_small_batches_past_the_hold_time_regression() {
    // CI (main 19247e1): n 200, dt 300, oldest = smallest. Each batch of 10
    // tasks is due by the hold time at the next pack, so capped and uncapped
    // planners alike hand out ~10 partial workers; packing all 200 at once
    // gives 2. Not a packing bug: the property's reference was unfair.
    let s = settings();
    let n = 200usize;
    let mix: Vec<(u32, f64)> = (0..n)
        .map(|k| ([1u32, 1, 4, 16][k % 4], 10.0 + k as f64 * 0.5))
        .collect();
    let run = |cap: Option<usize>| {
        let mut p = Planner::new(&s);
        let (mut now, mut added, mut workers) = (T0, 0usize, 0usize);
        while added < n || !p.ids(HeldState::Held).is_empty() {
            for (k, (threads, time)) in mix.iter().enumerate().skip(added).take(10) {
                p.add(task(k as u64, "mix", *threads), prediction(*time, GIB));
            }
            added = (added + 10).min(n);
            now += 300.0;
            let out = p.pack_capped(now, &BUSY, false, cap, &NO_CAL);
            for w in &out.workers {
                workers += 1;
                let ids: Vec<TaskId> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
                p.submitted(&ids);
            }
        }
        workers
    };
    let capped = run(Some(1));
    let streamed = run(None);
    assert!(
        capped <= streamed + streamed / 10 + 3,
        "{capped} vs {streamed}"
    );
}
