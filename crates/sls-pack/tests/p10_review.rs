//! P10 review round 1 (#32): repros of P10R1-1, P10R1-2 and P10R1-5 by the reviewer.

mod common;

use common::{prediction, settings, task, MIB};
use sls_pack::planner::{FixedOracle, Planner};
use sls_schema::protocol::{HeldState, RunningSummary};

const T0: f64 = 1.8e9;
const BUSY: RunningSummary = RunningSummary {
    pending: 1,
    running: 0,
};
const NO_CAL: FixedOracle = FixedOracle(Some(false));

/// A few old small tasks, then many younger big ones. With one free slot
/// the worker holding the oldest task wins; largest-first packing put the
/// old small tasks into the last, partial worker, so the only slot goes to
/// a mostly empty worker while 190+ tasks wait.
#[test]
fn cap_one_slot_goes_to_a_partial_worker() {
    let mut p = Planner::new(&settings());
    for n in 0..3 {
        p.add(task(n, "small", 1), prediction(10.0, 100 * MIB));
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    for n in 100..300 {
        p.add(task(n, "big", 1), prediction(1000.0, 100 * MIB));
    }
    p.pack_capped(T0 + 10.0, &BUSY, false, Some(0), &NO_CAL);
    let out = p.pack_capped(T0 + 20.0, &BUSY, false, Some(1), &NO_CAL);
    assert_eq!(out.workers.len(), 1);
    let w = &out.workers[0];
    let core_s: f64 = w.tasks.iter().map(|t| t.planned_time_s).sum();
    eprintln!(
        "chosen worker: {} tasks, {:.0} core-s, reason {:?}, cores {}; held left {}",
        w.tasks.len(),
        core_s,
        w.reason,
        w.cores,
        p.ids(HeldState::Held).len()
    );
    // A full worker holds 32 of the big tasks (~32000 core-s).
    assert!(
        core_s > 20000.0,
        "the only free slot went to a partial worker ({core_s:.0} core-s) while {} tasks are held",
        p.ids(HeldState::Held).len()
    );
}

/// X4 says the sample's worker takes the next slot; a fallback rule's
/// sample is one worker per task (`pack_pool(.., 1)`), so one drawn sample
/// needs `calibration_runs` slots while its `calibration_max_wait` runs.
#[test]
fn cap_fallback_sample_needs_several_slots() {
    let mut s = settings();
    s.calibration_runs = 3;
    let mut p = Planner::new(&s);
    for n in 0..10 {
        let mut t = task(n, "fb", 1);
        t.flags.fallback = true;
        p.add(t, prediction(60.0, 100 * MIB));
    }
    let cal = FixedOracle(Some(true));
    p.pack_capped(T0, &BUSY, false, Some(0), &cal);
    let out = p.pack_capped(T0 + 100.0, &BUSY, false, Some(1), &cal);
    let sampled: usize = out
        .state_changes
        .iter()
        .filter_map(|c| match c {
            sls_schema::protocol::StateChange::CalibrationSampled { sample, .. } => {
                Some(sample.len())
            }
            _ => None,
        })
        .sum();
    eprintln!(
        "sample size {sampled}, workers out {}, tasks out {}",
        out.workers.len(),
        out.workers.iter().map(|w| w.tasks.len()).sum::<usize>()
    );
    assert_eq!(
        out.workers.iter().map(|w| w.tasks.len()).sum::<usize>(),
        sampled,
        "only part of the drawn sample got the slot"
    );
}

/// Cost of a `pack` with one free slot when most held tasks are long runs
/// (each its own worker): they are not bounded by the pool.
#[test]
#[ignore]
fn cap_one_slot_many_long_runs_cost() {
    let mut p = Planner::new(&settings());
    let n = 200_000u64;
    for k in 0..n {
        p.add(task(k, "long", 1), prediction(5000.0, 100 * MIB));
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    let t = std::time::Instant::now();
    p.pack_capped(T0 + 5.0, &BUSY, false, Some(0), &NO_CAL);
    let at_cap = t.elapsed();
    let t = std::time::Instant::now();
    let out = p.pack_capped(T0 + 10.0, &BUSY, false, Some(1), &NO_CAL);
    eprintln!(
        "{n} long runs: at the cap {:?}, one slot {:?} ({} workers)",
        at_cap,
        t.elapsed(),
        out.workers.len()
    );
    let mut q = Planner::new(&settings());
    for k in 0..n {
        q.add(task(k, "short", 1), prediction(30.0, 100 * MIB));
    }
    q.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    let t = std::time::Instant::now();
    let out = q.pack_capped(T0 + 10.0, &BUSY, false, Some(1), &NO_CAL);
    eprintln!(
        "{n} short: one slot {:?} ({} workers)",
        t.elapsed(),
        out.workers.len()
    );
}

/// Steady state at the cap: batches of mixed-size tasks arrive every
/// 5 s (one hand-over cycle each), one slot frees per pack. Reports the
/// fill of the workers that get the slots.
#[test]
fn cap_steady_state_fill() {
    let mut p = Planner::new(&settings());
    let mut now = T0;
    let mut next = 0u64;
    let sizes = [5.0, 20.0, 60.0, 200.0, 600.0];
    // A backlog: 40 batches of 100 tasks each, 5 s apart.
    for _ in 0..40 {
        for k in 0..100u64 {
            let planned = sizes[(next as usize * 7 + k as usize) % sizes.len()];
            p.add(task(next, "mixed", 1), prediction(planned, 100 * MIB));
            next += 1;
        }
        p.pack_capped(now, &BUSY, false, Some(0), &NO_CAL);
        now += 5.0;
    }
    let mut fills = Vec::new();
    for _ in 0..20 {
        now += 60.0;
        let out = p.pack_capped(now, &BUSY, false, Some(1), &NO_CAL);
        for w in &out.workers {
            let core_s: f64 = w.tasks.iter().map(|t| t.planned_time_s).sum();
            fills.push((w.tasks.len(), core_s.round(), w.cores));
            let ids: Vec<_> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
            p.submitted(&ids);
            p.collected(&ids);
        }
    }
    eprintln!("workers (tasks, core-s, cores): {fills:?}");
    let small = fills.iter().filter(|f| f.1 < 20000.0).count();
    assert!(
        small <= 2,
        "{small} of {} workers under half full",
        fills.len()
    );
}
