//! Slurm constraints (the jobs' resource `constraint`): tasks with
//! different constraints never share a worker, every worker carries its
//! tasks' constraint, and each constraint is packed with its pool's memory
//! caps (`pools`).

mod common;

use std::collections::BTreeMap;

use common::{id, prediction, settings, task, GIB, MIB};
use sls_pack::pack::PackConfig;
use sls_pack::planner::{FixedOracle, Planner};
use sls_schema::protocol::{PackReason, PackedWorker, Pool, RunningSummary, WorkerShape};
use sls_schema::{TaskId, Validate};

const IDLE: RunningSummary = RunningSummary {
    pending: 0,
    running: 0,
};
const NO_CAL: FixedOracle = FixedOracle(Some(false));
const T0: f64 = 1.8e9;

fn add(p: &mut Planner, n: u64, constraint: Option<&str>, planned: f64, mem: u64) {
    let mut t = task(n, "r", 1);
    t.features.constraint = constraint.map(str::to_owned);
    p.add(t, prediction(planned, mem));
}

/// The constraint of each packed task, by worker.
fn by_worker(workers: &[PackedWorker]) -> Vec<(Option<String>, Vec<TaskId>)> {
    workers
        .iter()
        .map(|w| {
            (
                w.constraint.clone(),
                w.tasks.iter().map(|t| t.task_id.clone()).collect(),
            )
        })
        .collect()
}

#[test]
fn constraints_never_share_a_worker() {
    let mut p = Planner::new(&settings());
    let constraints = [Some("ukko&c"), Some("c"), None];
    let mut want: BTreeMap<TaskId, Option<String>> = BTreeMap::new();
    for n in 0..30 {
        let c = constraints[n as usize % 3];
        add(&mut p, n, c, 60.0, 100 * MIB);
        want.insert(id(n), c.map(str::to_owned));
    }
    // Rule 3: nothing running, inbox quiet: everything is packed.
    let out = p.pack(T0, &IDLE, true, &NO_CAL);
    assert_eq!(out.workers.len(), 3, "{:?}", by_worker(&out.workers));
    let mut seen = 0;
    for (constraint, ids) in by_worker(&out.workers) {
        for t in ids {
            assert_eq!(want[&t], constraint, "task {t}");
            seen += 1;
        }
    }
    assert_eq!(seen, 30);
    let mut got: Vec<_> = out.workers.iter().map(|w| w.constraint.clone()).collect();
    got.sort();
    assert_eq!(got, vec![None, Some("c".into()), Some("ukko&c".into())]);
    for w in &out.workers {
        w.validate().unwrap();
        assert_ne!(w.reason, PackReason::LongRun);
    }
}

#[test]
fn each_constraint_is_packed_with_its_pool() {
    let s = settings();
    let small = 16_000 * MIB;
    let overhead = 4 * GIB;
    let pool = Pool {
        constraint: "ukko&c".into(),
        max_worker_mem_bytes: small,
        max_worker_overhead_bytes: overhead,
        shapes: vec![WorkerShape {
            cores: s.shapes[0].cores,
            mem_bytes: small - overhead,
        }],
    };
    pool.validate().unwrap();
    let mut p = Planner::new(&s);
    p.set_pool(&pool.constraint, PackConfig::from(&s.with_pool(&pool)));
    // 6 tasks of 3000 MiB each: without a constraint one default worker
    // runs them all at once (more memory than the small nodes have); with
    // the small pool the worker stays within the small nodes.
    for n in 0..6 {
        add(&mut p, n, Some("ukko&c"), 60.0, 3000 * MIB);
    }
    for n in 6..12 {
        add(&mut p, n, None, 60.0, 3000 * MIB);
    }
    let out = p.pack(T0, &IDLE, true, &NO_CAL);
    let (small_workers, default_workers): (Vec<_>, Vec<_>) = out
        .workers
        .iter()
        .partition(|w| w.constraint.as_deref() == Some("ukko&c"));
    assert!(!small_workers.is_empty(), "{:?}", by_worker(&out.workers));
    assert!(small_workers.iter().all(|w| w.mem_bytes <= small));
    assert_eq!(
        small_workers.iter().map(|w| w.tasks.len()).sum::<usize>(),
        6
    );
    assert_eq!(default_workers.len(), 1);
    assert!(default_workers[0].mem_bytes > small);
    assert!(default_workers[0].constraint.is_none());
    assert_eq!(default_workers[0].tasks.len(), 6);
}

#[test]
fn long_runs_and_own_workers_carry_their_constraint() {
    let s = settings();
    let mut p = Planner::new(&s);
    // A long run (rule 4) and an own-worker task.
    add(
        &mut p,
        1,
        Some("ukko&c"),
        s.target_worker_time_s * 2.0,
        100 * MIB,
    );
    let mut t = task(2, "r", 1);
    t.features.constraint = Some("c".into());
    t.flags.own_worker = true;
    p.add(t, prediction(60.0, 100 * MIB));
    let out = p.pack(T0, &IDLE, true, &NO_CAL);
    let mut got: Vec<_> = by_worker(&out.workers);
    got.sort();
    assert_eq!(
        got,
        vec![
            (Some("c".into()), vec![id(2)]),
            (Some("ukko&c".into()), vec![id(1)]),
        ]
    );
    assert!(out.workers.iter().all(|w| w.reason == PackReason::LongRun));
}
