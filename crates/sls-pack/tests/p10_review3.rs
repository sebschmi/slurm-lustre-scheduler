//! P10 review round 3 (#32): tasks that cannot share a worker with others
//! (blockers) never leave old small tasks in workers of their own under the
//! cap (P10R3-1; with the P10R4-1 redesign the capped workers are those of
//! the normal packing).

mod common;

use common::{prediction, settings, task, GIB};
use sls_pack::planner::{FixedOracle, Planner};
use sls_schema::protocol::{PackedWorker, RunningSummary};

const T0: f64 = 1.8e9;
const BUSY: RunningSummary = RunningSummary {
    pending: 1,
    running: 0,
};
const NO_CAL: FixedOracle = FixedOracle(Some(false));

fn show(tag: &str, ws: &[PackedWorker]) {
    let n: usize = ws.iter().map(|w| w.tasks.len()).sum();
    eprintln!(
        "{tag}: {} workers, {} tasks, per worker {:?}",
        ws.len(),
        n,
        ws.iter()
            .map(|w| (w.tasks.len(), w.cores, w.walltime_s))
            .collect::<Vec<_>>()
    );
}

/// 2000 old small tasks, then ONE young "blocker" that is the largest by
/// core-seconds and cannot share a worker with any other task within the
/// target (16 threads = the shape's cores, 2450 s planned, not a long run).
fn build(blocker_mem: u64, blocker_threads: u32, blocker_s: f64) -> Planner {
    let mut p = Planner::new(&settings());
    for k in 0..2000u64 {
        p.add(task(k, "small", 1), prediction(60.0, GIB));
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    p.add(
        task(5000, "big", blocker_threads),
        prediction(blocker_s, blocker_mem),
    );
    p.pack_capped(T0 + 10.0, &BUSY, false, Some(0), &NO_CAL);
    p
}

#[test]
fn probe_blocker_wide() {
    let mut a = build(GIB, 16, 2450.0);
    let ua = a.pack_capped(T0 + 100.0, &BUSY, false, None, &NO_CAL);
    show("uncapped", &ua.workers);
    let mut b = build(GIB, 16, 2450.0);
    let ub = b.pack_capped(T0 + 100.0, &BUSY, false, Some(3), &NO_CAL);
    show("cap 3", &ub.workers);
    assert_eq!(ub.workers.len(), 3);
    assert!(ub.workers.iter().all(|w| w.tasks.len() >= 600));
}

#[test]
fn probe_blocker_mem() {
    // 64 GiB admission memory: no other task fits beside it.
    let mut a = build(64 * GIB, 1, 2450.0);
    let ua = a.pack_capped(T0 + 100.0, &BUSY, false, None, &NO_CAL);
    show("uncapped", &ua.workers);
    let mut b = build(64 * GIB, 1, 2450.0);
    let ub = b.pack_capped(T0 + 100.0, &BUSY, false, Some(3), &NO_CAL);
    show("cap 3", &ub.workers);
    assert_eq!(ub.workers.len(), 3);
    assert!(ub.workers.iter().all(|w| w.tasks.len() >= 600));
}

/// Steady state at 1 slot: how many small tasks go out per slot while
/// the blocker is held.
#[test]
fn probe_blocker_steady() {
    let mut p = build(GIB, 16, 2450.0);
    let mut now = T0 + 100.0;
    let mut sizes = Vec::new();
    for _ in 0..30 {
        now += 60.0;
        let out = p.pack_capped(now, &BUSY, false, Some(1), &NO_CAL);
        for w in &out.workers {
            let ids: Vec<_> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
            sizes.push(ids.len());
            p.submitted(&ids);
            p.collected(&ids);
        }
    }
    eprintln!("steady 1 slot, tasks per worker: {sizes:?}");
    assert!(sizes[..3].iter().all(|&n| n >= 600), "{sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), 2001);
}

/// Less extreme: 1-thread 300 s 8 GiB tasks, one young 1-thread 2200 s
/// 60 GiB task (memory-exclusive with any 8 GiB task in a 64 GiB shape).
#[test]
fn probe_blocker_mem_realistic() {
    let mk = || {
        let mut p = Planner::new(&settings());
        for k in 0..2000u64 {
            p.add(task(k, "small", 1), prediction(300.0, 8 * GIB));
        }
        p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
        p.add(task(5000, "big", 1), prediction(2200.0, 60 * GIB));
        p.pack_capped(T0 + 10.0, &BUSY, false, Some(0), &NO_CAL);
        p
    };
    let mut a = mk();
    let ua = a.pack_capped(T0 + 100.0, &BUSY, false, None, &NO_CAL);
    show("uncapped", &ua.workers[..3.min(ua.workers.len())]);
    eprintln!("uncapped total workers {}", ua.workers.len());
    let mut b = mk();
    let ub = b.pack_capped(T0 + 100.0, &BUSY, false, Some(5), &NO_CAL);
    show("cap 5", &ub.workers);
    assert_eq!(ub.workers.len(), 5);
    assert!(ub.workers.iter().all(|w| w.tasks.len() >= 60));
}

/// Cost of the seeded packing with many slots at 1M held tasks.
#[test]
#[ignore]
fn probe_cost_seeded_many_slots() {
    let mut p = Planner::new(&settings());
    for k in 0..1_000_000u64 {
        p.add(task(k, "tiny", 1), prediction(10.0, 100 * common::MIB));
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    for slots in [150usize, 499, 1000] {
        let mut q = p.clone();
        let t = std::time::Instant::now();
        let out = q.pack_capped(T0 + 60.0, &BUSY, false, Some(slots), &NO_CAL);
        eprintln!(
            "uniform 1M, {slots} slots: {:?}, {} workers",
            t.elapsed(),
            out.workers.len()
        );
    }
    let th = [1u32, 4, 16, 1, 1, 4];
    let tm = [10.0, 100.0, 1000.0, 30.0, 300.0];
    let mm = [100 * common::MIB, 2 * GIB, 8 * GIB, 500 * common::MIB];
    let mut p = Planner::new(&settings());
    for k in 0..1_000_000u64 {
        let i = k as usize;
        p.add(
            task(k, "mixed", th[i % 6]),
            prediction(tm[(i / 7) % 5], mm[(i / 3) % 4]),
        );
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    for slots in [150usize, 1000, 3000] {
        let mut q = p.clone();
        let t = std::time::Instant::now();
        let out = q.pack_capped(T0 + 60.0, &BUSY, false, Some(slots), &NO_CAL);
        eprintln!(
            "mixed 1M, {slots} slots: {:?}, {} workers",
            t.elapsed(),
            out.workers.len()
        );
    }
}

#[test]
fn probe_many_distinct_blockers() {
    for nb in [10u64, 20, 40] {
        let mut p = Planner::new(&settings());
        for k in 0..2000u64 {
            p.add(task(k, "small", 1), prediction(60.0, GIB));
        }
        p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
        for b in 0..nb {
            // 16 threads, decreasing times: none dominates a later one.
            p.add(
                task(5000 + b, "big", 16),
                prediction(2450.0 - b as f64, GIB),
            );
        }
        p.pack_capped(T0 + 10.0, &BUSY, false, Some(0), &NO_CAL);
        let out = p.pack_capped(T0 + 100.0, &BUSY, false, Some(3), &NO_CAL);
        show(&format!("{nb} blockers, cap 3"), &out.workers);
        assert_eq!(out.workers.len(), 3);
        // The capped workers are workers of the normal (largest first)
        // packing, which is what the uncapped packing hands out first: never
        // a lone small task (review P10R4-1 redesign).
        assert!(out.workers.iter().all(|w| w.tasks.len() >= 2), "{nb}");
        if nb <= 10 {
            assert!(out.workers.iter().all(|w| w.tasks.len() >= 600), "{nb}");
        }
    }
}
