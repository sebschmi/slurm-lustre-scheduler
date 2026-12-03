//! P10 review round 4 (#32): thousands of identical blockers never cut the
//! capped workers of old small tasks down (P10R4-1).
mod common;

use common::{prediction, settings, task, GIB, MIB};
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
            .map(|w| (w.tasks.len(), w.cores, w.walltime_s as u64))
            .collect::<Vec<_>>()
    );
}

/// `n_small` old small tasks, then `n_big` young blockers.
fn build(n_small: u64, n_big: u64, big_threads: u32, big_s: f64, big_mem: u64) -> Planner {
    let mut p = Planner::new(&settings());
    for k in 0..n_small {
        p.add(task(k, "small", 1), prediction(60.0, GIB));
    }
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    for b in 0..n_big {
        p.add(
            task(100_000 + b, "big", big_threads),
            prediction(big_s, big_mem),
        );
    }
    p.pack_capped(T0 + 10.0, &BUSY, false, Some(0), &NO_CAL);
    p
}

/// No capped worker is a degenerate one: a worker with small tasks holds
/// at least 16 tasks (the normal packing gives 656 small ones, the
/// remainder, or a few blockers filled up with small ones); any other
/// holds blockers only.
fn assert_not_degenerate(ws: &[PackedWorker]) {
    for w in ws {
        let small = w
            .tasks
            .iter()
            .filter(|t| {
                t.task_id
                    .to_string()
                    .split('-')
                    .next()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap()
                    < 100_000
            })
            .count();
        assert!(
            small == 0 || w.tasks.len() >= 16,
            "a worker with {small} small tasks of {}",
            w.tasks.len()
        );
    }
}

fn steady(p: &mut Planner, slots: usize, cycles: usize) -> Vec<(usize, bool)> {
    let mut now = T0 + 100.0;
    let mut sizes = Vec::new();
    for _ in 0..cycles {
        now += 60.0;
        let out = p.pack_capped(now, &BUSY, false, Some(slots), &NO_CAL);
        for w in &out.workers {
            let ids: Vec<_> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
            let small = ids
                .iter()
                .filter(|i| {
                    i.to_string()
                        .split('-')
                        .next()
                        .unwrap()
                        .parse::<u64>()
                        .unwrap()
                        < 100_000
                })
                .count();
            assert!(
                small == 0 || small >= 300,
                "a worker with {small} small tasks"
            );
            sizes.push((ids.len(), small > 0));
            p.submitted(&ids);
            p.collected(&ids);
        }
    }
    sizes
}

#[test]
fn r4_many_blockers_beyond_skip_bound() {
    for (n_small, n_big, slots) in [(1000u64, 3000u64, 2usize), (1000, 5000, 3), (500, 9500, 5)] {
        let mut a = build(n_small, n_big, 16, 2450.0, GIB);
        let ua = a.pack_capped(T0 + 100.0, &BUSY, false, None, &NO_CAL);
        let smalls_a: Vec<usize> = ua
            .workers
            .iter()
            .filter(|w| w.cores < 16 || w.tasks.len() > 1)
            .map(|w| w.tasks.len())
            .collect();
        eprintln!(
            "uncapped {n_small}+{n_big}: {} workers; small-task workers {:?}",
            ua.workers.len(),
            smalls_a
        );
        let mut b = build(n_small, n_big, 16, 2450.0, GIB);
        let ub = b.pack_capped(T0 + 100.0, &BUSY, false, Some(slots), &NO_CAL);
        show(&format!("{n_small}+{n_big} cap {slots}"), &ub.workers);
        assert_eq!(ub.workers.len(), slots);
        assert_not_degenerate(&ub.workers);
    }
}

#[test]
fn r4_many_blockers_steady_one_slot() {
    let mut p = build(1000, 5000, 16, 2450.0, GIB);
    // pool at 1 slot = 2000 oldest = 1000 small + 1000 blockers: skippable.
    let s = steady(&mut p, 1, 20);
    eprintln!("1 slot: {:?}", s.iter().map(|x| x.0).collect::<Vec<_>>());
    let mut p = build(1000, 5000, 16, 2450.0, GIB);
    let s = steady(&mut p, 3, 20);
    eprintln!("3 slots: {:?}", s.iter().map(|x| x.0).collect::<Vec<_>>());
}

/// Memory blockers (half-shape memory, 1 thread) and medium blockers that
/// pair with each other but not with the seed.
#[test]
fn r4_mem_blockers() {
    let mut b = build(1000, 5000, 1, 2450.0, 40 * GIB);
    let ub = b.pack_capped(T0 + 100.0, &BUSY, false, Some(3), &NO_CAL);
    show("mem blockers cap 3", &ub.workers);
    assert_not_degenerate(&ub.workers);
    // 8-thread 2400 s tasks: two fill a 16-core worker; with a 1-thread seed?
    let mut b = build(1000, 5000, 8, 2400.0, GIB);
    let ub = b.pack_capped(T0 + 100.0, &BUSY, false, Some(3), &NO_CAL);
    show("8-thread cap 3", &ub.workers);
    assert_not_degenerate(&ub.workers);
}

/// Worst-case cost: every worker exhausts the skips.
#[test]
#[ignore]
fn r4_cost_all_skips() {
    for (n_small, n_big, slots) in [
        (500_000u64, 500_000u64, 500usize),
        (100_000, 900_000, 500),
        (10_000, 990_000, 500),
    ] {
        let mut p = build(n_small, n_big, 16, 2450.0, GIB);
        let t = std::time::Instant::now();
        let out = p.pack_capped(T0 + 100.0, &BUSY, false, Some(slots), &NO_CAL);
        let small: Vec<usize> = out
            .workers
            .iter()
            .filter(|w| w.tasks.len() > 1)
            .map(|w| w.tasks.len())
            .collect();
        eprintln!(
            "{n_small}+{n_big} slots {slots}: {:?}, {} workers, {} tasks, multi-task workers {}",
            t.elapsed(),
            out.workers.len(),
            out.workers.iter().map(|w| w.tasks.len()).sum::<usize>(),
            small.len()
        );
    }
    let _ = MIB;
}

/// Cost: few blockers ahead of many small tasks, many slots (used small
/// tasks pile up behind the unused blockers; `front` cannot pass them).
#[test]
#[ignore]
fn r4_cost_front_stuck() {
    for (n_small, n_big, slots) in [
        (1_000_000u64, 2000u64, 500usize),
        (1_000_000, 2000, 1500),
        (1_000_000, 2000, 3000),
        (1_000_000, 0, 1500),
    ] {
        let mut p = build(n_small, n_big, 16, 2450.0, GIB);
        let t = std::time::Instant::now();
        let out = p.pack_capped(T0 + 100.0, &BUSY, false, Some(slots), &NO_CAL);
        let sizes: Vec<usize> = out.workers.iter().map(|w| w.tasks.len()).collect();
        eprintln!(
            "{n_small}+{n_big} slots {slots}: {:?}, {} workers, min {:?} max {:?}",
            t.elapsed(),
            out.workers.len(),
            sizes.iter().min(),
            sizes.iter().max()
        );
    }
}
