//! Packing (plan §4.2): fill rule, worker size, memory accounting,
//! walltime, caps, and the properties of §4.2.

mod common;

use common::{settings, GIB, MIB};
use proptest::prelude::*;
use sls_admission::{Capacity, Need, SimTask};
use sls_pack::pack::{ceil_minutes, Cores, Item, PackConfig, Planned};
use sls_pack::sim;

fn cfg() -> PackConfig {
    PackConfig::from(&settings())
}

fn item(threads: u32, planned: f64, mem: u64) -> Item {
    Item {
        threads,
        order_key: planned * f64::from(threads),
        planned_time_s: planned,
        admission_mem_bytes: mem.div_ceil(MIB) * MIB,
        time_limit_s: (planned * 3.0).max(60.0),
        mem_limit_bytes: mem.div_ceil(MIB) * MIB,
    }
}

fn pack(cfg: &PackConfig, items: &[Item]) -> Vec<Planned> {
    cfg.pack(items, Cores::Shape, cfg.max_tasks_per_worker)
}

/// The worker's own admission (the reference of P2) with the packed
/// worker's capacity and time budget.
fn worker_simulation(cfg: &PackConfig, items: &[Item], w: &Planned) -> sim::Simulation {
    let tasks: Vec<SimTask> = w
        .tasks
        .iter()
        .enumerate()
        .map(|(k, &i)| SimTask {
            need: Need {
                threads: items[i].threads,
                admission_mem_bytes: w.admission_mem_bytes[k],
                planned_time_s: w.planned_time_s[k],
            },
            duration_s: w.planned_time_s[k],
        })
        .collect();
    sim::simulate_reference(
        Capacity {
            cores: w.admission_cores,
            mem_bytes: w.admission_mem_bytes_total,
        },
        // Planned with the plan budget: admitted even if the worker starts
        // 30 s late.
        w.walltime_s,
        cfg.grace_s,
        &tasks,
    )
    .expect("finite simulation inputs")
}

/// The checks every packing result must pass.
fn check_packing(cfg: &PackConfig, items: &[Item], workers: &[Planned], max_tasks: usize) {
    // No task lost or duplicated.
    let mut seen = vec![0u32; items.len()];
    for w in workers {
        for &i in &w.tasks {
            seen[i] += 1;
        }
    }
    assert!(seen.iter().all(|&n| n == 1), "every task exactly once");
    let target = cfg.makespan_target();
    for (k, w) in workers.iter().enumerate() {
        assert!(!w.tasks.is_empty());
        assert!(w.tasks.len() <= max_tasks);
        // Within the caps; whole MiB and minutes.
        assert!(w.cores <= cfg.max_worker_cores);
        assert!(w.admission_cores <= w.cores);
        assert!(w.mem_bytes <= cfg.max_worker_mem_bytes);
        assert_eq!(w.mem_bytes % MIB, 0);
        assert_eq!(w.admission_mem_bytes_total % MIB, 0);
        assert!(w.admission_mem_bytes_total <= cfg.mem_cap());
        assert!(w.admission_mem_bytes_total < w.mem_bytes);
        assert!(w.walltime_s <= cfg.max_walltime_s);
        assert_eq!(w.walltime_s % 60.0, 0.0);
        // The fill rule (a single task always fits an empty worker).
        if w.tasks.len() > 1 {
            assert!(w.makespan_s * cfg.slack + cfg.extra_s <= cfg.target_s);
        }
        // The worker does exactly what was simulated.
        let sim = worker_simulation(cfg, items, w);
        assert!(sim.starts.iter().all(Result::is_ok), "all admitted");
        assert_eq!(sim.peak_cores, w.admission_cores);
        assert_eq!(sim.peak_mem_bytes, w.admission_mem_bytes_total);
        assert_eq!(sim.makespan_s, w.makespan_s);
        // As few workers as possible: the next task did not fit (or the
        // task cap was reached).
        if let Some(next) = workers.get(k + 1) {
            if w.tasks.len() < max_tasks {
                let mut prefix: Vec<usize> = w.tasks.clone();
                prefix.push(next.tasks[0]);
                let shape = cfg.shape_for(&items[w.tasks[0]]).clone();
                let max_threads = prefix.iter().map(|&i| items[i].threads).max().unwrap();
                let max_mem = prefix
                    .iter()
                    .map(|&i| cfg.admission_mem(items[i].admission_mem_bytes))
                    .max()
                    .unwrap();
                let cap = Capacity {
                    cores: shape.cores.max(max_threads),
                    mem_bytes: (shape.mem_bytes / MIB * MIB)
                        .max(max_mem)
                        .min(cfg.mem_cap()),
                };
                let tasks: Vec<SimTask> = prefix
                    .iter()
                    .map(|&i| SimTask {
                        need: Need {
                            threads: items[i].threads,
                            admission_mem_bytes: cfg.admission_mem(items[i].admission_mem_bytes),
                            planned_time_s: items[i].planned_time_s,
                        },
                        duration_s: items[i].planned_time_s,
                    })
                    .collect();
                let s = sim::simulate_reference(cap, cfg.max_walltime_s, cfg.grace_s, &tasks)
                    .expect("finite simulation inputs");
                assert!(
                    s.makespan_s > target || s.starts.iter().any(Result::is_err),
                    "worker {k} could have taken the next task"
                );
            }
        }
    }
}

#[test]
fn default_worker_shape() {
    let cfg = cfg();
    assert_eq!(cfg.shapes.len(), 1);
    assert_eq!(cfg.shapes[0].cores, 16);
    assert_eq!(cfg.shapes[0].mem_bytes, 64 * GIB);
    // A full worker of 1-thread tasks gets the shape's 16 cores.
    let items: Vec<Item> = (0..400).map(|_| item(1, 300.0, 100 * MIB)).collect();
    let workers = pack(&cfg, &items);
    assert!(workers.len() > 1);
    assert!(workers[0].full);
    assert_eq!(workers[0].cores, 16);
    check_packing(&cfg, &items, &workers, cfg.max_tasks_per_worker);
}

#[test]
fn walltime_is_makespan_times_slack_plus_extra() {
    let cfg = cfg();
    // 16 tasks of 1000 s on 16 cores: makespan 1000 s → 1000 × 1.3 + 360
    // = 1660 s → 28 min.
    let items: Vec<Item> = (0..16).map(|_| item(1, 1000.0, 100 * MIB)).collect();
    let workers = pack(&cfg, &items);
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].makespan_s, 1000.0);
    assert_eq!(workers[0].walltime_s, 1680.0);
    assert_eq!(ceil_minutes(1000.0 * 1.3 + 360.0), 1680.0);
    // The 1 h target includes the slack: the makespan stays ≤ (3600 − 360)
    // / 1.3 ≈ 2492 s, so 3 × 16 tasks of 1000 s need two workers.
    let items: Vec<Item> = (0..48).map(|_| item(1, 1000.0, 100 * MIB)).collect();
    let workers = pack(&cfg, &items);
    assert_eq!(workers.len(), 2);
    assert_eq!(workers[0].tasks.len(), 32);
    assert_eq!(workers[0].makespan_s, 2000.0);
    assert_eq!(workers[0].walltime_s, ceil_minutes(2000.0 * 1.3 + 360.0));
    assert!(workers[0].walltime_s <= 3600.0);
    check_packing(&cfg, &items, &workers, cfg.max_tasks_per_worker);
}

#[test]
fn walltime_cap() {
    let mut cfg = cfg();
    assert_eq!(cfg.max_walltime_s, 41_400.0);
    // Even with a huge target, no worker exceeds max_walltime.
    cfg.target_s = 1e6;
    let items: Vec<Item> = (0..64).map(|_| item(1, 9_000.0, 100 * MIB)).collect();
    let workers = pack(&cfg, &items);
    assert!(workers.iter().all(|w| w.walltime_s <= 41_400.0));
    let long = cfg.single(&item(1, 40_000.0, MIB), false);
    assert_eq!(long.walltime_s, 41_400.0);
}

#[test]
fn long_run_walltime() {
    let cfg = cfg();
    // planned 3000 s: 3000 × 1.3 + 360 > 3600 → long run.
    assert!(cfg.is_long(3000.0));
    assert!(!cfg.is_long((3600.0 - 360.0) / 1.3));
    let it = Item {
        threads: 4,
        order_key: 0.0,
        planned_time_s: 3000.0,
        admission_mem_bytes: 2 * GIB,
        time_limit_s: 9000.0,
        mem_limit_bytes: 2 * GIB,
    };
    let w = cfg.single(&it, false);
    // kill limit + grace + 60 s = 9360 s = 156 min.
    assert_eq!(w.walltime_s, 9360.0);
    assert_eq!(w.cores, 4);
    assert_eq!(w.admission_cores, 4);
    assert_eq!(w.admission_mem_bytes_total, 2 * GIB);
    // Rounded up to whole minutes.
    let w = cfg.single(
        &Item {
            time_limit_s: 9001.0,
            ..it.clone()
        },
        false,
    );
    assert_eq!(w.walltime_s, 9420.0);
    // The task is admitted by the worker with that walltime.
    let sim = worker_simulation(&cfg, std::slice::from_ref(&it), &cfg.single(&it, false));
    assert!(sim.starts.iter().all(Result::is_ok));
}

#[test]
fn capacity_grows_for_large_tasks() {
    let cfg = cfg();
    // 32 threads > shape's 16 cores; 100 GiB > shape's 64 GiB.
    let items = vec![item(32, 100.0, 100 * GIB), item(1, 100.0, GIB)];
    let workers = pack(&cfg, &items);
    assert_eq!(workers.len(), 1);
    let w = &workers[0];
    assert!(w.cores >= 32);
    assert!(w.admission_mem_bytes_total >= 100 * GIB);
    check_packing(&cfg, &items, &workers, cfg.max_tasks_per_worker);
}

#[test]
fn largest_task_always_admissible() {
    let cfg = cfg();
    // The memory cap: floor_MiB(500 GiB − 19 GiB).
    assert_eq!(cfg.mem_cap(), 500 * GIB - 20_401_094_656 / MIB * MIB);
    let items = vec![item(1, 100.0, cfg.mem_cap())];
    let workers = pack(&cfg, &items);
    assert_eq!(workers[0].admission_mem_bytes_total, cfg.mem_cap());
    assert!(workers[0].mem_bytes <= 500 * GIB);
    check_packing(&cfg, &items, &workers, cfg.max_tasks_per_worker);
}

#[test]
fn limits_clamped_with_worst_case_overhead() {
    let cfg = cfg();
    // An admission above the cap (e.g. an escalation) is clamped to it, so
    // the task still fits a 500 GiB worker with the worst-case overhead.
    let items = vec![item(1, 100.0, 600 * GIB)];
    let workers = pack(&cfg, &items);
    assert_eq!(workers[0].admission_mem_bytes[0], cfg.mem_cap());
    assert!(workers[0].mem_bytes <= 500 * GIB);
    assert!(cfg.mem_cap() + cfg.max_overhead_bytes <= cfg.max_worker_mem_bytes);
}

#[test]
fn last_worker_shrinks() {
    let cfg = cfg();
    let items: Vec<Item> = (0..3).map(|_| item(1, 100.0, 10 * MIB)).collect();
    let workers = pack(&cfg, &items);
    assert_eq!(workers.len(), 1);
    assert!(!workers[0].full);
    assert_eq!(workers[0].cores, 3);
    assert_eq!(workers[0].admission_cores, 3);
    assert_eq!(workers[0].admission_mem_bytes_total, 30 * MIB);
    // One 8-thread task: 8 cores.
    let workers = pack(&cfg, &[item(8, 100.0, MIB)]);
    assert_eq!(workers[0].cores, 8);
}

#[test]
fn admission_is_simulated_peak() {
    let cfg = cfg();
    // 20 tasks of 1 thread and 4 GiB in a 16-core / 64 GiB shape: memory
    // allows 16 at once → peak 16 cores, 64 GiB.
    let items: Vec<Item> = (0..20).map(|_| item(1, 100.0, 4 * GIB)).collect();
    let workers = pack(&cfg, &items);
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].admission_mem_bytes_total, 64 * GIB);
    assert_eq!(workers[0].admission_cores, 16);
    // 5 GiB tasks: 12 fit in 64 GiB → peak 60 GiB, 12 cores.
    let items: Vec<Item> = (0..20).map(|_| item(1, 100.0, 5 * GIB)).collect();
    let workers = pack(&cfg, &items);
    assert_eq!(workers[0].admission_mem_bytes_total, 60 * GIB);
    assert_eq!(workers[0].admission_cores, 12);
    check_packing(&cfg, &items, &workers, cfg.max_tasks_per_worker);
}

#[test]
fn mem_includes_worker_overhead() {
    let cfg = cfg();
    // 512 MiB + min(tasks, cores) × 2 × 1 MiB + 3 % of P.
    assert_eq!(cfg.worker_overhead(3, 16, 0), 512 * MIB + 6 * MIB);
    assert_eq!(
        cfg.worker_overhead(100, 16, 100 * GIB),
        512 * MIB + 32 * MIB + (100.0 * GIB as f64 * 0.03).ceil() as u64
    );
    // At most max_worker_overhead (19 GiB).
    assert_eq!(
        cfg.worker_overhead(100, 16, 10_000 * GIB),
        cfg.max_overhead_bytes
    );
    let items: Vec<Item> = (0..3).map(|_| item(1, 100.0, 10 * MIB)).collect();
    let w = &pack(&cfg, &items)[0];
    assert_eq!(w.mem_bytes, (30 + 512 + 6 + 1) * MIB);
}

#[test]
fn mem_emitted_in_mib() {
    let cfg = cfg();
    let items = vec![item(1, 100.0, 1_000_001), item(2, 50.0, 3 * GIB + 1)];
    for w in pack(&cfg, &items) {
        assert_eq!(w.mem_bytes % MIB, 0);
        assert_eq!(w.admission_mem_bytes_total % MIB, 0);
        assert!(w.admission_mem_bytes.iter().all(|m| m % MIB == 0));
    }
}

#[test]
fn packing_uses_planned_values_not_limits() {
    let cfg = cfg();
    // Time limits of 10 h, planned 100 s: one short worker, not a long run.
    let items: Vec<Item> = (0..16)
        .map(|_| Item {
            time_limit_s: 36_000.0,
            ..item(1, 100.0, MIB)
        })
        .collect();
    let workers = pack(&cfg, &items);
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].makespan_s, 100.0);
    assert_eq!(workers[0].walltime_s, ceil_minutes(100.0 * 1.3 + 360.0));
    // Admission memory is the packed value (the kill limit, Q5), not more.
    let items = vec![Item {
        mem_limit_bytes: 8 * GIB,
        ..item(1, 100.0, 2 * GIB)
    }];
    assert_eq!(pack(&cfg, &items)[0].admission_mem_bytes_total, 2 * GIB);
}

#[test]
fn every_non_long_task_fits() {
    let cfg = cfg();
    let longest = cfg.makespan_target();
    for threads in [1, 16, 64, 128] {
        for mem in [MIB, 64 * GIB, cfg.mem_cap()] {
            let items = vec![item(threads, longest, mem)];
            assert!(!cfg.is_long(longest));
            let workers = pack(&cfg, &items);
            assert_eq!(workers.len(), 1);
            check_packing(&cfg, &items, &workers, cfg.max_tasks_per_worker);
        }
    }
}

#[test]
fn hold_rule_task_cap_closes_workers() {
    let cfg = cfg();
    let items: Vec<Item> = (0..4500).map(|_| item(1, 0.5, MIB)).collect();
    let workers = pack(&cfg, &items);
    assert_eq!(
        workers.iter().map(|w| w.tasks.len()).collect::<Vec<_>>(),
        [2000, 2000, 500]
    );
    assert!(workers[0].full && workers[1].full && !workers[2].full);
    check_packing(&cfg, &items, &workers, 2000);
}

#[test]
fn sequential_fallback_batch_runs_one_at_a_time() {
    let cfg = cfg();
    let items: Vec<Item> = (0..5).map(|_| item(4, 100.0, GIB)).collect();
    let workers = cfg.pack(&items, Cores::Largest, 3);
    assert_eq!(workers.len(), 2);
    assert_eq!(workers[0].tasks.len(), 3);
    assert_eq!(workers[0].cores, 4);
    assert_eq!(workers[0].makespan_s, 300.0);
    assert_eq!(workers[0].admission_mem_bytes_total, GIB);
}

fn arb_item(max_threads: u32) -> impl Strategy<Value = Item> {
    (
        1u32..=max_threads,
        prop_oneof![0.5f64..10.0, 10.0f64..600.0, 600.0f64..2400.0],
        prop_oneof![1u64..=1024, 1024u64..=65536, 65536u64..=600_000],
    )
        .prop_map(|(threads, planned, mem_mib)| item(threads, planned, mem_mib * MIB))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    /// No task lost or duplicated; sizes and walltimes within the caps;
    /// simulated concurrency equals the worker's admission; as few workers
    /// as the fill rule allows; deterministic.
    #[test]
    fn packing_properties(
        items in proptest::collection::vec(arb_item(32), 1..120),
        max_tasks in prop_oneof![Just(2000usize), 1usize..10],
        shape_cores in prop_oneof![Just(16u32), 1u32..64],
    ) {
        let mut cfg = cfg();
        cfg.shapes[0].cores = shape_cores;
        let items: Vec<Item> = items.into_iter().filter(|i| !cfg.is_long(i.planned_time_s)).collect();
        let workers = cfg.pack(&items, Cores::Shape, max_tasks);
        check_packing(&cfg, &items, &workers, max_tasks);
        prop_assert_eq!(&workers, &cfg.pack(&items, Cores::Shape, max_tasks));
    }

    /// As few workers as possible: every worker but the last is closed only
    /// because its next task does not fit (checked by `check_packing`), and
    /// small tasks share workers: the count is within one of the
    /// core-seconds bound when memory does not bind.
    #[test]
    fn packing_uses_few_workers(items in proptest::collection::vec(arb_item(4), 1..300)) {
        let cfg = cfg();
        let items: Vec<Item> = items
            .into_iter()
            .filter(|i| !cfg.is_long(i.planned_time_s))
            .map(|i| Item { admission_mem_bytes: MIB, mem_limit_bytes: MIB, ..i })
            .collect();
        let workers = pack(&cfg, &items);
        check_packing(&cfg, &items, &workers, cfg.max_tasks_per_worker);
        let core_s: f64 = items.iter().map(|i| i.planned_time_s * f64::from(i.threads)).sum();
        let bound = (core_s / (16.0 * cfg.makespan_target())).ceil();
        prop_assert!(workers.len() as f64 <= 1.5 * bound + 1.0,
            "{} workers for a bound of {}", workers.len(), bound);
    }

    #[test]
    fn single_workers_admit_their_task(it in arb_item(128), by_limit: bool) {
        let cfg = cfg();
        let w = cfg.single(&it, by_limit);
        prop_assert!(w.walltime_s <= cfg.max_walltime_s);
        prop_assert_eq!(w.walltime_s % 60.0, 0.0);
        prop_assert!(w.mem_bytes <= cfg.max_worker_mem_bytes);
        let sim = worker_simulation(&cfg, std::slice::from_ref(&it), &w);
        prop_assert!(sim.starts.iter().all(Result::is_ok));
    }
}

/// P5-2: a task whose planned time reaches or exceeds its kill limit is
/// still admitted by its own worker, also when the worker starts late.
#[test]
fn long_run_with_planned_at_least_the_limit_is_admitted() {
    let cfg = cfg();
    for (limit, planned) in [
        (3000.0, 3000.0),
        (3000.0, 3000.5),
        (2940.0, 3100.0),
        (41_000.0, 45_000.0),
    ] {
        let it = Item {
            time_limit_s: limit,
            ..item(2, planned, GIB)
        };
        let w = cfg.single(&it, false);
        let sim = worker_simulation(&cfg, std::slice::from_ref(&it), &w);
        assert!(
            sim.starts.iter().all(Result::is_ok),
            "{limit} {planned} {w:?}"
        );
        assert!(w.walltime_s >= limit + 360.0 || w.walltime_s == cfg.max_walltime_s);
    }
}

/// P5-3: cores that admission can never use are not requested, for full
/// workers too.
#[test]
fn full_workers_request_only_the_cores_they_use() {
    let cfg = cfg();
    // 8 GiB tasks: memory allows 8 at a time in the 64 GiB shape.
    let items: Vec<Item> = (0..200).map(|_| item(1, 300.0, 8 * GIB)).collect();
    let workers = pack(&cfg, &items);
    assert!(workers[0].full);
    assert_eq!(workers[0].cores, 8);
    assert_eq!(workers[0].admission_cores, 8);
    check_packing(&cfg, &items, &workers, cfg.max_tasks_per_worker);
}

/// Q4: the fill and admission order is the median core-seconds, not the
/// planned (mean) ones.
#[test]
fn order_is_by_median_core_seconds() {
    let cfg = cfg();
    let mut a = item(1, 100.0, MIB);
    a.order_key = 10.0;
    let mut b = item(1, 50.0, MIB);
    b.order_key = 20.0;
    let workers = pack(&cfg, &[a, b]);
    assert_eq!(workers[0].tasks, [1, 0]);
}

/// P5-7: the hello cross-checks.
#[test]
fn settings_cross_checks() {
    use sls_pack::pack::check_settings;
    let s = settings();
    assert_eq!(check_settings(&s), Ok(()));
    let mut bad = s.clone();
    bad.target_worker_time_s = bad.max_walltime_s - bad.grace_s - 60.0 - 29.0;
    assert!(check_settings(&bad).is_err());
    bad.target_worker_time_s -= 1.0;
    assert_eq!(check_settings(&bad), Ok(()));
    let mut bad = s.clone();
    bad.target_worker_time_s = bad.walltime_extra_s;
    assert!(check_settings(&bad).is_err());
    let mut bad = s.clone();
    bad.max_worker_overhead_bytes = bad.max_worker_mem_bytes;
    assert!(check_settings(&bad).is_err());
    let mut bad = s.clone();
    bad.shapes[0].mem_bytes = bad.max_worker_mem_bytes;
    assert!(check_settings(&bad).is_err());
}

/// R2-1 (Q3): a calibration sample is packed in one wave: capacity = the
/// sum of its threads and memory, capped at the normal shape (16 cores,
/// 64 GiB; Sebastian, 2026-12-08) but at least the largest task; every
/// task starts at time 0, and the walltime is the longest task plus the
/// margins.
#[test]
fn calibration_sample_is_one_short_wave() {
    let cfg = cfg();
    let items: Vec<Item> = (0..4).map(|i| item(4, 100.0 + i as f64, GIB)).collect();
    let workers = cfg.pack(&items, Cores::OneWave, cfg.max_tasks_per_worker);
    assert_eq!(workers.len(), 1);
    let w = &workers[0];
    assert_eq!((w.cores, w.admission_cores), (16, 16));
    assert_eq!(w.admission_mem_bytes_total, 4 * GIB);
    assert_eq!(w.makespan_s, 103.0);
    assert_eq!(w.walltime_s, cfg.normal_walltime(103.0));
    let sim = worker_simulation(&cfg, &items, w);
    assert!(sim.starts.iter().all(|s| *s == Ok(0.0)));
    // 20 × 4 threads exceed the shape's 16 cores: five one-wave workers.
    let items: Vec<Item> = (0..20).map(|_| item(4, 100.0, GIB)).collect();
    let workers = cfg.pack(&items, Cores::OneWave, cfg.max_tasks_per_worker);
    assert_eq!(
        workers.iter().map(|w| w.tasks.len()).collect::<Vec<_>>(),
        [4, 4, 4, 4, 4]
    );
    for w in &workers {
        assert!(w.cores <= cfg.shapes[0].cores);
        let sim = worker_simulation(&cfg, &items, w);
        assert!(sim.starts.iter().all(|s| *s == Ok(0.0)));
    }
    // Beyond the shape's memory: split as well (3 x 20 GiB per worker).
    let items: Vec<Item> = (0..7).map(|_| item(1, 100.0, 20 * GIB)).collect();
    let workers = cfg.pack(&items, Cores::OneWave, cfg.max_tasks_per_worker);
    assert_eq!(
        workers.iter().map(|w| w.tasks.len()).collect::<Vec<_>>(),
        [3, 3, 1]
    );
    for w in &workers {
        assert!(w.admission_mem_bytes_total <= cfg.shapes[0].mem_bytes);
        let sim = worker_simulation(&cfg, &items, w);
        assert!(sim.starts.iter().all(|s| *s == Ok(0.0)));
    }
    // A task larger than the shape (and threads beyond its cores) gets a
    // worker of its own that holds it, within the memory cap.
    let items = vec![item(32, 100.0, 200 * GIB), item(1, 100.0, GIB)];
    let workers = cfg.pack(&items, Cores::OneWave, cfg.max_tasks_per_worker);
    assert_eq!(workers.len(), 2);
    let big = workers.iter().find(|w| w.tasks.contains(&0)).unwrap();
    assert_eq!(big.tasks.len(), 1);
    assert!(big.cores >= 32 && big.admission_mem_bytes_total >= 200 * GIB);
    assert!(big.mem_bytes <= cfg.max_worker_mem_bytes);
}
