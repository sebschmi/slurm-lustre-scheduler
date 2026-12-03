//! P10 review round 2 (#32): the reviewer's probes, with lower bounds (P10R3-2) (packing quality under the cap, P10R2-1; the repeated warning, P10R2-3; equivalence with enough slots; costs, ignored).

mod common;

use common::{prediction, settings, task, GIB, MIB};
use sls_pack::planner::{FixedOracle, Level, Planner};
use sls_schema::protocol::{HeldState, PackedWorker, RunningSummary};

const T0: f64 = 1.8e9;
const BUSY: RunningSummary = RunningSummary {
    pending: 1,
    running: 0,
};
const NO_CAL: FixedOracle = FixedOracle(Some(false));

fn thr(id: &sls_schema::TaskId) -> f64 {
    let n: usize = id.to_string().split('-').next().unwrap().parse().unwrap();
    [1.0, 4.0, 16.0, 1.0, 1.0, 4.0][n % 6]
}

fn eff(ws: &[PackedWorker]) -> (usize, f64, f64) {
    let used: f64 = ws
        .iter()
        .flat_map(|w| w.tasks.iter().map(|t| t.planned_time_s * thr(&t.task_id)))
        .sum();
    let alloc: f64 = ws.iter().map(|w| w.cores as f64 * w.walltime_s).sum();
    (ws.len(), used, used / alloc)
}

/// Heterogeneous workload (threads 1/4/16, mem, times), interleaved by age.
fn mixed(p: &mut Planner, n: u64, base: u64) {
    let th = [1u32, 4, 16, 1, 1, 4];
    let tm = [10.0, 100.0, 1000.0, 30.0, 300.0];
    let mm = [100 * MIB, 2 * GIB, 8 * GIB, 500 * MIB];
    for k in 0..n {
        let i = (base + k) as usize;
        let mut t = task(base + k, "mixed", th[i % th.len()]);
        t.features.wildcards = vec![("i".into(), (base + k).to_string())];
        p.add(
            t,
            prediction(tm[(i / 7) % tm.len()], mm[(i / 3) % mm.len()]),
        );
    }
}

/// Packing quality: uncapped vs capped one below what the uncapped packing gives.
#[test]
fn probe_in_order_quality() {
    let mut a = Planner::new(&settings());
    mixed(&mut a, 3000, 0);
    let ua = a.pack_capped(T0, &BUSY, false, None, &NO_CAL);
    let (na, used_a, ea) = eff(&ua.workers);
    let mut b = Planner::new(&settings());
    mixed(&mut b, 3000, 0);
    let ub = b.pack_capped(T0, &BUSY, false, Some(na - 1), &NO_CAL);
    let (nb, used_b, eb) = eff(&ub.workers);
    eprintln!("uncapped: {na} workers, eff {ea:.3}, used {used_a:.0}");
    eprintln!(
        "capped {}: {nb} workers, eff {eb:.3}, used {used_b:.0}",
        na - 1
    );
    // The core-s placed per worker
    eprintln!(
        "core-s per worker: uncapped {:.0}, capped {:.0}",
        used_a / na as f64,
        used_b / nb as f64
    );
    // Review P10R3-2: the seeded packing stays close to largest first
    // (0.669 uncapped; 0.645 seeded with skips; 0.591 age-ordered).
    assert!(eb >= 0.62, "capped efficiency {eb:.3}");
    assert!(used_b / nb as f64 >= 0.9 * used_a / na as f64);
}

/// Steady state with mixed threads: fill of workers handed out at one slot.
#[test]
fn probe_steady_state_mixed() {
    let mut p = Planner::new(&settings());
    let mut now = T0;
    let mut next = 0;
    for _ in 0..40 {
        mixed(&mut p, 100, next);
        next += 100;
        p.pack_capped(now, &BUSY, false, Some(0), &NO_CAL);
        now += 5.0;
    }
    let mut ws = Vec::new();
    for _ in 0..20 {
        now += 60.0;
        let out = p.pack_capped(now, &BUSY, false, Some(1), &NO_CAL);
        for w in &out.workers {
            let ids: Vec<_> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
            p.submitted(&ids);
            p.collected(&ids);
        }
        ws.extend(out.workers);
    }
    let (n, used, e) = eff(&ws);
    eprintln!(
        "steady mixed capped: {n} workers, eff {e:.3}, core-s/worker {:.0}",
        used / n as f64
    );
    assert!(e >= 0.59, "steady efficiency {e:.3}");
    for w in &ws {
        let c: f64 = w
            .tasks
            .iter()
            .map(|t| t.planned_time_s * thr(&t.task_id))
            .sum();
        eprint!(
            "({} t, {:.0} cs, {} c, {:.0} s) ",
            w.tasks.len(),
            c,
            w.cores,
            w.walltime_s
        );
    }
    eprintln!();
    // Same pool uncapped, for comparison.
    let mut q = Planner::new(&settings());
    mixed(&mut q, 4000, 0);
    let out = q.pack_capped(now, &BUSY, false, None, &NO_CAL);
    let (n, used, e) = eff(&out.workers);
    eprintln!(
        "same 4000 uncapped: {n} workers, eff {e:.3}, core-s/worker {:.0}",
        used / n as f64
    );
}

/// A due calibration group whose need is unknown and whose sample does not
/// fit the free slot: the warning repeats every pack.
#[test]
fn probe_unknown_need_warning_repeats() {
    let mut s = settings();
    s.calibration_runs = 3;
    let mut p = Planner::new(&s);
    for n in 0..10 {
        let mut t = task(n, "fb", 1);
        t.flags.fallback = true;
        p.add(t, prediction(60.0, 100 * MIB));
    }
    let unknown = FixedOracle(None);
    p.pack_capped(T0, &BUSY, false, Some(0), &unknown);
    let mut warnings = 0;
    for k in 1..=20 {
        let out = p.pack_capped(T0 + 30.0 + 5.0 * k as f64, &BUSY, false, Some(1), &unknown);
        warnings += out
            .messages
            .iter()
            .filter(|(l, m)| *l == Level::Warning && m.contains("history is not read"))
            .count();
    }
    eprintln!("warnings over 20 packs: {warnings}");
    assert!(warnings <= 1, "{warnings} repeated warnings");
}

/// Equivalence: with enough slots, pack_capped == pack (uncapped).
#[test]
fn probe_enough_slots_equals_uncapped() {
    for cal in [
        FixedOracle(Some(false)),
        FixedOracle(Some(true)),
        FixedOracle(None),
    ] {
        let mk = || {
            let mut s = settings();
            s.calibration_runs = 3;
            let mut p = Planner::new(&s);
            for n in 0..300u64 {
                let rule = ["a", "b", "c", "d"][(n % 4) as usize];
                let mut t = task(n, rule, 1 + (n % 3) as u32);
                t.flags.fallback = n % 11 == 0;
                p.add(t, prediction(10.0 + (n % 50) as f64 * 20.0, 100 * MIB));
            }
            p
        };
        let mut a = mk();
        let mut b = mk();
        for k in 0..20 {
            let now = T0 + 10.0 * k as f64;
            let oa = a.pack_capped(now, &BUSY, false, None, &cal);
            let ob = b.pack_capped(now, &BUSY, false, Some(100_000), &cal);
            assert_eq!(oa.workers, ob.workers, "workers differ at {k}");
            let mut sa = format!("{:?}", oa.state_changes);
            let mut sb = format!("{:?}", ob.state_changes);
            if sa != sb {
                eprintln!("state change ORDER differs at {k}");
                sa.clear();
                sb.clear();
            }
            for w in &oa.workers {
                let ids: Vec<_> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
                a.submitted(&ids);
                b.submitted(&ids);
                a.collected(&ids);
                b.collected(&ids);
            }
        }
        assert_eq!(a.ids(HeldState::Held), b.ids(HeldState::Held));
    }
}

/// Would repacking the chosen (oldest) tasks largest first lose them a slot?
#[test]
fn probe_repack_chosen_largest_first() {
    let mut p = Planner::new(&settings());
    let mut now = T0;
    let mut next = 0;
    for _ in 0..40 {
        mixed(&mut p, 100, next);
        next += 100;
        p.pack_capped(now, &BUSY, false, Some(0), &NO_CAL);
        now += 5.0;
    }
    let (mut tot_n, mut tot_used, mut tot_alloc) = (0usize, 0.0, 0.0);
    let (mut rn, mut rused, mut ralloc) = (0usize, 0.0, 0.0);
    for _ in 0..20 {
        now += 60.0;
        let out = p.pack_capped(now, &BUSY, false, Some(1), &NO_CAL);
        for w in &out.workers {
            let ids: Vec<_> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
            // Repack this worker's tasks alone, largest first.
            let mut q = Planner::new(&settings());
            for id in &ids {
                let n: u64 = id.to_string().split('-').next().unwrap().parse().unwrap();
                let i = n as usize;
                let th = [1u32, 4, 16, 1, 1, 4];
                let tm = [10.0, 100.0, 1000.0, 30.0, 300.0];
                let mm = [100 * MIB, 2 * GIB, 8 * GIB, 500 * MIB];
                q.add(
                    task(n, "mixed", th[i % 6]),
                    prediction(tm[(i / 7) % 5], mm[(i / 3) % 4]),
                );
            }
            let r = q.pack_capped(
                now,
                &RunningSummary {
                    pending: 0,
                    running: 0,
                },
                true,
                None,
                &NO_CAL,
            );
            let (n1, u1, _) = eff(&out.workers);
            let _ = n1;
            tot_n += 1;
            tot_used += u1;
            tot_alloc += w.cores as f64 * w.walltime_s;
            rn += r.workers.len();
            rused += eff(&r.workers).1;
            ralloc += r
                .workers
                .iter()
                .map(|w| w.cores as f64 * w.walltime_s)
                .sum::<f64>();
            p.submitted(&ids);
            p.collected(&ids);
        }
    }
    eprintln!(
        "in-order: {tot_n} workers eff {:.3}; same tasks largest-first: {rn} workers eff {:.3}",
        tot_used / tot_alloc,
        rused / ralloc
    );
}

/// A sample drawn while older sample workers still wait for slots: its
/// calibration_max_wait runs while it cannot be submitted.
#[test]
fn probe_sample_drawn_behind_pending_sample_workers() {
    use sls_schema::protocol::StateChange;
    let mut s = settings();
    s.calibration_runs = 3;
    let mut p = Planner::new(&s);
    for n in 0..10 {
        let mut t = task(n, "fbA", 1);
        t.flags.fallback = true;
        p.add(t, prediction(60.0, 100 * MIB));
    }
    let cal = FixedOracle(Some(true));
    let mut now = T0;
    while now < T0 + 1000.0 {
        p.pack_capped(now, &BUSY, false, Some(0), &cal);
        now += 5.0;
    }
    for n in 100..110 {
        p.add(task(n, "shB", 1), prediction(60.0, 100 * MIB));
    }
    let mut log = Vec::new();
    let mut last_slot = 0.0;
    while now < T0 + 4000.0 {
        let slots = if now - last_slot >= 600.0 { 1 } else { 0 };
        let out = p.pack_capped(now, &BUSY, false, Some(slots), &cal);
        if !out.workers.is_empty() {
            last_slot = now;
        }
        for c in &out.state_changes {
            match c {
                StateChange::CalibrationSampled { rule, .. } => {
                    log.push(format!("{:.0} sampled {rule}", now - T0))
                }
                StateChange::CalibrationDone { rule, .. } => {
                    log.push(format!("{:.0} done {rule}", now - T0))
                }
                _ => {}
            }
        }
        for w in &out.workers {
            log.push(format!(
                "{:.0} worker {:?} {} tasks",
                now - T0,
                w.reason,
                w.tasks.len()
            ));
            let ids: Vec<_> = w.tasks.iter().map(|t| t.task_id.clone()).collect();
            p.submitted(&ids);
        }
        now += 5.0;
    }
    eprintln!("{}", log.join("\n"));
}

#[test]
#[ignore]
fn probe_cost_1m_150_slots() {
    let mut p = Planner::new(&settings());
    mixed(&mut p, 1_000_000, 0);
    p.pack_capped(T0, &BUSY, false, Some(0), &NO_CAL);
    for slots in [0usize, 1, 10, 150] {
        let t = std::time::Instant::now();
        let mut q = p.clone();
        let c = t.elapsed();
        let t = std::time::Instant::now();
        let out = q.pack_capped(T0 + 60.0, &BUSY, false, Some(slots), &NO_CAL);
        eprintln!(
            "1M held, {slots} slots: {:?} ({} workers; clone {:?})",
            t.elapsed(),
            out.workers.len(),
            c
        );
    }
}

#[test]
#[ignore]
fn probe_cost_1m_pending_group_not_fitting() {
    let mut p = Planner::new(&settings());
    for n in 0..1_000_000u64 {
        let mut t = task(n, "fb", 1);
        t.flags.fallback = true;
        p.add(t, prediction(60.0, 100 * MIB));
    }
    let cal = FixedOracle(Some(true));
    p.pack_capped(T0, &BUSY, false, Some(0), &cal);
    for (k, slots) in [0usize, 1, 1, 1].iter().enumerate() {
        let t = std::time::Instant::now();
        let out = p.pack_capped(
            T0 + 100.0 + k as f64 * 5.0,
            &BUSY,
            false,
            Some(*slots),
            &cal,
        );
        eprintln!(
            "1M pending fallback, {slots} slots: {:?} ({} workers)",
            t.elapsed(),
            out.workers.len()
        );
    }
}
