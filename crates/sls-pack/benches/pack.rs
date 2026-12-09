//! Benchmark of the holding decision and packing (plan §4.2, S20): add and
//! pack 50 000 held tasks with the default settings.
//!
//! `cargo bench -p sls-pack --bench pack -- [tasks]` (default 50000).
//! Single-threaded. The target: pack 50k held < 200 ms.
//!
//! The worker cap (P10): a `pack` at the cap (`max_new_workers` 0: ages
//! only, nothing packed) and with one free slot (everything packed, the
//! oldest worker chosen), both with all tasks held.

use std::time::Instant;

use sls_pack::{FixedOracle, Planner};
use sls_schema::protocol::{
    ColdStartResources, Distribution, Features, HeldState, HelloRequest, PlanTask, Prediction,
    RunningSummary, TaskFlags,
};
use sls_schema::TaskId;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * self.uniform()).cos()
    }
}

const MIB: u64 = 1 << 20;

fn task(rng: &mut Rng, n: u64) -> (PlanTask, Prediction) {
    // TSE-like: median ~1 s, heavy tail (sd log 2), 10–300 MB, a few
    // multi-threaded tasks.
    let planned = (0.0 + 2.0 * rng.normal()).exp().clamp(0.2, 1500.0) + 0.5;
    let mem = (((25.0f64).ln() + 1.5 * rng.normal())
        .exp()
        .clamp(1.0, 60_000.0) as u64
        + 1)
        * MIB;
    let threads = if rng.next() % 10 == 0 { 4 } else { 1 };
    let task = PlanTask {
        task_id: TaskId::new(n, 1),
        state: HeldState::Held,
        features: Features {
            rule: "align".into(),
            version_hash: "v1".into(),
            version_first_seen: 1.7e9,
            factor_group: None,
            wildcards: vec![("i".into(), n.to_string())],
            params: vec![],
            threads,
            input_key: None,
            resources: ColdStartResources::default(),
            constraint: None,
        },
        flags: TaskFlags::default(),
        not_before: None,
        packable_since: None,
        escalated: None,
    };
    let dist = |m: f64| Distribution {
        mean: m,
        median: m,
        sd_log: 0.5,
    };
    let prediction = Prediction {
        time_limit_s: (planned * 10.0).max(60.0),
        mem_limit_bytes: mem,
        planned_time_s: planned,
        admission_mem_bytes: mem,
        time: dist(planned),
        mem: dist(mem as f64),
        cold_start: false,
    };
    (task, prediction)
}

fn main() {
    let n: u64 = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .and_then(|a| a.parse().ok())
        .unwrap_or(50_000);
    let line = include_str!("../../../schemas/fixtures/valid/sls-plan-request.jsonl")
        .lines()
        .next()
        .unwrap();
    let hello: HelloRequest = sls_schema::parse_enveloped(line).unwrap();
    let settings = hello.settings;
    let mut rng = Rng(42);
    let tasks: Vec<(PlanTask, Prediction)> = (0..n).map(|i| task(&mut rng, i)).collect();
    let busy = RunningSummary {
        pending: 1,
        running: 1,
    };
    let oracle = FixedOracle(Some(false));

    let mut planner = Planner::new(&settings);
    let t = Instant::now();
    for (task, p) in tasks.iter().cloned() {
        planner.add(task, p);
    }
    println!(
        "add {n:<8}             {:8.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );

    // The first pack sees all tasks packable at once: rule 1 fires and
    // everything is packed.
    let t = Instant::now();
    let out = planner.pack(1.8e9, &busy, false, &oracle);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let packed: usize = out.workers.iter().map(|w| w.tasks.len()).sum();
    let core_h: f64 = out
        .workers
        .iter()
        .map(|w| f64::from(w.cores) * w.walltime_s / 3600.0)
        .sum();
    println!(
        "pack {n:<8} (rule 1)    {ms:8.1} ms  ({} workers, {packed} tasks, {core_h:.0} reserved core-h)",
        out.workers.len()
    );

    // The worker cap (P10): at the cap, then one slot free.
    let mut planner = Planner::new(&settings);
    for (task, p) in tasks.iter().cloned() {
        planner.add(task, p);
    }
    planner.pack_capped(1.8e9, &busy, false, Some(0), &oracle);
    let t = Instant::now();
    let out = planner.pack_capped(1.8e9 + 5.0, &busy, false, Some(0), &oracle);
    println!(
        "pack {n:<8} (at the cap) {:8.1} ms  ({} workers)",
        t.elapsed().as_secs_f64() * 1e3,
        out.workers.len()
    );
    let t = Instant::now();
    let out = planner.pack_capped(1.8e9 + 10.0, &busy, false, Some(1), &oracle);
    println!(
        "pack {n:<8} (1 slot)     {:8.1} ms  ({} workers, {} tasks)",
        t.elapsed().as_secs_f64() * 1e3,
        out.workers.len(),
        out.workers.iter().map(|w| w.tasks.len()).sum::<usize>()
    );

    // Hold time: young tasks first (nothing fires), then rule 2.
    let mut planner = Planner::new(&settings);
    let mut small: Vec<(PlanTask, Prediction)> = tasks.iter().take(1500).cloned().collect();
    for (_, p) in small.iter_mut() {
        p.planned_time_s = p.planned_time_s.min(5.0);
    }
    for (task, p) in small {
        planner.add(task, p);
    }
    let t = Instant::now();
    let out = planner.pack(1.8e9, &busy, false, &oracle);
    println!(
        "pack 1500 (no rule fires)     {:8.1} ms  ({} workers)",
        t.elapsed().as_secs_f64() * 1e3,
        out.workers.len()
    );

    // Calibration pending for all: the whole held set is classified, one
    // sample is drawn and packed.
    let mut planner = Planner::new(&settings);
    for (task, p) in tasks.iter().cloned() {
        planner.add(task, p);
    }
    let cal = FixedOracle(Some(true));
    planner.pack(1.8e9, &busy, false, &cal);
    let t = Instant::now();
    let out = planner.pack(1.8e9 + 30.0, &busy, false, &cal);
    println!(
        "pack {n:<8} (rule 5)    {:8.1} ms  ({} workers)",
        t.elapsed().as_secs_f64() * 1e3,
        out.workers.len()
    );
}
