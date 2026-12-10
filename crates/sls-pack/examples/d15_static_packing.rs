//! Helper of `bench/static_packing.py` (D15; not part of the product): a
//! static-packing simulation. Fits sls-predict on a training CSV (the
//! `import-history` format), observes the calibration runs, then packs all
//! test runs at once with the default settings and executes the workers
//! with the runs' TRUE wall time and peak memory (the worker's admission
//! rule, kill limits, walltime interruptions), re-packing failed and
//! interrupted runs in further rounds (escalation x2 on the failed limit,
//! own worker after 2 interruptions).
//!
//! `d15_static_packing <train.csv> <calib.csv|-> <test.csv> <limits-out.csv>`
//!
//! Prints one JSON object (totals) to stdout and writes the first-attempt
//! limits of every test run to `limits-out.csv` (time_limit_s,
//! mem_limit_bytes), for the per-task baseline.
//!
//! Model of a run in a worker: a memory kill happens after F = 0.5 of its
//! true time (as the evaluation's simulate.py), a time kill at its limit.
//! The worker stops admitting at walltime − grace, interrupts at walltime −
//! term_lead and ends when its last task ends. Predictions are not updated
//! from the outcomes between rounds (static), except by escalation.

use std::fs::File;
use std::io::Write;

use sls_pack::pack::{Cores, Item, PackConfig, Planned};
use sls_pack::sim::{self, Capacity, Need, SimTask};
use sls_predict::{Escalation, FitOptions, LimitKind, PredictSettings, Predictor};
use sls_schema::history::HistoryRecord;
use sls_schema::protocol::{ColdStartResources, Features, HelloRequest};
use sls_schema::RunId;

const F_OOM: f64 = 0.5;
const GIB: f64 = (1u64 << 30) as f64;
/// ukko3: 514 000 MB / 128 cores, as the evaluation (GB there = GiB).
const MEM_PER_CORE_GIB: f64 = 514_000.0 / 1024.0 / 128.0;
const MAX_ROUNDS: usize = 30;
/// `max_interruptions` (plan §3.4): error after this many.
const MAX_INTERRUPTIONS: u32 = 3;

fn read(path: &str, run: u64) -> Vec<HistoryRecord> {
    if path == "-" {
        return Vec::new();
    }
    let run = RunId::from_parts(1_800_000_000 + run, run);
    sls_predict::import::records_from_csv(File::open(path).expect(path), &run, 0.0)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn features(r: &HistoryRecord) -> Features {
    Features {
        rule: r.rule.clone(),
        version_hash: r.version_hash.clone(),
        version_first_seen: r.version_first_seen,
        factor_group: r.factor_group.clone(),
        wildcards: r.wildcards.clone(),
        params: r.params.clone(),
        threads: r.threads,
        input_key: r.input_key.clone(),
        resources: ColdStartResources::default(),
        constraint: None,
    }
}

struct Run {
    features: Features,
    true_s: f64,
    true_bytes: f64,
    esc: Escalation,
    interruptions: u32,
    done: bool,
    failed: bool,
}

#[derive(Default)]
struct Totals {
    workers: usize,
    long_workers: usize,
    rounds: usize,
    core_s: f64,
    blocked_s: f64,
    reserved_gib_s: f64,
    ok: usize,
    failed: usize,
    time_kills: usize,
    mem_kills: usize,
    interruptions: usize,
    not_started: usize,
    task_core_s: f64,
    at_cap: usize,
    too_many_retries: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let train = read(&args[1], 1);
    let calib = read(&args[2], 2);
    let test = read(&args[3], 3);
    let line = include_str!("../../../schemas/fixtures/valid/sls-plan-request.jsonl")
        .lines()
        .next()
        .unwrap();
    let hello: HelloRequest = sls_schema::parse_enveloped(line).unwrap();
    let settings = hello.settings;
    let ps = PredictSettings::from(&settings);
    let cfg = PackConfig::from(&settings);
    let mut predictor = Predictor::new(ps.clone());
    predictor.add_history(&train);
    predictor.fit_all(FitOptions::default());
    predictor.observe(&calib);

    let mut runs: Vec<Run> = test
        .iter()
        .map(|r| Run {
            features: features(r),
            true_s: r.wall_s,
            true_bytes: r.peak_rss_bytes as f64,
            esc: Escalation::default(),
            interruptions: 0,
            done: false,
            failed: false,
        })
        .collect();
    let mut limits = std::io::BufWriter::new(File::create(&args[4]).unwrap());
    writeln!(limits, "time_limit_s,mem_limit_bytes,planned_time_s").unwrap();
    for run in &runs {
        let p = predictor.predict(&run.features);
        writeln!(
            limits,
            "{},{},{}",
            p.time_limit_s, p.mem_limit_bytes, p.planned_time_s
        )
        .unwrap();
    }
    drop(limits);

    let mut t = Totals::default();
    for _ in 0..MAX_ROUNDS {
        let pending: Vec<usize> = (0..runs.len()).filter(|&i| !runs[i].done).collect();
        if pending.is_empty() {
            break;
        }
        t.rounds += 1;
        let preds: Vec<_> = pending
            .iter()
            .map(|&i| predictor.predict_escalated(&runs[i].features, Some(&runs[i].esc.limits)))
            .collect();
        let items: Vec<Item> = pending
            .iter()
            .zip(&preds)
            .map(|(&i, p)| Item {
                threads: runs[i].features.threads,
                order_key: p.time.median * f64::from(runs[i].features.threads),
                planned_time_s: p.planned_time_s,
                admission_mem_bytes: p.admission_mem_bytes,
                time_limit_s: p.time_limit_s,
                mem_limit_bytes: p.mem_limit_bytes,
            })
            .collect();
        // (worker, indices into `pending`)
        let mut workers: Vec<(Planned, Vec<usize>)> = Vec::new();
        let mut normal = Vec::new();
        for (k, it) in items.iter().enumerate() {
            let own = runs[pending[k]].interruptions >= 2;
            if cfg.is_long(it.planned_time_s) || own {
                workers.push((cfg.single(it, own), vec![k]));
                t.long_workers += 1;
            } else {
                normal.push(k);
            }
        }
        let normal_items: Vec<Item> = normal.iter().map(|&k| items[k].clone()).collect();
        for w in cfg.pack(&normal_items, Cores::Shape, cfg.max_tasks_per_worker) {
            let ks = w.tasks.iter().map(|&j| normal[j]).collect();
            workers.push((w, ks));
        }
        t.workers += workers.len();
        for (w, ks) in workers {
            // True durations and outcomes.
            let mut outcome = Vec::new();
            let tasks: Vec<SimTask> = ks
                .iter()
                .enumerate()
                .map(|(o, &k)| {
                    let run = &runs[pending[k]];
                    let p = &preds[k];
                    let oom = run.true_bytes > p.mem_limit_bytes as f64;
                    let t_oom = if oom {
                        F_OOM * run.true_s
                    } else {
                        f64::INFINITY
                    };
                    let t_to = if run.true_s > p.time_limit_s {
                        p.time_limit_s
                    } else {
                        f64::INFINITY
                    };
                    let (dur, what) = if t_oom.is_finite() && t_oom <= t_to {
                        (t_oom, 1)
                    } else if t_to.is_finite() {
                        (t_to, 2)
                    } else {
                        (run.true_s, 0)
                    };
                    outcome.push(what);
                    SimTask {
                        need: Need {
                            threads: run.features.threads,
                            admission_mem_bytes: w.admission_mem_bytes[o],
                            planned_time_s: w.planned_time_s[o],
                        },
                        duration_s: dur,
                    }
                })
                .collect();
            let cap = Capacity {
                cores: w.admission_cores,
                mem_bytes: w.admission_mem_bytes_total,
            };
            let s = sim::simulate(
                cap,
                sim::time_budget(w.walltime_s, settings.grace_s),
                &tasks,
            );
            let stop_admit = w.walltime_s - settings.grace_s;
            let term = w.walltime_s - settings.term_lead_s;
            let mut end_max: f64 = 0.0;
            for (o, &k) in ks.iter().enumerate() {
                let i = pending[k];
                let p = &preds[k];
                match s.starts[o] {
                    Ok(start) if start <= stop_admit => {
                        let end = start + tasks[o].duration_s;
                        if end > term {
                            end_max = end_max.max(term + 15.0);
                            t.task_core_s += (term - start) * f64::from(tasks[o].need.threads);
                            t.interruptions += 1;
                            runs[i].interruptions += 1;
                            if runs[i].interruptions >= MAX_INTERRUPTIONS {
                                runs[i].done = true;
                                runs[i].failed = true;
                            }
                            continue;
                        }
                        end_max = end_max.max(end);
                        t.task_core_s += tasks[o].duration_s * f64::from(tasks[o].need.threads);
                        let run = &mut runs[i];
                        let hit = match outcome[o] {
                            0 => {
                                run.done = true;
                                t.ok += 1;
                                continue;
                            }
                            1 => {
                                t.mem_kills += 1;
                                run.esc.on_limit_hit(
                                    LimitKind::Mem,
                                    p.mem_limit_bytes as f64,
                                    p.mem_limit_bytes as f64,
                                    None,
                                    &ps,
                                )
                            }
                            _ => {
                                t.time_kills += 1;
                                run.esc.on_limit_hit(
                                    LimitKind::Time,
                                    p.time_limit_s,
                                    p.time_limit_s,
                                    None,
                                    &ps,
                                )
                            }
                        };
                        match hit {
                            Err(sls_predict::EscalationError::AtCap) => {
                                t.at_cap += 1;
                                run.done = true;
                                run.failed = true;
                            }
                            Err(sls_predict::EscalationError::TooManyRetries) => {
                                t.too_many_retries += 1;
                                run.done = true;
                                run.failed = true;
                            }
                            Ok(()) => {}
                        }
                    }
                    _ => t.not_started += 1,
                }
            }
            let duration = end_max.min(w.walltime_s);
            let mem_gib = w.mem_bytes as f64 / GIB;
            t.core_s += f64::from(w.cores) * duration;
            t.blocked_s += f64::from(w.cores).max(mem_gib / MEM_PER_CORE_GIB) * duration;
            t.reserved_gib_s += mem_gib * duration;
        }
    }
    t.failed = runs.iter().filter(|r| r.failed || !r.done).count();
    let h = 1.0 / 3600.0;
    println!(
        "{{\"runs\":{},\"rounds\":{},\"workers\":{},\"own_workers\":{},\"core_h\":{},\"blocked_core_h\":{},\"reserved_gib_h\":{},\"task_core_h\":{},\"ok\":{},\"failed\":{},\"time_kills\":{},\"mem_kills\":{},\"interruptions\":{},\"not_started\":{},\"failed_at_cap\":{},\"failed_retries\":{}}}",
        runs.len(), t.rounds, t.workers, t.long_workers, t.core_s * h, t.blocked_s * h,
        t.reserved_gib_s * h, t.task_core_s * h, t.ok, t.failed, t.time_kills, t.mem_kills,
        t.interruptions, t.not_started, t.at_cap, t.too_many_retries
    );
}
