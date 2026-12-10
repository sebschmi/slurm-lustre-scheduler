//! Benchmark of the hot paths of sls-predict (plan §5.1, R7): loading
//! history records, the start-up fit, a warm refit, predicting, and the
//! model.json snapshot, on synthetic data shaped like the TSE workload
//! (6 wildcards, 1440 param sets, 1000 inputs, 3 versions in 2 factor
//! groups, ~1 run per cell at 1M records, 5 % censored).
//!
//! `cargo bench -p sls-predict --bench fit -- [records] [predictions] [--files]`
//! (defaults 1000000 and 10000). The fit runs its two targets (time and
//! memory) on 2 threads, as `plan --serve` does; everything else is
//! single-threaded.
//!
//! With `--files` the records are first written as a history run file
//! (JSONL under `$TMPDIR`, deleted afterwards), and the start-up path of
//! `plan --serve` is timed from there: read + parse + deduplicate
//! (`store::read_rule_history`), load into `HistoryData`, cold fit.

use std::time::Instant;

use sls_predict::{fit, FitOptions, HistoryData, RuleModel};
use sls_schema::history::{HistoryFormat, HistoryOutcome, HistoryRecord};
use sls_schema::{RunId, TaskId, WorkerName, V1};

const LEVELS: [u64; 6] = [4, 3, 5, 2, 3, 4];
const INPUTS: u64 = 1000;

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

fn record(rng: &mut Rng, run: &RunId, worker: &WorkerName, i: u64) -> HistoryRecord {
    let levels: Vec<u64> = LEVELS.iter().map(|&n| rng.next() % n).collect();
    let input = rng.next() % INPUTS;
    let version = rng.next() % 3;
    let mut y = 0.5 + 0.1 * version as f64;
    for (j, &l) in levels.iter().enumerate() {
        y += (l as f64 - 1.0) * 0.4 * (j as f64 + 1.0) / 3.0;
    }
    y += levels[0] as f64 * levels[1] as f64 * 0.2;
    y += ((input * 7919 % 101) as f64 - 50.0) / 40.0;
    y += 0.3 * rng.normal();
    let mut r = HistoryRecord {
        worker_attempt: None,
        format: HistoryFormat,
        version: V1::default(),
        at: 1.8e9 + i as f64,
        run_id: run.clone(),
        worker: worker.clone(),
        task_id: TaskId::new(i, 1),
        rule: "align".into(),
        version_hash: format!("version{version}"),
        version_first_seen: 1.7e9 + version as f64 * 1e5,
        factor_group: Some(format!("method{}", levels[0] % 2)),
        wildcards: levels
            .iter()
            .enumerate()
            .map(|(j, l)| (format!("w{j}"), format!("value{l}")))
            .collect(),
        params: Vec::new(),
        threads: 1,
        input_key: Some(format!("input{input}")),
        attempt: 1,
        outcome: HistoryOutcome::Ok,
        wall_s: y.exp(),
        overhead_s: 0.3,
        peak_rss_bytes: (17.0 + 0.5 * y + 0.2 * rng.normal()).exp() as u64,
        time_limit_s: 1e6,
        mem_limit_bytes: 1 << 40,
        slurm_job_id: None,
        host: "node".into(),
        constraint: None,
    };
    if rng.next() % 20 == 0 {
        r.outcome = HistoryOutcome::TimeLimit;
        r.time_limit_s = r.wall_s * 0.7;
        r.wall_s = r.time_limit_s;
    }
    r
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}

fn main() {
    let files = std::env::args().any(|a| a == "--files");
    let args: Vec<u64> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let n = args.first().copied().unwrap_or(1_000_000);
    let n_pred = args.get(1).copied().unwrap_or(10_000);
    let run = RunId::from_parts(1_800_000_000, 1);
    let worker = WorkerName::new(&run, 0);
    let mut rng = Rng(42);

    let mut data = HistoryData::new("align");
    let load = if files {
        let records: Vec<HistoryRecord> =
            (0..n).map(|i| record(&mut rng, &run, &worker, i)).collect();
        let tmp = std::env::var("TMPDIR").expect("set TMPDIR");
        let dir = std::path::Path::new(&tmp).join(format!("fit-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let t = Instant::now();
        let mut text = Vec::new();
        for r in &records {
            text.extend(sls_schema::jsonl::to_line(r).unwrap());
        }
        let path = dir.join(sls_predict::store::run_file_name(&run));
        std::fs::write(&path, &text).unwrap();
        println!(
            "write history file       {:.2} s  ({:.0} MB)",
            secs(t),
            text.len() as f64 / 1e6
        );
        drop((records, text));
        let t = Instant::now();
        let (read, report) =
            sls_predict::store::read_rule_history(&dir, std::slice::from_ref(&run));
        let parse = secs(t);
        assert_eq!(read.len() as u64, n, "{report:?}");
        let t = Instant::now();
        data.extend(&read);
        let extend = secs(t);
        println!("read+parse+dedup         {parse:.2} s");
        println!("load into HistoryData    {extend:.2} s");
        std::fs::remove_dir_all(&dir).unwrap();
        parse + extend
    } else {
        let t = Instant::now();
        for i in 0..n {
            data.add(&record(&mut rng, &run, &worker, i));
        }
        secs(t)
    };

    let t = Instant::now();
    let model = fit(&data, None, &FitOptions::default()).unwrap();
    let cold = secs(t);
    let sweeps = model.sweeps();

    let t = Instant::now();
    let fixed = fit(&data, None, &FitOptions::fixed(10)).unwrap();
    let ten = secs(t);
    drop(fixed);

    for i in 0..(n / 100).max(1) {
        data.add(&record(&mut rng, &run, &worker, n + i));
    }
    let t = Instant::now();
    let warm = fit(&data, Some(&model), &FitOptions::default()).unwrap();
    let warm_s = secs(t);

    let queries: Vec<HistoryRecord> = (0..n_pred)
        .map(|i| record(&mut rng, &run, &worker, 10 * n + i))
        .collect();
    let t = Instant::now();
    let mut sink = 0.0;
    for q in &queries {
        let p = warm.predict(q);
        sink += p.time.mu + p.mem.sd;
    }
    let predict = secs(t);

    let t = Instant::now();
    let snap = warm.to_snapshot("align", 0.0);
    let text = sls_schema::to_canonical(&snap).unwrap();
    let snap_write = secs(t);
    let t = Instant::now();
    let back: sls_schema::history::ModelSnapshot = sls_schema::parse_enveloped(&text).unwrap();
    let restored = RuleModel::from_snapshot(&back).unwrap();
    let snap_read = secs(t);
    assert_eq!(restored.predict(&queries[0]), warm.predict(&queries[0]));

    println!("records                  {n}");
    if !files {
        println!("load into HistoryData    {load:.2} s");
    }
    println!(
        "cold fit                 {cold:.2} s  (sweeps: time {} converged {}, mem {} converged {})",
        sweeps[0].0, sweeps[0].1, sweeps[1].0, sweeps[1].1
    );
    println!("fit with 10 sweeps       {ten:.2} s");
    println!(
        "warm refit (+1 %)        {warm_s:.2} s  (sweeps {} / {})",
        warm.sweeps()[0].0,
        warm.sweeps()[1].0
    );
    println!(
        "predict {n_pred:<8}         {:.1} ms  ({:.2} us each) [{sink:.1}]",
        predict * 1e3,
        predict * 1e6 / n_pred as f64
    );
    println!(
        "snapshot                 {:.1} MB, build+serialize {snap_write:.2} s, parse+restore {snap_read:.2} s",
        text.len() as f64 / 1e6
    );
    if files {
        println!("start-up (read+load+fit) {:.2} s", load + cold);
    }
}
