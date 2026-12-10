//! End-to-end benchmark of `plan --serve` over pipes (JSON included): add
//! 50 000 tasks in one request, pack them, and observe bursts while a
//! history of 200 000 records is fitted in the background.
//!
//! `cargo bench -p slurm-lustre-scheduler --bench plan_serve -- [tasks]`.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::{json, Value};
use sls_schema::history::{HistoryFormat, HistoryOutcome, HistoryRecord};
use sls_schema::{RunId, TaskId, WorkerName, V1};

fn record(i: u64) -> HistoryRecord {
    let run = RunId::from_parts(1_800_000_000, 7);
    let level = i % 50;
    HistoryRecord {
        worker_attempt: None,
        format: HistoryFormat,
        version: V1::default(),
        at: 1.8e9 + i as f64,
        run_id: run.clone(),
        worker: WorkerName::new(&run, 0),
        task_id: TaskId::new(i, 1),
        rule: "align".into(),
        version_hash: "v1".into(),
        version_first_seen: 1.7e9,
        factor_group: None,
        wildcards: vec![
            ("i".into(), level.to_string()),
            ("k".into(), (i % 7).to_string()),
        ],
        params: Vec::new(),
        threads: 1,
        input_key: Some(format!("in{}", i % 300)),
        attempt: 1,
        outcome: HistoryOutcome::Ok,
        wall_s: 0.5 * (level + 1) as f64 * (1.0 + 0.05 * (i % 11) as f64),
        overhead_s: 0.1,
        peak_rss_bytes: (10 << 20) * (level + 1),
        time_limit_s: 1e5,
        mem_limit_bytes: 1 << 40,
        slurm_job_id: None,
        host: "h".into(),
        constraint: None,
    }
}

fn tasks_json(base: u64, n: u64) -> Vec<Value> {
    (0..n)
        .map(|i| {
            json!({
                "task_id": format!("{}-1", i + base),
                "state": "held",
                "features": {
                    "rule": "align", "version_hash": "v1", "version_first_seen": 1.7e9,
                    "wildcards": [["i", (i % 50).to_string()], ["k", (i % 7).to_string()]],
                    "params": [], "threads": 1, "input_key": format!("in{}", i % 300),
                    "resources": {"runtime_s": 600.0, "mem_bytes": 1u64 << 30},
                },
                "flags": {"blocked": false, "fallback": false, "own_worker": false},
            })
        })
        .collect()
}

fn main() {
    let n: u64 = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .and_then(|a| a.parse().ok())
        .unwrap_or(50_000);
    let tmp = std::env::var("TMPDIR").expect("set TMPDIR");
    let dir = std::path::Path::new(&tmp).join(format!("plan-serve-bench-{}", std::process::id()));
    let run = RunId::from_parts(1_800_000_000, 7);
    std::fs::create_dir_all(dir.join("runs")).unwrap();
    std::fs::write(
        dir.join("runs/active.jsonl"),
        sls_schema::jsonl::to_line(&sls_schema::index::ActiveLine {
            format: Default::default(),
            version: V1::default(),
            event: sls_schema::index::ActiveEvent::Start,
            run_id: run.clone(),
            at: 1.8e9,
            by: None,
        })
        .unwrap(),
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("history/align")).unwrap();
    let mut bytes = Vec::new();
    for i in 0..200_000 {
        bytes.extend(sls_schema::jsonl::to_line(&record(i)).unwrap());
    }
    std::fs::write(dir.join(format!("history/align/{run}.jsonl")), bytes).unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_slurm-lustre-scheduler"))
        .args(["plan", "--serve"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut ask = |v: Value| -> (f64, usize) {
        let t = Instant::now();
        let mut s = v.to_string();
        s.push('\n');
        stdin.write_all(s.as_bytes()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        assert!(!line.contains("\"op\":\"error\""), "{line}");
        (t.elapsed().as_secs_f64() * 1e3, line.len())
    };
    let line = include_str!("../../../schemas/fixtures/valid/sls-plan-request.jsonl")
        .lines()
        .next()
        .unwrap();
    let mut hello: Value = serde_json::from_str(line).unwrap();
    hello["state_dir"] = json!(dir.to_str().unwrap());
    hello["settings"]["calibration_runs"] = json!(0);
    ask(hello);
    let tasks = tasks_json(1_000_000, n);
    let (ms, size) = ask(json!({"op": "add", "id": 1, "tasks": tasks}));
    println!(
        "add {n} (1 request)          {ms:8.1} ms  (reply {} kB)",
        size / 1000
    );
    let (ms, size) = ask(
        json!({"op": "pack", "id": 2, "now": 1.8e9, "running": {"pending": 1, "running": 0}, "inbox_quiet": false}),
    );
    println!(
        "pack {n} (rule 1, all packed) {ms:8.1} ms  (reply {} kB)",
        size / 1000
    );
    // 1500 young tasks: packs where nothing fires, while refits run.
    let more: Vec<Value> = tasks_json(2_000_000, 1500);
    ask(json!({"op": "add", "id": 3, "tasks": more}));
    let mut worst: f64 = 0.0;
    for k in 0..20 {
        let (ms, _) = ask(
            json!({"op": "pack", "id": 4 + k, "now": 1.8e9 + 1.0 + k as f64 * 0.1, "running": {"pending": 1, "running": 0}, "inbox_quiet": false}),
        );
        worst = worst.max(ms);
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    println!("pack 1500, nothing fires (20x): worst {worst:8.1} ms");
    for (k, burst) in [100u64, 1000, 10_000].into_iter().enumerate() {
        let records: Vec<Value> = (0..burst)
            .map(|i| serde_json::to_value(record(300_000 + 100_000 * k as u64 + i)).unwrap())
            .collect();
        let (ms, _) = ask(json!({"op": "observe", "id": 200 + k, "records": records}));
        println!("observe burst {burst:<6}           {ms:8.1} ms");
    }
    ask(json!({"op": "shutdown", "id": 999}));
    drop(stdin);
    child.wait().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
