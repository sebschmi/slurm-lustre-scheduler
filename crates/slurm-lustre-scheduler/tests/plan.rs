//! `plan --serve` over pipes: the real binary (plan §1.2, §3.5).

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sls_schema::history::{HistoryFormat, HistoryOutcome, HistoryRecord};
use sls_schema::protocol::PlanReply;
use sls_schema::{RunId, TaskId, WorkerName, V1};

fn hello(state_dir: &Path) -> Value {
    let line = include_str!("../../../schemas/fixtures/valid/sls-plan-request.jsonl")
        .lines()
        .next()
        .unwrap();
    let mut v: Value = serde_json::from_str(line).unwrap();
    v["state_dir"] = json!(state_dir.to_str().unwrap());
    v
}

struct Plan {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Plan {
    fn spawn(args: &[&str], env: &[(&str, &str)]) -> Plan {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_slurm-lustre-scheduler"));
        cmd.arg("plan")
            .arg("--serve")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().unwrap();
        let stdin = child.stdin.take();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Plan {
            child,
            stdin,
            stdout,
            next_id: 1,
        }
    }

    fn start(state_dir: &Path, args: &[&str], env: &[(&str, &str)]) -> Plan {
        let mut p = Plan::spawn(args, env);
        p.write(&hello(state_dir).to_string());
        let reply: Value = serde_json::from_str(&p.read_line()).unwrap();
        assert_eq!(reply["op"], "hello");
        assert_eq!(reply["format"], "sls-plan-reply");
        assert_eq!(reply["binary_version"], env!("CARGO_PKG_VERSION"));
        p
    }

    fn write(&mut self, line: &str) {
        let stdin = self.stdin.as_mut().unwrap();
        stdin.write_all(line.as_bytes()).unwrap();
        stdin.write_all(b"\n").unwrap();
        stdin.flush().unwrap();
    }

    fn read_line(&mut self) -> String {
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        assert!(line.ends_with('\n'), "a whole reply line: {line:?}");
        line
    }

    /// Sends a request (its id is set here) and returns the parsed and
    /// validated reply.
    fn request(&mut self, mut request: Value) -> PlanReply {
        let id = self.next_id;
        self.next_id += 1;
        request["id"] = json!(id);
        self.write(&request.to_string());
        let line = self.read_line();
        let reply: PlanReply = sls_schema::parse_line(line.trim_end()).unwrap();
        assert_eq!(reply.id(), Some(id));
        reply
    }

    fn close(mut self) -> (Option<i32>, String) {
        drop(self.stdin.take());
        let output = self.child.wait_with_output().unwrap();
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }
}

fn task(n: u64, rule: &str, extra: Value) -> Value {
    let mut t = json!({
        "task_id": format!("{n}-1"),
        "state": "held",
        "features": {
            "rule": rule,
            "version_hash": "v1",
            "version_first_seen": 1.7e9,
            "wildcards": [["i", (n % 4).to_string()]],
            "params": [],
            "threads": 1,
            "resources": {"runtime_s": 600.0, "mem_bytes": 1u64 << 30},
        },
        "flags": {"blocked": false, "fallback": false, "own_worker": false},
    });
    if let Value::Object(m) = extra {
        for (k, v) in m {
            t[k] = v;
        }
    }
    t
}

fn pack(now: f64, idle: bool) -> Value {
    json!({"op": "pack", "now": now, "running": {"pending": u32::from(!idle), "running": 0}, "inbox_quiet": idle})
}

fn record(i: u64, rule: &str) -> HistoryRecord {
    let run = RunId::from_parts(1_800_000_000, 7);
    let level = i % 4;
    HistoryRecord {
        worker_attempt: None,
        format: HistoryFormat,
        version: V1::default(),
        at: 1.8e9 + i as f64,
        run_id: run.clone(),
        worker: WorkerName::new(&run, 0),
        task_id: TaskId::new(i, 1),
        rule: rule.into(),
        version_hash: "v1".into(),
        version_first_seen: 1.7e9,
        factor_group: None,
        wildcards: vec![("i".into(), level.to_string())],
        params: Vec::new(),
        threads: 1,
        input_key: None,
        attempt: 1,
        outcome: HistoryOutcome::Ok,
        wall_s: 5.0 * (level + 1) as f64 * (1.0 + 0.01 * (i % 7) as f64),
        overhead_s: 0.1,
        peak_rss_bytes: (100 << 20) * (level + 1),
        time_limit_s: 1e5,
        mem_limit_bytes: 1 << 40,
        slurm_job_id: None,
        host: "h".into(),
        constraint: None,
    }
}

/// Writes `n` records of `rule` as the history of a run listed in
/// `runs/active.jsonl`.
fn write_history(state_dir: &Path, rule: &str, n: u64) {
    write_history_with(state_dir, rule, n, |_| {});
}

/// [`write_history`] with each record changed by `f`.
fn write_history_with(state_dir: &Path, rule: &str, n: u64, f: impl Fn(&mut HistoryRecord)) {
    let run = RunId::from_parts(1_800_000_000, 7);
    let runs = state_dir.join("runs");
    std::fs::create_dir_all(&runs).unwrap();
    let active = sls_schema::index::ActiveLine {
        format: Default::default(),
        version: V1::default(),
        event: sls_schema::index::ActiveEvent::Start,
        run_id: run.clone(),
        at: 1.8e9,
        by: None,
    };
    std::fs::write(
        runs.join("active.jsonl"),
        sls_schema::jsonl::to_line(&active).unwrap(),
    )
    .unwrap();
    let dir = state_dir.join("history").join(rule);
    std::fs::create_dir_all(&dir).unwrap();
    let mut bytes = Vec::new();
    for i in 0..n {
        let mut r = record(i, rule);
        f(&mut r);
        bytes.extend(sls_schema::jsonl::to_line(&r).unwrap());
    }
    std::fs::write(dir.join(format!("{run}.jsonl")), bytes).unwrap();
}

fn predictions(reply: &PlanReply) -> Vec<(String, bool)> {
    match reply {
        PlanReply::Add { predictions, .. } => predictions
            .iter()
            .map(|p| (p.task_id.to_string(), p.prediction.cold_start))
            .collect(),
        PlanReply::Pack {
            changed_predictions,
            ..
        } => changed_predictions
            .iter()
            .map(|p| (p.task_id.to_string(), p.prediction.cold_start))
            .collect(),
        other => panic!("no predictions in {other:?}"),
    }
}

/// Polls `pack` (nothing fires: workers running, young tasks) until a
/// changed prediction of `task` is not a cold start.
fn wait_for_warm_prediction(p: &mut Plan, task: &str, now: f64) {
    let start = Instant::now();
    loop {
        let reply = p.request(pack(now, false));
        if predictions(&reply)
            .iter()
            .any(|(t, cold)| t == task && !cold)
        {
            return;
        }
        assert!(start.elapsed() < Duration::from_secs(120), "no fit");
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn plan_protocol_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let mut p = Plan::start(dir.path(), &[], &[]);
    // add → predictions (cold start: no history).
    let reply = p
        .request(json!({"op": "add", "tasks": [task(1, "a", json!({})), task(2, "a", json!({}))]}));
    assert_eq!(
        predictions(&reply),
        [("1-1".into(), true), ("2-1".into(), true)]
    );
    // update, predict.
    assert!(matches!(
        p.request(json!({"op": "update", "task_id": "2-1", "flags": {"blocked": true, "fallback": false, "own_worker": false}, "escalated": {"mem_limit_bytes": 4u64 << 30}})),
        PlanReply::Ack { .. }
    ));
    let unknown = p.request(json!({"op": "update", "task_id": "9-1", "flags": {"blocked": true, "fallback": false, "own_worker": false}}));
    assert!(matches!(unknown, PlanReply::Error { .. }));
    match p.request(json!({"op": "predict", "features": task(3, "a", json!({}))["features"], "escalated": {"time_limit_s": 1e9}})) {
        // An escalation beyond the cap is clamped to the task time cap.
        PlanReply::Predict { prediction, .. } => {
            assert_eq!(prediction.time_limit_s, 41_400.0 - 300.0 - 60.0 - 45.0)
        }
        other => panic!("{other:?}"),
    }
    // calibration replay, observe.
    assert!(matches!(
        p.request(json!({"op": "calibration", "groups": [{"rule": "a", "version_hash": "v1", "state": "done", "sample": [], "outstanding": [], "started_at": 1.0}]})),
        PlanReply::Ack { .. }
    ));
    assert!(matches!(
        p.request(
            json!({"op": "observe", "records": [serde_json::to_value(record(1, "b")).unwrap()]})
        ),
        PlanReply::Ack { .. }
    ));
    // pack: nothing more can arrive → the unblocked task goes.
    let reply = p.request(pack(1.8e9, true));
    let PlanReply::Pack {
        workers,
        state_changes,
        model_token,
        ..
    } = &reply
    else {
        panic!("{reply:?}")
    };
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].tasks[0].task_id.to_string(), "1-1");
    assert!(!model_token.is_empty());
    assert!(
        state_changes.is_empty()
            || state_changes
                .iter()
                .all(|c| matches!(c, sls_schema::protocol::StateChange::PackableSince { .. }))
    );
    // submitted, collected, release (unknown ids are listed), remove.
    assert!(matches!(
        p.request(json!({"op": "submitted", "task_ids": ["1-1"]})),
        PlanReply::Ack { .. }
    ));
    assert!(matches!(
        p.request(json!({"op": "collected", "task_ids": ["1-1"]})),
        PlanReply::Ack { .. }
    ));
    match p.request(json!({"op": "release", "task_ids": ["1-1", "2-1"], "not_before": 1.9e9})) {
        PlanReply::Release { unknown, .. } => assert_eq!(unknown, [TaskId::new(1, 1)]),
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        p.request(json!({"op": "remove", "task_ids": ["2-1"]})),
        PlanReply::Ack { .. }
    ));
    assert!(matches!(
        p.request(json!({"op": "shutdown"})),
        PlanReply::Ack { .. }
    ));
    let (code, stderr) = p.close();
    assert_eq!(code, Some(0), "{stderr}");
}

#[test]
fn plan_exits_on_eof() {
    let dir = tempfile::tempdir().unwrap();
    let mut p = Plan::start(dir.path(), &[], &[]);
    p.request(json!({"op": "add", "tasks": [task(1, "a", json!({}))]}));
    let (code, stderr) = p.close();
    assert_eq!(code, Some(0), "{stderr}");
}

#[test]
fn failed_hello_exits_non_zero() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong_version = hello(dir.path());
    wrong_version["version"] = json!(2);
    let mut too_long_target = hello(dir.path());
    too_long_target["settings"]["target_worker_time_s"] = json!(41_400.0);
    let mut relative = hello(dir.path());
    relative["state_dir"] = json!("relative/dir");
    for first in [
        None,
        Some("not json".to_owned()),
        Some(json!({"op": "pack", "id": 1, "now": 1.0, "running": {"pending": 0, "running": 0}, "inbox_quiet": true}).to_string()),
        Some(wrong_version.to_string()),
        Some(relative.to_string()),
        Some(too_long_target.to_string()),
    ] {
        let mut p = Plan::spawn(&[], &[]);
        if let Some(line) = &first {
            p.write(line);
        }
        let mut rest = String::new();
        let (code, stderr) = {
            drop(p.stdin.take());
            p.stdout.read_line(&mut rest).unwrap();
            let out = p.child.wait_with_output().unwrap();
            (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
        };
        assert_eq!(code, Some(1), "{first:?}");
        assert!(rest.is_empty(), "no reply to a failed hello");
        assert!(stderr.contains("hello"), "{stderr}");
    }
}

#[test]
fn bad_request_lines_get_error_replies() {
    let dir = tempfile::tempdir().unwrap();
    let mut p = Plan::start(dir.path(), &[], &[]);
    // Unreadable: no id.
    p.write("{not json");
    let reply: PlanReply = sls_schema::parse_line(p.read_line().trim_end()).unwrap();
    assert!(matches!(reply, PlanReply::Error { id: None, .. }));
    // Invalid with an id: the id is echoed.
    p.write(&json!({"op": "remove", "id": 77, "task_ids": ["1-1", "1-1"]}).to_string());
    let reply: PlanReply = sls_schema::parse_line(p.read_line().trim_end()).unwrap();
    assert!(matches!(reply, PlanReply::Error { id: Some(77), .. }));
    // A second hello is not a request.
    p.write(&hello(dir.path()).to_string());
    let reply: PlanReply = sls_schema::parse_line(p.read_line().trim_end()).unwrap();
    assert!(matches!(reply, PlanReply::Error { id: Some(0), .. }));
    // Bad UTF-8: an error without id.
    {
        let stdin = p.stdin.as_mut().unwrap();
        stdin
            .write_all(b"{\"op\":\"remove\",\"id\":5,\"task_ids\":[\"\xff\"]}\n")
            .unwrap();
        stdin.flush().unwrap();
    }
    let reply: PlanReply = sls_schema::parse_line(p.read_line().trim_end()).unwrap();
    assert!(
        matches!(reply, PlanReply::Error { id: None, ref message } if message.contains("UTF-8"))
    );
    // Threads beyond max_worker_cores: only that task is refused (missing
    // from the predictions, named on stderr).
    let mut big = task(2, "a", json!({}));
    big["features"]["threads"] = json!(129);
    let reply = p.request(json!({"op": "add", "tasks": [task(1, "a", json!({})), big]}));
    assert_eq!(predictions(&reply), [("1-1".into(), true)]);
    // Still serving.
    let reply = p.request(json!({"op": "add", "tasks": [task(3, "a", json!({}))]}));
    assert_eq!(predictions(&reply).len(), 1);
    let (code, stderr) = p.close();
    assert_eq!(code, Some(0));
    assert!(stderr.contains("task 2-1 refused"), "{stderr}");
}

#[test]
fn serve_answers_before_fit_finishes() {
    let dir = tempfile::tempdir().unwrap();
    write_history(dir.path(), "a", 300_000);
    let mut p = Plan::start(dir.path(), &[], &[]);
    // Answered at once, from the cold start: the history is still being
    // read and fitted.
    let start = Instant::now();
    let reply = p.request(json!({"op": "add", "tasks": [task(1, "a", json!({}))]}));
    assert_eq!(predictions(&reply), [("1-1".into(), true)]);
    assert!(start.elapsed() < Duration::from_secs(2));
    // pack does not wait for the fit either; the fitted prediction arrives
    // as a changed prediction.
    wait_for_warm_prediction(&mut p, "1-1", 1.8e9);
    // model.json is written after the fit.
    let model = dir.path().join("history/a/model.json");
    let start = Instant::now();
    while !model.exists() {
        assert!(start.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(p.close().0, Some(0));
    let check = Command::new(env!("CARGO_BIN_EXE_slurm-lustre-scheduler"))
        .arg("check")
        .arg(&model)
        .output()
        .unwrap();
    assert!(check.status.success(), "{check:?}");

    // A new co-process without the history files predicts from the snapshot
    // until it has fitted.
    let other = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(other.path().join("history/a")).unwrap();
    std::fs::copy(&model, other.path().join("history/a/model.json")).unwrap();
    let mut p = Plan::start(other.path(), &[], &[]);
    p.request(json!({"op": "add", "tasks": [task(1, "a", json!({}))]}));
    wait_for_warm_prediction(&mut p, "1-1", 1.8e9);
    assert_eq!(p.close().0, Some(0));

    // --no-history: cold start only, nothing read or written.
    let before = std::fs::metadata(&model).unwrap().modified().unwrap();
    let mut p = Plan::start(dir.path(), &["--no-history"], &[]);
    let reply = p.request(json!({"op": "add", "tasks": [task(1, "a", json!({}))]}));
    assert_eq!(predictions(&reply), [("1-1".into(), true)]);
    p.request(json!({"op": "observe", "records": (0..50).map(|i| serde_json::to_value(record(10_000 + i, "a")).unwrap()).collect::<Vec<_>>()}));
    std::thread::sleep(Duration::from_millis(500));
    let reply = p.request(pack(1.8e9, false));
    assert!(predictions(&reply).is_empty());
    // Calibration is off: rule 3 packs the task at once.
    let reply = p.request(pack(1.8e9 + 1.0, true));
    assert!(matches!(reply, PlanReply::Pack { ref workers, .. } if workers.len() == 1));
    assert_eq!(p.close().0, Some(0));
    assert_eq!(
        std::fs::metadata(&model).unwrap().modified().unwrap(),
        before
    );
}

#[test]
fn refit_after_observe() {
    let dir = tempfile::tempdir().unwrap();
    let mut p = Plan::start(dir.path(), &[], &[("SLS_PLAN_MIN_REFIT_S", "0")]);
    let reply = p.request(json!({"op": "add", "tasks": [task(1, "a", json!({}))]}));
    assert_eq!(predictions(&reply), [("1-1".into(), true)]);
    let PlanReply::Pack {
        model_token: before,
        ..
    } = p.request(pack(1.8e9, false))
    else {
        panic!()
    };
    let records: Vec<Value> = (0..60)
        .map(|i| serde_json::to_value(record(i, "a")).unwrap())
        .collect();
    assert!(matches!(
        p.request(json!({"op": "observe", "records": records})),
        PlanReply::Ack { .. }
    ));
    wait_for_warm_prediction(&mut p, "1-1", 1.8e9);
    let PlanReply::Pack {
        model_token: after, ..
    } = p.request(pack(1.8e9, false))
    else {
        panic!()
    };
    assert_ne!(before, after);
    assert_eq!(p.close().0, Some(0));
    assert!(dir.path().join("history/a/model.json").exists());
}

#[test]
fn replay_after_restart_over_pipes() {
    // The plugin replays held and submitting tasks, then the calibration
    // state; a released sample task goes out as a calibration worker again
    // and the rest of its group waits.
    let dir = tempfile::tempdir().unwrap();
    let mut p = Plan::start(dir.path(), &[], &[]);
    let reply = p.request(json!({"op": "add", "tasks": [
        task(1, "a", json!({"state": "submitting", "packable_since": 1.8e9})),
        task(2, "a", json!({"packable_since": 1.8e9})),
    ]}));
    assert_eq!(predictions(&reply).len(), 2);
    p.request(json!({"op": "calibration", "groups": [{"rule": "a", "version_hash": "v1", "state": "sampling", "sample": ["1-1"], "outstanding": ["1-1"], "started_at": 1.8e9}]}));
    let reply = p.request(pack(1.8e9 + 10.0, true));
    let PlanReply::Pack {
        workers,
        state_changes,
        ..
    } = &reply
    else {
        panic!()
    };
    assert!(
        workers.is_empty(),
        "the sample is submitting, the rest waits"
    );
    assert!(
        state_changes.contains(&sls_schema::protocol::StateChange::PackableSince {
            task_id: TaskId::new(2, 1),
            packable_since: None
        })
    );
    p.request(json!({"op": "release", "task_ids": ["1-1"]}));
    let reply = p.request(pack(1.8e9 + 20.0, false));
    let PlanReply::Pack { workers, .. } = &reply else {
        panic!()
    };
    assert_eq!(workers.len(), 1);
    assert_eq!(
        workers[0].reason,
        sls_schema::protocol::PackReason::Calibration
    );
    p.request(json!({"op": "submitted", "task_ids": ["1-1"]}));
    p.request(json!({"op": "collected", "task_ids": ["1-1"]}));
    let reply = p.request(pack(1.8e9 + 30.0, true));
    let PlanReply::Pack {
        workers,
        state_changes,
        ..
    } = &reply
    else {
        panic!()
    };
    assert!(state_changes
        .iter()
        .any(|c| matches!(c, sls_schema::protocol::StateChange::CalibrationDone { .. })));
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].tasks[0].task_id, TaskId::new(2, 1));
    assert_eq!(p.close().0, Some(0));
}

/// P5-1/P5-10: a panicking or stuck loader and a panicking fit never block
/// the holding decision: the rule gets empty history (or, stuck, the
/// group's need is assumed after the hold time) and serving goes on.
#[test]
fn loader_and_fitter_failures_do_not_block() {
    let dir = tempfile::tempdir().unwrap();
    write_history(dir.path(), "a", 100);
    for fault in ["loader-panic", "loader-stall", "fit-panic"] {
        let mut p = Plan::start(dir.path(), &[], &[("SLS_PLAN_FAULT", fault)]);
        let tasks: Vec<Value> = (1..=25).map(|n| task(n, "a", json!({}))).collect();
        p.request(json!({"op": "add", "tasks": tasks}));
        // Packable from 1.8e9; after the hold time a rule (calibration
        // sample or hold time) packs something, whatever the loader did.
        let start = Instant::now();
        loop {
            p.request(pack(1.8e9, false));
            let reply = p.request(pack(1.8e9 + 31.0, false));
            let PlanReply::Pack { workers, .. } = &reply else {
                panic!()
            };
            if !workers.is_empty() {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(60),
                "{fault}: nothing packed"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
        if fault == "fit-panic" {
            // The fit starts once the history is read; serving goes on.
            std::thread::sleep(Duration::from_secs(2));
            p.request(pack(1.8e9 + 32.0, false));
        }
        let start = Instant::now();
        let (code, stderr) = p.close();
        assert_eq!(code, Some(0), "{fault}: {stderr}");
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "{fault}: slow exit"
        );
        if fault != "loader-stall" {
            assert!(stderr.contains("panic"), "{fault}: {stderr}");
        }
    }
}

#[test]
fn pools_cap_the_tasks_of_their_constraint() {
    let dir = tempfile::tempdir().unwrap();
    // No history: no calibration, cold-start predictions.
    let mut p = Plan::start(dir.path(), &["--no-history"], &[]);
    let small: u64 = 16_000 << 20;
    let overhead: u64 = 4 << 30;
    // A pool whose nodes have 16000 MiB; an invalid pool is an error.
    let pool = json!({"constraint": "ukko&c", "max_worker_mem_bytes": small,
        "max_worker_overhead_bytes": overhead,
        "shapes": [{"cores": 16, "mem_bytes": small - overhead}]});
    assert!(matches!(
        p.request(json!({"op": "pools", "pools": [pool]})),
        PlanReply::Ack { .. }
    ));
    let bad = json!({"constraint": "ukko&c", "max_worker_mem_bytes": 1u64 << 30,
        "max_worker_overhead_bytes": overhead,
        "shapes": [{"cores": 16, "mem_bytes": 1u64 << 30}]});
    assert!(matches!(
        p.request(json!({"op": "pools", "pools": [bad]})),
        PlanReply::Error { .. }
    ));
    // Tasks that declare 100 GiB: capped by their constraint's pool.
    let big = json!({"runtime_s": 600.0, "mem_bytes": 100u64 << 30});
    let mut a = task(1, "a", json!({}));
    a["features"]["resources"] = big.clone();
    a["features"]["constraint"] = json!("ukko&c");
    let mut b = task(2, "a", json!({}));
    b["features"]["resources"] = big;
    let reply = p.request(json!({"op": "add", "tasks": [a, b]}));
    let PlanReply::Add { predictions, .. } = &reply else {
        panic!("{reply:?}")
    };
    let limit = |id: &str| {
        predictions
            .iter()
            .find(|t| t.task_id.to_string() == id)
            .unwrap()
            .prediction
            .mem_limit_bytes
    };
    assert!(limit("1-1") <= small - overhead, "{}", limit("1-1"));
    assert_eq!(limit("2-1"), 100 << 30);
    let reply = p.request(pack(1.8e9, true));
    let PlanReply::Pack { workers, .. } = &reply else {
        panic!("{reply:?}")
    };
    assert_eq!(workers.len(), 2);
    for w in workers {
        let id = w.tasks[0].task_id.to_string();
        if id == "1-1" {
            assert_eq!(w.constraint.as_deref(), Some("ukko&c"));
            assert!(w.mem_bytes <= small);
        } else {
            assert_eq!(w.constraint, None);
        }
    }
    let (code, stderr) = p.close();
    assert_eq!(code, Some(0), "{stderr}");
}

/// [`wait_for_warm_prediction`] for tasks `1-1` to `n-1`.
fn wait_for_warm_predictions(p: &mut Plan, n: u64, now: f64) {
    let mut warm = std::collections::BTreeSet::new();
    let start = Instant::now();
    while (warm.len() as u64) < n {
        let reply = p.request(pack(now, false));
        for (t, cold) in predictions(&reply) {
            if !cold {
                warm.insert(t);
            }
        }
        assert!(
            start.elapsed() < Duration::from_secs(120),
            "no fit: {warm:?}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Waits until `history/<rule>/model.json` exists.
fn wait_for_model(state_dir: &Path, rule: &str) -> std::path::PathBuf {
    let model = state_dir.join("history").join(rule).join("model.json");
    let start = Instant::now();
    while !model.exists() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "no {rule} model.json"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    model
}

/// Changes the time target of a `model.json`.
fn edit_time_fit(model: &Path, f: impl Fn(&mut Value)) {
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(model).unwrap()).unwrap();
    f(&mut v["model"]["time"]);
    std::fs::write(model, format!("{v}\n")).unwrap();
}

/// Every divergence (plan §5.1) is logged as a warning on stderr (the
/// plugin logs those as Snakemake warnings), naming the rule, the target
/// and the offending values: a cold fit that diverged (a: runs of over a
/// year), a `model.json` that is refused (b), a warm start that ignores a
/// diverged target (d), a prediction that is not plausible (c, once per
/// target and model, not per task). The warm fit that diverged and is
/// redone cold is covered by the sls-predict tests (`fit_with_warnings`).
#[test]
fn divergence_events_are_logged_as_warnings() {
    let dir = tempfile::tempdir().unwrap();
    for rule in ["b", "c", "d"] {
        write_history(dir.path(), rule, 100);
    }
    // Fit b, c and d once to get their model.json.
    let mut p = Plan::start(dir.path(), &[], &[]);
    let tasks: Vec<Value> = ["b", "c", "d"]
        .iter()
        .enumerate()
        .map(|(n, r)| task(n as u64 + 1, r, json!({})))
        .collect();
    p.request(json!({"op": "add", "tasks": tasks}));
    wait_for_warm_predictions(&mut p, 3, 1.8e9);
    let models: Vec<_> = ["b", "c", "d"]
        .iter()
        .map(|r| wait_for_model(dir.path(), r))
        .collect();
    let (code, stderr) = p.close();
    assert_eq!(code, Some(0), "{stderr}");
    assert!(!stderr.contains("diverged"), "{stderr}");
    // b: diverged (pilot S7); c: plausible parameters, but every effect
    // +1 above a typical time just under a year; d: diverged but `empty`.
    edit_time_fit(&models[0], |t| t["mu"] = json!(5e6));
    edit_time_fit(&models[1], |t| {
        t["mu"] = json!(17.2);
        for b in t["blocks"].as_array_mut().unwrap() {
            for e in b["eff"].as_array_mut().unwrap() {
                *e = json!(1.0);
            }
        }
    });
    edit_time_fit(&models[2], |t| {
        t["mu"] = json!(5e6);
        t["empty"] = json!(true);
    });
    // c keeps its model: no history to refit it from.
    for entry in std::fs::read_dir(dir.path().join("history/c")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "jsonl") {
            std::fs::remove_file(path).unwrap();
        }
    }
    // a: runs of 16 to 74 years.
    write_history_with(dir.path(), "a", 100, |r| r.wall_s *= 1e8);

    let mut p = Plan::start(dir.path(), &[], &[]);
    let tasks: Vec<Value> = ["a", "b", "c", "d", "c", "c"]
        .iter()
        .enumerate()
        .map(|(n, r)| task(n as u64 + 1, r, json!({})))
        .collect();
    p.request(json!({"op": "add", "tasks": tasks}));
    wait_for_warm_predictions(&mut p, 6, 1.8e9);
    // The fits of a, b and d have finished (warm predictions); one more
    // add of a c task predicts it from the same model.
    p.request(json!({"op": "add", "tasks": [task(7, "c", json!({}))]}));
    let (code, stderr) = p.close();
    assert_eq!(code, Some(0), "{stderr}");
    let warnings: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("slurm-lustre-scheduler plan: warning: "))
        .collect();
    let has = |parts: &[&str]| {
        warnings
            .iter()
            .filter(|w| parts.iter().all(|p| w.contains(p)))
            .count()
    };
    assert_eq!(
        has(&[
            "rule a: the cold time fit has diverged (mu ",
            "not in [-13.82, 17.27]",
            "predicted as a cold start"
        ]),
        1,
        "{stderr}"
    );
    assert_eq!(
        has(&[
            "model.json: ignored:",
            "rule b: the time fit has diverged (mu 5000000 not in"
        ]),
        1,
        "{stderr}"
    );
    assert_eq!(
        has(&[
            "rule d: the previous time fit has diverged (mu 5000000 not in",
            "fitting cold"
        ]),
        1,
        "{stderr}"
    );
    assert_eq!(
        has(&[
            "rule c: the time prediction is not plausible (log median ",
            "predicted as a cold start"
        ]),
        1,
        "{stderr}"
    );
    assert!(!stderr.contains("memory"), "{stderr}");
}
