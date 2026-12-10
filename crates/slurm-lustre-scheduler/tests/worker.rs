//! Real-process tests of `slurm-lustre-scheduler run <dir>` (part P2): the
//! worker runs as a child of the test with a `batch.json` built here, and
//! the tests check its manifest, task files and processes. Timings are
//! scaled down through the batch values (watchdog, kill delays) and
//! `SLURM_JOB_END_TIME`. Memory hogs stay at tens of MB.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sls_schema::jsonl::{read_with_header, JsonlWithHeader};
use sls_schema::manifest::{
    ManifestHeader, ManifestLine, NotStartedReason, Outcome, WorkerDoneReason,
};

const MIB: u64 = 1024 * 1024;
const RUN_ID: &str = "20261201T143005Z-0123456789abcdef";

type Manifest = JsonlWithHeader<ManifestHeader, ManifestLine>;
type Extents = Vec<(u64, u64)>;

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

fn python() -> String {
    for candidate in ["/usr/bin/python3", "/bin/python3", "/usr/local/bin/python3"] {
        if Path::new(candidate).exists() {
            return candidate.into();
        }
    }
    panic!("python3 is needed for the memory hogs");
}

/// A shell snippet that runs a process holding `mb` MB of touched memory
/// for `seconds`.
fn hog(mb: u64, seconds: f64) -> String {
    format!(
        "{} -c 'import time; x = b\"x\" * ({mb} * 1000 * 1000); time.sleep({seconds})'",
        python()
    )
}

/// Like [`hog`], but the process first writes its pid to `pidfile` (so the
/// file is complete before the memory can trigger a kill).
fn hog_with_pidfile(mb: u64, seconds: f64, pidfile: &str) -> String {
    format!(
        "{} -c 'import os, time; open(\"{pidfile}\", \"w\").write(str(os.getpid())); \
         x = b\"x\" * ({mb} * 1000 * 1000); time.sleep({seconds})'",
        python()
    )
}

/// A batch under construction plus its directories: `<tmp>/wf` is the
/// workflow's working directory, `<tmp>/wf/w` the worker directory.
struct Setup {
    _tmp: tempfile::TempDir,
    wf: PathBuf,
    dir: PathBuf,
    batch: Value,
    env: Vec<(String, String)>,
}

impl Setup {
    fn new() -> Setup {
        let tmp = tempfile::tempdir().unwrap();
        let wf = tmp.path().join("wf");
        let dir = wf.join("w");
        fs::create_dir_all(&dir).unwrap();
        let batch = json!({
            "format": "sls-batch",
            "version": 1,
            "worker": {
                "name": format!("sls-{RUN_ID}-7"),
                "seq": 7,
                "run_id": RUN_ID,
                "cores": 4,
                "mem_bytes": 8192 * MIB,
                "admission_cores": 4,
                "admission_mem_bytes": 4096 * MIB,
                "walltime_s": 3600.0,
                "grace_s": 0.0,
                "term_lead_s": 1.0,
                "plugin_version": "0.1.0",
                "watchdog_interval_s": 0.1,
                "fsync_interval_s": 0.5,
                "per_task_tmpdir": false,
                "io_buffer_bytes": MIB,
            },
            "tasks": [],
        });
        Setup {
            _tmp: tmp,
            wf,
            dir,
            batch,
            env: Vec::new(),
        }
    }

    fn worker(&mut self) -> &mut serde_json::Map<String, Value> {
        self.batch["worker"].as_object_mut().unwrap()
    }

    /// Adds a `bash -c <script>` task with id `<n>-1` and order `n`.
    fn task(&mut self, n: u32, script: &str) -> &mut serde_json::Map<String, Value> {
        let task = json!({
            "task_id": format!("{n}-1"),
            "rule": "r",
            "kind": "shell",
            "workdir": self.wf.to_str().unwrap(),
            "executable": "/bin/bash",
            "argv0": "/bin/sh",
            "args": ["-c", script],
            "env_set": {},
            "env_unset": [],
            "outputs": [],
            "logs": [],
            "threads": 1,
            "mem_limit_bytes": 1024 * MIB,
            "admission_mem_bytes": MIB,
            "time_limit_s": 60.0,
            "planned_time_s": 0.0,
            "order": n,
        });
        let tasks = self.batch["tasks"].as_array_mut().unwrap();
        tasks.push(task);
        tasks.last_mut().unwrap().as_object_mut().unwrap()
    }

    fn env(&mut self, name: &str, value: impl ToString) {
        self.env.push((name.into(), value.to_string()));
    }

    fn write_batch(&self, name: &str) {
        fs::write(
            self.dir.join(name),
            serde_json::to_string(&self.batch).unwrap(),
        )
        .unwrap();
    }

    fn spawn(&self) -> Running {
        self.write_batch("batch.json");
        self.spawn_only()
    }

    fn spawn_only(&self) -> Running {
        let log = fs::File::create(self.dir.with_file_name("worker.log")).unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_slurm-lustre-scheduler"));
        command
            .arg("run")
            .arg(&self.dir)
            .env_remove("SLURM_JOB_END_TIME")
            .env_remove("SLURM_JOB_START_TIME")
            .env_remove("SLURM_JOB_ID")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log);
        for (name, value) in &self.env {
            command.env(name, value);
        }
        let child = command.spawn().unwrap();
        Running {
            pid: child.id() as i32,
            child: Some(child),
            dir: self.dir.clone(),
            started: Instant::now(),
        }
    }

    /// Runs the worker to completion (at most 60 s).
    fn run(&self) -> Done {
        self.spawn().wait(Duration::from_secs(60))
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.wf.join(relative)
    }

    fn task_file(&self, task_id: &str, extension: &str) -> PathBuf {
        self.dir
            .join("tasks")
            .join(format!("{task_id}.{extension}"))
    }

    /// A task's output, reassembled from the extents of its last manifest
    /// line in the worker's stream `output.<extension>` ("" without a line).
    fn read_task_file(&self, task_id: &str, extension: &str) -> String {
        let Some(manifest) = read_manifest(&self.dir) else {
            return String::new();
        };
        let extents = manifest
            .lines
            .iter()
            .rev()
            .find_map(|l| match l {
                ManifestLine::Finished {
                    task_id: t,
                    stdout_extents,
                    stderr_extents,
                    ..
                }
                | ManifestLine::Interrupted {
                    task_id: t,
                    stdout_extents,
                    stderr_extents,
                    ..
                } if t.as_str() == task_id => Some(if extension == "out" {
                    stdout_extents.clone()
                } else {
                    stderr_extents.clone()
                }),
                _ => None,
            })
            .unwrap_or_default();
        let stream = fs::read(self.dir.join(format!("output.{extension}"))).unwrap();
        let mut text = Vec::new();
        for (offset, length) in extents {
            text.extend_from_slice(&stream[offset as usize..(offset + length) as usize]);
        }
        String::from_utf8(text).unwrap()
    }

    /// A per-task file (`None` if it does not exist).
    fn per_task_file(&self, task_id: &str, extension: &str) -> Option<String> {
        fs::read_to_string(self.task_file(task_id, extension)).ok()
    }

    fn log(&self) -> String {
        fs::read_to_string(self.dir.with_file_name("worker.log")).unwrap_or_default()
    }
}

/// A running worker. Dropping it kills the worker and every task process
/// group it started, so a failing test leaks nothing.
struct Running {
    pid: i32,
    child: Option<Child>,
    dir: PathBuf,
    started: Instant,
}

struct Done {
    pid: i32,
    status: ExitStatus,
    manifest: Manifest,
    elapsed: Duration,
}

fn read_manifest(dir: &Path) -> Option<Manifest> {
    let bytes = fs::read(dir.join("manifest.jsonl")).ok()?;
    Some(read_with_header(&bytes).unwrap())
}

fn kill(pid: i32, signal: i32) {
    // SAFETY: plain kill(2).
    unsafe { libc::kill(pid, signal) };
}

fn alive(pid: i32) -> bool {
    // A zombie counts as dead.
    match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => {
            let state = stat[stat.rfind(')').unwrap() + 2..].chars().next().unwrap();
            state != 'Z'
        }
        Err(_) => false,
    }
}

impl Running {
    /// Waits until the manifest satisfies `predicate` (at most 30 s).
    fn wait_for(&self, what: &str, predicate: impl Fn(&Manifest) -> bool) -> Manifest {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(manifest) = read_manifest(&self.dir) {
                if predicate(&manifest) {
                    return manifest;
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn wait_started(&self, task_id: &str) -> Manifest {
        self.wait_for(&format!("{task_id} started"), |m| {
            m.lines.iter().any(
                |l| matches!(l, ManifestLine::Started { task_id: t, .. } if t.as_str() == task_id),
            )
        })
    }

    fn signal(&self, signal: i32) {
        kill(self.pid, signal);
    }

    fn wait(mut self, timeout: Duration) -> Done {
        let mut child = self.child.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(child.wait());
        });
        let status = match rx.recv_timeout(timeout) {
            Ok(status) => status.unwrap(),
            Err(_) => {
                kill(self.pid, libc::SIGKILL);
                panic!("the worker did not finish within {timeout:?}");
            }
        };
        let elapsed = self.started.elapsed();
        Done {
            pid: self.pid,
            status,
            manifest: read_manifest(&self.dir).expect("a manifest"),
            elapsed,
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(manifest) = read_manifest(&self.dir) {
            for line in &manifest.lines {
                if let ManifestLine::Started { pid, .. } = line {
                    kill(-(*pid as i32), libc::SIGKILL);
                }
            }
        }
    }
}

impl Done {
    fn lines(&self, task_id: &str) -> Vec<&ManifestLine> {
        self.manifest
            .lines
            .iter()
            .filter(|l| l.task_id().is_some_and(|t| t.as_str() == task_id))
            .collect()
    }

    /// The last line of a task (last line wins).
    fn last(&self, task_id: &str) -> &ManifestLine {
        self.lines(task_id)
            .last()
            .copied()
            .unwrap_or_else(|| panic!("no line for {task_id}: {:#?}", self.manifest.lines))
    }

    fn outcome(&self, task_id: &str) -> Outcome {
        match self.last(task_id) {
            ManifestLine::Finished { outcome, .. } => *outcome,
            ManifestLine::Interrupted { .. } => Outcome::Interrupted,
            other => panic!("{task_id}: not finished: {other:?}"),
        }
    }

    fn finished(&self, task_id: &str) -> (Option<i32>, Option<i32>, f64, f64, u64, f64) {
        match self.last(task_id) {
            ManifestLine::Finished {
                exit_code,
                signal,
                wall_s,
                cpu_s,
                peak_rss_bytes,
                overhead_s,
                ..
            } => (
                *exit_code,
                *signal,
                *wall_s,
                *cpu_s,
                *peak_rss_bytes,
                *overhead_s,
            ),
            other => panic!("{task_id}: not finished: {other:?}"),
        }
    }

    /// `(started_at, at, stdout_extents, stderr_extents, output_complete)`
    /// of the last line.
    fn times_and_extents(&self, task_id: &str) -> (f64, f64, Extents, Extents, bool) {
        match self.last(task_id) {
            ManifestLine::Finished {
                started_at,
                at,
                stdout_extents,
                stderr_extents,
                output_complete,
                ..
            }
            | ManifestLine::Interrupted {
                started_at,
                at,
                stdout_extents,
                stderr_extents,
                output_complete,
                ..
            } => (
                *started_at,
                *at,
                stdout_extents.clone(),
                stderr_extents.clone(),
                *output_complete,
            ),
            other => panic!("{task_id}: not finished: {other:?}"),
        }
    }

    fn maxrss(&self, task_id: &str) -> Option<u64> {
        match self.last(task_id) {
            ManifestLine::Finished { maxrss_bytes, .. }
            | ManifestLine::Interrupted { maxrss_bytes, .. } => *maxrss_bytes,
            other => panic!("{task_id}: not finished: {other:?}"),
        }
    }

    fn not_started(&self, task_id: &str) -> NotStartedReason {
        match self.last(task_id) {
            ManifestLine::NotStarted { reason, .. } => *reason,
            other => panic!("{task_id}: started: {other:?}"),
        }
    }

    fn worker_done(&self) -> WorkerDoneReason {
        match self.manifest.lines.last() {
            Some(ManifestLine::WorkerDone { reason, .. }) => *reason,
            other => panic!("the last line is not worker_done: {other:?}"),
        }
    }

    fn assert_success(&self) {
        assert!(
            self.status.success(),
            "worker exit status {:?}",
            self.status
        );
        assert!(self.manifest.torn.is_empty());
    }
}

/// The largest number of tasks running at once, from the manifest times.
fn max_concurrency(done: &Done) -> usize {
    let mut events = Vec::new();
    for line in &done.manifest.lines {
        match line {
            ManifestLine::Started { at, .. } => events.push((*at, 1i32)),
            ManifestLine::Finished { at, .. } => events.push((*at, -1)),
            _ => {}
        }
    }
    // Ends before starts at equal times.
    events.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    let (mut current, mut max) = (0i32, 0i32);
    for (_, delta) in events {
        current += delta;
        max = max.max(current);
    }
    max as usize
}

fn read_pid(path: &Path) -> i32 {
    fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .trim()
        .parse()
        .unwrap()
}

// ---------------------------------------------------------------------------
// Basics, layout, manifest

#[test]
fn worker_runs_batch() {
    let mut s = Setup::new();
    s.task(1, "echo hello; echo oops >&2");
    s.task(2, "exit 0");
    let done = s.run();
    done.assert_success();
    let header = done.manifest.header.as_ref().unwrap();
    assert_eq!(header.worker.as_str(), format!("sls-{RUN_ID}-7"));
    assert_eq!(header.seq, 7);
    assert_eq!(header.pid as i32, done.pid);
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
    assert_eq!(done.outcome("2-1"), Outcome::Ok);
    assert_eq!(done.finished("1-1").0, Some(0));
    assert!(matches!(done.lines("1-1")[0], ManifestLine::Started { .. }));
    assert_eq!(done.worker_done(), WorkerDoneReason::Completed);
    assert_eq!(s.read_task_file("1-1", "out"), "hello\n");
    assert_eq!(s.read_task_file("1-1", "err"), "oops\n");
    let header = done.manifest.header.as_ref().unwrap();
    assert_eq!(header.plugin_version, env!("CARGO_PKG_VERSION"));
    let (started_at, at, out, err, complete) = done.times_and_extents("1-1");
    assert!(header.started_at <= started_at && started_at <= at);
    assert_eq!((out, err, complete), (vec![(0, 6)], vec![(0, 5)], true));
    let (_, _, out, err, _) = done.times_and_extents("2-1");
    assert!(out.is_empty() && err.is_empty());
    // Successful tasks get no per-task files.
    assert!(!s.dir.join("tasks").exists());
}

#[test]
fn worker_dir_layout() {
    let mut s = Setup::new();
    s.task(1, "echo out; touch \"$TMPDIR/scratch\"");
    let done = s.run();
    done.assert_success();
    let names: BTreeSet<String> = fs::read_dir(&s.dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "batch.json",
            "manifest.jsonl",
            "output.err",
            "output.out",
            "tmp"
        ]
        .map(String::from)
        .into()
    );
    assert_eq!(
        fs::read_to_string(s.dir.join("output.out")).unwrap(),
        "out\n"
    );
}

#[test]
fn per_task_files_only_for_failed_tasks() {
    // Q8 (ii): a failed task gets tasks/<id>.out and .err with exactly its
    // bytes, both created even if empty; a successful one gets none.
    let mut s = Setup::new();
    s.worker().insert("admission_cores".into(), json!(1));
    s.task(1, "echo fine");
    s.task(2, "echo e >&2; exit 1");
    s.task(3, "printf 'o1\\no2\\n'; exit 2");
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
    assert_eq!(s.per_task_file("1-1", "out"), None);
    assert_eq!(s.per_task_file("1-1", "err"), None);
    assert_eq!(s.per_task_file("2-1", "out").as_deref(), Some(""));
    assert_eq!(s.per_task_file("2-1", "err").as_deref(), Some("e\n"));
    assert_eq!(s.per_task_file("3-1", "out").as_deref(), Some("o1\no2\n"));
    assert_eq!(s.per_task_file("3-1", "err").as_deref(), Some(""));
    assert_eq!(s.read_task_file("3-1", "out"), "o1\no2\n");
}

#[test]
fn task_output_files_all() {
    let mut s = Setup::new();
    s.worker().insert("task_output_files".into(), json!("all"));
    s.task(1, "echo fine");
    s.task(2, "true");
    let done = s.run();
    done.assert_success();
    assert_eq!(s.per_task_file("1-1", "out").as_deref(), Some("fine\n"));
    assert_eq!(s.per_task_file("1-1", "err").as_deref(), Some(""));
    assert_eq!(s.per_task_file("2-1", "out").as_deref(), Some(""));
    assert_eq!(s.per_task_file("2-1", "err").as_deref(), Some(""));
}

#[test]
fn empty_streams_are_kept() {
    // No task writes anything: both streams exist, empty; nothing is
    // deleted for being empty.
    let mut s = Setup::new();
    s.task(1, "true");
    s.run().assert_success();
    for name in ["output.out", "output.err"] {
        assert_eq!(fs::metadata(s.dir.join(name)).unwrap().len(), 0, "{name}");
    }
    assert!(!s.dir.join("tasks").exists());
}

#[test]
fn interleaved_output_reassembles_per_task() {
    // Q8 (ii): 4 tasks write to the shared streams at once; each task's
    // extents give exactly its own output, and the extents of all tasks
    // tile each stream.
    let mut s = Setup::new();
    for n in 1..=4 {
        s.task(
            n,
            "for i in $(seq 300); do echo \"$SLS_TASK_ID out $i\"; echo \"$SLS_TASK_ID err $i\" >&2; \
             if [ $((i % 50)) = 0 ]; then sleep 0.01; fi; done",
        );
    }
    let done = s.run();
    done.assert_success();
    let mut interleaved = false;
    for extension in ["out", "err"] {
        let mut all: Vec<(u64, u64)> = Vec::new();
        for n in 1..=4 {
            let id = format!("{n}-1");
            let expected: String = (1..=300)
                .map(|i| format!("{id} {extension} {i}\n"))
                .collect();
            assert_eq!(
                s.read_task_file(&id, extension),
                expected,
                "{id} {extension}"
            );
            let (_, _, out, err, complete) = done.times_and_extents(&id);
            assert!(complete);
            let extents = if extension == "out" { out } else { err };
            interleaved |= extents.len() > 1;
            all.extend(extents);
        }
        all.sort_unstable();
        let mut end = 0;
        for (offset, length) in all {
            assert_eq!(offset, end, "the extents tile output.{extension}");
            end = offset + length;
        }
        assert_eq!(
            end,
            fs::metadata(s.dir.join(format!("output.{extension}")))
                .unwrap()
                .len()
        );
    }
    assert!(interleaved, "the tasks' output did not interleave");
}

#[test]
fn manifest_created_before_first_task() {
    let mut s = Setup::new();
    s.task(1, "head -n 1 w/manifest.jsonl");
    let done = s.run();
    done.assert_success();
    let first = s.read_task_file("1-1", "out");
    assert!(first.starts_with("{\"format\":\"sls-manifest\""), "{first}");
}

#[test]
fn manifest_records_measurements() {
    let mut s = Setup::new();
    let busy = format!(
        "{} -c 'import time\nx = b\"x\" * (40 * 1000 * 1000)\ntime.sleep(1.5)\nt = time.process_time()\nwhile time.process_time() - t < 0.3: pass'",
        python()
    );
    s.task(1, &busy);
    let done = s.run();
    done.assert_success();
    let (exit, signal, wall, cpu, peak, overhead) = done.finished("1-1");
    assert_eq!((exit, signal), (Some(0), None));
    assert!(wall >= 1.8, "wall {wall}");
    assert!(cpu >= 0.25, "cpu {cpu}");
    // The memory is held for 1.5 s, so a scan sees it even when the worker
    // is starved of CPU (under heavy load the 0.1 s ticks were seen 0.8 s
    // apart).
    assert!(peak >= 40_000_000, "peak {peak}, wall {wall}\n{}", s.log());
    assert!(done.maxrss("1-1").unwrap() >= 40_000_000);
    assert!(overhead >= 0.0);
}

#[test]
fn maxrss_is_recorded_without_samples() {
    // No watchdog sample during the task: peak_rss_bytes (the enforced,
    // sampled measure) is 0, maxrss_bytes comes from ru_maxrss (K5).
    let mut s = Setup::new();
    s.worker().insert("watchdog_interval_s".into(), json!(30.0));
    s.task(1, &hog(40, 0.0));
    let done = s.run();
    done.assert_success();
    let (_, _, _, _, peak, _) = done.finished("1-1");
    assert_eq!(peak, 0);
    let maxrss = done.maxrss("1-1").unwrap();
    assert!(maxrss >= 40_000_000, "maxrss {maxrss}");
}

/// A task: a parent touches 60 MB and forks 3 children that share the
/// pages. RssAnon summed over the 4 processes is about 240 MB; the
/// proportional set size about 60 MB.
fn cow_fork_script() -> String {
    cow_fork_script_for(1.5)
}

/// [`cow_fork_script`] with children that live `seconds`.
fn cow_fork_script_for(seconds: f64) -> String {
    format!(
        "{} -c 'import os, time\nx = b\"x\" * (60 * 1000 * 1000)\npids = []\n\
         for _ in range(3):\n    pid = os.fork()\n    if pid == 0:\n        time.sleep({seconds})\n        os._exit(0)\n    pids.append(pid)\n\
         for pid in pids: os.waitpid(pid, 0)'",
        python()
    )
}

/// The number of `smaps_rollup` reads the worker logged at its end.
fn pss_reads(log: &str) -> u64 {
    log.lines()
        .find_map(|l| l.split("done: ").nth(1)?.split(' ').next()?.parse().ok())
        .unwrap_or_else(|| panic!("no read count in {log}"))
}

#[test]
fn cow_after_fork_is_counted_once() {
    // K1: the status sum (about 240 MB) exceeds the 150 MiB limit, so the
    // worker reads PSS (about 60 MB) before deciding, and does not kill.
    let mut s = Setup::new();
    s.task(1, &cow_fork_script())
        .insert("mem_limit_bytes".into(), json!(150 * MIB));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok, "{}", s.log());
    let (_, _, _, _, peak, _) = done.finished("1-1");
    assert!((50_000_000..150 * MIB).contains(&peak), "peak {peak}");
    assert!(pss_reads(&s.log()) > 0);
}

#[test]
fn slow_pss_read_is_not_a_hang() {
    // R1: each smaps_rollup read takes 1.5 s (as for a process of about
    // 100 GiB). The status sum is over the 150 MiB limit, so the worker asks
    // for PSS and waits for the answer (about 6 s for 4 processes) without
    // excluding anyone or killing on the status sum.
    let mut s = Setup::new();
    s.env("SLS_WORKER_TEST_PSS_DELAY_MS", "1500");
    s.task(1, &cow_fork_script_for(8.0))
        .insert("mem_limit_bytes".into(), json!(150 * MIB));
    let done = s.run();
    done.assert_success();
    let log = s.log();
    assert_eq!(done.outcome("1-1"), Outcome::Ok, "{log}");
    assert!(!log.contains("hangs"), "{log}");
    // At least one PSS read (all 4 processes if the forks were done when
    // the read was requested); no re-reads while the PSS is within the
    // limit (S1).
    assert!(pss_reads(&log) >= 1, "{log}");
}

#[test]
fn real_hog_next_to_cow_task_is_killed_promptly() {
    // S1: a copy-on-write task stays over its status-sum limit but under it
    // by PSS. With 1.5 s per smaps_rollup read, it must not keep the
    // helper busy with back-to-back re-reads: a real hog that starts after
    // the first PSS answer is killed after about one read of its own.
    let mut s = Setup::new();
    s.env("SLS_WORKER_TEST_PSS_DELAY_MS", "1500");
    s.task(1, &cow_fork_script_for(14.0))
        .insert("mem_limit_bytes".into(), json!(150 * MIB));
    s.task(2, &format!("sleep 7; exec {}", hog(80, 30.0)))
        .insert("mem_limit_bytes".into(), json!(48 * MIB));
    let done = s.run();
    done.assert_success();
    let log = s.log();
    assert_eq!(done.outcome("1-1"), Outcome::Ok, "{log}");
    assert_eq!(done.outcome("2-1"), Outcome::MemLimit, "{log}");
    let (_, _, wall, ..) = done.finished("2-1");
    // About 7 s + one 1.5 s read (+ a tick); back-to-back re-reads of the
    // copy-on-write task (6 s per round) would make it about 13.7 s.
    assert!(wall < 11.5, "the hog lived {wall} s\n{log}");
}

#[test]
fn failed_write_marks_output_incomplete() {
    // S3: the first chunk write fails (a test hook): its bytes are in no
    // extent, `output_complete` is false, and the loss is logged.
    let mut s = Setup::new();
    s.env("SLS_WORKER_TEST_FAIL_WRITE", "1");
    s.task(1, "echo a; sleep 0.3; echo b");
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
    let (_, _, out, _, complete) = done.times_and_extents("1-1");
    assert!(!complete);
    assert_eq!(out, [(0, 2)]);
    assert_eq!(s.read_task_file("1-1", "out"), "b\n");
    assert!(
        s.log().contains("1-1: 2 bytes of its output were lost"),
        "{}",
        s.log()
    );
}

#[test]
fn unresolved_daemon_is_killed_at_exit() {
    // S5: a setsid'ed daemon reparented to the worker that no scan saw
    // while the task ran (30 s watchdog) is an untagged orphan at the end
    // and dies.
    let mut s = Setup::new();
    s.worker().insert("watchdog_interval_s".into(), json!(30.0));
    s.task(1, "( setsid sleep 30 & echo $! > daemon )");
    let done = s.run();
    done.assert_success();
    let daemon = read_pid(&s.path("daemon"));
    assert!(
        !alive(daemon),
        "the daemon survived the worker\n{}",
        s.log()
    );
}

#[test]
fn non_dumpable_hog_is_killed() {
    // R2: smaps_rollup of a non-dumpable process is unreadable (EACCES);
    // its status memory counts instead of 0.
    let mut s = Setup::new();
    let script = format!(
        "{} -c 'import ctypes, time\nctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\n\
         x = b\"x\" * (80 * 1000 * 1000)\ntime.sleep(30)'",
        python()
    );
    s.task(1, &script)
        .insert("mem_limit_bytes".into(), json!(48 * MIB));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::MemLimit, "{}", s.log());
}

#[test]
fn every_task_ends_with_a_line_at_the_hard_deadline() {
    // R4: the hard deadline (4 s, a test hook; room for a late start under
    // load) cuts tasks short: one in its
    // time-limit kill delay gets `finished {time_limit}`, a held zombie's
    // task its normal `finished` line, any other `interrupted`.
    let mut s = Setup::new();
    s.env("SLS_WORKER_TEST_HARD_DEADLINE_S", "4");
    s.worker().insert("kill_delay_s".into(), json!(30.0));
    s.task(1, "trap '' TERM; sleep 30")
        .insert("time_limit_s".into(), json!(0.5));
    s.task(2, "sleep 30");
    let held = "trap 'sleep 30' TERM; while :; do sleep 0.1; done";
    s.task(
        3,
        &format!("set -euo pipefail; sh -c \"{held}\"; echo after"),
    )
    .insert("time_limit_s".into(), json!(0.5));
    let done = s.run();
    done.assert_success();
    assert!(done.elapsed < Duration::from_secs(10), "{:?}", done.elapsed);
    assert_eq!(done.outcome("1-1"), Outcome::TimeLimit);
    assert_eq!(done.finished("1-1").1, None);
    assert!(matches!(done.last("2-1"), ManifestLine::Interrupted { .. }));
    assert_eq!(done.outcome("3-1"), Outcome::TimeLimit);
    assert_eq!(done.finished("3-1").1, Some(libc::SIGTERM));
    assert!(matches!(
        done.manifest.lines.last(),
        Some(ManifestLine::WorkerDone { .. })
    ));
}

#[test]
fn multi_process_task_below_its_limit_reads_no_pss() {
    // Q3: the status sum (an upper bound of PSS) stays below the limit, so
    // no smaps_rollup is read (about 9 ms per GiB under the mmap lock).
    let mut s = Setup::new();
    s.task(1, &cow_fork_script())
        .insert("mem_limit_bytes".into(), json!(1024 * MIB));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
    assert_eq!(pss_reads(&s.log()), 0, "{}", s.log());
    // The peak is then the status sum (no PSS sample yet).
    let (_, _, _, _, peak, _) = done.finished("1-1");
    assert!(peak > 150 * MIB, "peak {peak}");
}

#[test]
fn manifest_survives_kill_9() {
    let mut s = Setup::new();
    s.task(1, "sleep 30");
    let running = s.spawn();
    running.wait_started("1-1");
    running.signal(libc::SIGKILL);
    let manifest = running.wait_for("nothing", |_| true);
    assert!(manifest.header.is_some());
    assert!(matches!(
        manifest.lines.as_slice(),
        [ManifestLine::Started { .. }]
    ));
    // A torn last line (a crash in the middle of a write) is ignored.
    let path = s.dir.join("manifest.jsonl");
    let mut bytes = fs::read(&path).unwrap();
    bytes.extend_from_slice(b"{\"event\":\"finished\",\"task_id\":\"1-");
    fs::write(&path, &bytes).unwrap();
    let torn = read_manifest(&s.dir).unwrap();
    assert_eq!(torn.lines, manifest.lines);
    assert_eq!(torn.torn, [3]);
    drop(running);
}

#[test]
fn tombstoned_worker_runs_nothing() {
    let mut s = Setup::new();
    s.task(1, "touch marker");
    s.write_batch("batch.abandoned");
    let mut running = s.spawn_only();
    let status = running.child.take().unwrap().wait().unwrap();
    assert!(status.success());
    assert!(!s.dir.join("manifest.jsonl").exists());
    assert!(!s.path("marker").exists());
    assert!(!s.dir.join("tmp").exists());
    assert!(s.log().contains("tombstoned"));
}

#[test]
fn existing_manifest_or_invalid_batch_runs_nothing() {
    let mut s = Setup::new();
    s.task(1, "touch marker");
    fs::write(s.dir.join("manifest.jsonl"), "old\n").unwrap();
    let mut running = s.spawn();
    let status = running.child.take().unwrap().wait().unwrap();
    assert_eq!(status.code(), Some(1));
    assert_eq!(
        fs::read_to_string(s.dir.join("manifest.jsonl")).unwrap(),
        "old\n"
    );
    assert!(!s.path("marker").exists());
    let s = Setup::new();
    fs::write(s.dir.join("batch.json"), "{\"format\":\"sls-batch\"").unwrap();
    let mut running = s.spawn_only();
    let status = running.child.take().unwrap().wait().unwrap();
    assert_eq!(status.code(), Some(1));
    assert!(!s.dir.join("manifest.jsonl").exists());
}

// ---------------------------------------------------------------------------
// Admission

#[test]
fn parallel_admission_respects_cores_and_memory() {
    // Cores: 2 of 4 tasks at once.
    let mut s = Setup::new();
    s.worker().insert("admission_cores".into(), json!(2));
    for n in 0..4 {
        s.task(n, "sleep 0.3");
    }
    let done = s.run();
    done.assert_success();
    assert_eq!(max_concurrency(&done), 2);
    // Memory: 60 + 60 > 100 MiB, so one at a time; the 30 MiB task skips
    // ahead next to the first.
    let mut s = Setup::new();
    s.worker()
        .insert("admission_mem_bytes".into(), json!(100 * MIB));
    for n in 0..2 {
        s.task(n, "sleep 0.3")
            .insert("admission_mem_bytes".into(), json!(60 * MIB));
    }
    s.task(2, "sleep 0.3")
        .insert("admission_mem_bytes".into(), json!(30 * MIB));
    let done = s.run();
    done.assert_success();
    assert_eq!(max_concurrency(&done), 2);
    let start = |id: &str| match done.lines(id)[0] {
        ManifestLine::Started { at, .. } => *at,
        _ => panic!(),
    };
    let end = |id: &str| match done.last(id) {
        ManifestLine::Finished { at, .. } => *at,
        _ => panic!(),
    };
    assert!(start("2-1") < end("0-1"), "skip-ahead");
    assert!(start("1-1") >= end("0-1"), "memory");
}

#[test]
fn admission_respects_remaining_walltime() {
    // Walltime ends in 100 s, grace 30: 100 − 30 − 60 = 10 s left.
    let mut s = Setup::new();
    s.worker().insert("grace_s".into(), json!(30.0));
    s.worker().insert("term_lead_s".into(), json!(5.0));
    s.env("SLURM_JOB_END_TIME", now_unix() as u64 + 100);
    s.task(0, "true")
        .insert("planned_time_s".into(), json!(20.0));
    s.task(1, "true")
        .insert("planned_time_s".into(), json!(5.0));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.not_started("0-1"), NotStartedReason::Walltime);
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
}

// ---------------------------------------------------------------------------
// Task set-up

#[test]
fn task_runs_in_workdir() {
    let mut s = Setup::new();
    s.task(1, "pwd -P");
    let done = s.run();
    done.assert_success();
    let pwd = s.read_task_file("1-1", "out");
    assert_eq!(Path::new(pwd.trim()), s.wf.canonicalize().unwrap());
}

#[test]
fn prepare_deletes_old_outputs_and_logs() {
    let mut s = Setup::new();
    fs::create_dir_all(s.path("out/d/deep")).unwrap();
    fs::write(s.path("out/d/deep/x"), "old").unwrap();
    fs::write(s.path("out/f"), "old").unwrap();
    fs::create_dir_all(s.path("logs")).unwrap();
    fs::write(s.path("logs/l"), "old\n").unwrap();
    let task = s.task(
        1,
        "test ! -e out/f && test ! -e out/d && test ! -e logs/l && echo new >> logs/l && touch out/f",
    );
    task.insert(
        "outputs".into(),
        json!([{"path": "out/f", "is_directory": false}, {"path": "out/d", "is_directory": true}]),
    );
    task.insert("logs".into(), json!(["logs/l"]));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
    assert_eq!(fs::read_to_string(s.path("logs/l")).unwrap(), "new\n");
}

#[test]
fn worker_never_creates_output_dirs() {
    // Q1: the plugin creates the parent dirs before sbatch; the worker never does.
    let mut s = Setup::new();
    let task = s.task(1, "test ! -e new");
    task.insert(
        "outputs".into(),
        json!([{"path": "new/sub/f", "is_directory": false}]),
    );
    let done = s.run();
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
}

#[test]
fn overhead_measured_separately() {
    let mut s = Setup::new();
    fs::create_dir_all(s.path("big")).unwrap();
    for i in 0..2000 {
        fs::write(s.path(&format!("big/{i}")), "x").unwrap();
    }
    s.task(1, "sleep 0.2").insert(
        "outputs".into(),
        json!([{"path": "big", "is_directory": true}]),
    );
    let done = s.run();
    done.assert_success();
    let (_, _, wall, _, _, overhead) = done.finished("1-1");
    // The prepare time is measured apart from the wall time (K8: only its
    // existence is asserted, not a size that depends on the file system).
    assert!(overhead > 0.0, "overhead {overhead}");
    assert!((0.2..5.2).contains(&wall), "wall {wall}");
    assert!(!s.path("big").exists());
}

#[test]
fn argv0_is_bin_sh() {
    let mut s = Setup::new();
    s.task(1, "echo \"$0\"; shopt -o posix");
    let done = s.run();
    done.assert_success();
    let out = s.read_task_file("1-1", "out");
    let mut lines = out.lines();
    assert_eq!(lines.next(), Some("/bin/sh"));
    assert!(lines.next().unwrap().ends_with("on"), "{out}");
}

#[test]
fn pipefail_failure_is_detected() {
    let mut s = Setup::new();
    s.task(1, "set -euo pipefail; false | cat; echo after");
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Error);
    assert_eq!(done.finished("1-1").0, Some(1));
    assert_eq!(s.read_task_file("1-1", "out"), "");
}

#[test]
fn long_command_goes_to_script_file() {
    let mut s = Setup::new();
    let long = "x".repeat(200_000);
    let script = s.dir.with_file_name("task.sh");
    fs::write(
        &script,
        format!("set -euo pipefail; v={long}; echo ${{#v}}\n"),
    )
    .unwrap();
    let task = s.task(1, "");
    task.remove("args");
    task.insert("script_file".into(), json!(script.to_str().unwrap()));
    let done = s.run();
    done.assert_success();
    assert_eq!(s.read_task_file("1-1", "out"), "200000\n");
}

#[test]
fn environment_set_unset_prepend() {
    let mut s = Setup::new();
    s.env("SLS_TEST_UNSET_ME", "1");
    s.env("SLS_TEST_SEARCH", "/old/a:/old/b");
    let task = s.task(
        1,
        "echo \"$A|${SLS_TEST_UNSET_ME-unset}|$SLS_TEST_SEARCH|$SLS_TEST_NEW|$SLS_TASK_ID\"",
    );
    task.insert("env_set".into(), json!({"A": "literal $PATH"}));
    task.insert("env_unset".into(), json!(["SLS_TEST_UNSET_ME"]));
    task.insert(
        "env_prepend".into(),
        json!({"SLS_TEST_SEARCH": "/env/bin", "SLS_TEST_NEW": "/new/bin"}),
    );
    let done = s.run();
    done.assert_success();
    assert_eq!(
        s.read_task_file("1-1", "out"),
        "literal $PATH|unset|/env/bin:/old/a:/old/b|/new/bin|1-1\n"
    );
}

#[test]
fn no_tmp_use() {
    let mut s = Setup::new();
    s.task(
        1,
        "echo \"$TMPDIR|$TMP|$TEMP|$TEMPDIR\"; touch \"$TMPDIR/f\"; mkdir \"$TMPDIR/d\"",
    );
    let done = s.run();
    done.assert_success();
    let tmp = s.dir.join("tmp");
    let t = tmp.to_str().unwrap();
    assert_eq!(s.read_task_file("1-1", "out"), format!("{t}|{t}|{t}|{t}\n"));
    // worker_tmp_emptied_at_exit
    assert!(tmp.is_dir());
    assert_eq!(fs::read_dir(&tmp).unwrap().count(), 0);
}

#[test]
fn per_task_tmpdir_setting() {
    let mut s = Setup::new();
    s.worker().insert("per_task_tmpdir".into(), json!(true));
    s.task(
        1,
        "echo \"$TMPDIR\"; test -d \"$TMPDIR\" && touch \"$TMPDIR/f\"; sleep 0.2",
    );
    s.task(
        2,
        "echo \"$TMPDIR\"; test -d \"$TMPDIR\" && touch \"$TMPDIR/f\"; sleep 0.2",
    );
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
    for id in ["1-1", "2-1"] {
        assert_eq!(
            s.read_task_file(id, "out").trim(),
            s.dir.join("tmp").join(id).to_str().unwrap()
        );
    }
    assert_eq!(fs::read_dir(s.dir.join("tmp")).unwrap().count(), 0);
}

#[test]
fn child_stdout_is_blocking() {
    let mut s = Setup::new();
    s.task(
        1,
        "grep '^flags' /proc/$$/fdinfo/1 /proc/$$/fdinfo/2 | cut -f2; readlink /proc/$$/fd/0; grep SigBlk /proc/self/status | cut -f2",
    );
    let done = s.run();
    done.assert_success();
    let out = s.read_task_file("1-1", "out");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 4, "{out}");
    for flags in &lines[..2] {
        let flags = u32::from_str_radix(flags.trim(), 8).unwrap();
        assert_eq!(
            flags & libc::O_NONBLOCK as u32,
            0,
            "stdout/stderr must block"
        );
    }
    assert_eq!(lines[2], "/dev/null");
    assert_eq!(
        u64::from_str_radix(lines[3].trim(), 16).unwrap(),
        0,
        "signal mask"
    );
}

#[test]
fn oom_score_adj_raised_for_tasks() {
    let mut s = Setup::new();
    s.task(1, "cat /proc/self/oom_score_adj");
    let done = s.run();
    done.assert_success();
    let own: i32 = fs::read_to_string("/proc/self/oom_score_adj")
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_eq!(
        s.read_task_file("1-1", "out").trim(),
        (own + 500).min(1000).to_string()
    );
}

// ---------------------------------------------------------------------------
// Output

#[test]
fn high_output_task_with_slow_writes() {
    // 100 MB as fast as possible, a 256 KiB buffer and a writer that sleeps
    // 1 ms per write: the task must block (not fail with EAGAIN) and the
    // worker must buffer at most its bound.
    let mut s = Setup::new();
    s.worker()
        .insert("io_buffer_bytes".into(), json!(256 * 1024));
    s.env("SLS_WORKER_TEST_WRITE_DELAY_MS", "1");
    s.task(1, "head -c 100000000 /dev/zero; echo done >&2");
    let done = s.run();
    done.assert_success();
    assert_eq!(
        done.outcome("1-1"),
        Outcome::Ok,
        "{}",
        s.read_task_file("1-1", "err")
    );
    assert_eq!(
        fs::metadata(s.dir.join("output.out")).unwrap().len(),
        100_000_000
    );
    assert_eq!(done.times_and_extents("1-1").2, [(0, 100_000_000)]);
    assert_eq!(s.read_task_file("1-1", "err"), "done\n");
    let (_, _, wall, _, _, _) = done.finished("1-1");
    assert!(wall >= 1.0, "the task was not slowed down: {wall} s");
    let log = s.log();
    let buffered: usize = log
        .lines()
        .find_map(|l| l.split("at most ").nth(1)?.split(' ').next()?.parse().ok())
        .unwrap_or_else(|| panic!("no buffer statistics in {log}"));
    assert!(buffered <= 2 * 256 * 1024, "buffered {buffered}");
    assert!(log.contains(", 0 write errors"));
}

// ---------------------------------------------------------------------------
// Limits

#[test]
fn slow_writer_does_not_spin_the_worker() {
    // Q1: after the task ends, its last 3 MiB take the writer about 4 s
    // (80 ms per 64 KiB). The `finished` line waits for them without the
    // main loop spinning: the worker's own CPU time stays small.
    let mut s = Setup::new();
    s.worker().insert("io_buffer_bytes".into(), json!(4 * MIB));
    s.worker().insert("watchdog_interval_s".into(), json!(0.5));
    s.env("SLS_WORKER_TEST_WRITE_DELAY_MS", "80");
    s.task(1, "head -c 3145728 /dev/zero");
    let done = s.run();
    done.assert_success();
    assert_eq!(done.times_and_extents("1-1").2, [(0, 3 * MIB)]);
    let log = s.log();
    let cpu: f64 = log
        .lines()
        .find_map(|l| {
            l.split("worker CPU ")
                .nth(1)?
                .split(' ')
                .next()?
                .parse()
                .ok()
        })
        .unwrap_or_else(|| panic!("no CPU time in {log}"));
    assert!(done.elapsed > Duration::from_secs(3), "{:?}", done.elapsed);
    assert!(cpu < 1.0, "the worker used {cpu} s of CPU\n{log}");
}

#[test]
fn sigterm_with_slow_writer_stays_in_budget() {
    // Q2: a task being killed for its time limit, 3 MiB of output for a
    // writer that needs about 10 s, and a SIGTERM: the worker SIGKILLs the
    // task after sigterm_wait_s (1 s) and ends within its fixed cleanup
    // budget (6 s) instead of waiting for the writer.
    let mut s = Setup::new();
    s.worker().insert("io_buffer_bytes".into(), json!(4 * MIB));
    s.worker().insert("kill_delay_s".into(), json!(30.0));
    s.worker().insert("sigterm_wait_s".into(), json!(1.0));
    s.env("SLS_WORKER_TEST_WRITE_DELAY_MS", "200");
    s.task(1, "trap '' TERM; head -c 3145728 /dev/zero; sleep 30")
        .insert("time_limit_s".into(), json!(0.3));
    let running = s.spawn();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !s.log().contains("time limit reached") {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(20));
    }
    let sent = Instant::now();
    running.signal(libc::SIGTERM);
    let done = running.wait(Duration::from_secs(60));
    let took = sent.elapsed();
    done.assert_success();
    assert!(took < Duration::from_secs(10), "{took:?}\n{}", s.log());
    // The task keeps its own outcome; its line comes after worker_done
    // (K6), with the output counted so far (a lower bound).
    assert_eq!(done.outcome("1-1"), Outcome::TimeLimit);
    assert!(done.manifest.lines.iter().any(|l| matches!(
        l,
        ManifestLine::WorkerDone {
            reason: WorkerDoneReason::Sigterm,
            ..
        }
    )));
    // Written before the writer caught up: not complete, the extents
    // listed are exact.
    let (_, _, out, _, complete) = done.times_and_extents("1-1");
    assert!(!complete);
    assert!(out.iter().map(|e| e.1).sum::<u64>() < 3 * MIB);
    // A failed task: its per-task files hold the listed extents.
    let listed: u64 = out.iter().map(|e| e.1).sum();
    let copied = fs::metadata(s.task_file("1-1", "out")).unwrap().len();
    assert_eq!(copied, listed);
}

#[test]
fn time_limit_kills_only_that_task() {
    let mut s = Setup::new();
    s.worker().insert("kill_delay_s".into(), json!(0.5));
    s.task(1, "sleep 30")
        .insert("time_limit_s".into(), json!(0.5));
    s.task(2, "sleep 1.5");
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::TimeLimit);
    assert_eq!(done.finished("1-1").1, Some(libc::SIGTERM));
    assert_eq!(done.outcome("2-1"), Outcome::Ok);
}

#[test]
fn time_limit_term_then_kill() {
    let mut s = Setup::new();
    s.worker().insert("kill_delay_s".into(), json!(0.5));
    s.task(1, "trap '' TERM; sleep 30")
        .insert("time_limit_s".into(), json!(0.5));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::TimeLimit);
    let (_, signal, wall, ..) = done.finished("1-1");
    assert_eq!(signal, Some(libc::SIGKILL));
    assert!((0.95..5.0).contains(&wall), "wall {wall}");
}

#[test]
fn kill_delay_gives_shell_children_grace() {
    // K2: bash dies at once on the time limit's SIGTERM; the program under
    // it handles SIGTERM, cleans up for 1 s and exits. The worker keeps the
    // main process as a zombie, so the group is not SIGKILLed before the
    // kill delay (5 s) is over.
    let mut s = Setup::new();
    s.worker().insert("kill_delay_s".into(), json!(5.0));
    let child = "trap 'sleep 1; echo cleaned > cleanup; exit 0' TERM; while :; do sleep 0.1; done";
    let task = s.task(
        1,
        &format!("set -euo pipefail; sh -c \"{child}\"; echo after"),
    );
    task.insert("time_limit_s".into(), json!(2.0));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::TimeLimit);
    assert_eq!(fs::read_to_string(s.path("cleanup")).unwrap(), "cleaned\n");
    let (_, signal, wall, ..) = done.finished("1-1");
    assert_eq!(signal, Some(libc::SIGTERM), "bash died of the SIGTERM");
    assert!((2.9..6.9).contains(&wall), "wall {wall}");
}

#[test]
fn time_limited_task_keeps_its_outcome_on_sigterm() {
    // K6: a task already being killed for its time limit when the worker
    // gets SIGTERM keeps `time_limit` instead of `interrupted`.
    let mut s = Setup::new();
    s.worker().insert("kill_delay_s".into(), json!(30.0));
    s.worker().insert("sigterm_wait_s".into(), json!(0.5));
    s.task(1, "trap '' TERM; sleep 30")
        .insert("time_limit_s".into(), json!(0.3));
    let running = s.spawn();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !s.log().contains("time limit reached") {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(20));
    }
    running.signal(libc::SIGTERM);
    let done = running.wait(Duration::from_secs(30));
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::TimeLimit);
    assert_eq!(done.finished("1-1").1, Some(libc::SIGKILL));
}

#[test]
fn nofile_limit_is_restored_for_tasks() {
    // K3: the worker raises its own soft limit; the task gets the original.
    let mut s = Setup::new();
    s.task(1, "ulimit -Sn");
    let done = s.run();
    done.assert_success();
    // SAFETY: valid out-pointer.
    let soft = unsafe {
        let mut limit: libc::rlimit = std::mem::zeroed();
        assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit), 0);
        limit.rlim_cur
    };
    assert_eq!(s.read_task_file("1-1", "out").trim(), soft.to_string());
}

#[test]
fn missing_executable_is_an_error() {
    let mut s = Setup::new();
    s.task(1, "true")
        .insert("executable".into(), json!("/nonexistent/sh"));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Error);
    assert_eq!(done.finished("1-1").0, None);
    let err = s.per_task_file("1-1", "err").unwrap();
    assert!(err.contains("cannot start /nonexistent/sh"), "{err}");
    assert_eq!(s.per_task_file("1-1", "out").as_deref(), Some(""));
    let (_, _, out, err, complete) = done.times_and_extents("1-1");
    assert!(out.is_empty() && err.is_empty() && complete);
}

#[test]
fn leftover_pids_killed() {
    let mut s = Setup::new();
    s.worker().insert("admission_cores".into(), json!(1));
    s.task(
        1,
        "sleep 30 & echo $! > p1; setsid sleep 30 & echo $! > p2; ( sleep 30 & echo $! > p3 ); exit 0",
    );
    // Starts only after the first task ended (one core); the leftovers must
    // be gone (dead or reaped zombies) within a few watchdog ticks.
    s.task(
        2,
        "for i in $(seq 50); do alive=; for p in $(cat p1 p2 p3); do \
           if [ -e /proc/$p ] && ! grep -q '^[0-9]* (.*) Z' /proc/$p/stat; then alive=\"$alive $p\"; fi; \
         done; [ -z \"$alive\" ] && exit 0; sleep 0.1; done; echo alive$alive",
    );
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
    assert_eq!(done.outcome("2-1"), Outcome::Ok);
    assert_eq!(
        s.read_task_file("2-1", "out"),
        "",
        "leftovers survived the task"
    );
}

#[test]
fn memory_watchdog_kills_only_the_hog() {
    let mut s = Setup::new();
    s.task(1, &hog(80, 30.0))
        .insert("mem_limit_bytes".into(), json!(48 * MIB));
    s.task(2, "sleep 1");
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::MemLimit);
    let (_, signal, wall, _, peak, _) = done.finished("1-1");
    assert_eq!(signal, Some(libc::SIGKILL));
    assert!(wall < 10.0);
    assert!(peak > 50_000_000, "peak {peak}");
    assert_eq!(done.outcome("2-1"), Outcome::Ok);
}

#[test]
fn forking_hog_is_caught() {
    // Three children of 25 MB each: every one is below the 50 MB limit,
    // their sum is not. All of them die.
    let mut s = Setup::new();
    let script = format!(
        "for i in 1 2 3; do {} & echo $! >> pids; done; wait",
        hog(25, 30.0)
    );
    s.task(1, &script)
        .insert("mem_limit_bytes".into(), json!(48 * MIB));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::MemLimit);
    for pid in fs::read_to_string(s.path("pids")).unwrap().lines() {
        assert!(!alive(pid.parse().unwrap()), "{pid} survived");
    }
}

#[test]
fn setsid_and_double_fork_are_tracked() {
    // A setsid'ed child (other session and process group, same parent) and
    // a double-forked one (reparented to the worker, found by its
    // SLS_TASK_ID) together exceed the limit; the shell itself is tiny.
    let mut s = Setup::new();
    let script = format!(
        "setsid {} & ( {} & ) & wait $!; sleep 30",
        hog_with_pidfile(30, 30.0, "p1"),
        hog_with_pidfile(30, 30.0, "p2"),
    );
    s.task(1, &script)
        .insert("mem_limit_bytes".into(), json!(48 * MIB));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::MemLimit);
    assert!(!alive(read_pid(&s.path("p1"))));
    assert!(!alive(read_pid(&s.path("p2"))));
}

#[test]
fn untagged_orphan_counts_as_worker_memory() {
    // Task 1 leaves a 60 MB process without SLS_TASK_ID (env -i) that is
    // reparented to the worker. It is not the task's (no mem_limit at
    // 50 MB), but it takes 60 of the 100 MiB admission memory: task 2
    // (60 MiB) can then never start, task 3 (30 MiB) can. The orphan is
    // killed at exit.
    //
    // A process first seen while it is still a descendant of the task
    // belongs to the task for good (by parent), so the first scan after the
    // task's start must come after the reparenting: the scans run at start
    // (before the task) and every 2 s, and task 1 ends after 2.5 s, so the
    // scan at 2 s (or a late one, before the next admission) sees it.
    let mut s = Setup::new();
    s.worker().insert("watchdog_interval_s".into(), json!(2.0));
    s.worker().insert("admission_cores".into(), json!(1));
    s.worker()
        .insert("admission_mem_bytes".into(), json!(100 * MIB));
    let script = format!(
        "( setsid env -i {} & echo $! > orphan ); sleep 2.5",
        hog(60, 30.0)
    );
    let t = s.task(1, &script);
    t.insert("admission_mem_bytes".into(), json!(30 * MIB));
    t.insert("mem_limit_bytes".into(), json!(48 * MIB));
    s.task(2, "true")
        .insert("admission_mem_bytes".into(), json!(60 * MIB));
    s.task(3, "true")
        .insert("admission_mem_bytes".into(), json!(30 * MIB));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
    assert_eq!(done.not_started("2-1"), NotStartedReason::DoesNotFit);
    assert_eq!(done.outcome("3-1"), Outcome::Ok);
    let orphan = read_pid(&s.path("orphan"));
    assert!(!alive(orphan), "the orphan survived the worker");
    let log = s.log();
    assert!(
        log.contains(&format!("untagged orphan process {orphan}")),
        "{log}"
    );
}

// ---------------------------------------------------------------------------
// Outcome classification

#[test]
fn oom_classification_with_injected_memory_events() {
    let mut s = Setup::new();
    let events = s.dir.with_file_name("memory.events");
    fs::write(&events, "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n").unwrap();
    s.worker()
        .insert("memory_events_path".into(), json!(events.to_str().unwrap()));
    s.worker().insert("admission_cores".into(), json!(1));
    let ev = events.to_str().unwrap();
    // The counter rises and the task dies of SIGKILL: oom_killed.
    s.task(
        1,
        &format!("printf 'oom 1\\noom_kill 1\\n' > {ev}; kill -9 $$"),
    );
    // SIGKILL without a rise: error_sigkill.
    s.task(2, "kill -9 $$");
    // A rise with an ordinary failure: error.
    s.task(3, &format!("printf 'oom_kill 2\\n' > {ev}; exit 3"));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::OomKilled);
    assert_eq!(done.finished("1-1").1, Some(libc::SIGKILL));
    assert_eq!(done.outcome("2-1"), Outcome::ErrorSigkill);
    assert_eq!(done.outcome("3-1"), Outcome::Error);
}

#[test]
fn pipeline_exit_137_is_oom() {
    let mut s = Setup::new();
    let events = s.dir.with_file_name("memory.events");
    fs::write(&events, "oom_kill 0\n").unwrap();
    s.worker()
        .insert("memory_events_path".into(), json!(events.to_str().unwrap()));
    s.worker().insert("admission_cores".into(), json!(1));
    let ev = events.to_str().unwrap();
    // A pipeline member is killed (by "the kernel") while the counter rises.
    s.task(
        1,
        &format!("set -o pipefail; bash -c 'printf \"oom_kill 1\\n\" > {ev}; kill -9 $$' | cat"),
    );
    s.task(2, "set -o pipefail; bash -c 'kill -9 $$' | cat");
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::OomKilled);
    assert_eq!(done.finished("1-1").0, Some(137));
    assert_eq!(done.outcome("2-1"), Outcome::ErrorSigkill);
    assert_eq!(done.finished("2-1").0, Some(137));
}

// ---------------------------------------------------------------------------
// Signals

#[test]
fn early_usr1_only_stops_admission() {
    let mut s = Setup::new();
    s.worker().insert("admission_cores".into(), json!(1));
    s.task(1, "sleep 0.8; echo done");
    s.task(2, "echo never");
    let running = s.spawn();
    running.wait_started("1-1");
    running.signal(libc::SIGUSR1);
    let done = running.wait(Duration::from_secs(30));
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok);
    assert_eq!(s.read_task_file("1-1", "out"), "done\n");
    assert_eq!(done.not_started("2-1"), NotStartedReason::Stopping);
    assert!(!s.task_file("2-1", "out").exists());
    assert_eq!(done.worker_done(), WorkerDoneReason::Completed);
}

#[test]
fn term_lead_interrupts_running_tasks() {
    // The walltime ends 70 s after the (whole) second of the start; with a
    // term lead of 65 s the worker interrupts its tasks 4–5 s after start
    // (room for a late start under load).
    // deadline_from_slurm_job_end_time: only SLURM_JOB_END_TIME sets it.
    let mut s = Setup::new();
    s.worker().insert("admission_cores".into(), json!(2));
    s.worker().insert("term_lead_s".into(), json!(65.0));
    s.worker()
        .insert("term_lead_kill_delay_s".into(), json!(0.5));
    s.env("SLURM_JOB_END_TIME", now_unix() as u64 + 70);
    s.env("SLURM_JOB_START_TIME", now_unix() as u64 - 3000);
    s.task(1, "sleep 30");
    s.task(2, "trap '' TERM; sleep 30; echo $$ > p2");
    s.task(3, "echo never");
    let done = s.run();
    done.assert_success();
    assert!(done.elapsed < Duration::from_secs(15), "{:?}", done.elapsed);
    assert_eq!(done.outcome("1-1"), Outcome::Interrupted);
    assert!(matches!(done.last("1-1"), ManifestLine::Interrupted { .. }));
    assert!(matches!(done.last("2-1"), ManifestLine::Interrupted { .. }));
    assert_eq!(done.not_started("3-1"), NotStartedReason::Stopping);
    assert_eq!(done.worker_done(), WorkerDoneReason::TermLead);
    assert!(!s.path("p2").exists());
    let log = s.log();
    assert!(
        log.contains("tasks still running after the term lead: SIGKILL"),
        "{log}"
    );
}

#[test]
fn sigterm_records_interrupted_and_exits() {
    // Slurm's end: SIGTERM to every process of the job, SIGKILL after
    // KillWait (30 s; scaled to 6 s here, with room for a loaded machine).
    // The worker waits sigterm_wait_s (1 s) for its tasks, then SIGKILLs
    // them and exits well before KillWait.
    let mut s = Setup::new();
    s.worker().insert("sigterm_wait_s".into(), json!(1.0));
    s.task(1, "sleep 30");
    s.task(2, "trap '' TERM; touch ready; sleep 30");
    s.task(3, "trap '' TERM; sleep 30")
        .insert("threads".into(), json!(4));
    let running = s.spawn();
    let manifest = running.wait_for("both started, the trap set", |m| {
        m.lines
            .iter()
            .filter(|l| matches!(l, ManifestLine::Started { .. }))
            .count()
            == 2
            && s.path("ready").exists()
    });
    let sent = Instant::now();
    let mut pids = Vec::new();
    for line in &manifest.lines {
        if let ManifestLine::Started { pid, .. } = line {
            pids.push(*pid as i32);
            kill(-(*pid as i32), libc::SIGTERM);
        }
    }
    running.signal(libc::SIGTERM);
    let done = running.wait(Duration::from_secs(30));
    assert!(
        sent.elapsed() < Duration::from_secs(6),
        "{:?}",
        sent.elapsed()
    );
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Interrupted);
    assert!(
        matches!(done.last("2-1"), ManifestLine::Interrupted { .. }),
        "{:#?}\n{}",
        done.manifest.lines,
        s.log()
    );
    assert_eq!(done.not_started("3-1"), NotStartedReason::Stopping);
    assert_eq!(done.worker_done(), WorkerDoneReason::Sigterm);
    // Interrupted tasks count as failed: their per-task files exist.
    for id in ["1-1", "2-1"] {
        assert!(
            s.task_file(id, "out").exists() && s.task_file(id, "err").exists(),
            "{id}"
        );
    }
    assert!(!s.task_file("3-1", "out").exists());
    for pid in pids {
        assert!(!alive(pid));
    }
}

#[test]
fn exit_143_before_worker_sigterm_is_interrupted() {
    // A task that fails just before the worker's SIGTERM (Slurm signalled
    // it first) is interrupted; one that failed earlier than 2 s stays an
    // error. (4 s apart, so a loaded machine cannot bring them within 2 s.)
    let mut s = Setup::new();
    s.task(1, "exit 1");
    s.task(2, "sleep 4; exit 143");
    s.task(3, "sleep 30");
    let running = s.spawn();
    running.wait_for("2-1 finished", |m| {
        m.lines.iter().any(
            |l| matches!(l, ManifestLine::Finished { task_id, .. } if task_id.as_str() == "2-1"),
        )
    });
    running.signal(libc::SIGTERM);
    let done = running.wait(Duration::from_secs(30));
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Error);
    assert_eq!(done.lines("1-1").len(), 2);
    let two = done.lines("2-1");
    assert!(matches!(
        two[1],
        ManifestLine::Finished {
            outcome: Outcome::Error,
            ..
        }
    ));
    assert!(matches!(
        two[2],
        ManifestLine::Finished {
            outcome: Outcome::Interrupted,
            exit_code: Some(143),
            ..
        }
    ));
    assert_eq!(done.outcome("3-1"), Outcome::Interrupted);
    assert_eq!(done.worker_done(), WorkerDoneReason::Sigterm);
}

// ---------------------------------------------------------------------------
// Throughput

#[test]
fn many_short_tasks_all_finish() {
    // No exit is lost (coalesced SIGCHLDs), every task gets its own files.
    let mut s = Setup::new();
    for n in 0..300 {
        s.task(n, "echo $SLS_TASK_ID");
    }
    let done = s.run();
    done.assert_success();
    for n in 0..300 {
        let id = format!("{n}-1");
        assert_eq!(done.outcome(&id), Outcome::Ok);
        assert_eq!(s.read_task_file(&id, "out"), format!("{id}\n"));
    }
    assert!(done.elapsed < Duration::from_secs(30), "{:?}", done.elapsed);
}

// ---------------------------------------------------------------------------
// In-worker retries (Q9, plan §3.3 step 8a)

/// Enables in-worker retries: the worker's caps and the task's declared
/// values (far above, so no hit is counted).
fn enable_retries(s: &mut Setup) {
    s.worker().insert(
        "retry".into(),
        json!({"time_cap_s": 40_000.0, "mem_cap_bytes": 100 * 1024 * MIB}),
    );
}

fn task_retry() -> Value {
    json!({"declared_time_s": 3600.0, "declared_mem_bytes": 100 * 1024 * MIB})
}

/// A `retried` line: (attempt, time limit, memory limit, admission memory).
type RetriedLimits = (u32, f64, u64, u64);

/// The outcome of each attempt and the `retried` lines' limits.
fn attempts(done: &Done, task_id: &str) -> (Vec<Outcome>, Vec<RetriedLimits>) {
    let mut outcomes = Vec::new();
    let mut retried = Vec::new();
    for line in done.lines(task_id) {
        match line {
            ManifestLine::Finished { outcome, .. } => outcomes.push(*outcome),
            ManifestLine::Retried {
                attempt,
                time_limit_s,
                mem_limit_bytes,
                admission_mem_bytes,
                ..
            } => retried.push((
                *attempt,
                *time_limit_s,
                *mem_limit_bytes,
                *admission_mem_bytes,
            )),
            _ => {}
        }
    }
    (outcomes, retried)
}

fn start_times(done: &Done, task_id: &str) -> Vec<f64> {
    done.lines(task_id)
        .iter()
        .filter_map(|l| match l {
            ManifestLine::Started { at, .. } => Some(*at),
            _ => None,
        })
        .collect()
}

fn end_time(done: &Done, task_id: &str) -> f64 {
    match done.last(task_id) {
        ManifestLine::Finished { at, .. } => *at,
        other => panic!("{task_id}: not finished: {other:?}"),
    }
}

#[test]
fn time_limit_hit_is_retried_in_the_worker_with_the_limit_doubled() {
    let mut s = Setup::new();
    enable_retries(&mut s);
    s.worker().insert("kill_delay_s".into(), json!(0.5));
    let t = s.task(1, "sleep 3; echo done");
    t.insert("time_limit_s".into(), json!(0.5));
    t.insert("retry".into(), task_retry());
    let done = s.run();
    done.assert_success();
    let (outcomes, retried) = attempts(&done, "1-1");
    assert_eq!(
        outcomes,
        [Outcome::TimeLimit, Outcome::TimeLimit, Outcome::Ok],
        "{:#?}",
        done.lines("1-1")
    );
    assert_eq!(retried.len(), 2);
    assert_eq!((retried[0].0, retried[1].0), (2, 3));
    // 2 × max(limit, wall, 1 s): each at least double the one before.
    assert_eq!(retried[0].1, 2.0, "{retried:?}");
    assert!(retried[1].1 >= 2.0 * retried[0].1, "{retried:?}");
    assert_eq!(retried[0].2, 1024 * MIB, "memory unchanged");
    assert_eq!(s.read_task_file("1-1", "out"), "done\n");
    assert!(s.log().contains("retried in this worker (attempt 3)"));
}

#[test]
fn memory_limit_hit_is_retried_in_the_worker_with_the_limit_doubled() {
    let mut s = Setup::new();
    enable_retries(&mut s);
    let t = s.task(1, &hog(100, 0.5));
    t.insert("mem_limit_bytes".into(), json!(32 * MIB));
    t.insert("admission_mem_bytes".into(), json!(32 * MIB));
    t.insert("retry".into(), task_retry());
    let done = s.run();
    done.assert_success();
    let (outcomes, retried) = attempts(&done, "1-1");
    assert_eq!(
        outcomes.last(),
        Some(&Outcome::Ok),
        "{:#?}",
        done.lines("1-1")
    );
    assert!(outcomes[..outcomes.len() - 1]
        .iter()
        .all(|o| *o == Outcome::MemLimit));
    assert_eq!(retried.len(), outcomes.len() - 1);
    let mut before = 32 * MIB;
    for (_, time, mem, admission) in &retried {
        assert!(*mem >= 2 * before, "{retried:?}");
        assert_eq!(*admission, *mem, "admission follows the limit");
        assert_eq!(*time, 60.0, "time unchanged");
        before = *mem;
    }
}

#[test]
fn memory_retry_that_does_not_fit_the_worker_is_left_to_the_plugin() {
    let mut s = Setup::new();
    enable_retries(&mut s);
    // 2 × 32 MiB or more never fits 48 MiB of admission memory.
    s.worker()
        .insert("admission_mem_bytes".into(), json!(48 * MIB));
    let t = s.task(1, &hog(100, 0.5));
    t.insert("mem_limit_bytes".into(), json!(32 * MIB));
    t.insert("admission_mem_bytes".into(), json!(32 * MIB));
    t.insert("retry".into(), task_retry());
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::MemLimit);
    assert!(attempts(&done, "1-1").1.is_empty());
    assert!(s.log().contains("does not fit the worker"), "{}", s.log());
}

#[test]
fn time_retry_that_does_not_fit_the_walltime_is_left_to_the_plugin() {
    // Walltime ends in 93 s, grace 30: 93 − 30 − 60 = 3 s of budget; the
    // doubled limit (≥ 2 × 1.6 s) does not fit.
    let mut s = Setup::new();
    enable_retries(&mut s);
    s.worker().insert("grace_s".into(), json!(30.0));
    s.worker().insert("term_lead_s".into(), json!(5.0));
    s.worker().insert("kill_delay_s".into(), json!(0.5));
    s.env("SLURM_JOB_END_TIME", now_unix() as u64 + 93);
    let t = s.task(1, "sleep 5");
    t.insert("time_limit_s".into(), json!(1.6));
    t.insert("retry".into(), task_retry());
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::TimeLimit);
    assert!(attempts(&done, "1-1").1.is_empty());
    assert!(s.log().contains("remaining walltime"), "{}", s.log());
}

#[test]
fn no_retry_without_the_batch_settings_or_after_a_kernel_oom_kill() {
    let mut s = Setup::new();
    let events = s.dir.with_file_name("memory.events");
    fs::write(&events, "oom_kill 0\n").unwrap();
    s.worker()
        .insert("memory_events_path".into(), json!(events.to_str().unwrap()));
    enable_retries(&mut s);
    s.worker().insert("admission_cores".into(), json!(1));
    s.worker().insert("kill_delay_s".into(), json!(0.5));
    let ev = events.to_str().unwrap();
    // A kernel OOM kill: back to the plugin (it doubles the memory).
    s.task(1, &format!("printf 'oom_kill 1\\n' > {ev}; kill -9 $$"))
        .insert("retry".into(), task_retry());
    // A time limit hit of a task without `retry` (a rule that renders
    // {resources}): back to the plugin, which passes it to Snakemake.
    s.task(2, "sleep 5")
        .insert("time_limit_s".into(), json!(0.3));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::OomKilled);
    assert_eq!(done.outcome("2-1"), Outcome::TimeLimit);
    assert!(attempts(&done, "1-1").1.is_empty());
    assert!(attempts(&done, "2-1").1.is_empty());
}

#[test]
fn memory_retry_waits_for_the_memory_of_the_tasks_next_to_it() {
    // 300 MiB of admission memory: the retry of task 1 (2 × its ~104 MiB
    // peak) does not fit next to task 2 (150 MiB) and starts only after it.
    let mut s = Setup::new();
    enable_retries(&mut s);
    s.worker()
        .insert("admission_mem_bytes".into(), json!(300 * MIB));
    let t = s.task(1, &hog(100, 0.3));
    t.insert("mem_limit_bytes".into(), json!(48 * MIB));
    t.insert("admission_mem_bytes".into(), json!(48 * MIB));
    t.insert("retry".into(), task_retry());
    let t = s.task(2, "sleep 3");
    t.insert("mem_limit_bytes".into(), json!(150 * MIB));
    t.insert("admission_mem_bytes".into(), json!(150 * MIB));
    let done = s.run();
    done.assert_success();
    assert_eq!(done.outcome("1-1"), Outcome::Ok, "{:#?}", done.lines("1-1"));
    assert_eq!(done.outcome("2-1"), Outcome::Ok);
    let starts = start_times(&done, "1-1");
    assert!(starts.len() >= 2);
    assert!(
        starts[1] >= end_time(&done, "2-1"),
        "the retry started at {} before task 2 ended at {}",
        starts[1],
        end_time(&done, "2-1")
    );
}

#[test]
fn counted_retries_stop_at_the_task_budget() {
    // Declared runtime 0.3 s and one counted retry left: the first hit (at
    // 0.3 s, the declared value) is retried, the second goes back.
    let mut s = Setup::new();
    enable_retries(&mut s);
    s.worker().insert("kill_delay_s".into(), json!(0.5));
    let t = s.task(1, "sleep 5");
    t.insert("time_limit_s".into(), json!(0.3));
    t.insert(
        "retry".into(),
        json!({"declared_time_s": 0.3, "declared_mem_bytes": MIB, "time_retries_left": 1}),
    );
    let done = s.run();
    done.assert_success();
    let (outcomes, retried) = attempts(&done, "1-1");
    assert_eq!(outcomes, [Outcome::TimeLimit, Outcome::TimeLimit]);
    assert_eq!(retried.len(), 1);
    assert!(s.log().contains("max_limit_retries"), "{}", s.log());
}
