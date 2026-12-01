//! `plan --serve` (plan §1.2, §3.5): the prediction and packing co-process
//! of the plugin, JSON lines on stdin/stdout.
//!
//! Threads:
//! - **main**: owns all state (the held set in [`sls_pack::Planner`], the
//!   [`sls_predict::Predictor`]) and handles one event at a time: request
//!   lines, history loaded, fit finished. It never waits for a fit, so a
//!   `pack` is answered with the models installed at that moment.
//! - **reader**: reads stdin lines; EOF ends the server.
//! - **loader** (not with `--no-history`): for each rule seen for the first
//!   time, restores `history/<rule>/model.json` (predictions until the first
//!   fit), then reads and indexes the rule's history (run files named by
//!   `runs/active.jsonl`, then `compacted.json`); also writes `model.json`
//!   after each fit (write + rename).
//! - **fitter**: runs fits one at a time. A rule is fitted once its history
//!   is read, and refitted after `observe` brought new data, at most every
//!   max(10 s, 2 × its last fit time) [plan choice: bounds the CPU use on
//!   the login node; `observe` already updates the version calibration at
//!   once].
//!
//! With `--no-history` there are no reads, writes or fits: cold-start
//! predictions only, and rule 5 (calibration) is off since it could not
//! improve them.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sls_pack::{CalibrationOracle, GroupKey, Planner};
use sls_predict::store::read_rule_history;
use sls_predict::{
    FitJob, FitOptions, FitResult, HistoryData, PredictSettings, Predictor, RuleModel,
};
use sls_schema::history::ModelSnapshot;
use sls_schema::index::{ActiveEvent, ActiveLine};
use sls_schema::jsonl::{read_self_describing, to_line};
use sls_schema::protocol::{
    Features, HelloOp, HelloReply, HelloRequest, Limits, PlanReply, PlanRequest, Prediction,
    TaskPrediction,
};
use sls_schema::{parse_enveloped, parse_line, to_canonical, RunId};

/// Exit status after a failed `hello` (unreadable, invalid, or EOF first).
pub const EXIT_BAD_HELLO: u8 = 1;
/// Exit status when stdin cannot be read or stdout cannot be written.
pub const EXIT_IO: u8 = 3;

/// The smallest pause between two fits of a rule. The environment variable
/// `SLS_PLAN_MIN_REFIT_S` overrides it (tests).
const MIN_REFIT_INTERVAL_S: f64 = 10.0;

const LOG: &str = "slurm-lustre-scheduler plan";

enum Event {
    Line(String),
    Eof,
    InputError(io::Error),
    Snapshot {
        rule: String,
        model: Option<RuleModel>,
    },
    History {
        rule: String,
        data: HistoryData,
    },
    Fitted {
        result: FitResult,
        seconds: f64,
    },
}

enum IoJob {
    Load(String),
    Write(String, Box<ModelSnapshot>),
}

#[derive(Default)]
struct Rule {
    history: bool,
    fitting: bool,
    want_fit: bool,
    next_fit: Option<Instant>,
    fits: u32,
}

/// Rule 5's oracle: a group needs calibration while it has fewer runs than
/// `calibration_runs`; unknown until the rule's history is read.
struct Oracle<'a> {
    predictor: &'a Predictor,
    rules: &'a BTreeMap<String, Rule>,
    no_history: bool,
}

impl CalibrationOracle for Oracle<'_> {
    fn needs_calibration(&self, key: &GroupKey, calibration_runs: u32) -> Option<bool> {
        if self.no_history {
            return Some(false);
        }
        if !self.rules.get(&key.0).is_some_and(|r| r.history) {
            return None;
        }
        let runs = self
            .predictor
            .version_runs(&key.0, &key.1, key.2.as_deref());
        Some(runs < calibration_runs as usize)
    }
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Escalated limits beyond the caps are clamped to them (plan §4.2: the
/// plugin reports such a run as an error and should never send it).
pub fn clamp_escalated(e: &Limits, s: &PredictSettings) -> Limits {
    let mem_cap = sls_predict::limits::mem_cap_whole_mib(s);
    Limits {
        time_limit_s: e.time_limit_s.map(|t| t.min(s.time_cap_s)),
        mem_limit_bytes: e.mem_limit_bytes.map(|m| m.min(mem_cap)),
        ..e.clone()
    }
}

struct Server<W: Write> {
    out: W,
    planner: Planner,
    predictor: Predictor,
    no_history: bool,
    rules: BTreeMap<String, Rule>,
    /// Rules whose predictions may have changed since the last `pack`.
    dirty: BTreeSet<String>,
    fit_busy: bool,
    min_refit: Duration,
    io: Option<Sender<IoJob>>,
    fit: Sender<FitJob>,
    status: u8,
}

enum Flow {
    Continue,
    Stop,
}

impl<W: Write> Server<W> {
    fn send(&mut self, reply: &PlanReply) -> Flow {
        let line = match to_line(reply) {
            Ok(line) => line,
            Err(e) => {
                eprintln!("{LOG}: internal error, invalid reply: {e}");
                let fallback = PlanReply::Error {
                    id: reply.id(),
                    message: format!("internal error: invalid reply: {e}"),
                };
                to_line(&fallback).expect("an error reply is valid")
            }
        };
        match self.out.write_all(&line).and_then(|()| self.out.flush()) {
            Ok(()) => Flow::Continue,
            Err(e) => {
                eprintln!("{LOG}: cannot write the reply: {e}");
                self.status = EXIT_IO;
                Flow::Stop
            }
        }
    }

    /// A rule seen for the first time: load its snapshot and history.
    fn discover(&mut self, rule: &str) {
        if self.rules.contains_key(rule) {
            return;
        }
        self.rules.insert(rule.to_owned(), Rule::default());
        if let Some(io) = &self.io {
            let _ = io.send(IoJob::Load(rule.to_owned()));
        }
    }

    fn predict(&self, features: &Features, escalated: Option<&Limits>) -> Prediction {
        let clamped = escalated.map(|e| clamp_escalated(e, &self.predictor.settings));
        self.predictor.predict_escalated(features, clamped.as_ref())
    }

    fn want_fit(&mut self, rule: &str) {
        if self.no_history {
            return;
        }
        if let Some(r) = self.rules.get_mut(rule) {
            r.want_fit = true;
        }
    }

    fn start_fits(&mut self) {
        if self.fit_busy {
            return;
        }
        let now = Instant::now();
        let due: Vec<String> = self
            .rules
            .iter()
            .filter(|(_, r)| r.want_fit && r.history && !r.fitting)
            .filter(|(_, r)| r.next_fit.is_none_or(|t| t <= now))
            .map(|(name, _)| name.clone())
            .collect();
        for name in due {
            let rule = self.rules.get_mut(&name).expect("listed");
            rule.want_fit = false;
            let Some(job) = self.predictor.fit_job(&name, FitOptions::default()) else {
                continue;
            };
            if job.n_runs() == 0 {
                continue;
            }
            rule.fitting = true;
            self.fit_busy = true;
            let _ = self.fit.send(job);
            return;
        }
    }

    fn next_deadline(&self) -> Option<Instant> {
        if self.fit_busy {
            return None;
        }
        self.rules
            .values()
            .filter(|r| r.want_fit && r.history)
            .filter_map(|r| r.next_fit)
            .min()
    }

    fn on_event(&mut self, event: Event) -> Flow {
        match event {
            Event::Line(line) => return self.on_line(&line),
            Event::Eof => return Flow::Stop,
            Event::InputError(e) => {
                eprintln!("{LOG}: cannot read stdin: {e}");
                self.status = EXIT_IO;
                return Flow::Stop;
            }
            Event::Snapshot { rule, model } => {
                if let Some(model) = model {
                    if self.predictor.install_snapshot_model(&rule, model) {
                        self.dirty.insert(rule);
                    }
                }
            }
            Event::History { rule, data } => {
                self.predictor.add_history_data(data);
                if let Some(r) = self.rules.get_mut(&rule) {
                    r.history = true;
                    r.want_fit = true;
                }
                self.dirty.insert(rule);
            }
            Event::Fitted { result, seconds } => {
                let rule = result.rule.clone();
                let again = self.predictor.install(result);
                self.fit_busy = false;
                self.dirty.insert(rule.clone());
                let pause = self.min_refit.max(Duration::from_secs_f64(2.0 * seconds));
                if let Some(r) = self.rules.get_mut(&rule) {
                    r.fitting = false;
                    r.fits += 1;
                    r.next_fit = Some(Instant::now() + pause);
                    r.want_fit |= again;
                    if r.fits == 1 {
                        eprintln!("{LOG}: rule {rule}: first fit took {seconds:.2} s");
                    }
                }
                if let (Some(io), Some(snapshot)) =
                    (&self.io, self.predictor.snapshot(&rule, unix_now()))
                {
                    let _ = io.send(IoJob::Write(rule, Box::new(snapshot)));
                }
            }
        }
        Flow::Continue
    }

    fn on_line(&mut self, line: &str) -> Flow {
        let request = match parse_line::<PlanRequest>(line) {
            Ok(r) => r,
            Err(e) => {
                let id = serde_json::from_str::<serde_json::Value>(line)
                    .ok()
                    .and_then(|v| v.get("id").and_then(serde_json::Value::as_u64));
                return self.send(&PlanReply::Error {
                    id,
                    message: e.to_string(),
                });
            }
        };
        match self.handle(request) {
            Ok((reply, stop)) => match (self.send(&reply), stop) {
                (Flow::Continue, false) => Flow::Continue,
                _ => Flow::Stop,
            },
            Err(reply) => self.send(&reply),
        }
    }

    fn handle(&mut self, request: PlanRequest) -> Result<(PlanReply, bool), PlanReply> {
        let id = request.id();
        let error = |message: String| PlanReply::Error {
            id: Some(id),
            message,
        };
        let ack = Ok((PlanReply::Ack { id }, false));
        match request {
            PlanRequest::Add { tasks, .. } => {
                let max = self.planner.pack.max_worker_cores;
                if let Some(t) = tasks.iter().find(|t| t.features.threads > max) {
                    return Err(error(format!(
                        "task {}: threads {} exceed max_worker_cores {max}",
                        t.task_id, t.features.threads
                    )));
                }
                let mut predictions = Vec::with_capacity(tasks.len());
                for task in tasks {
                    self.discover(&task.features.rule);
                    let prediction = self.predict(&task.features, task.escalated.as_ref());
                    predictions.push(TaskPrediction {
                        task_id: task.task_id.clone(),
                        prediction: prediction.clone(),
                    });
                    self.planner.add(task, prediction);
                }
                Ok((PlanReply::Add { id, predictions }, false))
            }
            PlanRequest::Update {
                task_id,
                flags,
                not_before,
                escalated,
                ..
            } => {
                let Some(task) = self.planner.task(&task_id) else {
                    return Err(error(format!("unknown task {task_id}")));
                };
                let prediction = self.predict(&task.features.clone(), escalated.as_ref());
                self.planner
                    .update(&task_id, flags, not_before, escalated, prediction);
                ack
            }
            PlanRequest::Remove { task_ids, .. } => {
                self.planner.remove(&task_ids);
                ack
            }
            PlanRequest::Observe { records, .. } => {
                if !self.no_history {
                    for r in &records {
                        self.discover(&r.rule);
                    }
                    for rule in self.predictor.observe(&records) {
                        self.want_fit(&rule);
                        self.dirty.insert(rule);
                    }
                }
                ack
            }
            PlanRequest::Calibration { groups, .. } => {
                self.planner.calibration(&groups);
                ack
            }
            PlanRequest::Pack {
                now,
                running,
                inbox_quiet,
                ..
            } => {
                if !self.dirty.is_empty() {
                    let dirty = std::mem::take(&mut self.dirty);
                    let predictor = &self.predictor;
                    let settings = &predictor.settings;
                    self.planner.repredict(|t| {
                        dirty.contains(&t.features.rule).then(|| {
                            let clamped =
                                t.escalated.as_ref().map(|e| clamp_escalated(e, settings));
                            predictor.predict_escalated(&t.features, clamped.as_ref())
                        })
                    });
                }
                let oracle = Oracle {
                    predictor: &self.predictor,
                    rules: &self.rules,
                    no_history: self.no_history,
                };
                let out = self.planner.pack(now, &running, inbox_quiet, &oracle);
                for m in &out.messages {
                    eprintln!("{LOG}: {m}");
                }
                let reply = PlanReply::Pack {
                    id,
                    workers: out.workers,
                    changed_predictions: out.changed_predictions,
                    model_token: self.predictor.token(),
                    state_changes: out.state_changes,
                };
                if let Err(e) = to_canonical(&reply) {
                    // Never strand tasks in `submitting`.
                    if let PlanReply::Pack { workers, .. } = &reply {
                        let ids: Vec<_> = workers
                            .iter()
                            .flat_map(|w| w.tasks.iter().map(|t| t.task_id.clone()))
                            .collect();
                        self.planner.release(&ids, None);
                    }
                    return Err(error(format!("internal error: invalid pack reply: {e}")));
                }
                Ok((reply, false))
            }
            PlanRequest::Submitted { task_ids, .. } => {
                self.planner.submitted(&task_ids);
                ack
            }
            PlanRequest::Collected { task_ids, .. } => {
                self.planner.collected(&task_ids);
                ack
            }
            PlanRequest::Release {
                task_ids,
                not_before,
                ..
            } => {
                let unknown = self.planner.release(&task_ids, not_before);
                Ok((PlanReply::Release { id, unknown }, false))
            }
            PlanRequest::Predict {
                features,
                escalated,
                ..
            } => {
                self.discover(&features.rule);
                let prediction = self.predict(&features, escalated.as_ref());
                Ok((PlanReply::Predict { id, prediction }, false))
            }
            PlanRequest::Shutdown { .. } => Ok((PlanReply::Ack { id }, true)),
        }
    }
}

/// The run ids whose history files may exist: every run with a `start`
/// line in `runs/active.jsonl`, and this run.
fn run_ids(state_dir: &Path, own: &RunId) -> Vec<RunId> {
    let mut ids = Vec::new();
    match fs::read(state_dir.join("runs").join("active.jsonl")) {
        Ok(bytes) => {
            for line in read_self_describing::<ActiveLine>(&bytes).lines {
                if line.event == ActiveEvent::Start && !ids.contains(&line.run_id) {
                    ids.push(line.run_id);
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => eprintln!("{LOG}: cannot read runs/active.jsonl: {e}"),
    }
    if !ids.contains(own) {
        ids.push(own.clone());
    }
    ids
}

fn read_snapshot(rule_dir: &Path, rule: &str) -> Option<RuleModel> {
    let path = rule_dir.join("model.json");
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return None,
        Err(e) => {
            eprintln!("{LOG}: {}: {e}", path.display());
            return None;
        }
    };
    let restored = parse_enveloped::<ModelSnapshot>(&text)
        .map_err(|e| e.to_string())
        .and_then(|s| {
            if s.rule == rule {
                RuleModel::from_snapshot(&s).map_err(|e| e.to_string())
            } else {
                Err(format!("for rule {}, not {rule}", s.rule))
            }
        });
    match restored {
        Ok(model) => Some(model),
        Err(e) => {
            eprintln!("{LOG}: {}: ignored: {e}", path.display());
            None
        }
    }
}

fn write_snapshot(rule_dir: &Path, run_id: &RunId, snapshot: &ModelSnapshot) -> io::Result<()> {
    let text = to_canonical(snapshot).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::create_dir_all(rule_dir)?;
    let tmp = rule_dir.join(format!(".model.json.{run_id}.tmp"));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_all()?;
    }
    fs::rename(&tmp, rule_dir.join("model.json"))
}

fn loader(
    state_dir: PathBuf,
    run_id: RunId,
    stopping: Arc<AtomicBool>,
    jobs: Receiver<IoJob>,
    events: Sender<Event>,
) {
    let history = state_dir.join("history");
    let mut runs: Option<Vec<RunId>> = None;
    for job in jobs {
        match job {
            IoJob::Load(_) if stopping.load(Ordering::Relaxed) => {}
            IoJob::Load(rule) => {
                let valid = sls_predict::import::is_rule_dir_name(&rule);
                let dir = history.join(&rule);
                let model = valid.then(|| read_snapshot(&dir, &rule)).flatten();
                if events
                    .send(Event::Snapshot {
                        rule: rule.clone(),
                        model,
                    })
                    .is_err()
                {
                    return;
                }
                let mut data = HistoryData::new(rule.clone());
                if valid {
                    let ids = runs.get_or_insert_with(|| run_ids(&state_dir, &run_id));
                    let (records, report) = read_rule_history(&dir, ids);
                    for (path, e) in report.bad_files.iter().chain(&report.bad_lines) {
                        eprintln!("{LOG}: {}: {e}", path.display());
                    }
                    data.extend(&records);
                }
                if events.send(Event::History { rule, data }).is_err() {
                    return;
                }
            }
            IoJob::Write(rule, snapshot) => {
                if let Err(e) = write_snapshot(&history.join(&rule), &run_id, &snapshot) {
                    eprintln!("{LOG}: rule {rule}: cannot write model.json: {e}");
                }
            }
        }
    }
}

fn fitter(jobs: Receiver<FitJob>, events: Sender<Event>) {
    for job in jobs {
        let start = Instant::now();
        let result = job.run();
        let seconds = start.elapsed().as_secs_f64();
        if events.send(Event::Fitted { result, seconds }).is_err() {
            return;
        }
    }
}

/// Serves the protocol until `shutdown` or EOF on `input`. Returns the exit
/// status.
pub fn serve<R, W>(mut input: R, mut out: W, no_history: bool) -> u8
where
    R: BufRead + Send + 'static,
    W: Write,
{
    let mut first = String::new();
    match input.read_line(&mut first) {
        Ok(0) => {
            eprintln!("{LOG}: stdin closed before hello");
            return EXIT_BAD_HELLO;
        }
        Ok(_) => {}
        Err(e) => {
            eprintln!("{LOG}: cannot read hello: {e}");
            return EXIT_BAD_HELLO;
        }
    }
    let hello = match parse_enveloped::<HelloRequest>(first.trim_end_matches(['\n', '\r'])) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("{LOG}: invalid hello: {e}");
            return EXIT_BAD_HELLO;
        }
    };
    let reply = HelloReply {
        op: HelloOp,
        format: Default::default(),
        version: Default::default(),
        id: hello.id,
        binary_version: env!("CARGO_PKG_VERSION").to_owned(),
    };
    let line = to_canonical(&reply).expect("a valid hello reply");
    if out
        .write_all(line.as_bytes())
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.flush())
        .is_err()
    {
        return EXIT_IO;
    }

    let (events_tx, events) = mpsc::channel::<Event>();
    {
        let tx = events_tx.clone();
        thread::Builder::new()
            .name("plan-stdin".into())
            .spawn(move || {
                let mut line = String::new();
                loop {
                    line.clear();
                    match input.read_line(&mut line) {
                        Ok(0) => {
                            let _ = tx.send(Event::Eof);
                            return;
                        }
                        Ok(_) => {
                            let text = line.trim_end_matches(['\n', '\r']).to_owned();
                            if tx.send(Event::Line(text)).is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Event::InputError(e));
                            return;
                        }
                    }
                }
            })
            .expect("spawn the stdin thread");
    }
    let (fit_tx, fit_rx) = mpsc::channel::<FitJob>();
    {
        let tx = events_tx.clone();
        thread::Builder::new()
            .name("plan-fit".into())
            .spawn(move || fitter(fit_rx, tx))
            .expect("spawn the fit thread");
    }
    let mut loader_handle = None;
    let stopping = Arc::new(AtomicBool::new(false));
    let io = if no_history {
        None
    } else {
        let (io_tx, io_rx) = mpsc::channel::<IoJob>();
        let tx = events_tx.clone();
        let state_dir = PathBuf::from(&hello.state_dir);
        let run_id = hello.run_id.clone();
        let stop = Arc::clone(&stopping);
        loader_handle = Some(
            thread::Builder::new()
                .name("plan-history".into())
                .spawn(move || loader(state_dir, run_id, stop, io_rx, tx))
                .expect("spawn the history thread"),
        );
        Some(io_tx)
    };
    drop(events_tx);

    let min_refit = std::env::var("SLS_PLAN_MIN_REFIT_S")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(MIN_REFIT_INTERVAL_S);
    let mut server = Server {
        out,
        planner: Planner::new(&hello.settings),
        predictor: Predictor::new(PredictSettings::from(&hello.settings)),
        no_history,
        rules: BTreeMap::new(),
        dirty: BTreeSet::new(),
        fit_busy: false,
        min_refit: Duration::from_secs_f64(min_refit),
        io,
        fit: fit_tx,
        status: 0,
    };
    loop {
        server.start_fits();
        let event = match server.next_deadline() {
            Some(deadline) => {
                match events.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                    Ok(e) => e,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            None => match events.recv() {
                Ok(e) => e,
                Err(_) => break,
            },
        };
        if let Flow::Stop = server.on_event(event) {
            break;
        }
    }
    // Let pending model.json writes finish (pending reads are skipped); a
    // running fit is abandoned.
    stopping.store(true, Ordering::Relaxed);
    drop(server.io.take());
    if let Some(h) = loader_handle {
        let _ = h.join();
    }
    server.status
}
