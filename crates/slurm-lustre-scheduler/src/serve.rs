//! `plan --serve` (plan §1.2, §3.5): the prediction and packing co-process
//! of the plugin, JSON lines on stdin/stdout.
//!
//! Threads:
//! - **main**: owns all state (the held set in [`sls_pack::Planner`], the
//!   [`sls_predict::Predictor`]) and handles one event at a time: request
//!   lines, history loaded, fit finished. It never waits for a fit, so a
//!   `pack` is answered with the models installed at that moment.
//! - **reader**: reads stdin lines (at most [`MAX_LINE_BYTES`], UTF-8); EOF
//!   ends the server.
//! - **loader** (not with `--no-history`): for each rule seen for the first
//!   time, restores `history/<rule>/model.json` (predictions until the first
//!   fit), then reads and indexes the rule's history (run files named by
//!   `runs/active.jsonl`, then `compacted.json`); also writes `model.json`
//!   after each fit (write + rename). A panic or error while loading a rule
//!   is logged and the rule gets empty history, so nothing waits for it.
//! - **fitter**: runs fits one at a time. A rule is fitted once its history
//!   is read, and refitted after `observe` brought new data, at most every
//!   max(10 s, 2 × its last fit time) [plan choice: bounds the CPU use on
//!   the login node; `observe` already updates the version calibration at
//!   once]. A panicking fit is logged and the rule keeps its model.
//!
//! With `--no-history` there are no reads, writes or fits: cold-start
//! predictions only, and rule 5 (calibration) is off since it could not
//! improve them.
//!
//! Logging (stderr, prefix `slurm-lustre-scheduler plan:`): errors and
//! warnings always (the plugin logs them as Snakemake warnings and errors;
//! among them every divergence of plan §5.1: a fit's, an ignored
//! `model.json`, an implausible prediction once per rule, target and
//! model); one info line per completed calibration; debug lines
//! (calibration draws, fit times) only with `SLS_PLAN_DEBUG=1`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sls_pack::{CalibrationOracle, GroupKey, Level, Planner};
use sls_predict::store::{model_tmp_name, read_history_file, read_pointer, run_file_name};
use sls_predict::{
    Fallback, FitJob, FitOptions, FitResult, HistoryData, PredictSettings, Predictor, RuleModel,
};
use sls_schema::history::{HistoryRecord, ModelSnapshot};
use sls_schema::index::{ActiveEvent, ActiveLine};
use sls_schema::jsonl::{read_self_describing, to_line};
use sls_schema::protocol::{
    Features, HelloOp, HelloReply, HelloRequest, Limits, PlanReply, PlanRequest, PlanSettings,
    Pool, Prediction, TaskPrediction,
};
use sls_schema::{parse_enveloped, parse_line, to_canonical, RunId, Validate};

/// Exit status after a failed `hello` (unreadable, invalid, or EOF first).
pub const EXIT_BAD_HELLO: u8 = 1;
/// Exit status when stdin cannot be read or stdout cannot be written.
pub const EXIT_IO: u8 = 3;
/// The longest request line accepted (an `add` of 50 000 tasks is ~25 MB).
pub const MAX_LINE_BYTES: usize = 64 << 20;

/// The smallest pause between two fits of a rule. The environment variable
/// `SLS_PLAN_MIN_REFIT_S` overrides it (tests).
const MIN_REFIT_INTERVAL_S: f64 = 10.0;
/// How long the exit waits for the loader (pending `model.json` writes).
const EXIT_WAIT: Duration = Duration::from_secs(5);

const LOG: &str = "slurm-lustre-scheduler plan";

fn debug_enabled() -> bool {
    std::env::var("SLS_PLAN_DEBUG").is_ok_and(|v| v == "1")
}

fn log(level: Level, message: &str) {
    if level == Level::Debug && !debug_enabled() {
        return;
    }
    let tag = match level {
        Level::Debug => "debug: ",
        Level::Info => "",
        Level::Warning => "warning: ",
        Level::Error => "error: ",
    };
    eprintln!("{LOG}: {tag}{message}");
}

/// Fault injection for the tests of the loader and fitter threads
/// (`SLS_PLAN_FAULT` = `loader-panic`, `loader-stall`, `fit-panic`).
fn fault(name: &str) -> bool {
    std::env::var("SLS_PLAN_FAULT").is_ok_and(|v| v.split(',').any(|f| f == name))
}

enum Event {
    Line(String),
    /// A line that is too long or not UTF-8.
    BadLine(String),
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
    FitFailed {
        rule: String,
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

    fn awaits_fit(&self, key: &GroupKey) -> bool {
        !self.no_history
            && self
                .rules
                .get(&key.0)
                .is_some_and(|r| r.history && (r.want_fit || r.fitting))
            && self
                .predictor
                .awaits_refit(&key.0, &key.1, key.2.as_deref())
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
    /// The settings of `hello` (the base of every pool's settings).
    settings: PlanSettings,
    planner: Planner,
    predictor: Predictor,
    no_history: bool,
    rules: BTreeMap<String, Rule>,
    /// Rules whose predictions may have changed since the last `pack`.
    dirty: BTreeSet<String>,
    /// (rule, target, model token) of the implausible predictions already
    /// warned about: one warning per target and model, not per task.
    warned_fallbacks: BTreeSet<(String, usize, String)>,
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
                log(Level::Error, &format!("internal error, invalid reply: {e}"));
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
                log(Level::Error, &format!("cannot write the reply: {e}"));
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

    fn predict(&mut self, features: &Features, escalated: Option<&Limits>) -> Prediction {
        let settings = self.predictor.settings_for(features);
        let clamped = escalated.map(|e| clamp_escalated(e, settings));
        let mut fallbacks = Vec::new();
        let p = self
            .predictor
            .predict_escalated_noting(features, clamped.as_ref(), &mut fallbacks);
        self.warn_fallbacks(fallbacks);
        p
    }

    /// Warns of model predictions that fell back to the cold start (plan
    /// §5.1), once per rule, target and model.
    fn warn_fallbacks(&mut self, fallbacks: Vec<Fallback>) {
        for f in fallbacks {
            if self
                .warned_fallbacks
                .insert((f.rule, f.target.index(), f.model_token))
            {
                log(Level::Warning, &f.message);
            }
        }
    }

    /// `pools`: each pool's settings are the `hello` settings with its
    /// memory caps and shapes, checked as `hello` checks them. A pool that
    /// changes re-predicts the held tasks of its constraint.
    fn set_pools(&mut self, pools: &[Pool]) -> Result<(), String> {
        let mut checked = Vec::with_capacity(pools.len());
        for pool in pools {
            let settings = self.settings.with_pool(pool);
            settings
                .validate()
                .and_then(|()| sls_pack::pack::check_settings(&settings))
                .map_err(|e| format!("pool {:?}: {e}", pool.constraint))?;
            checked.push((pool.constraint.as_str(), settings));
        }
        let mut changed = BTreeSet::new();
        for (constraint, settings) in checked {
            let pack = sls_pack::PackConfig::from(&settings);
            if self.planner.config(Some(constraint)) != &pack {
                changed.insert(constraint.to_owned());
            }
            self.planner.set_pool(constraint, pack);
            self.predictor
                .set_pool(constraint, PredictSettings::from(&settings));
        }
        if !changed.is_empty() {
            let predictor = &self.predictor;
            let mut fallbacks = Vec::new();
            self.planner.repredict(|t| {
                let c = t.features.constraint.as_ref()?;
                if !changed.contains(c) {
                    return None;
                }
                let settings = predictor.settings_for(&t.features);
                let clamped = t.escalated.as_ref().map(|e| clamp_escalated(e, settings));
                let p = predictor.predict_escalated_noting(
                    &t.features,
                    clamped.as_ref(),
                    &mut fallbacks,
                );
                p.validate().is_ok().then_some(p)
            });
            self.warn_fallbacks(fallbacks);
        }
        Ok(())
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

    fn fit_ended(&mut self, rule: &str, pause: Duration) {
        self.fit_busy = false;
        if let Some(r) = self.rules.get_mut(rule) {
            r.fitting = false;
            r.next_fit = Some(Instant::now() + pause);
        }
    }

    fn on_event(&mut self, event: Event) -> Flow {
        match event {
            Event::Line(line) => return self.on_line(&line),
            Event::BadLine(message) => return self.send(&PlanReply::Error { id: None, message }),
            Event::Eof => return Flow::Stop,
            Event::InputError(e) => {
                log(Level::Error, &format!("cannot read stdin: {e}"));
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
                // Divergences the fit handled (plan §5.1).
                for w in &result.warnings {
                    log(Level::Warning, w);
                }
                let again = self.predictor.install(result);
                self.dirty.insert(rule.clone());
                let pause = self.min_refit.max(Duration::from_secs_f64(2.0 * seconds));
                self.fit_ended(&rule, pause);
                if let Some(r) = self.rules.get_mut(&rule) {
                    r.want_fit |= again;
                }
                log(
                    Level::Debug,
                    &format!("rule {rule}: fit took {seconds:.2} s"),
                );
                if let (Some(io), Some(snapshot)) =
                    (&self.io, self.predictor.snapshot(&rule, unix_now()))
                {
                    let _ = io.send(IoJob::Write(rule, Box::new(snapshot)));
                }
            }
            Event::FitFailed { rule } => {
                log(
                    Level::Error,
                    &format!("rule {rule}: the fit failed (panic); the rule keeps its model"),
                );
                let pause = self.min_refit;
                self.fit_ended(&rule, pause);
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
                // A task the co-process cannot plan is refused alone: it is
                // missing from the reply's predictions, with an error on
                // stderr naming it (P5-6); the plugin reports it as failed.
                let max = self.planner.pack.max_worker_cores;
                let mut predictions = Vec::with_capacity(tasks.len());
                for task in tasks {
                    if task.features.threads > max {
                        log(
                            Level::Error,
                            &format!(
                                "task {} refused: threads {} exceed max_worker_cores {max}",
                                task.task_id, task.features.threads
                            ),
                        );
                        continue;
                    }
                    self.discover(&task.features.rule);
                    let prediction = self.predict(&task.features, task.escalated.as_ref());
                    if let Err(e) = prediction.validate() {
                        log(
                            Level::Error,
                            &format!("task {} refused: invalid prediction: {e}", task.task_id),
                        );
                        continue;
                    }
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
                let mut prediction = self.predict(&task.features.clone(), escalated.as_ref());
                if let Err(e) = prediction.validate() {
                    // As for re-predictions: keep the old one (R2-2).
                    log(
                        Level::Error,
                        &format!("task {task_id}: invalid prediction after update, kept the old one: {e}"),
                    );
                    prediction = self
                        .planner
                        .prediction(&task_id)
                        .expect("known task")
                        .clone();
                }
                self.planner
                    .update(&task_id, flags, not_before, escalated, prediction);
                ack
            }
            PlanRequest::Remove { task_ids, .. } => {
                self.planner.remove(&task_ids);
                ack
            }
            PlanRequest::Unblock { task_ids, .. } => {
                self.planner.unblock(&task_ids);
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
            PlanRequest::Pools { pools, .. } => match self.set_pools(&pools) {
                Ok(()) => ack,
                Err(e) => Err(error(e)),
            },
            PlanRequest::Calibration { groups, .. } => {
                self.planner.calibration(&groups);
                ack
            }
            PlanRequest::Pack {
                now,
                running,
                inbox_quiet,
                max_new_workers,
                ..
            } => {
                if !self.dirty.is_empty() {
                    let dirty = std::mem::take(&mut self.dirty);
                    let predictor = &self.predictor;
                    let mut fallbacks = Vec::new();
                    self.planner.repredict(|t| {
                        if !dirty.contains(&t.features.rule) {
                            return None;
                        }
                        let settings = predictor.settings_for(&t.features);
                        let clamped = t.escalated.as_ref().map(|e| clamp_escalated(e, settings));
                        let p = predictor.predict_escalated_noting(
                            &t.features,
                            clamped.as_ref(),
                            &mut fallbacks,
                        );
                        // Keep the old prediction rather than an invalid one.
                        p.validate().is_ok().then_some(p)
                    });
                    self.warn_fallbacks(fallbacks);
                }
                let oracle = Oracle {
                    predictor: &self.predictor,
                    rules: &self.rules,
                    no_history: self.no_history,
                };
                let out = self.planner.pack_capped(
                    now,
                    &running,
                    inbox_quiet,
                    max_new_workers.map(|n| n as usize),
                    &oracle,
                );
                for (level, m) in &out.messages {
                    log(*level, m);
                }
                let reply = PlanReply::Pack {
                    id,
                    workers: out.workers.clone(),
                    changed_predictions: out.changed_predictions.clone(),
                    model_token: self.predictor.token(),
                    state_changes: out.state_changes.clone(),
                };
                if let Err(e) = to_canonical(&reply) {
                    // Never strand tasks in `submitting` or lose state
                    // changes: undo, and send them with the next pack.
                    self.planner.requeue(out);
                    log(
                        Level::Error,
                        &format!("internal error: invalid pack reply: {e}"),
                    );
                    return Err(error(format!("internal error: invalid pack reply: {e}")));
                }
                Ok((reply, false))
            }
            PlanRequest::Submitted { task_ids, .. } => {
                self.planner.submitted(&task_ids);
                ack
            }
            PlanRequest::Collected {
                task_ids,
                resampled,
                ..
            } => {
                self.planner
                    .collected_resampled(&task_ids, resampled.as_ref().map_or(&[], Vec::as_slice));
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
        Err(e) => log(Level::Error, &format!("cannot read runs/active.jsonl: {e}")),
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
            log(Level::Error, &format!("{}: {e}", path.display()));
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
            log(Level::Warning, &format!("{}: ignored: {e}", path.display()));
            None
        }
    }
}

/// Reads a rule's history like `sls_predict::store::read_rule_history`
/// (run files, then the compacted files; deduplicated), checking `stop`
/// between files and logging one line per file with skipped lines.
fn read_history(rule_dir: &Path, runs: &[RunId], stop: &AtomicBool) -> Vec<HistoryRecord> {
    let mut files: Vec<PathBuf> = runs
        .iter()
        .map(|r| rule_dir.join(run_file_name(r)))
        .collect();
    let mut records = Vec::new();
    let read = |path: &Path, records: &mut Vec<HistoryRecord>| match read_history_file(path) {
        Ok(None) => {}
        Ok(Some((mut recs, torn, invalid))) => {
            if torn + invalid.len() > 0 {
                log(
                    Level::Warning,
                    &format!(
                        "{}: skipped {} torn and {} invalid lines{}",
                        path.display(),
                        torn,
                        invalid.len(),
                        invalid
                            .first()
                            .map(|(e, _)| format!(" (first: {e})"))
                            .unwrap_or_default()
                    ),
                );
            }
            records.append(&mut recs);
        }
        Err(e) => log(Level::Error, &format!("{}: {e}", path.display())),
    };
    for path in files.drain(..) {
        if stop.load(Ordering::Relaxed) {
            return Vec::new();
        }
        read(&path, &mut records);
    }
    match read_pointer(rule_dir) {
        Ok(Some(pointer)) => {
            for name in &pointer.files {
                if stop.load(Ordering::Relaxed) {
                    return Vec::new();
                }
                read(&rule_dir.join(name), &mut records);
            }
        }
        Ok(None) => {}
        Err(e) => log(Level::Error, &e.to_string()),
    }
    sls_schema::history::dedup_history(records)
}

/// Writes `model.json` by write + rename; the temporary file is named by
/// the run ([`model_tmp_name`]): the plugin runs one co-process per run at
/// a time (it waits for a crashed one to be gone before it starts the
/// next), so no two co-processes share it. It is removed if the write
/// fails. A co-process killed during the write leaves it behind; the next
/// compaction after the run ended deletes it by name (P7; the directory is
/// never listed, plan §5.3).
fn write_snapshot(rule_dir: &Path, run_id: &RunId, snapshot: &ModelSnapshot) -> io::Result<()> {
    let text = to_canonical(snapshot).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::create_dir_all(rule_dir)?;
    let tmp = rule_dir.join(model_tmp_name(run_id));
    let result = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_all()?;
        fs::rename(&tmp, rule_dir.join("model.json"))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn load_rule(
    history: &Path,
    rule: &str,
    runs: &mut Option<Vec<RunId>>,
    state_dir: &Path,
    run_id: &RunId,
    stop: &AtomicBool,
    events: &Sender<Event>,
) -> bool {
    if fault("loader-panic") {
        panic!("injected loader panic");
    }
    if fault("loader-stall") {
        while !stop.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(20));
        }
        return true;
    }
    let valid = sls_predict::import::is_rule_dir_name(rule);
    let dir = history.join(rule);
    let model = valid.then(|| read_snapshot(&dir, rule)).flatten();
    if events
        .send(Event::Snapshot {
            rule: rule.to_owned(),
            model,
        })
        .is_err()
    {
        return false;
    }
    let mut data = HistoryData::new(rule.to_owned());
    if valid {
        let ids = runs.get_or_insert_with(|| run_ids(state_dir, run_id));
        data.extend(&read_history(&dir, ids, stop));
    }
    events
        .send(Event::History {
            rule: rule.to_owned(),
            data,
        })
        .is_ok()
}

fn loader(
    state_dir: PathBuf,
    run_id: RunId,
    stop: Arc<AtomicBool>,
    jobs: Receiver<IoJob>,
    events: Sender<Event>,
) {
    let history = state_dir.join("history");
    let mut runs: Option<Vec<RunId>> = None;
    for job in jobs {
        match job {
            IoJob::Load(_) if stop.load(Ordering::Relaxed) => {}
            IoJob::Load(rule) => {
                let loaded = catch_unwind(AssertUnwindSafe(|| {
                    load_rule(
                        &history, &rule, &mut runs, &state_dir, &run_id, &stop, &events,
                    )
                }));
                match loaded {
                    Ok(true) => {}
                    Ok(false) => return,
                    Err(_) => {
                        log(
                            Level::Error,
                            &format!("rule {rule}: reading the history failed (panic); using none"),
                        );
                        let data = HistoryData::new(rule.clone());
                        if events.send(Event::History { rule, data }).is_err() {
                            return;
                        }
                    }
                }
            }
            IoJob::Write(rule, snapshot) => {
                if let Err(e) = write_snapshot(&history.join(&rule), &run_id, &snapshot) {
                    log(
                        Level::Error,
                        &format!("rule {rule}: cannot write model.json: {e}"),
                    );
                }
            }
        }
    }
}

fn fitter(jobs: Receiver<FitJob>, events: Sender<Event>) {
    for job in jobs {
        let rule = job.rule.clone();
        let start = Instant::now();
        let result = catch_unwind(AssertUnwindSafe(|| {
            if fault("fit-panic") {
                panic!("injected fit panic");
            }
            job.run()
        }));
        let event = match result {
            Ok(result) => Event::Fitted {
                result,
                seconds: start.elapsed().as_secs_f64(),
            },
            Err(_) => Event::FitFailed { rule },
        };
        if events.send(event).is_err() {
            return;
        }
    }
}

/// Reads one line of at most [`MAX_LINE_BYTES`]: `Ok(None)` at EOF;
/// `Err(message)` for a line that is too long (the rest of it is skipped)
/// or not UTF-8.
fn read_request_line<R: BufRead>(input: &mut R) -> io::Result<Option<Result<String, String>>> {
    let mut buf = Vec::new();
    let n = input
        .by_ref()
        .take(MAX_LINE_BYTES as u64 + 1)
        .read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.last() != Some(&b'\n') && buf.len() > MAX_LINE_BYTES {
        // Skip the rest of the line.
        let mut rest = Vec::new();
        loop {
            rest.clear();
            let m = input.by_ref().take(1 << 20).read_until(b'\n', &mut rest)?;
            if m == 0 || rest.last() == Some(&b'\n') {
                break;
            }
        }
        return Ok(Some(Err(format!(
            "request line longer than {MAX_LINE_BYTES} bytes"
        ))));
    }
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    Ok(Some(
        String::from_utf8(buf).map_err(|e| format!("request line is not UTF-8: {e}")),
    ))
}

/// Serves the protocol until `shutdown` or EOF on `input`. Returns the exit
/// status.
pub fn serve<R, W>(mut input: R, mut out: W, no_history: bool) -> u8
where
    R: BufRead + Send + 'static,
    W: Write,
{
    let first = match read_request_line(&mut input) {
        Ok(None) => {
            log(Level::Error, "stdin closed before hello");
            return EXIT_BAD_HELLO;
        }
        Ok(Some(Ok(line))) => line,
        Ok(Some(Err(e))) => {
            log(Level::Error, &format!("invalid hello: {e}"));
            return EXIT_BAD_HELLO;
        }
        Err(e) => {
            log(Level::Error, &format!("cannot read hello: {e}"));
            return EXIT_BAD_HELLO;
        }
    };
    let hello = match parse_enveloped::<HelloRequest>(&first) {
        Ok(h) => h,
        Err(e) => {
            log(Level::Error, &format!("invalid hello: {e}"));
            return EXIT_BAD_HELLO;
        }
    };
    if let Err(e) = sls_pack::pack::check_settings(&hello.settings) {
        log(Level::Error, &format!("invalid hello: settings: {e}"));
        return EXIT_BAD_HELLO;
    }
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
            .spawn(move || loop {
                let event = match read_request_line(&mut input) {
                    Ok(None) => Event::Eof,
                    Ok(Some(Ok(line))) => Event::Line(line),
                    Ok(Some(Err(message))) => Event::BadLine(message),
                    Err(e) => Event::InputError(e),
                };
                let last = matches!(event, Event::Eof | Event::InputError(_));
                if tx.send(event).is_err() || last {
                    return;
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
        settings: hello.settings.clone(),
        planner: Planner::new(&hello.settings),
        predictor: Predictor::new(PredictSettings::from(&hello.settings)),
        no_history,
        rules: BTreeMap::new(),
        dirty: BTreeSet::new(),
        warned_fallbacks: BTreeSet::new(),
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
    // Let pending model.json writes finish (pending and running history
    // reads stop), for at most EXIT_WAIT; a running fit is abandoned.
    stopping.store(true, Ordering::Relaxed);
    drop(server.io.take());
    if let Some(h) = loader_handle {
        let (done_tx, done) = mpsc::channel();
        thread::spawn(move || {
            let _ = h.join();
            let _ = done_tx.send(());
        });
        let _ = done.recv_timeout(EXIT_WAIT);
    }
    server.status
}
