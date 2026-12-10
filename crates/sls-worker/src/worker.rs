//! The worker's main thread: admission, process tracking, limits, signals
//! and the manifest (plan §1.3, §3.3).
//!
//! **Threads.** The main thread owns all state and runs one event loop. It
//! blocks SIGCHLD, SIGUSR1, SIGTERM and SIGINT before any other thread
//! exists and receives them through a `signalfd`. It `poll`s the signalfd
//! and a wake-up eventfd (output progress, finished preparations) with a
//! timeout up to the next deadline (watchdog tick, a task's time limit, a
//! kill delay, walltime − `term_lead_s`, an output wait). Tasks reset their
//! signal mask between fork and exec. Other threads: the output reader and
//! writer ([`crate::io`]), the manifest fsync timer ([`crate::manifest`]),
//! a short-lived thread per task preparation (deleting old outputs on
//! Lustre) and per tick for the slow `/proc` reads ([`crate::track`]).
//!
//! **Kill delays** (K2). While a task is between SIGTERM and SIGKILL (its
//! time limit, the term lead, or a SIGTERM to the worker), its main process
//! is not reaped when it exits: the zombie keeps the process group id
//! reserved, and the rest of the group gets its grace period (a shell dies
//! at once on SIGTERM, the program under it may still clean up). The task
//! ends when it has no live process left (seen by a scan after the main
//! process exited) or the kill deadline passed.

use std::collections::HashMap;
use std::fs;
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sls_admission::retry::{retry_limits, Hit};
use sls_admission::{admit, time_budget, Capacity, Free, Need, Verdict};
use sls_schema::batch::{Batch, Task, TaskOutputFiles};
use sls_schema::manifest::{
    ManifestHeader, ManifestLine, NotStartedReason, Outcome, WorkerDoneReason,
};
use sls_schema::{SlurmJobId, V1};

use crate::io::{Extent, IoHub, Stream, TaskFiles, Token};
use crate::manifest::Manifest;
use crate::outcome::{classify, job_end_time, EndFacts};
use crate::procfs;
use crate::sys::{self, EventFd, Exit, Reaped};
use crate::task;
use crate::track::{Owner, Snapshot, Tracker};
use crate::{log, now_unix, INTERRUPT_WINDOW};

/// How long a `finished` line waits for a pipe that is still open (a
/// process that escaped the kill, e.g. an untagged orphan, can hold it until
/// the worker exits).
const OUTPUT_WAIT: Duration = Duration::from_secs(2);
/// How long a `finished` line waits for the writer once both pipes are at
/// EOF (the bytes are in the worker; only the file system is slow).
const WRITER_WAIT: Duration = Duration::from_secs(60);
/// After a SIGTERM: the whole worker ends at most this long after the
/// SIGKILL of its tasks (`sigterm_wait_s`): 20 s + 6 s stays below Slurm's
/// KillWait of 30 s (Q2). A SIGTERM after the tasks ended gives the same
/// budget from its arrival.
const SIGTERM_CLEANUP: Duration = Duration::from_secs(6);
/// Within the cleanup budget, at most this long for killing leftovers.
const KILL_LEFTOVERS: Duration = Duration::from_secs(2);

/// A running task.
struct Run {
    pid: i32,
    started: Instant,
    /// The stdout and stderr streams.
    out: Option<Token>,
    err: Option<Token>,
    overhead_s: f64,
    /// When the time-limit SIGTERM was sent.
    term_sent: Option<Instant>,
    kill_sent: bool,
    mem_killed: bool,
    oom_before: Option<u64>,
    /// The enforced memory measure's peak.
    peak_sampled: u64,
    /// CPU seconds of the live processes at the last scan.
    cpu_live_s: f64,
    /// CPU seconds and max RSS of descendants the worker reaped itself.
    cpu_reaped_s: f64,
    maxrss_reaped: u64,
    tmpdir: Option<PathBuf>,
    /// An `interrupted` line was written: no further line for this task.
    interrupted: bool,
    /// The main process exited during a kill delay and is kept as a zombie:
    /// the scan sequence number at that moment.
    held_since_scan: Option<u64>,
}

enum State {
    Waiting,
    /// Admitted; its old outputs are being deleted on a helper thread.
    Preparing,
    Running(Box<Run>),
    Done,
}

/// A finished preparation.
struct Prepared {
    idx: usize,
    tmpdir: PathBuf,
    result: Result<(), String>,
    overhead_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Normal,
    /// USR1: no more admission; running tasks continue.
    NoAdmission,
    /// Walltime − term_lead reached: tasks got SIGTERM, SIGKILL at `kill_at`.
    TermLead {
        kill_at: Instant,
        killed: bool,
    },
    /// SIGTERM received: `worker_done` written, SIGKILL at `kill_at`.
    Sigterm {
        kill_at: Instant,
        killed: bool,
    },
}

/// A non-zero `finished` line that a SIGTERM within the window turns into
/// `interrupted`.
struct Recent {
    at: Instant,
    line: ManifestLine,
}

/// A `finished` line waiting until the task's output is written, so that
/// its extents are complete; or (`line: None`) an interrupted task whose
/// per-task files wait for its output.
struct Pending {
    idx: usize,
    line: Option<ManifestLine>,
    out: Option<Token>,
    err: Option<Token>,
    ended: Instant,
}

struct Worker {
    dir: PathBuf,
    batch: Batch,
    capacity: Capacity,
    limits: Vec<u64>,
    /// The attempt of each task in this worker (in-worker retries, Q9).
    attempts: Vec<u32>,
    /// The main loop has ended: no more in-worker retries.
    finishing: bool,
    /// Task indices in admission order.
    order: Vec<usize>,
    states: Vec<State>,
    tags: HashMap<String, usize>,
    leaders: HashMap<i32, usize>,
    tracker: Tracker,
    /// The last scan.
    snapshot: Snapshot,
    manifest: Manifest,
    io: IoHub,
    signals: OwnedFd,
    wake: Arc<EventFd>,
    prepared_tx: Sender<Prepared>,
    prepared_rx: Receiver<Prepared>,
    me: i32,
    clock_ticks: f64,
    oom_score_adj: i32,
    nofile: Option<libc::rlimit>,
    memory_events: Option<PathBuf>,
    end_at_unix: f64,
    term_lead_at: Instant,
    phase: Phase,
    worker_done_written: bool,
    recent: Vec<Recent>,
    pending: Vec<Pending>,
    watchdog: Duration,
    next_tick: Instant,
    /// During `finish`: when to give up waiting (shortened by a SIGTERM).
    finish_deadline: Instant,
    /// No wait of any kind goes beyond this: the walltime's end, or after a
    /// SIGTERM its kill deadline + [`SIGTERM_CLEANUP`] (Q2).
    hard_deadline: Instant,
}

/// What [`run`] returns: the process exit status.
pub type ExitStatus = i32;

/// `slurm-lustre-scheduler run <dir>`.
pub fn run(dir: &Path) -> ExitStatus {
    let signal_list = [libc::SIGCHLD, libc::SIGUSR1, libc::SIGTERM, libc::SIGINT];
    if let Err(e) = sys::block_signals(&signal_list) {
        log(&format!("cannot block signals: {e}"));
        return 1;
    }
    let batch_path = dir.join(crate::BATCH_FILE_NAME);
    let text = match fs::read_to_string(&batch_path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Tombstoned (T1): the plugin renamed batch.json away.
            log(&format!(
                "{} does not exist (tombstoned worker): nothing to do",
                batch_path.display()
            ));
            return 0;
        }
        Err(e) => {
            log(&format!("cannot read {}: {e}", batch_path.display()));
            return 1;
        }
    };
    let batch: Batch = match sls_schema::parse_enveloped(&text) {
        Ok(batch) => batch,
        Err(e) => {
            log(&format!("invalid {}: {e}", batch_path.display()));
            return 1;
        }
    };
    match Worker::new(dir, batch, &signal_list) {
        Ok(mut worker) => worker.main(),
        Err(e) => {
            log(&format!("cannot start: {e}"));
            1
        }
    }
}

fn dur(seconds: f64) -> Duration {
    Duration::from_secs_f64(seconds.max(0.0))
}

/// Removes a directory tree on a helper thread (Lustre unlinks may hang).
fn remove_in_background(path: PathBuf) {
    let _ = std::thread::Builder::new()
        .name("sls-rm".into())
        .spawn(move || {
            let _ = fs::remove_dir_all(path);
        });
}

impl Worker {
    fn new(dir: &Path, batch: Batch, signal_list: &[libc::c_int]) -> Result<Worker, String> {
        let signals = sys::signalfd(signal_list).map_err(|e| format!("signalfd: {e}"))?;
        sys::set_child_subreaper().map_err(|e| format!("PR_SET_CHILD_SUBREAPER: {e}"))?;
        let nofile = sys::raise_nofile();
        let started_unix = now_unix();
        let started = Instant::now();
        let spec = &batch.worker;
        let end_at_unix = job_end_time(
            std::env::var("SLURM_JOB_END_TIME").ok().as_deref(),
            std::env::var("SLURM_JOB_START_TIME").ok().as_deref(),
            started_unix,
            spec.walltime_s,
        );
        let term_lead_at = started + dur(end_at_unix - spec.term_lead_s - started_unix);
        let memory_events = spec
            .memory_events_path
            .clone()
            .or_else(procfs::own_memory_events_path)
            .map(PathBuf::from);
        fs::create_dir_all(dir.join(crate::TMP_DIR_NAME))
            .map_err(|e| format!("cannot create tmp/: {e}"))?;
        let header = ManifestHeader {
            format: Default::default(),
            version: V1::default(),
            worker: spec.name.clone(),
            run_id: spec.run_id.clone(),
            seq: spec.seq,
            slurm_job_id: std::env::var("SLURM_JOB_ID")
                .ok()
                .and_then(|id| id.parse::<SlurmJobId>().ok()),
            host: sys::hostname(),
            pid: std::process::id(),
            started_at: started_unix,
            plugin_version: env!("CARGO_PKG_VERSION").into(),
        };
        let manifest = Manifest::create(
            &dir.join(crate::MANIFEST_FILE_NAME),
            &header,
            dur(spec.fsync_interval_s),
        )
        .map_err(|e| format!("cannot create {}: {e}", crate::MANIFEST_FILE_NAME))?;
        let write_delay = std::env::var(crate::TEST_WRITE_DELAY_ENV)
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|ms| dur(ms / 1000.0));
        let wake = Arc::new(EventFd::new().map_err(|e| format!("eventfd: {e}"))?);
        let pss_delay = std::env::var(crate::TEST_PSS_DELAY_ENV)
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|ms| dur(ms / 1000.0));
        let buffer = usize::try_from(spec.io_buffer_bytes).unwrap_or(usize::MAX);
        let hooks = crate::io::TestHooks {
            write_delay,
            fail_write: std::env::var(crate::TEST_FAIL_WRITE_ENV)
                .ok()
                .and_then(|v| v.parse::<u64>().ok()),
        };
        let io = IoHub::start(
            buffer,
            hooks,
            wake.clone(),
            &dir.join(crate::OUTPUT_OUT_NAME),
            &dir.join(crate::OUTPUT_ERR_NAME),
        )
        .map_err(|e| format!("I/O threads: {e}"))?;
        let mut order: Vec<usize> = (0..batch.tasks.len()).collect();
        order.sort_by_key(|&i| batch.tasks[i].order);
        let tags = batch
            .tasks
            .iter()
            .enumerate()
            .map(|(i, t)| (t.task_id.as_str().to_owned(), i))
            .collect();
        let (prepared_tx, prepared_rx) = mpsc::channel();
        log(&format!(
            "{} starting: {} tasks, {} cores / {} bytes for admission, walltime ends at {:.0} \
             (in {:.0} s), term lead at {:.0} s",
            spec.name,
            batch.tasks.len(),
            spec.admission_cores,
            spec.admission_mem_bytes,
            end_at_unix,
            end_at_unix - started_unix,
            end_at_unix - spec.term_lead_s - started_unix,
        ));
        Ok(Worker {
            dir: dir.to_owned(),
            capacity: Capacity::of(spec),
            limits: batch.tasks.iter().map(|t| t.mem_limit_bytes).collect(),
            attempts: vec![1; batch.tasks.len()],
            finishing: false,
            states: batch.tasks.iter().map(|_| State::Waiting).collect(),
            order,
            tags,
            leaders: HashMap::new(),
            tracker: Tracker::new(wake.clone(), pss_delay),
            snapshot: Snapshot::default(),
            manifest,
            io,
            signals,
            wake,
            prepared_tx,
            prepared_rx,
            me: std::process::id() as i32,
            clock_ticks: sys::clock_ticks(),
            oom_score_adj: task::task_oom_score_adj(),
            nofile,
            memory_events,
            end_at_unix,
            term_lead_at,
            phase: Phase::Normal,
            worker_done_written: false,
            recent: Vec::new(),
            pending: Vec::new(),
            watchdog: dur(spec.watchdog_interval_s),
            next_tick: started,
            finish_deadline: started,
            hard_deadline: started
                + std::env::var(crate::TEST_HARD_DEADLINE_ENV)
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .map_or(dur(end_at_unix - started_unix), dur),
            batch,
        })
    }

    fn task(&self, idx: usize) -> &Task {
        &self.batch.tasks[idx]
    }

    fn oom_kill_count(&self) -> Option<u64> {
        let path = self.memory_events.as_ref()?;
        procfs::parse_oom_kill(&fs::read_to_string(path).ok()?)
    }

    fn running(&self) -> impl Iterator<Item = (usize, &Run)> {
        self.states.iter().enumerate().filter_map(|(i, s)| match s {
            State::Running(run) => Some((i, &**run)),
            _ => None,
        })
    }

    fn run_mut(&mut self, idx: usize) -> Option<&mut Run> {
        match &mut self.states[idx] {
            State::Running(run) => Some(run),
            _ => None,
        }
    }

    fn busy(&self) -> bool {
        self.states.iter().any(|s| !matches!(s, State::Done)) || !self.pending.is_empty()
    }

    /// After the SIGKILL of a SIGTERM, nothing waits for output any more.
    fn sigterm_killed(&self) -> bool {
        matches!(self.phase, Phase::Sigterm { killed: true, .. })
    }

    /// When a pending `finished` line is written at the latest (Q1: the
    /// same in `wait_for_event` and `flush_pending`): 2 s after the task's
    /// end while a pipe is open, 60 s once both are at EOF and only the
    /// writer is behind; never after the hard deadline.
    fn pending_deadline(&self, pending: &Pending) -> Instant {
        let eof = [pending.out, pending.err]
            .into_iter()
            .flatten()
            .all(|t| self.io.progress(t).eof);
        let wait = if eof { WRITER_WAIT } else { OUTPUT_WAIT };
        (pending.ended + wait).min(self.hard_deadline)
    }

    fn main(&mut self) -> ExitStatus {
        loop {
            self.wait_for_event();
            // Reap first (K6): an exit that happened before a signal is
            // seen as such.
            self.reap_all();
            if self.tracker.poll_readers() {
                // New tags: assign the processes (and count orphans) now.
                self.next_tick = Instant::now();
            }
            self.apply_pss_answers();
            for signal in sys::read_signals(&self.signals) {
                match signal {
                    libc::SIGUSR1 => self.on_usr1(),
                    libc::SIGTERM | libc::SIGINT => self.on_sigterm(),
                    _ => {}
                }
            }
            self.start_prepared();
            let now = Instant::now();
            if now >= self.next_tick {
                self.next_tick = now + self.watchdog;
                self.tick();
            }
            self.enforce_time_limits();
            if matches!(self.phase, Phase::Normal | Phase::NoAdmission)
                && Instant::now() >= self.term_lead_at
            {
                self.on_term_lead();
            }
            self.enforce_phase_kill();
            self.release_held();
            self.flush_pending(false);
            if self.phase == Phase::Normal {
                self.admit();
            }
            if !self.busy() {
                break;
            }
            if Instant::now() >= self.hard_deadline {
                // Walltime over, or the SIGTERM budget used up (e.g. a task
                // in D state that SIGKILL cannot end).
                log("deadline reached with work left: finishing");
                break;
            }
        }
        self.finish()
    }

    /// Sleeps until a signal, a wake-up, or the next deadline.
    fn wait_for_event(&self) {
        let mut deadline = self.next_tick;
        for (idx, run) in self.running().filter(|(_, run)| !run.interrupted) {
            match run.term_sent {
                None => deadline = deadline.min(run.started + dur(self.task(idx).time_limit_s)),
                Some(sent) if !run.kill_sent => {
                    deadline = deadline.min(sent + dur(self.batch.worker.kill_delay()));
                }
                Some(_) => {}
            }
        }
        for pending in &self.pending {
            deadline = deadline.min(self.pending_deadline(pending));
        }
        deadline = deadline.min(self.hard_deadline);
        match self.phase {
            Phase::Normal | Phase::NoAdmission => deadline = deadline.min(self.term_lead_at),
            Phase::TermLead {
                kill_at,
                killed: false,
            }
            | Phase::Sigterm {
                kill_at,
                killed: false,
            } => deadline = deadline.min(kill_at),
            _ => {}
        }
        self.poll_until(deadline);
    }

    fn poll_until(&self, deadline: Instant) {
        let timeout = deadline.saturating_duration_since(Instant::now());
        // Round up, so the deadline has passed when poll returns.
        let ms = timeout.as_micros().div_ceil(1000).min(i32::MAX as u128) as i32;
        sys::poll_readable(&[self.signals.as_raw_fd(), self.wake.raw()], Some(ms));
        self.wake.drain();
    }

    /// Whether a task is in a kill delay (between SIGTERM and SIGKILL), so
    /// its exited main process is kept as a zombie.
    fn in_kill_delay(&self, run: &Run) -> bool {
        let phase_delay = matches!(
            self.phase,
            Phase::TermLead { killed: false, .. } | Phase::Sigterm { killed: false, .. }
        );
        (run.term_sent.is_some() && !run.kill_sent) || (run.interrupted && phase_delay)
    }

    /// Sends `signal` to all processes of a running task: its process group
    /// (safe: the main process is not reaped yet, so the group id cannot be
    /// reused) and every process the last scan found outside it.
    fn signal_task(&self, idx: usize, signal: libc::c_int) {
        if let State::Running(run) = &self.states[idx] {
            sys::kill(-run.pid, signal);
        }
        for (stat, owner) in &self.snapshot.procs {
            if *owner == Owner::Task(idx) {
                sys::kill_verified(stat.pid, stat.starttime, signal);
            }
        }
    }

    /// One watchdog tick: the scan, memory and CPU per task, the memory
    /// limits, leftovers of ended tasks.
    fn tick(&mut self) {
        // After a SIGTERM no slow reads (they could block up to 1 s each):
        // the remaining kill decisions use the status memory.
        let slow = !matches!(self.phase, Phase::Sigterm { .. });
        self.snapshot = self.tracker.scan(
            self.me,
            &self.leaders,
            &self.tags,
            &self.limits,
            slow,
            false,
        );
        for (stat, owner) in &self.snapshot.procs {
            if let Owner::Task(idx) = owner {
                if !matches!(self.states[*idx], State::Running(_)) {
                    sys::kill_verified(stat.pid, stat.starttime, libc::SIGKILL);
                }
            }
        }
        let ticks = self.clock_ticks;
        let mut to_kill = Vec::new();
        for (idx, state) in self.states.iter_mut().enumerate() {
            let State::Running(run) = state else {
                continue;
            };
            let task = &self.batch.tasks[idx];
            let mem = self
                .snapshot
                .task_mem
                .get(&idx)
                .copied()
                .unwrap_or_default();
            run.cpu_live_s =
                self.snapshot.task_cpu_ticks.get(&idx).copied().unwrap_or(0) as f64 / ticks;
            if let Some(estimate) = mem.estimate_bytes {
                run.peak_sampled = run.peak_sampled.max(estimate);
            }
            // A status sum over the limit asks for PSS (the tracker started
            // the read); the kill waits for its answer. Only after slow
            // reads stopped does the status sum decide.
            if self.snapshot.status_decides
                && mem.status_bytes > task.mem_limit_bytes
                && !run.mem_killed
                && !run.interrupted
            {
                run.mem_killed = true;
                log(&format!(
                    "task {}: memory {} bytes (status sum) above its limit {}: SIGKILL",
                    task.task_id, mem.status_bytes, task.mem_limit_bytes
                ));
                to_kill.push(idx);
            }
        }
        for idx in to_kill {
            self.signal_task(idx, libc::SIGKILL);
        }
        self.apply_pss_answers();
    }

    /// Kill decisions on the PSS answers that arrived (R1): above its limit
    /// the task gets SIGKILL. An answer also updates the peak.
    fn apply_pss_answers(&mut self) {
        let mut to_kill = Vec::new();
        for (idx, answer) in self.tracker.take_answers() {
            let task = &self.batch.tasks[idx];
            let State::Running(run) = &mut self.states[idx] else {
                continue;
            };
            run.peak_sampled = run
                .peak_sampled
                .max(crate::track::peak_estimate(answer.status, Some(answer)));
            if answer.pss > task.mem_limit_bytes && !run.mem_killed && !run.interrupted {
                run.mem_killed = true;
                log(&format!(
                    "task {}: memory {} bytes (PSS) above its limit {}: SIGKILL",
                    task.task_id, answer.pss, task.mem_limit_bytes
                ));
                to_kill.push(idx);
            }
        }
        for idx in to_kill {
            self.signal_task(idx, libc::SIGKILL);
        }
    }

    fn enforce_time_limits(&mut self) {
        let now = Instant::now();
        let kill_delay = dur(self.batch.worker.kill_delay());
        let mut actions = Vec::new();
        for (idx, run) in self.running() {
            if run.interrupted {
                continue;
            }
            match run.term_sent {
                None if now >= run.started + dur(self.task(idx).time_limit_s) => {
                    actions.push((idx, libc::SIGTERM));
                }
                Some(sent) if !run.kill_sent && now >= sent + kill_delay => {
                    actions.push((idx, libc::SIGKILL));
                }
                _ => {}
            }
        }
        for (idx, signal) in actions {
            let task_id = self.task(idx).task_id.clone();
            let run = self.run_mut(idx).expect("running");
            if signal == libc::SIGTERM {
                run.term_sent = Some(now);
                log(&format!("task {task_id}: time limit reached: SIGTERM"));
            } else {
                run.kill_sent = true;
                log(&format!(
                    "task {task_id}: still running after the time limit: SIGKILL"
                ));
            }
            self.signal_task(idx, signal);
        }
    }

    /// Reaps exited children. A task's main process ends the task, or is
    /// held as a zombie during a kill delay; other (reparented) descendants
    /// add their CPU time and max RSS to their task.
    fn reap_all(&mut self) {
        match procfs::children(self.me) {
            Some(children) => {
                for pid in children {
                    if let Some(&idx) = self.leaders.get(&pid) {
                        let held = matches!(
                            &self.states[idx],
                            State::Running(run) if run.held_since_scan.is_some()
                        );
                        if !held && sys::has_exited(pid) {
                            self.on_leader_exit(idx, pid);
                        }
                    } else {
                        self.reap_other(pid);
                    }
                }
            }
            None => {
                // No `children` file. Per pid first (Q7): the main processes,
                // and the worker's other children from the last scan, so a
                // held zombie cannot hide them.
                let leaders: Vec<(i32, usize)> =
                    self.leaders.iter().map(|(&p, &i)| (p, i)).collect();
                for (pid, idx) in leaders {
                    let held = matches!(
                        &self.states[idx],
                        State::Running(run) if run.held_since_scan.is_some()
                    );
                    if !held && sys::has_exited(pid) {
                        self.on_leader_exit(idx, pid);
                    }
                }
                let others: Vec<i32> = self
                    .snapshot
                    .procs
                    .iter()
                    .filter(|(s, _)| s.ppid == self.me && !self.leaders.contains_key(&s.pid))
                    .map(|(s, _)| s.pid)
                    .collect();
                for pid in others {
                    self.reap_other(pid);
                }
                // Then exited children the scan never saw; a held main
                // process stops this loop (it would come first again).
                while let Some(pid) = sys::peek_exited_child() {
                    if let Some(&idx) = self.leaders.get(&pid) {
                        if matches!(
                            &self.states[idx],
                            State::Running(run) if run.held_since_scan.is_some()
                        ) {
                            break;
                        }
                        self.on_leader_exit(idx, pid);
                    } else if !self.reap_other(pid) {
                        break;
                    }
                }
            }
        }
    }

    /// Reaps a non-leader child if it exited; returns whether it did.
    fn reap_other(&mut self, pid: i32) -> bool {
        let stat = procfs::read_stat(pid);
        let Some(reaped) = sys::reap(pid) else {
            return false;
        };
        let owner = stat.and_then(|s| self.tracker.owner(s.pid, s.starttime));
        if let Some(Owner::Task(idx)) = owner {
            if let Some(run) = self.run_mut(idx) {
                run.cpu_reaped_s += reaped.cpu_s;
                run.maxrss_reaped = run.maxrss_reaped.max(reaped.maxrss_bytes);
            }
        }
        true
    }

    fn on_leader_exit(&mut self, idx: usize, pid: i32) {
        let seq = self.snapshot.seq;
        let State::Running(run) = &self.states[idx] else {
            return;
        };
        if self.in_kill_delay(run) {
            // Hold the zombie: the group keeps its grace period (K2).
            self.run_mut(idx).expect("running").held_since_scan = Some(seq);
            // A scan soon shows whether anything of the task is left.
            self.next_tick = self
                .next_tick
                .min(Instant::now() + Duration::from_millis(50));
        } else {
            self.finish_leader(idx, pid);
        }
    }

    /// Ends held tasks whose processes are all gone (seen by a scan after
    /// the main process exited) or whose kill delay is over.
    fn release_held(&mut self) {
        let mut release = Vec::new();
        for (idx, run) in self.running() {
            let Some(since) = run.held_since_scan else {
                continue;
            };
            let empty =
                self.snapshot.seq > since && !self.snapshot.task_has_live_process(idx, run.pid);
            if empty || !self.in_kill_delay(run) {
                release.push((idx, run.pid));
            }
        }
        for (idx, pid) in release {
            self.finish_leader(idx, pid);
        }
    }

    /// Kills what is left of the task's process group while its id is still
    /// reserved by the unreaped main process, then reaps it.
    fn finish_leader(&mut self, idx: usize, pid: i32) {
        sys::kill(-pid, libc::SIGKILL);
        let Some(reaped) = sys::reap(pid) else {
            return;
        };
        self.leaders.remove(&pid);
        self.end_task(idx, reaped);
    }

    fn end_task(&mut self, idx: usize, reaped: Reaped) {
        let State::Running(run) = std::mem::replace(&mut self.states[idx], State::Done) else {
            return;
        };
        // Leftover processes outside the process group (setsid, reparented)
        // known from the last scan. Newer ones are killed by the next tick,
        // which treats every process of an ended task as a leftover.
        for (stat, owner) in &self.snapshot.procs {
            if *owner == Owner::Task(idx) {
                sys::kill_verified(stat.pid, stat.starttime, libc::SIGKILL);
            }
        }
        if let Some(tmpdir) = run.tmpdir.clone() {
            remove_in_background(tmpdir);
        }
        if run.interrupted {
            // Its line is written; its per-task files wait for its output.
            self.pending.push(Pending {
                idx,
                line: None,
                out: run.out,
                err: run.err,
                ended: Instant::now(),
            });
            return;
        }
        let oom_after = self.oom_kill_count();
        let facts = EndFacts {
            exit: reaped.exit,
            mem_killed: run.mem_killed,
            time_killed: run.term_sent.is_some(),
            oom_kill_rose: matches!((run.oom_before, oom_after), (Some(b), Some(a)) if a > b),
        };
        let outcome = classify(facts);
        let (exit_code, signal) = match reaped.exit {
            Exit::Code(code) => (Some(code), None),
            Exit::Signal(signal) => (None, Some(signal)),
        };
        let wall_s = run.started.elapsed().as_secs_f64();
        let at = now_unix();
        let line = ManifestLine::Finished {
            task_id: self.task(idx).task_id.clone(),
            at,
            started_at: (at - wall_s).max(0.0),
            outcome,
            exit_code,
            signal,
            wall_s,
            cpu_s: reaped.cpu_s + run.cpu_reaped_s,
            peak_rss_bytes: run.peak_sampled,
            maxrss_bytes: Some(reaped.maxrss_bytes.max(run.maxrss_reaped)).filter(|&m| m > 0),
            overhead_s: run.overhead_s,
            // Set when the line is written (`flush_pending`).
            stdout_extents: Vec::new(),
            stderr_extents: Vec::new(),
            output_complete: false,
        };
        if outcome != Outcome::Ok {
            log(&format!(
                "task {} ended: {outcome:?} ({:?})",
                self.task(idx).task_id,
                reaped.exit
            ));
        }
        self.pending.push(Pending {
            idx,
            line: Some(line),
            out: run.out,
            err: run.err,
            ended: Instant::now(),
        });
    }

    /// A pipe's extents in its stream so far, and whether they are complete.
    /// The extents are cloned here only, when a line is written (S4);
    /// "complete" means done and no byte lost to a failed write (S3).
    fn extents(&self, token: Option<Token>) -> (Vec<Extent>, bool) {
        match token {
            Some(token) => {
                let status = self.io.status(token);
                (status.extents, status.done && status.lost == 0)
            }
            None => (Vec::new(), true),
        }
    }

    /// Bytes of a task's output lost to failed writes.
    fn lost(&self, out: Option<Token>, err: Option<Token>) -> u64 {
        [out, err]
            .into_iter()
            .flatten()
            .map(|t| self.io.progress(t).lost)
            .sum()
    }

    /// Asks the writer for the per-task files of a task (Q8 (ii)).
    fn copy_task_files(
        &self,
        idx: usize,
        out: Vec<Extent>,
        err: Vec<Extent>,
        text: Option<String>,
    ) {
        self.io.copy(TaskFiles {
            out_path: self.task_file(idx, "out"),
            err_path: self.task_file(idx, "err"),
            out_extents: out,
            err_extents: err,
            err_text: text,
        });
    }

    fn all_task_files(&self) -> bool {
        self.batch.worker.task_output_files() == TaskOutputFiles::All
    }

    /// Writes the pending `finished` lines whose output is complete, or
    /// that waited long enough, or all of them with `force`.
    fn flush_pending(&mut self, force: bool) {
        let now = Instant::now();
        let mut keep = Vec::new();
        let mut hits = Vec::new();
        for mut pending in std::mem::take(&mut self.pending) {
            let done = [pending.out, pending.err]
                .into_iter()
                .flatten()
                .all(|t| self.io.progress(t).done);
            let force = force || self.sigterm_killed();
            if !(force || done || now >= self.pending_deadline(&pending)) {
                keep.push(pending);
                continue;
            }
            let (out, out_done) = self.extents(pending.out);
            let (err, err_done) = self.extents(pending.err);
            let lost = self.lost(pending.out, pending.err);
            if lost > 0 {
                log(&format!(
                    "task {}: {lost} bytes of its output were lost to failed writes",
                    self.task(pending.idx).task_id
                ));
            }
            let failed = !matches!(
                pending.line,
                Some(ManifestLine::Finished {
                    outcome: Outcome::Ok,
                    ..
                })
            );
            if failed || self.all_task_files() {
                self.copy_task_files(pending.idx, out.clone(), err.clone(), None);
            }
            if let Some(ManifestLine::Finished {
                task_id,
                stdout_extents,
                stderr_extents,
                output_complete,
                outcome,
                ..
            }) = &mut pending.line
            {
                *stdout_extents = out;
                *stderr_extents = err;
                *output_complete = out_done && err_done;
                if !done {
                    log(&format!(
                        "task {task_id}: its output was not complete {:?} after it ended",
                        now - pending.ended
                    ));
                }
                // A failure the worker did not cause itself may be the
                // start of a termination (Slurm signals all processes): R16.
                if !matches!(
                    outcome,
                    Outcome::Ok | Outcome::MemLimit | Outcome::TimeLimit
                ) {
                    self.recent.push(Recent {
                        at: pending.ended,
                        line: pending.line.clone().expect("a line"),
                    });
                }
            }
            if let Some(line) = &pending.line {
                self.manifest.write(line);
                if let ManifestLine::Finished {
                    outcome,
                    wall_s,
                    peak_rss_bytes,
                    maxrss_bytes,
                    ..
                } = line
                {
                    match outcome {
                        Outcome::TimeLimit => hits.push((pending.idx, Hit::Time, *wall_s)),
                        Outcome::MemLimit => hits.push((
                            pending.idx,
                            Hit::Mem,
                            (*peak_rss_bytes).max(maxrss_bytes.unwrap_or(0)) as f64,
                        )),
                        _ => {}
                    }
                }
            }
            [pending.out, pending.err]
                .into_iter()
                .flatten()
                .for_each(|t| self.io.forget(t));
        }
        self.pending = keep;
        for (idx, hit, measured) in hits {
            self.retry_in_worker(idx, hit, measured);
        }
    }

    /// After a time or memory limit hit (its `finished` line is written):
    /// runs the task again in this worker with only that limit doubled, if
    /// that fits the worker ([`sls_admission::retry`]); the retry waits for
    /// admission like any other task. Otherwise the plugin re-plans it.
    fn retry_in_worker(&mut self, idx: usize, hit: Hit, measured: f64) {
        let task_id = self.task(idx).task_id.clone();
        if self.phase != Phase::Normal || self.finishing {
            if self.task(idx).retry.is_some() {
                log(&format!(
                    "task {task_id}: not retried in this worker (it is stopping)"
                ));
            }
            return;
        }
        let budget = time_budget(self.end_at_unix - now_unix(), self.batch.worker.grace_s);
        let next = match retry_limits(
            self.task(idx),
            self.batch.worker.retry.as_ref(),
            self.capacity,
            hit,
            measured,
            budget,
        ) {
            Ok(next) => next,
            Err(reason) => {
                if self.task(idx).retry.is_some() {
                    log(&format!(
                        "task {task_id}: not retried in this worker ({reason}): \
                         left to the plugin"
                    ));
                }
                return;
            }
        };
        let task = &mut self.batch.tasks[idx];
        task.time_limit_s = next.time_limit_s;
        task.mem_limit_bytes = next.mem_limit_bytes;
        task.admission_mem_bytes = next.admission_mem_bytes;
        task.planned_time_s = next.planned_time_s;
        if next.counted {
            if let Some(retry) = task.retry.as_mut() {
                let left = match hit {
                    Hit::Time => &mut retry.time_retries_left,
                    Hit::Mem => &mut retry.mem_retries_left,
                };
                if let Some(n) = left.as_mut() {
                    *n = n.saturating_sub(1);
                }
            }
        }
        self.limits[idx] = next.mem_limit_bytes;
        self.attempts[idx] += 1;
        let attempt = self.attempts[idx];
        log(&format!(
            "task {task_id}: retried in this worker (attempt {attempt}) with memory limit \
             {} bytes, time limit {:.0} s",
            next.mem_limit_bytes, next.time_limit_s
        ));
        self.manifest.write(&ManifestLine::Retried {
            task_id,
            at: now_unix(),
            attempt,
            time_limit_s: next.time_limit_s,
            mem_limit_bytes: next.mem_limit_bytes,
            admission_mem_bytes: next.admission_mem_bytes,
            planned_time_s: next.planned_time_s,
        });
        self.states[idx] = State::Waiting;
    }

    fn admit(&mut self) {
        let waiting: Vec<usize> = self
            .order
            .iter()
            .copied()
            .filter(|&i| matches!(self.states[i], State::Waiting))
            .collect();
        if waiting.is_empty() {
            return;
        }
        let (mut used_cores, mut used_mem) = (0u32, 0u64);
        for (idx, state) in self.states.iter().enumerate() {
            if matches!(state, State::Running(_) | State::Preparing) {
                used_cores += self.task(idx).threads;
                used_mem += self.task(idx).admission_mem_bytes;
            }
        }
        let mut free = Free {
            cores: self.capacity.cores.saturating_sub(used_cores),
            mem_bytes: self
                .capacity
                .mem_bytes
                .saturating_sub(used_mem)
                .saturating_sub(self.snapshot.orphan_mem),
            time_s: time_budget(self.end_at_unix - now_unix(), self.batch.worker.grace_s),
        };
        let needs: Vec<Need> = waiting.iter().map(|&i| Need::of(self.task(i))).collect();
        let verdicts = admit(&mut free, self.capacity, &needs);
        for (&idx, verdict) in waiting.iter().zip(verdicts) {
            match verdict {
                Verdict::Start => self.prepare(idx),
                Verdict::Never(reason) => self.not_started(idx, reason),
                Verdict::Wait => {}
            }
        }
        let active = self
            .states
            .iter()
            .any(|s| matches!(s, State::Running(_) | State::Preparing));
        if !active && self.states.iter().any(|s| matches!(s, State::Waiting)) {
            // Only worker-level (orphan) memory can keep a task that fits the
            // empty worker from starting; it is freed only at exit.
            log(&format!(
                "untagged orphans use {} bytes: the remaining tasks do not fit",
                self.snapshot.orphan_mem
            ));
            for idx in self.order.clone() {
                if matches!(self.states[idx], State::Waiting) {
                    self.not_started(idx, NotStartedReason::DoesNotFit);
                }
            }
        }
    }

    fn not_started(&mut self, idx: usize, reason: NotStartedReason) {
        self.states[idx] = State::Done;
        self.manifest.write(&ManifestLine::NotStarted {
            task_id: self.task(idx).task_id.clone(),
            at: now_unix(),
            reason,
        });
    }

    /// The task's stdout/stderr file.
    fn task_file(&self, idx: usize, extension: &str) -> PathBuf {
        self.dir
            .join(crate::TASKS_DIR_NAME)
            .join(format!("{}.{extension}", self.task(idx).task_id))
    }

    /// A task that ended before it ran (`error`, or `interrupted` for a
    /// problem of the worker, K3): the message goes to its `.err` file
    /// (written by the writer thread) and the manifest.
    fn end_before_start(&mut self, idx: usize, outcome: Outcome, message: &str, overhead_s: f64) {
        log(&format!("task {}: {message}", self.task(idx).task_id));
        self.copy_task_files(
            idx,
            Vec::new(),
            Vec::new(),
            Some(format!("slurm-lustre-scheduler: {message}\n")),
        );
        self.states[idx] = State::Done;
        let at = now_unix();
        self.manifest.write(&ManifestLine::Finished {
            task_id: self.task(idx).task_id.clone(),
            at,
            started_at: at,
            outcome,
            exit_code: None,
            signal: None,
            wall_s: 0.0,
            cpu_s: 0.0,
            peak_rss_bytes: 0,
            maxrss_bytes: None,
            overhead_s,
            stdout_extents: Vec::new(),
            stderr_extents: Vec::new(),
            output_complete: true,
        });
    }

    /// Step 2 on a helper thread: the task's tmp dir, deleting the old
    /// outputs and logs, creating their parents. Its duration is the
    /// overhead.
    fn prepare(&mut self, idx: usize) {
        self.states[idx] = State::Preparing;
        let task = self.task(idx).clone();
        let tmp_root = self.dir.join(crate::TMP_DIR_NAME);
        let tmpdir = if self.batch.worker.per_task_tmpdir {
            tmp_root.join(task.task_id.as_str())
        } else {
            tmp_root
        };
        let (tx, wake) = (self.prepared_tx.clone(), self.wake.clone());
        let spawned = std::thread::Builder::new()
            .name("sls-prepare".into())
            .spawn(move || {
                let begin = Instant::now();
                let result = fs::create_dir_all(&tmpdir)
                    .map_err(|e| format!("cannot create {}: {e}", tmpdir.display()))
                    .and_then(|()| task::prepare(&task));
                let _ = tx.send(Prepared {
                    idx,
                    tmpdir,
                    result,
                    overhead_s: begin.elapsed().as_secs_f64(),
                });
                wake.notify();
            });
        if let Err(e) = spawned {
            self.end_before_start(
                idx,
                Outcome::Interrupted,
                &format!("cannot start a preparation thread: {e}"),
                0.0,
            );
        }
    }

    /// Spawns the tasks whose preparation finished.
    fn start_prepared(&mut self) {
        while let Ok(prepared) = self.prepared_rx.try_recv() {
            let idx = prepared.idx;
            if !matches!(self.states[idx], State::Preparing) {
                // The worker stopped meanwhile (`not_started` written).
                continue;
            }
            match prepared.result {
                Err(message) => {
                    self.end_before_start(idx, Outcome::Error, &message, prepared.overhead_s)
                }
                Ok(()) => self.spawn(idx, prepared.tmpdir, prepared.overhead_s),
            }
        }
    }

    fn spawn(&mut self, idx: usize, tmpdir: PathBuf, overhead_s: f64) {
        let task = self.task(idx).clone();
        let oom_before = self.oom_kill_count();
        // The task's clock starts before the fork (K8).
        let started = Instant::now();
        let spawned = match task::spawn(&task, &tmpdir, self.oom_score_adj, self.nofile) {
            Ok(spawned) => spawned,
            Err(e) => {
                let outcome = if task::spawn_error_is_permanent(&e) {
                    Outcome::Error
                } else {
                    Outcome::Interrupted
                };
                let message = format!("cannot start {}: {e}", task.executable);
                return self.end_before_start(idx, outcome, &message, overhead_s);
            }
        };
        let mut tokens = [None, None];
        for (slot, (fd, stream, extension)) in [
            (spawned.stdout, Stream::Out, "out"),
            (spawned.stderr, Stream::Err, "err"),
        ]
        .into_iter()
        .enumerate()
        {
            match self.io.add(fd, stream) {
                Ok(token) => tokens[slot] = Some(token),
                Err(e) => log(&format!(
                    "task {}: cannot watch its {extension}: {e}",
                    task.task_id
                )),
            }
        }
        self.leaders.insert(spawned.pid, idx);
        let at = now_unix();
        self.manifest.write(&ManifestLine::Started {
            task_id: task.task_id.clone(),
            at,
            pid: spawned.pid as u32,
        });
        self.states[idx] = State::Running(Box::new(Run {
            pid: spawned.pid,
            started,
            out: tokens[0],
            err: tokens[1],
            overhead_s,
            term_sent: None,
            kill_sent: false,
            mem_killed: false,
            oom_before,
            peak_sampled: 0,
            cpu_live_s: 0.0,
            cpu_reaped_s: 0.0,
            maxrss_reaped: 0,
            tmpdir: self.batch.worker.per_task_tmpdir.then_some(tmpdir),
            interrupted: false,
            held_since_scan: None,
        }));
    }

    /// `not_started {reason: stopping}` for every waiting task, and with
    /// `preparing` also for the admitted ones not spawned yet.
    fn stop_admission(&mut self, preparing: bool) {
        for idx in self.order.clone() {
            let stop = match self.states[idx] {
                State::Waiting => true,
                State::Preparing => preparing,
                _ => false,
            };
            if stop {
                self.not_started(idx, NotStartedReason::Stopping);
            }
        }
    }

    /// `interrupted` lines for the running tasks, with their measurements
    /// so far. A task the worker is already killing for its own limit keeps
    /// that outcome (K6).
    fn write_interrupted(&mut self) {
        let mut lines = Vec::new();
        for idx in 0..self.states.len() {
            let task_id = self.task(idx).task_id.clone();
            let Some((out, err)) = self.run_mut(idx).map(|run| (run.out, run.err)) else {
                continue;
            };
            let (stdout_extents, out_done) = self.extents(out);
            let (stderr_extents, err_done) = self.extents(err);
            let run = self.run_mut(idx).expect("running");
            if run.interrupted || run.term_sent.is_some() || run.mem_killed {
                continue;
            }
            run.interrupted = true;
            let wall_s = run.started.elapsed().as_secs_f64();
            let at = now_unix();
            lines.push(ManifestLine::Interrupted {
                task_id,
                at,
                started_at: (at - wall_s).max(0.0),
                wall_s,
                cpu_s: run.cpu_live_s + run.cpu_reaped_s,
                peak_rss_bytes: run.peak_sampled,
                maxrss_bytes: Some(run.maxrss_reaped).filter(|&m| m > 0),
                overhead_s: run.overhead_s,
                stdout_extents,
                stderr_extents,
                output_complete: out_done && err_done,
            });
        }
        for line in &lines {
            self.manifest.write(line);
        }
    }

    fn signal_running(&mut self, signal: libc::c_int) {
        let running: Vec<usize> = self.running().map(|(i, _)| i).collect();
        for idx in running {
            self.signal_task(idx, signal);
        }
    }

    fn on_usr1(&mut self) {
        if self.phase == Phase::Normal {
            log("USR1: no more tasks are started");
            self.phase = Phase::NoAdmission;
            self.stop_admission(false);
        }
    }

    fn on_term_lead(&mut self) {
        log("walltime − term lead reached: interrupting the running tasks");
        self.stop_admission(true);
        self.write_interrupted();
        self.manifest.sync();
        self.signal_running(libc::SIGTERM);
        self.phase = Phase::TermLead {
            kill_at: Instant::now() + dur(self.batch.worker.term_lead_kill_delay()),
            killed: false,
        };
    }

    /// Writes the `interrupted` versions of failures within the window
    /// before a SIGTERM (R16).
    fn reclassify_recent(&mut self) {
        let now = Instant::now();
        for recent in std::mem::take(&mut self.recent) {
            if now.duration_since(recent.at) <= INTERRUPT_WINDOW {
                let mut line = recent.line;
                if let ManifestLine::Finished { outcome, at, .. } = &mut line {
                    *outcome = Outcome::Interrupted;
                    *at = now_unix();
                }
                self.manifest.write(&line);
            }
        }
    }

    fn on_sigterm(&mut self) {
        if matches!(self.phase, Phase::Sigterm { .. }) {
            return;
        }
        log("SIGTERM: interrupting the running tasks");
        self.flush_pending(true);
        self.stop_admission(true);
        self.write_interrupted();
        self.reclassify_recent();
        self.manifest.write(&ManifestLine::WorkerDone {
            at: now_unix(),
            reason: WorkerDoneReason::Sigterm,
        });
        self.worker_done_written = true;
        self.manifest.sync();
        self.signal_running(libc::SIGTERM);
        let kill_at = Instant::now() + dur(self.batch.worker.sigterm_wait());
        self.hard_deadline = self.hard_deadline.min(kill_at + SIGTERM_CLEANUP);
        self.phase = Phase::Sigterm {
            kill_at,
            killed: false,
        };
    }

    fn enforce_phase_kill(&mut self) {
        let now = Instant::now();
        match self.phase {
            Phase::TermLead {
                kill_at,
                killed: false,
            } if now >= kill_at => {
                log("tasks still running after the term lead: SIGKILL");
                self.signal_running(libc::SIGKILL);
                self.phase = Phase::TermLead {
                    kill_at,
                    killed: true,
                };
            }
            Phase::Sigterm {
                kill_at,
                killed: false,
            } if now >= kill_at => {
                if self.running().next().is_some() {
                    log("tasks still running after SIGTERM: SIGKILL");
                }
                self.signal_running(libc::SIGKILL);
                self.phase = Phase::Sigterm {
                    kill_at,
                    killed: true,
                };
            }
            _ => {}
        }
        self.recent
            .retain(|r| now.duration_since(r.at) <= INTERRUPT_WINDOW);
    }

    /// During `finish`: waits until `done` holds or the finish deadline,
    /// still handling signals (K11): a SIGTERM writes `worker_done` (if not
    /// yet written), fsyncs, and shortens the deadline.
    fn finish_wait(&mut self, mut done: impl FnMut(&mut Self) -> bool) -> bool {
        loop {
            if done(self) {
                return true;
            }
            if Instant::now() >= self.finish_deadline {
                return false;
            }
            let deadline = self
                .finish_deadline
                .min(Instant::now() + Duration::from_millis(50));
            self.poll_until(deadline);
            for signal in sys::read_signals(&self.signals) {
                if matches!(signal, libc::SIGTERM | libc::SIGINT) {
                    log("SIGTERM while finishing");
                    if !self.worker_done_written {
                        self.manifest.write(&ManifestLine::WorkerDone {
                            at: now_unix(),
                            reason: WorkerDoneReason::Sigterm,
                        });
                        self.worker_done_written = true;
                    }
                    self.manifest.sync();
                    self.hard_deadline = self.hard_deadline.min(Instant::now() + SIGTERM_CLEANUP);
                    self.finish_deadline = self.finish_deadline.min(self.hard_deadline);
                }
            }
        }
    }

    /// `now + wait`, but never after the hard deadline.
    fn bounded(&self, wait: Duration) -> Instant {
        (Instant::now() + wait).min(self.hard_deadline)
    }

    /// At the hard deadline with tasks left (R4): every task gets an end
    /// line. A held main process is reaped (its normal `finished` line); a
    /// task the worker was killing for its own limit gets a `finished` line
    /// with that outcome and the measurements so far; any other running
    /// task `interrupted`; a preparing one `not_started {stopping}`.
    fn end_unfinished(&mut self) {
        self.stop_admission(true);
        let held: Vec<(usize, i32)> = self
            .running()
            .filter(|(_, run)| run.held_since_scan.is_some())
            .map(|(idx, run)| (idx, run.pid))
            .collect();
        for (idx, pid) in held {
            self.finish_leader(idx, pid);
        }
        self.write_interrupted();
        for idx in 0..self.states.len() {
            let State::Running(run) = &self.states[idx] else {
                continue;
            };
            let (pid, out, err) = (run.pid, run.out, run.err);
            let outcome = if run.mem_killed {
                Some(Outcome::MemLimit)
            } else if run.term_sent.is_some() {
                Some(Outcome::TimeLimit)
            } else {
                None
            };
            let (stdout_extents, out_done) = self.extents(out);
            let (stderr_extents, err_done) = self.extents(err);
            // A task cut short: its per-task files with the output so far.
            self.copy_task_files(idx, stdout_extents.clone(), stderr_extents.clone(), None);
            if let Some(outcome) = outcome {
                let task_id = self.task(idx).task_id.clone();
                let State::Running(run) = &self.states[idx] else {
                    continue;
                };
                let wall_s = run.started.elapsed().as_secs_f64();
                let at = now_unix();
                let line = ManifestLine::Finished {
                    task_id,
                    at,
                    started_at: (at - wall_s).max(0.0),
                    outcome,
                    exit_code: None,
                    signal: None,
                    wall_s,
                    cpu_s: run.cpu_live_s + run.cpu_reaped_s,
                    peak_rss_bytes: run.peak_sampled,
                    maxrss_bytes: Some(run.maxrss_reaped).filter(|&m| m > 0),
                    overhead_s: run.overhead_s,
                    stdout_extents,
                    stderr_extents,
                    output_complete: out_done && err_done,
                };
                self.manifest.write(&line);
            }
            log(&format!(
                "task {} still running at the deadline: SIGKILL",
                self.task(idx).task_id
            ));
            self.signal_task(idx, libc::SIGKILL);
            // From now on an ordinary child: reaped without a task.
            self.leaders.remove(&pid);
            self.states[idx] = State::Done;
        }
        self.flush_pending(true);
        self.manifest.sync();
    }

    fn finish(&mut self) -> ExitStatus {
        self.finishing = true;
        if self
            .states
            .iter()
            .any(|s| matches!(s, State::Running(_) | State::Preparing))
        {
            self.end_unfinished();
        }
        // Untagged orphans and leftovers: kill and reap (no slow reads).
        self.finish_deadline = self.bounded(KILL_LEFTOVERS);
        let all_gone = self.finish_wait(|w| {
            w.reap_all();
            // Unknown reparented processes count as orphans and die (S5).
            w.snapshot = w
                .tracker
                .scan(w.me, &w.leaders, &w.tags, &w.limits, false, true);
            for (stat, owner) in &w.snapshot.procs {
                if *owner == Owner::Orphan {
                    log(&format!("killing untagged orphan {}", stat.pid));
                }
                sys::kill_verified(stat.pid, stat.starttime, libc::SIGKILL);
            }
            w.snapshot.procs.is_empty()
        });
        if !all_gone {
            log(&format!(
                "{} processes did not die",
                self.snapshot.procs.len()
            ));
        }
        // The task output, within the hard deadline (after a SIGTERM only
        // briefly: KillWait is 30 s).
        self.finish_deadline = self.bounded(WRITER_WAIT);
        self.io.close();
        if self.finish_wait(|w| w.io.try_finished().is_some()) {
            let stats = self.io.try_finished().expect("finished");
            log(&format!(
                "task output: at most {} bytes buffered, {} write errors",
                stats.max_total_pending, stats.write_errors
            ));
        } else {
            log("task output was not completely written");
        }
        self.flush_pending(true);
        if !self.worker_done_written {
            let reason = match self.phase {
                Phase::TermLead { .. } => WorkerDoneReason::TermLead,
                _ => WorkerDoneReason::Completed,
            };
            self.manifest.write(&ManifestLine::WorkerDone {
                at: now_unix(),
                reason,
            });
            self.worker_done_written = true;
        }
        self.manifest.sync();
        // Emptying tmp/ (Lustre unlinks) on a helper thread, bounded.
        let (tx, rx) = mpsc::channel();
        let (tmp, wake) = (self.dir.join(crate::TMP_DIR_NAME), self.wake.clone());
        let _ = std::thread::Builder::new()
            .name("sls-rm".into())
            .spawn(move || {
                empty_dir(&tmp);
                let _ = tx.send(());
                wake.notify();
            });
        self.finish_deadline = self.bounded(WRITER_WAIT);
        if !self.finish_wait(|_| rx.try_recv().is_ok()) {
            log("tmp/ was not emptied in time");
        }
        log(&format!(
            "done: {} smaps_rollup reads, worker CPU {:.3} s",
            self.tracker.pss_reads(),
            sys::own_cpu_seconds()
        ));
        0
    }
}

/// Removes the contents of `dir`, keeping `dir` itself.
fn empty_dir(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let result = match entry.file_type() {
            Ok(t) if t.is_dir() => fs::remove_dir_all(&path),
            _ => fs::remove_file(&path),
        };
        if let Err(e) = result {
            log(&format!("cannot remove {}: {e}", path.display()));
        }
    }
}
