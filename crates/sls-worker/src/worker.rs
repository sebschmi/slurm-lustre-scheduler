//! The worker's main thread: admission, process tracking, limits, signals
//! and the manifest (plan §1.3, §3.3).
//!
//! **Threads.** The main thread owns all state and runs one event loop. It
//! blocks SIGCHLD, SIGUSR1, SIGTERM and SIGINT before any other thread
//! exists and receives them through a `signalfd`, which it `poll`s with a
//! timeout up to the next deadline (watchdog tick, a task's time limit, a
//! kill delay, walltime − `term_lead_s`). Tasks reset their signal mask to
//! empty between fork and exec. Other threads: the output
//! reader and writer ([`crate::io`]) and the manifest fsync timer
//! ([`crate::manifest`]).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use sls_admission::{admit, time_budget, Capacity, Free, Need, Verdict};
use sls_schema::batch::{Batch, Task};
use sls_schema::manifest::{
    ManifestHeader, ManifestLine, NotStartedReason, Outcome, WorkerDoneReason,
};
use sls_schema::{SlurmJobId, V1};

use crate::io::{IoHub, Token};
use crate::manifest::Manifest;
use crate::outcome::{classify, job_end_time, EndFacts};
use crate::procfs::{self, Stat};
use crate::sys::{self, Exit, Reaped};
use crate::task;
use crate::{log, now_unix, INTERRUPT_WINDOW};

/// Who a process belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    Task(usize),
    /// Reparented to the worker without a readable `SLS_TASK_ID`.
    Orphan,
}

/// A running task.
struct Run {
    pid: i32,
    started: Instant,
    started_unix: f64,
    /// The stdout and stderr streams.
    out: Option<Token>,
    err: Option<Token>,
    overhead_s: f64,
    /// When the time-limit SIGTERM was sent.
    term_sent: Option<Instant>,
    kill_sent: bool,
    mem_killed: bool,
    oom_before: Option<u64>,
    peak_sampled: u64,
    /// CPU seconds of the live processes at the last scan.
    cpu_live_s: f64,
    /// CPU seconds and max RSS of descendants the worker reaped itself.
    cpu_reaped_s: f64,
    maxrss_reaped: u64,
    tmpdir: Option<PathBuf>,
    /// An `interrupted` line was written: no further line for this task.
    interrupted: bool,
}

enum State {
    Waiting,
    Running(Box<Run>),
    Done,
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
/// `stdout_bytes`/`stderr_bytes` are final (at most [`OUTPUT_WAIT`]).
struct Pending {
    line: ManifestLine,
    out: Option<Token>,
    err: Option<Token>,
    reaped: Instant,
}

/// How long a `finished` line waits for the task's output streams to end
/// (a process that escaped the kill, e.g. an untagged orphan, can hold a
/// pipe open until the worker exits).
const OUTPUT_WAIT: Duration = Duration::from_secs(2);

/// The pid → owner map, keyed by (pid, starttime).
#[derive(Default)]
struct Tracker {
    owners: HashMap<(i32, u64), Owner>,
    logged_orphans: HashSet<(i32, u64)>,
}

impl Tracker {
    /// One `/proc` scan: every process in the worker's subtree with its
    /// owner. A direct child of the worker is a task's main process, a
    /// known process, or a reparented one, identified by `SLS_TASK_ID`
    /// (else an orphan); deeper processes belong to their parent's owner.
    fn scan(
        &mut self,
        me: i32,
        leaders: &HashMap<i32, usize>,
        tags: &HashMap<String, usize>,
    ) -> Vec<(Stat, Owner)> {
        let stats: Vec<Stat> = procfs::list_pids()
            .into_iter()
            .filter_map(procfs::read_stat)
            .collect();
        let mut children: HashMap<i32, Vec<usize>> = HashMap::new();
        for (i, stat) in stats.iter().enumerate() {
            children.entry(stat.ppid).or_default().push(i);
        }
        let mut result = Vec::new();
        let mut owners = HashMap::new();
        let mut visited = HashSet::new();
        let mut stack: Vec<(usize, Option<Owner>)> = children
            .get(&me)
            .map(|c| c.iter().map(|&i| (i, None)).collect())
            .unwrap_or_default();
        while let Some((i, inherited)) = stack.pop() {
            let stat = stats[i];
            if !visited.insert(stat.pid) {
                continue;
            }
            let key = (stat.pid, stat.starttime);
            let owner = self.owners.get(&key).copied().unwrap_or_else(|| {
                inherited.unwrap_or_else(|| {
                    if let Some(&idx) = leaders.get(&stat.pid) {
                        Owner::Task(idx)
                    } else {
                        procfs::task_tag(stat.pid)
                            .and_then(|tag| tags.get(&tag).copied())
                            .map_or(Owner::Orphan, Owner::Task)
                    }
                })
            });
            owners.insert(key, owner);
            result.push((stat, owner));
            for &child in children.get(&stat.pid).into_iter().flatten() {
                stack.push((child, Some(owner)));
            }
        }
        self.owners = owners;
        result
    }
}

struct Worker {
    dir: PathBuf,
    batch: Batch,
    capacity: Capacity,
    /// Task indices in admission order.
    order: Vec<usize>,
    states: Vec<State>,
    tags: HashMap<String, usize>,
    leaders: HashMap<i32, usize>,
    tracker: Tracker,
    /// The processes of the last scan.
    procs: Vec<(Stat, Owner)>,
    orphan_mem: u64,
    manifest: Manifest,
    io: Option<IoHub>,
    signals: OwnedFd,
    me: i32,
    clock_ticks: f64,
    oom_score_adj: i32,
    memory_events: Option<PathBuf>,
    end_at_unix: f64,
    term_lead_at: Instant,
    phase: Phase,
    worker_done_written: bool,
    recent: Vec<Recent>,
    pending: Vec<Pending>,
    watchdog: Duration,
    next_tick: Instant,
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

impl Worker {
    fn new(dir: &Path, batch: Batch, signal_list: &[libc::c_int]) -> Result<Worker, String> {
        let signals = sys::signalfd(signal_list).map_err(|e| format!("signalfd: {e}"))?;
        sys::set_child_subreaper().map_err(|e| format!("PR_SET_CHILD_SUBREAPER: {e}"))?;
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
        let buffer = usize::try_from(spec.io_buffer_bytes).unwrap_or(usize::MAX);
        let io = IoHub::start(buffer, write_delay).map_err(|e| format!("I/O threads: {e}"))?;
        let mut order: Vec<usize> = (0..batch.tasks.len()).collect();
        order.sort_by_key(|&i| batch.tasks[i].order);
        let tags = batch
            .tasks
            .iter()
            .enumerate()
            .map(|(i, t)| (t.task_id.as_str().to_owned(), i))
            .collect();
        let watchdog = dur(spec.watchdog_interval_s);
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
            states: batch.tasks.iter().map(|_| State::Waiting).collect(),
            order,
            tags,
            leaders: HashMap::new(),
            tracker: Tracker::default(),
            procs: Vec::new(),
            orphan_mem: 0,
            manifest,
            io: Some(io),
            signals,
            me: std::process::id() as i32,
            clock_ticks: sys::clock_ticks(),
            oom_score_adj: task::task_oom_score_adj(),
            memory_events,
            end_at_unix,
            term_lead_at,
            phase: Phase::Normal,
            worker_done_written: false,
            recent: Vec::new(),
            pending: Vec::new(),
            watchdog,
            next_tick: started,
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

    fn any_running(&self) -> bool {
        self.running().next().is_some()
    }

    fn any_waiting(&self) -> bool {
        self.states.iter().any(|s| matches!(s, State::Waiting))
    }

    fn main(&mut self) -> ExitStatus {
        loop {
            self.wait_for_event();
            for signal in sys::read_signals(&self.signals) {
                match signal {
                    libc::SIGUSR1 => self.on_usr1(),
                    libc::SIGTERM | libc::SIGINT => self.on_sigterm(),
                    _ => {}
                }
            }
            self.reap_all();
            self.flush_pending(false);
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
            if self.phase == Phase::Normal {
                self.admit();
            }
            if !self.any_running() && !self.any_waiting() && self.pending.is_empty() {
                break;
            }
        }
        self.finish()
    }

    /// Sleeps until a signal arrives or the next deadline.
    fn wait_for_event(&self) {
        let mut deadline = self.next_tick;
        // Interrupted tasks are past their limits' concern (the phase kill
        // deadline covers them): skipping them avoids a busy loop.
        for (idx, run) in self.running().filter(|(_, run)| !run.interrupted) {
            let limit = run.started + dur(self.task(idx).time_limit_s);
            match run.term_sent {
                None => deadline = deadline.min(limit),
                Some(sent) if !run.kill_sent => {
                    deadline = deadline.min(sent + dur(self.batch.worker.kill_delay()));
                }
                Some(_) => {}
            }
        }
        for pending in &self.pending {
            deadline = deadline.min(pending.reaped + OUTPUT_WAIT);
        }
        match self.phase {
            Phase::Normal | Phase::NoAdmission => deadline = deadline.min(self.term_lead_at),
            Phase::TermLead {
                kill_at,
                killed: false,
            }
            | Phase::Sigterm {
                kill_at,
                killed: false,
            } => {
                deadline = deadline.min(kill_at);
            }
            _ => {}
        }
        let timeout = deadline.saturating_duration_since(Instant::now());
        // Round up, so the deadline has passed when poll returns.
        let ms = (timeout.as_micros().div_ceil(1000)).min(i32::MAX as u128) as i32;
        let mut fds = vec![self.signals.as_raw_fd()];
        if let Some(io) = &self.io {
            fds.push(io.done_fd());
        }
        sys::poll_readable(&fds, Some(ms));
        if let Some(io) = &self.io {
            io.drain_done();
        }
    }

    fn run_mut(&mut self, idx: usize) -> Option<&mut Run> {
        match &mut self.states[idx] {
            State::Running(run) => Some(run),
            _ => None,
        }
    }

    fn scan(&mut self) {
        self.procs = self.tracker.scan(self.me, &self.leaders, &self.tags);
    }

    /// Sends `signal` to all processes of a running task: its process group
    /// (safe: the main process is not reaped yet, so the group id cannot be
    /// reused) and every tracked process outside it.
    fn signal_task(&self, idx: usize, signal: libc::c_int) {
        if let State::Running(run) = &self.states[idx] {
            sys::kill(-run.pid, signal);
        }
        for (stat, owner) in &self.procs {
            if *owner == Owner::Task(idx) {
                sys::kill_verified(stat.pid, stat.starttime, signal);
            }
        }
    }

    /// One watchdog tick: `/proc` scan, memory and CPU per task, the memory
    /// limits, leftovers of ended tasks and untagged orphans.
    fn tick(&mut self) {
        self.scan();
        let mut mem: HashMap<usize, u64> = HashMap::new();
        let mut cpu: HashMap<usize, u64> = HashMap::new();
        let mut orphan_mem = 0;
        let mut leftovers = Vec::new();
        for (stat, owner) in &self.procs {
            let bytes = if stat.state == b'Z' {
                0
            } else {
                procfs::mem_bytes(stat.pid)
            };
            match *owner {
                Owner::Task(idx) => {
                    if matches!(self.states[idx], State::Running(_)) {
                        *mem.entry(idx).or_default() += bytes;
                        *cpu.entry(idx).or_default() += stat.cpu_ticks;
                    } else {
                        leftovers.push(*stat);
                    }
                }
                Owner::Orphan => {
                    orphan_mem += bytes;
                    if self
                        .tracker
                        .logged_orphans
                        .insert((stat.pid, stat.starttime))
                    {
                        log(&format!(
                            "untagged orphan process {} ({}) counts as worker memory and is \
                             killed at exit",
                            stat.pid,
                            procfs::cmdline(stat.pid)
                        ));
                    }
                }
            }
        }
        self.orphan_mem = orphan_mem;
        for stat in leftovers {
            sys::kill_verified(stat.pid, stat.starttime, libc::SIGKILL);
        }
        let ticks = self.clock_ticks;
        let mut to_kill = Vec::new();
        for (idx, state) in self.states.iter_mut().enumerate() {
            let State::Running(run) = state else {
                continue;
            };
            let task = &self.batch.tasks[idx];
            let limit = task.mem_limit_bytes;
            let bytes = mem.get(&idx).copied().unwrap_or(0);
            run.peak_sampled = run.peak_sampled.max(bytes);
            run.cpu_live_s = cpu.get(&idx).copied().unwrap_or(0) as f64 / ticks;
            if bytes > limit && !run.mem_killed && !run.interrupted {
                run.mem_killed = true;
                log(&format!(
                    "task {}: memory {bytes} bytes above its limit {limit}: SIGKILL",
                    task.task_id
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
        if actions.is_empty() {
            return;
        }
        self.scan();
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

    /// Reaps every exited child: a task's main process ends the task; other
    /// (reparented) descendants add their CPU time and max RSS to their task.
    fn reap_all(&mut self) {
        while let Some(pid) = sys::peek_exited_child() {
            if let Some(&idx) = self.leaders.get(&pid) {
                // Kill what is left of its process group while the group id
                // is still reserved by the unreaped main process.
                sys::kill(-pid, libc::SIGKILL);
                let Some(reaped) = sys::reap(pid) else {
                    break;
                };
                self.leaders.remove(&pid);
                self.end_task(idx, reaped);
            } else {
                let stat = procfs::read_stat(pid);
                let Some(reaped) = sys::reap(pid) else {
                    break;
                };
                let owner =
                    stat.and_then(|s| self.tracker.owners.get(&(s.pid, s.starttime)).copied());
                if let Some(Owner::Task(idx)) = owner {
                    if let Some(run) = self.run_mut(idx) {
                        run.cpu_reaped_s += reaped.cpu_s;
                        run.maxrss_reaped = run.maxrss_reaped.max(reaped.maxrss_bytes);
                    }
                }
            }
        }
    }

    fn end_task(&mut self, idx: usize, reaped: Reaped) {
        let State::Running(run) = std::mem::replace(&mut self.states[idx], State::Done) else {
            return;
        };
        // Leftover processes outside the process group (setsid, reparented)
        // known from the last scan. Newer ones are killed by the next tick,
        // which treats every process of an ended task as a leftover; no
        // extra /proc scan per task (thousands of short tasks).
        for (stat, owner) in &self.procs {
            if *owner == Owner::Task(idx) {
                sys::kill_verified(stat.pid, stat.starttime, libc::SIGKILL);
            }
        }
        if let Some(tmpdir) = &run.tmpdir {
            let _ = fs::remove_dir_all(tmpdir);
        }
        if run.interrupted {
            if let Some(io) = &self.io {
                run.out
                    .into_iter()
                    .chain(run.err)
                    .for_each(|t| io.forget(t));
            }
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
        let line = ManifestLine::Finished {
            task_id: self.task(idx).task_id.clone(),
            at: now_unix(),
            started_at: run.started_unix,
            outcome,
            exit_code,
            signal,
            wall_s: run.started.elapsed().as_secs_f64(),
            cpu_s: reaped.cpu_s + run.cpu_reaped_s,
            peak_rss_bytes: run
                .peak_sampled
                .max(reaped.maxrss_bytes)
                .max(run.maxrss_reaped),
            overhead_s: run.overhead_s,
            stdout_bytes: None,
            stderr_bytes: None,
        };
        if outcome != Outcome::Ok {
            log(&format!(
                "task {} ended: {outcome:?} ({:?})",
                self.task(idx).task_id,
                reaped.exit
            ));
        }
        self.pending.push(Pending {
            line,
            out: run.out,
            err: run.err,
            reaped: Instant::now(),
        });
    }

    /// The bytes written so far to a task's stdout/stderr file (`None`: no
    /// file).
    fn written(&self, token: Option<Token>) -> Option<u64> {
        let io = self.io.as_ref()?;
        Some(io.status(token?).written).filter(|&n| n > 0)
    }

    fn output_done(&self, token: Option<Token>) -> bool {
        match (&self.io, token) {
            (Some(io), Some(token)) => io.status(token).done,
            _ => true,
        }
    }

    /// Writes the pending `finished` lines whose output is complete, or
    /// that waited [`OUTPUT_WAIT`], or all of them with `force`.
    fn flush_pending(&mut self, force: bool) {
        let now = Instant::now();
        let mut keep = Vec::new();
        for mut pending in std::mem::take(&mut self.pending) {
            let complete = self.output_done(pending.out) && self.output_done(pending.err);
            if !(force || complete || now >= pending.reaped + OUTPUT_WAIT) {
                keep.push(pending);
                continue;
            }
            let (out, err) = (self.written(pending.out), self.written(pending.err));
            if let ManifestLine::Finished {
                task_id,
                stdout_bytes,
                stderr_bytes,
                outcome,
                ..
            } = &mut pending.line
            {
                (*stdout_bytes, *stderr_bytes) = (out, err);
                if !complete {
                    log(&format!(
                        "task {}: its output was still open {OUTPUT_WAIT:?} after it ended",
                        task_id
                    ));
                }
                // A failure the worker did not cause itself may be the
                // start of a termination (Slurm signals all processes): R16.
                if !matches!(
                    outcome,
                    Outcome::Ok | Outcome::MemLimit | Outcome::TimeLimit
                ) {
                    self.recent.push(Recent {
                        at: pending.reaped,
                        line: pending.line.clone(),
                    });
                }
            }
            self.manifest.write(&pending.line);
            if let Some(io) = &self.io {
                pending
                    .out
                    .into_iter()
                    .chain(pending.err)
                    .for_each(|t| io.forget(t));
            }
        }
        self.pending = keep;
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
        for (idx, _) in self.running() {
            used_cores += self.task(idx).threads;
            used_mem += self.task(idx).admission_mem_bytes;
        }
        let mut free = Free {
            cores: self.capacity.cores.saturating_sub(used_cores),
            mem_bytes: self
                .capacity
                .mem_bytes
                .saturating_sub(used_mem)
                .saturating_sub(self.orphan_mem),
            time_s: time_budget(self.end_at_unix - now_unix(), self.batch.worker.grace_s),
        };
        let needs: Vec<Need> = waiting.iter().map(|&i| Need::of(self.task(i))).collect();
        let verdicts = admit(&mut free, self.capacity, &needs);
        for (&idx, verdict) in waiting.iter().zip(verdicts) {
            match verdict {
                Verdict::Start => self.start_task(idx),
                Verdict::Never(reason) => self.not_started(idx, reason),
                Verdict::Wait => {}
            }
        }
        if !self.any_running() && self.any_waiting() {
            // Only worker-level (orphan) memory can keep a task that fits the
            // empty worker from starting; it is freed only at exit.
            log(&format!(
                "untagged orphans use {} bytes: the remaining tasks do not fit",
                self.orphan_mem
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

    /// A task that failed before it ran: its error goes to its `.err` file
    /// and the manifest.
    fn fail_before_start(&mut self, idx: usize, message: &str, overhead_s: f64) {
        log(&format!("task {}: {message}", self.task(idx).task_id));
        let path = self.task_file(idx, "err");
        let _ = fs::create_dir_all(path.parent().expect("tasks dir"));
        let _ = fs::write(&path, format!("slurm-lustre-scheduler: {message}\n"));
        self.states[idx] = State::Done;
        let at = now_unix();
        self.manifest.write(&ManifestLine::Finished {
            task_id: self.task(idx).task_id.clone(),
            at,
            started_at: at,
            outcome: Outcome::Error,
            exit_code: None,
            signal: None,
            wall_s: 0.0,
            cpu_s: 0.0,
            peak_rss_bytes: 0,
            overhead_s,
            stdout_bytes: None,
            stderr_bytes: fs::metadata(&path).ok().map(|m| m.len()).filter(|&n| n > 0),
        });
    }

    fn start_task(&mut self, idx: usize) {
        let begin = Instant::now();
        let task = self.task(idx).clone();
        let tmp_root = self.dir.join(crate::TMP_DIR_NAME);
        let tmpdir = if self.batch.worker.per_task_tmpdir {
            tmp_root.join(task.task_id.as_str())
        } else {
            tmp_root
        };
        let prepared = fs::create_dir_all(&tmpdir)
            .map_err(|e| format!("cannot create {}: {e}", tmpdir.display()))
            .and_then(|()| task::prepare(&task, self.batch.worker.worker_creates_dirs));
        let overhead_s = begin.elapsed().as_secs_f64();
        if let Err(message) = prepared {
            return self.fail_before_start(idx, &message, overhead_s);
        }
        let oom_before = self.oom_kill_count();
        let spawned = match task::spawn(&task, &tmpdir, self.oom_score_adj) {
            Ok(spawned) => spawned,
            Err(e) => {
                let message = format!("cannot start {}: {e}", task.executable);
                return self.fail_before_start(idx, &message, overhead_s);
            }
        };
        let started = Instant::now();
        let started_unix = now_unix();
        let mut tokens = [None, None];
        for (slot, (fd, extension)) in [(spawned.stdout, "out"), (spawned.stderr, "err")]
            .into_iter()
            .enumerate()
        {
            let path = self.task_file(idx, extension);
            match self.io.as_mut().expect("I/O running").add(fd, path) {
                Ok(token) => tokens[slot] = Some(token),
                Err(e) => log(&format!(
                    "task {}: cannot watch its {extension}: {e}",
                    task.task_id
                )),
            }
        }
        self.leaders.insert(spawned.pid, idx);
        self.manifest.write(&ManifestLine::Started {
            task_id: task.task_id.clone(),
            at: started_unix,
            pid: spawned.pid as u32,
        });
        self.states[idx] = State::Running(Box::new(Run {
            pid: spawned.pid,
            started,
            started_unix,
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
        }));
    }

    /// `not_started {reason: stopping}` for every waiting task.
    fn stop_admission(&mut self) {
        for idx in self.order.clone() {
            if matches!(self.states[idx], State::Waiting) {
                self.not_started(idx, NotStartedReason::Stopping);
            }
        }
    }

    /// `interrupted` lines for the running tasks, with their measurements
    /// so far.
    fn write_interrupted(&mut self) {
        let mut lines = Vec::new();
        for idx in 0..self.states.len() {
            let task_id = self.task(idx).task_id.clone();
            let Some((out, err)) = self.run_mut(idx).map(|run| (run.out, run.err)) else {
                continue;
            };
            let (stdout_bytes, stderr_bytes) = (self.written(out), self.written(err));
            let run = self.run_mut(idx).expect("running");
            if run.interrupted {
                continue;
            }
            run.interrupted = true;
            lines.push(ManifestLine::Interrupted {
                task_id,
                at: now_unix(),
                started_at: run.started_unix,
                wall_s: run.started.elapsed().as_secs_f64(),
                cpu_s: run.cpu_live_s + run.cpu_reaped_s,
                peak_rss_bytes: run.peak_sampled.max(run.maxrss_reaped),
                overhead_s: run.overhead_s,
                stdout_bytes,
                stderr_bytes,
            });
        }
        for line in &lines {
            self.manifest.write(line);
        }
    }

    fn signal_running(&mut self, signal: libc::c_int) {
        self.scan();
        let running: Vec<usize> = self.running().map(|(i, _)| i).collect();
        for idx in running {
            self.signal_task(idx, signal);
        }
    }

    fn on_usr1(&mut self) {
        if self.phase == Phase::Normal {
            log("USR1: no more tasks are started");
            self.phase = Phase::NoAdmission;
            self.stop_admission();
        }
    }

    fn on_term_lead(&mut self) {
        log("walltime − term lead reached: interrupting the running tasks");
        self.stop_admission();
        self.write_interrupted();
        self.manifest.sync();
        self.signal_running(libc::SIGTERM);
        self.phase = Phase::TermLead {
            kill_at: Instant::now() + dur(self.batch.worker.term_lead_kill_delay()),
            killed: false,
        };
    }

    fn on_sigterm(&mut self) {
        if matches!(self.phase, Phase::Sigterm { .. }) {
            return;
        }
        log("SIGTERM: interrupting the running tasks");
        self.flush_pending(true);
        self.stop_admission();
        self.write_interrupted();
        // Failures just before the SIGTERM were probably caused by the same
        // termination (Slurm signals every process of the job): R16.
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
        self.manifest.write(&ManifestLine::WorkerDone {
            at: now_unix(),
            reason: WorkerDoneReason::Sigterm,
        });
        self.worker_done_written = true;
        self.manifest.sync();
        self.signal_running(libc::SIGTERM);
        self.phase = Phase::Sigterm {
            kill_at: Instant::now() + dur(self.batch.worker.sigterm_wait()),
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
                log("tasks still running after SIGTERM: SIGKILL");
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

    /// Kills everything left in the worker's subtree (untagged orphans,
    /// leftovers) and reaps it, for at most `timeout`.
    fn kill_all_descendants(&mut self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            self.reap_all();
            self.scan();
            if self.procs.is_empty() {
                return;
            }
            for (stat, owner) in &self.procs {
                if *owner == Owner::Orphan {
                    log(&format!("killing untagged orphan {}", stat.pid));
                }
                sys::kill_verified(stat.pid, stat.starttime, libc::SIGKILL);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                log(&format!("{} processes did not die", self.procs.len()));
                return;
            }
            sys::poll_readable(
                &[self.signals.as_raw_fd()],
                Some(left.as_millis().min(50) as i32 + 1),
            );
            let _ = sys::read_signals(&self.signals);
        }
    }

    fn finish(&mut self) -> ExitStatus {
        let sigterm = matches!(self.phase, Phase::Sigterm { .. });
        self.kill_all_descendants(Duration::from_secs(2));
        // Flush the task output; after a SIGTERM only briefly (Slurm's
        // KillWait is 30 s).
        let io_timeout = if sigterm {
            Duration::from_secs(3)
        } else {
            Duration::from_secs(60)
        };
        match self.io.take().map(|io| io.finish(io_timeout)) {
            Some(Some(stats)) => log(&format!(
                "task output: at most {} bytes buffered, {} write errors",
                stats.max_total_pending, stats.write_errors
            )),
            _ => log("task output was not completely written"),
        }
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
        empty_dir(&self.dir.join(crate::TMP_DIR_NAME));
        log("done");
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
