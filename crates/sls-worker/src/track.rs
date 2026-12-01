//! Process tracking: one scan per watchdog tick (plan §3.3 steps 4–5).
//!
//! - **Which processes** (K9): the leaf cgroup's `cgroup.procs`, else a walk
//!   of `/proc/<pid>/task/*/children`, else all of `/proc`
//!   ([`procfs::enumerate`]); the worker's subtree is then selected by
//!   parent pid. Zombies may be missing (`cgroup.procs` does not list them);
//!   nothing relies on seeing them.
//! - **Owners**, keyed by (pid, starttime) and kept while the process exists
//!   (K7): a task's main process; a known process; a direct child of the
//!   worker (reparented) by its `SLS_TASK_ID`, else an untagged orphan;
//!   deeper processes inherit their parent's owner.
//! - **Memory** (plan §3.3 step 5, K1, Q3): the status sum
//!   `RssAnon + RssShmem + VmSwap` over a task's processes is read every
//!   tick; it is an upper bound of the proportional sum
//!   `Pss_Anon + Pss_Shmem + SwapPss`. `smaps_rollup` is read only for a
//!   task whose status sum exceeds its limit (the kill is decided on that
//!   answer), and for the peak of a large task with several processes every
//!   [`PEAK_PSS_INTERVAL`].
//! - **Slow reads** (`environ`/`cmdline` for new reparented processes,
//!   `smaps_rollup`) run on helper threads that may take as long as they
//!   need (about 10–18 ms per GiB of each process's RSS for
//!   `smaps_rollup`, R1): the tick never waits for them; their answers are
//!   taken when they arrive (the helper wakes the main loop). A task over
//!   its status-sum limit gets no kill decision until its PSS answer is in.
//!   Only a **stall** on one process (30 s, or 2 s while that process is in
//!   state D) excludes it, by (pid, starttime): it is not read again (its
//!   status memory counts, it has no tag), and the helper is abandoned.
//!   After [`MAX_ABANDONED`] abandoned helpers no slow reads are made and
//!   the status sum decides (an upper bound).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::log;
use crate::procfs::{self, Pss, Stat};
use crate::sys::EventFd;

/// A read that has not finished after this long is a hang.
const STALL: Duration = Duration::from_secs(30);
/// … or after this long while the process read is in state D.
const STALL_IN_D: Duration = Duration::from_secs(2);
/// After this many abandoned helpers, no slow reads are made at all.
const MAX_ABANDONED: usize = 4;
/// The peak of a large task with several processes is sampled from PSS
/// this often (R3).
pub const PEAK_PSS_INTERVAL: Duration = Duration::from_secs(60);
/// "Large" for the peak samples: a status sum of at least this, or of half
/// the task's limit.
const PEAK_SAMPLE_BYTES: u64 = 1 << 30;

/// A process: (pid, starttime).
type Key = (i32, u64);

/// Who a process belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Task(usize),
    /// Reparented to the worker without a readable `SLS_TASK_ID`.
    Orphan,
}

/// The memory of one task in one scan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TaskMem {
    /// Σ `RssAnon + RssShmem + VmSwap`: an upper bound of the PSS sum.
    pub status_bytes: u64,
    /// The estimate of the enforced measure for the peak ([`peak_estimate`]);
    /// `None` for a task with several processes over its limit before its
    /// first PSS answer (the status sum would overstate it; the answer
    /// sets the peak).
    pub estimate_bytes: Option<u64>,
    pub processes: usize,
}

/// A PSS answer for one task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PssAnswer {
    /// Σ PSS over the task's processes (a gone process 0; an unreadable or
    /// excluded one its status memory).
    pub pss: u64,
    /// Σ status memory, read at the same time.
    pub status: u64,
}

/// The peak estimate (R3): the PSS of the last read, plus any growth of the
/// status sum since then counted as private; never above the status sum.
/// Without a PSS read: the status sum.
pub fn peak_estimate(status: u64, last: Option<PssAnswer>) -> u64 {
    match last {
        Some(at) => status.min(at.pss + status.saturating_sub(at.status)),
        None => status,
    }
}

/// The result of one scan.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// Increases with every scan.
    pub seq: u64,
    /// Every assigned process of the worker's subtree (zombies may be
    /// missing).
    pub procs: Vec<(Stat, Owner)>,
    pub task_mem: HashMap<usize, TaskMem>,
    /// utime + stime + cutime + cstime of each task's processes, in ticks.
    pub task_cpu_ticks: HashMap<usize, u64>,
    /// Σ status memory of untagged orphans.
    pub orphan_mem: u64,
    /// Slow reads stopped: a status sum over the limit decides by itself.
    pub status_decides: bool,
}

impl Snapshot {
    /// Whether a task still has a live process other than `except`.
    pub fn task_has_live_process(&self, idx: usize, except: i32) -> bool {
        self.procs.iter().any(|(stat, owner)| {
            *owner == Owner::Task(idx) && stat.pid != except && stat.state != b'Z'
        })
    }
}

/// What a helper is reading now, and since when (one slot per helper).
type Slot = Arc<Mutex<Option<(Key, Instant)>>>;

struct Inflight<T> {
    rx: Receiver<T>,
    slot: Slot,
}

enum Polled<T> {
    Idle,
    Waiting,
    Answer(T),
    /// The helper stalls on this process: abandoned.
    Stalled(Key),
}

/// One helper thread at a time for one kind of slow read.
struct AsyncReader<T> {
    inflight: Option<Inflight<T>>,
}

impl<T: Send + 'static> AsyncReader<T> {
    fn new() -> Self {
        AsyncReader { inflight: None }
    }

    fn busy(&self) -> bool {
        self.inflight.is_some()
    }

    /// Starts `job` on a helper thread. The job calls its argument before
    /// each read with the process it reads.
    fn start(&mut self, wake: &Arc<EventFd>, job: impl FnOnce(&dyn Fn(Key)) -> T + Send + 'static) {
        let slot: Slot = Arc::default();
        let (tx, rx) = mpsc::channel();
        let (marks, wake) = (slot.clone(), wake.clone());
        let spawned = std::thread::Builder::new()
            .name("sls-proc-reader".into())
            .spawn(move || {
                let mark = |key: Key| *marks.lock().unwrap() = Some((key, Instant::now()));
                let result = job(&mark);
                let _ = tx.send(result);
                wake.notify();
            });
        if spawned.is_ok() {
            self.inflight = Some(Inflight { rx, slot });
        }
    }

    fn poll(&mut self) -> Polled<T> {
        let Some(inflight) = &self.inflight else {
            return Polled::Idle;
        };
        if let Ok(answer) = inflight.rx.try_recv() {
            self.inflight = None;
            return Polled::Answer(answer);
        }
        let current = *inflight.slot.lock().unwrap();
        if let Some((key, since)) = current {
            let stalled = since.elapsed();
            let in_d = || {
                procfs::read_stat(key.0).is_some_and(|s| s.starttime == key.1 && s.state == b'D')
            };
            if stalled >= STALL || (stalled >= STALL_IN_D && in_d()) {
                self.inflight = None;
                return Polled::Stalled(key);
            }
        }
        Polled::Waiting
    }
}

/// Per task, for the PSS reads.
#[derive(Clone, Copy, Debug)]
struct PssState {
    /// When the task was first seen, or its PSS last read.
    last_read: Instant,
    last: Option<PssAnswer>,
}

type TagMap = HashMap<Key, (Option<String>, String)>;

pub struct Tracker {
    owners: HashMap<Key, Owner>,
    logged_orphans: HashSet<Key>,
    cgroup_procs: Option<String>,
    wake: Arc<EventFd>,
    tag_reader: AsyncReader<TagMap>,
    /// Tags read, until the process is gone.
    tag_results: TagMap,
    pss_reader: AsyncReader<HashMap<usize, PssAnswer>>,
    /// PSS answers not yet taken by the worker.
    answers: Vec<(usize, PssAnswer)>,
    /// Processes whose slow read stalled: never read again.
    excluded: HashSet<Key>,
    abandoned: usize,
    stopped: bool,
    pss: HashMap<usize, PssState>,
    pss_reads: Arc<AtomicU64>,
    /// Test hook: a sleep before each `smaps_rollup` read.
    pss_delay: Option<Duration>,
    seq: u64,
}

impl Tracker {
    pub fn new(wake: Arc<EventFd>, pss_delay: Option<Duration>) -> Tracker {
        Tracker {
            owners: HashMap::new(),
            logged_orphans: HashSet::new(),
            cgroup_procs: procfs::own_cgroup_procs_path(),
            wake,
            tag_reader: AsyncReader::new(),
            tag_results: HashMap::new(),
            pss_reader: AsyncReader::new(),
            answers: Vec::new(),
            excluded: HashSet::new(),
            abandoned: 0,
            stopped: false,
            pss: HashMap::new(),
            pss_reads: Arc::default(),
            pss_delay,
            seq: 0,
        }
    }

    /// The owner recorded for a process.
    pub fn owner(&self, pid: i32, starttime: u64) -> Option<Owner> {
        self.owners.get(&(pid, starttime)).copied()
    }

    /// How many `smaps_rollup` reads were made (for the log and the tests).
    pub fn pss_reads(&self) -> u64 {
        self.pss_reads.load(Ordering::SeqCst)
    }

    fn stalled(&mut self, key: Key, what: &str) {
        self.abandoned += 1;
        if self.excluded.insert(key) {
            log(&format!(
                "reading /proc/{}/{what} hangs: the process is not read again (its status \
                 memory counts, it has no tag)",
                key.0
            ));
        }
        if self.abandoned >= MAX_ABANDONED && !self.stopped {
            self.stopped = true;
            log(&format!(
                "{MAX_ABANDONED} /proc reads hung: no more smaps_rollup/environ reads; the \
                 status memory sum (an upper bound of PSS) decides, reparented processes \
                 count as untagged"
            ));
        }
    }

    /// Takes the answers of the helpers that finished, and abandons stalled
    /// ones. Call it whenever the main loop wakes. Returns whether new tags
    /// arrived (then a scan should follow at once, to assign them).
    pub fn poll_readers(&mut self) -> bool {
        let mut new_tags = false;
        match self.tag_reader.poll() {
            Polled::Answer(tags) => {
                new_tags = !tags.is_empty();
                self.tag_results.extend(tags);
            }
            Polled::Stalled(key) => self.stalled(key, "environ"),
            Polled::Idle | Polled::Waiting => {}
        }
        match self.pss_reader.poll() {
            Polled::Answer(answers) => {
                let now = Instant::now();
                for (idx, answer) in answers {
                    if let Some(state) = self.pss.get_mut(&idx) {
                        state.last_read = now;
                        state.last = Some(answer);
                    }
                    self.answers.push((idx, answer));
                }
            }
            Polled::Stalled(key) => self.stalled(key, "smaps_rollup"),
            Polled::Idle | Polled::Waiting => {}
        }
        new_tags
    }

    /// The PSS answers that arrived since the last call.
    pub fn take_answers(&mut self) -> Vec<(usize, PssAnswer)> {
        std::mem::take(&mut self.answers)
    }

    /// One scan. `leaders` maps the running tasks' main processes to their
    /// task, `tags` the task ids to tasks, `limits[i]` is task i's memory
    /// limit. Without `slow`, no slow reads are started.
    pub fn scan(
        &mut self,
        me: i32,
        leaders: &HashMap<i32, usize>,
        tags: &HashMap<String, usize>,
        limits: &[u64],
        slow: bool,
    ) -> Snapshot {
        self.poll_readers();
        self.seq += 1;
        let now = Instant::now();
        let stats = procfs::enumerate(me, self.cgroup_procs.as_deref());
        let mut children: HashMap<i32, Vec<usize>> = HashMap::new();
        for (i, stat) in stats.iter().enumerate() {
            children.entry(stat.ppid).or_default().push(i);
        }
        // Reparented processes resolved by a tag read (or excluded:
        // untagged).
        let mut resolved: HashMap<Key, Owner> = HashMap::new();
        for stat in &stats {
            let key = (stat.pid, stat.starttime);
            if let Some((tag, _)) = self.tag_results.get(&key) {
                let owner = tag
                    .as_ref()
                    .and_then(|tag| tags.get(tag).copied())
                    .map_or(Owner::Orphan, Owner::Task);
                resolved.insert(key, owner);
            } else if self.excluded.contains(&key) || self.stopped {
                resolved.insert(key, Owner::Orphan);
            }
        }
        let mut walk = Vec::new();
        let mut visited = HashSet::new();
        let mut stack: Vec<(usize, Option<Option<Owner>>)> = children
            .get(&me)
            .map(|c| c.iter().map(|&i| (i, None)).collect())
            .unwrap_or_default();
        while let Some((i, inherited)) = stack.pop() {
            let stat = stats[i];
            if !visited.insert(stat.pid) {
                continue;
            }
            let key = (stat.pid, stat.starttime);
            let owner = match (self.owners.get(&key).copied(), inherited) {
                (Some(owner), _) => Some(owner),
                (None, Some(parent)) => parent,
                (None, None) => match leaders.get(&stat.pid) {
                    Some(&idx) => Some(Owner::Task(idx)),
                    None => resolved.get(&key).copied(),
                },
            };
            walk.push((i, owner));
            for &child in children.get(&stat.pid).into_iter().flatten() {
                stack.push((child, Some(owner)));
            }
        }
        // Tags to read: unknown, live, direct children.
        let need_tags: Vec<Key> = walk
            .iter()
            .map(|(i, owner)| (stats[*i], owner))
            .filter(|(s, owner)| owner.is_none() && s.ppid == me && s.state != b'Z')
            .map(|(s, _)| (s.pid, s.starttime))
            .collect();
        if slow && !self.stopped && !need_tags.is_empty() && !self.tag_reader.busy() {
            self.tag_reader.start(&self.wake, move |mark| {
                let mut result = TagMap::new();
                for key in need_tags {
                    mark(key);
                    result.insert(key, (procfs::task_tag(key.0), procfs::cmdline(key.0)));
                }
                result
            });
        }
        // Keep the owners of processes that still exist, add the new ones.
        let alive: HashSet<Key> = stats.iter().map(|s| (s.pid, s.starttime)).collect();
        self.owners.retain(|key, _| alive.contains(key));
        self.logged_orphans.retain(|key| alive.contains(key));
        self.excluded.retain(|key| alive.contains(key));
        self.tag_results.retain(|key, _| alive.contains(key));
        let mut snapshot = Snapshot {
            seq: self.seq,
            status_decides: self.stopped,
            ..Snapshot::default()
        };
        let mut members: HashMap<usize, Vec<Key>> = HashMap::new();
        for (i, owner) in walk {
            let Some(owner) = owner else {
                continue;
            };
            let stat = stats[i];
            let key = (stat.pid, stat.starttime);
            self.owners.insert(key, owner);
            snapshot.procs.push((stat, owner));
            let status = if stat.state == b'Z' {
                None
            } else {
                Some(procfs::mem_bytes(stat.pid))
            };
            match owner {
                Owner::Task(idx) => {
                    *snapshot.task_cpu_ticks.entry(idx).or_default() += stat.cpu_ticks;
                    if let Some(status) = status {
                        let mem = snapshot.task_mem.entry(idx).or_default();
                        mem.status_bytes += status;
                        mem.processes += 1;
                        members.entry(idx).or_default().push(key);
                    }
                }
                Owner::Orphan => {
                    snapshot.orphan_mem += status.unwrap_or(0);
                    if self.logged_orphans.insert(key) {
                        let command = self
                            .tag_results
                            .get(&key)
                            .map(|(_, c)| c.clone())
                            .unwrap_or_default();
                        log(&format!(
                            "untagged orphan process {} ({command}) counts as worker memory \
                             and is killed at exit",
                            stat.pid
                        ));
                    }
                }
            }
        }
        // PSS: for tasks over their limit, and peak samples of large tasks
        // with several processes.
        let mut request: Vec<(usize, Vec<Key>)> = Vec::new();
        for (&idx, mem) in snapshot.task_mem.iter_mut() {
            let state = self.pss.entry(idx).or_insert(PssState {
                last_read: now,
                last: None,
            });
            let limit = limits.get(idx).copied().unwrap_or(0);
            let over = mem.status_bytes > limit;
            mem.estimate_bytes = if over && mem.processes > 1 && state.last.is_none() {
                None
            } else {
                Some(peak_estimate(mem.status_bytes, state.last))
            };
            let large = mem.status_bytes >= PEAK_SAMPLE_BYTES.min(limit / 2);
            let sample_due = mem.processes > 1
                && large
                && now.duration_since(state.last_read) >= PEAK_PSS_INTERVAL;
            if over || sample_due {
                request.push((idx, members[&idx].clone()));
            }
        }
        let live: HashSet<usize> = snapshot.task_mem.keys().copied().collect();
        self.pss.retain(|idx, _| live.contains(idx));
        if slow && !self.stopped && !request.is_empty() && !self.pss_reader.busy() {
            let excluded = self.excluded.clone();
            let (reads, delay) = (self.pss_reads.clone(), self.pss_delay);
            self.pss_reader.start(&self.wake, move |mark| {
                let mut answers = HashMap::new();
                for (idx, keys) in request {
                    let mut answer = PssAnswer { pss: 0, status: 0 };
                    for key in keys {
                        let status = procfs::mem_bytes(key.0);
                        answer.status += status;
                        if excluded.contains(&key) {
                            answer.pss += status;
                            continue;
                        }
                        mark(key);
                        if let Some(delay) = delay {
                            std::thread::sleep(delay);
                        }
                        reads.fetch_add(1, Ordering::SeqCst);
                        answer.pss += match procfs::pss_bytes(key.0) {
                            Pss::Bytes(bytes) => bytes,
                            Pss::Gone => 0,
                            Pss::Unreadable => status,
                        };
                    }
                    answers.insert(idx, answer);
                }
                answers
            });
        }
        snapshot
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_estimate_counts_growth_as_private() {
        assert_eq!(peak_estimate(240, None), 240);
        let at = PssAnswer {
            pss: 60,
            status: 240,
        };
        // Unchanged: the PSS read.
        assert_eq!(peak_estimate(240, Some(at)), 60);
        // Grown by 30: private.
        assert_eq!(peak_estimate(270, Some(at)), 90);
        // Shrunk: still the PSS read, at most the status sum.
        assert_eq!(peak_estimate(200, Some(at)), 60);
        assert_eq!(peak_estimate(40, Some(at)), 40);
    }

    #[test]
    fn a_slow_read_is_waited_for_and_a_stalled_one_abandoned() {
        let wake = Arc::new(EventFd::new().unwrap());
        let mut reader: AsyncReader<u32> = AsyncReader::new();
        assert!(matches!(reader.poll(), Polled::Idle));
        let (go, gate) = mpsc::channel::<()>();
        reader.start(&wake, move |mark| {
            mark((1, 1));
            let _ = gate.recv();
            7
        });
        assert!(matches!(reader.poll(), Polled::Waiting));
        go.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match reader.poll() {
                Polled::Answer(7) => break,
                Polled::Waiting => assert!(Instant::now() < deadline),
                _ => panic!("unexpected"),
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        // A read marked long ago counts as stalled.
        let mut reader: AsyncReader<u32> = AsyncReader::new();
        let (_keep, gate) = mpsc::channel::<()>();
        reader.start(&wake, move |mark| {
            mark((1, 1));
            let _ = gate.recv();
            0
        });
        let slot = reader.inflight.as_ref().unwrap().slot.clone();
        while slot.lock().unwrap().is_none() {
            std::thread::yield_now();
        }
        *slot.lock().unwrap() = Some(((1, 1), Instant::now() - STALL));
        assert!(matches!(reader.poll(), Polled::Stalled((1, 1))));
        assert!(!reader.busy());
    }
}
