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
//! - **Memory** (plan v9 §3.3 step 5, K1, Q3): the status sum
//!   `RssAnon + RssShmem + VmSwap` over a task's processes is read every
//!   tick; it is an upper bound of the proportional sum
//!   `Pss_Anon + Pss_Shmem + SwapPss`. `smaps_rollup` (about 9 ms per GiB,
//!   under the target's mmap lock) is read only for a task whose status sum
//!   exceeds its limit, before the kill decision, and for the peak at most
//!   every [`PEAK_PSS_INTERVAL`] when the status sum has grown beyond what
//!   it was at the last read.
//! - **Slow reads** (`environ`, `cmdline`, `smaps_rollup` can block on a
//!   process in D state) run on a helper thread with a timeout. The helper
//!   publishes the pid it is reading; after a timeout that pid is excluded
//!   from later slow reads (its status memory and an unreadable tag are
//!   used instead). After [`MAX_STUCK_HELPERS`] hanging helpers, slow reads
//!   stop altogether: the status sum then decides (safe: an upper bound).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use crate::log;
use crate::procfs::{self, Stat};

/// How long a scan waits for its slow reads.
const SLOW_READ_TIMEOUT: Duration = Duration::from_secs(1);
/// At most this many helper threads may hang (D state) before slow reads
/// are skipped altogether.
const MAX_STUCK_HELPERS: usize = 4;
/// The peak of a task with several processes is sampled from PSS at most
/// this often (a kill decision reads it whenever needed).
pub const PEAK_PSS_INTERVAL: Duration = Duration::from_secs(60);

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
    /// Σ PSS, if it was read this tick for every process of the task (a
    /// process excluded after a hanging read counts with its status
    /// memory; after slow reads stopped, this is the status sum).
    pub pss_bytes: Option<u64>,
    /// The best estimate of the enforced measure for the peak: the PSS sum
    /// when read, else the status sum scaled by the task's last PSS/status
    /// ratio (1 before the first read), never above the status sum.
    pub estimate_bytes: u64,
    pub processes: usize,
}

impl TaskMem {
    /// The measure a kill is decided on, if it may be decided this tick:
    /// the status sum when it is within the limit (then so is PSS); else
    /// the PSS sum; for a single process without an answer, its status.
    pub fn kill_measure(&self, limit: u64) -> Option<u64> {
        if self.status_bytes <= limit {
            Some(self.status_bytes)
        } else if let Some(pss) = self.pss_bytes {
            Some(pss)
        } else if self.processes == 1 {
            Some(self.status_bytes)
        } else {
            None
        }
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
}

impl Snapshot {
    /// Whether a task still has a live process other than `except`.
    pub fn task_has_live_process(&self, idx: usize, except: i32) -> bool {
        self.procs.iter().any(|(stat, owner)| {
            *owner == Owner::Task(idx) && stat.pid != except && stat.state != b'Z'
        })
    }
}

#[derive(Default)]
struct SlowRequest {
    tags: Vec<i32>,
    pss: Vec<i32>,
}

#[derive(Default)]
struct SlowResult {
    /// pid → its `SLS_TASK_ID` (`None`: none, or unreadable) and command.
    tags: HashMap<i32, (Option<String>, String)>,
    /// pid → PSS (0 if the process is gone or a zombie, Q4).
    pss: HashMap<i32, u64>,
}

/// Per task, for the occasional PSS samples of the peak.
#[derive(Clone, Copy, Debug)]
struct PeakState {
    /// When the task was first seen, or its PSS last read.
    last_read: Instant,
    /// The status sum at the last PSS read (0: never read).
    status_at_read: u64,
    /// PSS / status at the last read.
    ratio: f64,
}

pub struct Tracker {
    owners: HashMap<(i32, u64), Owner>,
    logged_orphans: HashSet<(i32, u64)>,
    cgroup_procs: Option<String>,
    stuck: Arc<AtomicUsize>,
    /// The pid the current helper is reading (0: none).
    reading: Arc<AtomicI32>,
    /// Pids whose slow read hung: never read again.
    excluded: HashSet<i32>,
    stopped: bool,
    peak: HashMap<usize, PeakState>,
    pss_reads: Arc<AtomicU64>,
    seq: u64,
}

impl Tracker {
    pub fn new() -> Tracker {
        Tracker {
            owners: HashMap::new(),
            logged_orphans: HashSet::new(),
            cgroup_procs: procfs::own_cgroup_procs_path(),
            stuck: Arc::default(),
            reading: Arc::default(),
            excluded: HashSet::new(),
            stopped: false,
            peak: HashMap::new(),
            pss_reads: Arc::default(),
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

    /// Runs the slow reads on a helper thread, waiting at most
    /// [`SLOW_READ_TIMEOUT`]. `None`: no answer (timeout, or slow reads
    /// stopped).
    fn slow_reads(&mut self, request: SlowRequest) -> Option<SlowResult> {
        if request.tags.is_empty() && request.pss.is_empty() {
            return Some(SlowResult::default());
        }
        if self.stopped {
            return None;
        }
        if self.stuck.load(Ordering::SeqCst) >= MAX_STUCK_HELPERS {
            self.stopped = true;
            log(&format!(
                "{MAX_STUCK_HELPERS} /proc reads hang (processes in D state?): no more \
                 smaps_rollup/environ reads; the status memory sum (an upper bound of PSS) \
                 decides, reparented processes count as untagged"
            ));
            return None;
        }
        let (tx, rx) = mpsc::channel();
        let (stuck, reading, reads) = (
            self.stuck.clone(),
            self.reading.clone(),
            self.pss_reads.clone(),
        );
        stuck.fetch_add(1, Ordering::SeqCst);
        let spawned = std::thread::Builder::new()
            .name("sls-proc-reader".into())
            .spawn(move || {
                let mut result = SlowResult::default();
                for pid in request.tags {
                    reading.store(pid, Ordering::SeqCst);
                    result
                        .tags
                        .insert(pid, (procfs::task_tag(pid), procfs::cmdline(pid)));
                }
                for pid in request.pss {
                    reading.store(pid, Ordering::SeqCst);
                    reads.fetch_add(1, Ordering::SeqCst);
                    // Gone, or a zombie without memory: 0 (Q4).
                    result.pss.insert(pid, procfs::pss_bytes(pid).unwrap_or(0));
                }
                reading.store(0, Ordering::SeqCst);
                stuck.fetch_sub(1, Ordering::SeqCst);
                let _ = tx.send(result);
            });
        if spawned.is_err() {
            self.stuck.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        match rx.recv_timeout(SLOW_READ_TIMEOUT) {
            Ok(result) => Some(result),
            Err(_) => {
                let pid = self.reading.swap(0, Ordering::SeqCst);
                if pid != 0 && self.excluded.insert(pid) {
                    log(&format!(
                        "reading /proc/{pid} hangs: it is not read again (its status memory \
                         counts, it has no tag)"
                    ));
                }
                None
            }
        }
    }

    /// One scan. `leaders` maps the running tasks' main processes to their
    /// task, `tags` the task ids to tasks, `limits[i]` is task i's memory
    /// limit. Without `slow`, no slow reads are made (status memory only;
    /// unknown reparented processes stay unassigned).
    pub fn scan(
        &mut self,
        me: i32,
        leaders: &HashMap<i32, usize>,
        tags: &HashMap<String, usize>,
        limits: &[u64],
        slow: bool,
    ) -> Snapshot {
        self.seq += 1;
        let now = Instant::now();
        let stats = procfs::enumerate(me, self.cgroup_procs.as_deref());
        let mut children: HashMap<i32, Vec<usize>> = HashMap::new();
        for (i, stat) in stats.iter().enumerate() {
            children.entry(stat.ppid).or_default().push(i);
        }
        // Owners from what is known; unknown direct children are `None`
        // until their tag is read, and so are their descendants.
        let walk = |owners: &HashMap<(i32, u64), Owner>,
                    resolved: &HashMap<i32, Owner>|
         -> Vec<(usize, Option<Owner>)> {
            let mut result = Vec::new();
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
                let known = owners.get(&(stat.pid, stat.starttime)).copied();
                let owner = match (known, inherited) {
                    (Some(owner), _) => Some(owner),
                    (None, Some(parent)) => parent,
                    (None, None) => match leaders.get(&stat.pid) {
                        Some(&idx) => Some(Owner::Task(idx)),
                        None => resolved.get(&stat.pid).copied(),
                    },
                };
                result.push((i, owner));
                for &child in children.get(&stat.pid).into_iter().flatten() {
                    stack.push((child, Some(owner)));
                }
            }
            result
        };
        let first = walk(&self.owners, &HashMap::new());
        // Unknown reparented processes; an excluded one (its read hung) is
        // untagged without reading.
        let mut resolved: HashMap<i32, Owner> = HashMap::new();
        let mut need_tags = Vec::new();
        for (i, owner) in &first {
            let stat = stats[*i];
            if owner.is_none() && stat.ppid == me && stat.state != b'Z' {
                if self.excluded.contains(&stat.pid) || self.stopped {
                    resolved.insert(stat.pid, Owner::Orphan);
                } else if slow {
                    need_tags.push(stat.pid);
                }
            }
        }
        // The status memory of every live process, summed per task.
        let status_mem: HashMap<i32, u64> = first
            .iter()
            .filter(|(i, _)| stats[*i].state != b'Z')
            .map(|(i, _)| (stats[*i].pid, procfs::mem_bytes(stats[*i].pid)))
            .collect();
        let mut status_sum: HashMap<usize, u64> = HashMap::new();
        let mut members: HashMap<usize, Vec<i32>> = HashMap::new();
        for (i, owner) in &first {
            let pid = stats[*i].pid;
            if let (Some(Owner::Task(idx)), Some(&mem)) = (owner, status_mem.get(&pid)) {
                *status_sum.entry(*idx).or_default() += mem;
                members.entry(*idx).or_default().push(pid);
            }
        }
        // Which tasks get a PSS read: over their limit, or a due peak
        // sample of a task with several processes.
        let mut pss_tasks = HashSet::new();
        for (&idx, &sum) in &status_sum {
            let state = self.peak.entry(idx).or_insert(PeakState {
                last_read: now,
                status_at_read: 0,
                ratio: 1.0,
            });
            let over = sum > limits.get(idx).copied().unwrap_or(0);
            let peak_due = members[&idx].len() > 1
                && sum > state.status_at_read
                && now.duration_since(state.last_read) >= PEAK_PSS_INTERVAL;
            if over || peak_due {
                pss_tasks.insert(idx);
            }
        }
        let pss_request: Vec<i32> = if slow && !self.stopped {
            pss_tasks
                .iter()
                .flat_map(|idx| members[idx].iter().copied())
                .filter(|pid| !self.excluded.contains(pid))
                .collect()
        } else {
            Vec::new()
        };
        let answer = self.slow_reads(SlowRequest {
            tags: need_tags,
            pss: pss_request,
        });
        if let Some(answer) = &answer {
            for (pid, (tag, _)) in &answer.tags {
                let owner = tag
                    .as_ref()
                    .and_then(|tag| tags.get(tag).copied())
                    .map_or(Owner::Orphan, Owner::Task);
                resolved.insert(*pid, owner);
            }
        }
        // The PSS sum of each task that got one: every member read, or
        // excluded (status), or slow reads stopped (status sum).
        let mut pss_sum: HashMap<usize, u64> = HashMap::new();
        for idx in &pss_tasks {
            let mut sum = Some(0u64);
            for pid in &members[idx] {
                let value = if self.stopped || self.excluded.contains(pid) {
                    status_mem.get(pid).copied()
                } else {
                    answer.as_ref().and_then(|a| a.pss.get(pid)).copied()
                };
                sum = sum.zip(value).map(|(s, v)| s + v);
            }
            if let Some(sum) = sum {
                pss_sum.insert(*idx, sum);
            }
        }
        let second = walk(&self.owners, &resolved);
        // Keep the owners of processes that still exist, add the new ones.
        let alive: HashSet<(i32, u64)> = stats.iter().map(|s| (s.pid, s.starttime)).collect();
        self.owners.retain(|key, _| alive.contains(key));
        self.logged_orphans.retain(|key| alive.contains(key));
        let alive_pids: HashSet<i32> = stats.iter().map(|s| s.pid).collect();
        self.excluded.retain(|pid| alive_pids.contains(pid));
        let mut snapshot = Snapshot {
            seq: self.seq,
            ..Snapshot::default()
        };
        for (i, owner) in second {
            let Some(owner) = owner else {
                continue;
            };
            let stat = stats[i];
            self.owners.insert((stat.pid, stat.starttime), owner);
            snapshot.procs.push((stat, owner));
            let status = status_mem.get(&stat.pid).copied().unwrap_or(0);
            match owner {
                Owner::Task(idx) => {
                    *snapshot.task_cpu_ticks.entry(idx).or_default() += stat.cpu_ticks;
                }
                Owner::Orphan => {
                    snapshot.orphan_mem += status;
                    if self.logged_orphans.insert((stat.pid, stat.starttime)) {
                        let command = answer
                            .as_ref()
                            .and_then(|s| s.tags.get(&stat.pid))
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
        for (&idx, &status_bytes) in &status_sum {
            let processes = members[&idx].len();
            let pss_bytes = pss_sum.get(&idx).copied();
            let state = self.peak.get_mut(&idx).expect("peak state");
            let estimate_bytes = match pss_bytes {
                Some(pss) => {
                    state.last_read = now;
                    state.status_at_read = status_bytes;
                    state.ratio = if status_bytes > 0 {
                        (pss as f64 / status_bytes as f64).min(1.0)
                    } else {
                        1.0
                    };
                    pss.min(status_bytes)
                }
                None if processes == 1 => status_bytes,
                None => ((status_bytes as f64 * state.ratio).ceil() as u64).min(status_bytes),
            };
            snapshot.task_mem.insert(
                idx,
                TaskMem {
                    status_bytes,
                    pss_bytes,
                    estimate_bytes,
                    processes,
                },
            );
        }
        let live_tasks: HashSet<usize> = status_sum.keys().copied().collect();
        self.peak.retain(|idx, _| live_tasks.contains(idx));
        snapshot
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kill_measure_reads_pss_only_above_the_limit() {
        let mem = |status, pss, processes| TaskMem {
            status_bytes: status,
            pss_bytes: pss,
            estimate_bytes: 0,
            processes,
        };
        // Within the limit: the status sum, an upper bound, decides.
        assert_eq!(mem(90, None, 3).kill_measure(100), Some(90));
        // Above: PSS decides; without an answer no decision for several
        // processes, the status memory for one.
        assert_eq!(mem(240, Some(60), 4).kill_measure(100), Some(60));
        assert_eq!(mem(240, None, 4).kill_measure(100), None);
        assert_eq!(mem(240, None, 1).kill_measure(100), Some(240));
    }
}
