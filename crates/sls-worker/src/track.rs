//! Process tracking: one scan per watchdog tick (plan §3.3 steps 4–5).
//!
//! - **Which processes** (K9): the leaf cgroup's `cgroup.procs`, else a walk
//!   of `/proc/<pid>/task/*/children`, else all of `/proc`
//!   ([`procfs::enumerate`]); the worker's subtree is then selected by
//!   parent pid.
//! - **Owners**, keyed by (pid, starttime) and kept while the process exists
//!   (K7): a task's main process; a known process; a direct child of the
//!   worker (reparented) by its `SLS_TASK_ID`, else an untagged orphan;
//!   deeper processes inherit their parent's owner.
//! - **Memory** (K1): `RssAnon + RssShmem + VmSwap` from `status` is the
//!   cheap measure for a task with a single process. For a task with
//!   several processes, and for a single process above its limit before a
//!   kill, the proportional `Pss_Anon + Pss_Shmem + SwapPss` from
//!   `smaps_rollup` is used, so copy-on-write pages shared after fork() are
//!   counted once.
//! - **Slow reads** (`environ`, `cmdline`, `smaps_rollup` take the target's
//!   mmap lock, so a process in D state can block them) run on a helper
//!   thread with a timeout; a scan whose helper does not answer in time
//!   leaves new processes unassigned and makes no kill decision for tasks
//!   with several processes, until a later tick.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use crate::log;
use crate::procfs::{self, Stat};

/// How long a scan waits for its slow reads.
const SLOW_READ_TIMEOUT: Duration = Duration::from_secs(1);
/// At most this many helper threads may hang (D state) before slow reads
/// are skipped altogether.
const MAX_STUCK_HELPERS: usize = 4;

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
    /// The enforced measure, in bytes.
    pub bytes: u64,
    /// Whether `bytes` may decide a kill (single process, or PSS of every
    /// process).
    pub reliable: bool,
}

/// The result of one scan.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// Increases with every scan.
    pub seq: u64,
    /// Every assigned process of the worker's subtree (zombies included).
    pub procs: Vec<(Stat, Owner)>,
    pub task_mem: HashMap<usize, TaskMem>,
    /// utime + stime + cutime + cstime of each task's processes, in ticks.
    pub task_cpu_ticks: HashMap<usize, u64>,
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
    pss: HashMap<i32, u64>,
}

pub struct Tracker {
    owners: HashMap<(i32, u64), Owner>,
    logged_orphans: HashSet<(i32, u64)>,
    cgroup_procs: Option<String>,
    stuck: Arc<AtomicUsize>,
    warned_stuck: bool,
    seq: u64,
}

impl Tracker {
    pub fn new() -> Tracker {
        Tracker {
            owners: HashMap::new(),
            logged_orphans: HashSet::new(),
            cgroup_procs: procfs::own_cgroup_procs_path(),
            stuck: Arc::default(),
            warned_stuck: false,
            seq: 0,
        }
    }

    /// The owner recorded for a process.
    pub fn owner(&self, pid: i32, starttime: u64) -> Option<Owner> {
        self.owners.get(&(pid, starttime)).copied()
    }

    /// Runs the slow reads on a helper thread, waiting at most
    /// [`SLOW_READ_TIMEOUT`].
    fn slow_reads(&mut self, request: SlowRequest) -> Option<SlowResult> {
        if request.tags.is_empty() && request.pss.is_empty() {
            return Some(SlowResult::default());
        }
        if self.stuck.load(Ordering::SeqCst) >= MAX_STUCK_HELPERS {
            if !self.warned_stuck {
                self.warned_stuck = true;
                log("process reads hang (D state?): using status memory only");
            }
            return None;
        }
        let (tx, rx) = mpsc::channel();
        let stuck = self.stuck.clone();
        stuck.fetch_add(1, Ordering::SeqCst);
        let spawned = std::thread::Builder::new()
            .name("sls-proc-reader".into())
            .spawn(move || {
                let mut result = SlowResult::default();
                for pid in request.tags {
                    result
                        .tags
                        .insert(pid, (procfs::task_tag(pid), procfs::cmdline(pid)));
                }
                for pid in request.pss {
                    if let Some(bytes) = procfs::pss_bytes(pid) {
                        result.pss.insert(pid, bytes);
                    }
                }
                stuck.fetch_sub(1, Ordering::SeqCst);
                let _ = tx.send(result);
            });
        if spawned.is_err() {
            self.stuck.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        rx.recv_timeout(SLOW_READ_TIMEOUT).ok()
    }

    /// One scan. `leaders` maps the running tasks' main processes to their
    /// task, `tags` the task ids to tasks, `limits[i]` is task i's memory
    /// limit.
    pub fn scan(
        &mut self,
        me: i32,
        leaders: &HashMap<i32, usize>,
        tags: &HashMap<String, usize>,
        limits: &[u64],
    ) -> Snapshot {
        self.seq += 1;
        let stats = procfs::enumerate(me, self.cgroup_procs.as_deref());
        let mut children: HashMap<i32, Vec<usize>> = HashMap::new();
        for (i, stat) in stats.iter().enumerate() {
            children.entry(stat.ppid).or_default().push(i);
        }
        // Pass 1: owners from what is known; unknown direct children are
        // `None` (their tag must be read), and so are their descendants.
        let walk = |owners: &HashMap<(i32, u64), Owner>,
                    resolved: &HashMap<i32, Option<Owner>>|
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
                        None => resolved.get(&stat.pid).copied().flatten(),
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
        let need_tags: Vec<i32> = first
            .iter()
            .filter(|(i, owner)| owner.is_none() && stats[*i].ppid == me && stats[*i].state != b'Z')
            .map(|(i, _)| stats[*i].pid)
            .collect();
        // The cheap memory, and which processes need PSS.
        let status_mem: HashMap<i32, u64> = first
            .iter()
            .filter(|(i, _)| stats[*i].state != b'Z')
            .map(|(i, _)| (stats[*i].pid, procfs::mem_bytes(stats[*i].pid)))
            .collect();
        let mut count: HashMap<usize, usize> = HashMap::new();
        let mut single_mem: HashMap<usize, u64> = HashMap::new();
        for (i, owner) in &first {
            if let (Some(Owner::Task(idx)), Some(&mem)) = (owner, status_mem.get(&stats[*i].pid)) {
                *count.entry(*idx).or_default() += 1;
                single_mem.insert(*idx, mem);
            }
        }
        let pss: Vec<i32> = first
            .iter()
            .filter(|(i, _)| status_mem.contains_key(&stats[*i].pid))
            .filter(|(_, owner)| match owner {
                Some(Owner::Task(idx)) => {
                    count[idx] > 1 || single_mem[idx] > limits.get(*idx).copied().unwrap_or(0)
                }
                _ => true,
            })
            .map(|(i, _)| stats[*i].pid)
            .collect();
        let slow = self.slow_reads(SlowRequest {
            tags: need_tags.clone(),
            pss,
        });
        let pss = slow.as_ref().map(|s| &s.pss);
        // Pass 2 with the tags read.
        let mut resolved: HashMap<i32, Option<Owner>> = HashMap::new();
        if let Some(slow) = &slow {
            for (pid, (tag, _)) in &slow.tags {
                let owner = tag
                    .as_ref()
                    .and_then(|tag| tags.get(tag).copied())
                    .map_or(Owner::Orphan, Owner::Task);
                resolved.insert(*pid, Some(owner));
            }
        }
        let second = walk(&self.owners, &resolved);
        // Keep the owners of processes that still exist, add the new ones.
        let alive: HashSet<(i32, u64)> = stats.iter().map(|s| (s.pid, s.starttime)).collect();
        self.owners.retain(|key, _| alive.contains(key));
        self.logged_orphans.retain(|key| alive.contains(key));
        let mut snapshot = Snapshot {
            seq: self.seq,
            ..Snapshot::default()
        };
        let mut complete: HashMap<usize, bool> = HashMap::new();
        let mut processes: HashMap<usize, usize> = HashMap::new();
        for (i, owner) in second {
            let Some(owner) = owner else {
                continue;
            };
            let stat = stats[i];
            self.owners.insert((stat.pid, stat.starttime), owner);
            snapshot.procs.push((stat, owner));
            let status = status_mem.get(&stat.pid).copied();
            let proportional = pss.and_then(|p| p.get(&stat.pid)).copied();
            match owner {
                Owner::Task(idx) => {
                    *snapshot.task_cpu_ticks.entry(idx).or_default() += stat.cpu_ticks;
                    if let Some(status) = status {
                        *processes.entry(idx).or_default() += 1;
                        snapshot.task_mem.entry(idx).or_default().bytes +=
                            proportional.unwrap_or(status);
                        let entry = complete.entry(idx).or_insert(true);
                        *entry &= proportional.is_some();
                    }
                }
                Owner::Orphan => {
                    snapshot.orphan_mem += proportional.or(status).unwrap_or(0);
                    if self.logged_orphans.insert((stat.pid, stat.starttime)) {
                        let command = slow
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
        for (idx, mem) in snapshot.task_mem.iter_mut() {
            // A single process may always decide (its PSS, or its status
            // memory if the PSS read did not answer); several only with the
            // PSS of each.
            mem.reliable = processes[idx] == 1 || complete[idx];
        }
        snapshot
    }
}
