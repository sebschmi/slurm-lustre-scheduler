//! Packing tasks into workers (plan §4.2): pure functions of the tasks'
//! planned values and the settings.
//!
//! - Tasks are taken in median core-seconds, largest first (Q4: the median
//!   only orders; sizes and walltimes use the planned mean; ties by the
//!   caller's order, so the result is deterministic). This is also the
//!   admission `order` within a worker.
//! - Each worker takes a prefix of the remaining tasks. The prefix grows
//!   while a lower bound of its makespan (core-seconds / cores,
//!   memory-seconds / memory, the longest task) stays within the makespan
//!   target (target − extra) / slack; the simulation is not run while
//!   growing (S20). Then the largest prefix whose simulated makespan
//!   satisfies makespan × slack + extra ≤ target is found by bisection:
//!   O(log n) simulations per worker, then a short linear extension (the
//!   next [`LINEAR_EXTENSION`] prefixes). Bisection assumes that "fits" is
//!   monotone in the prefix length; with skip-ahead first fit it nearly is
//!   (a longer prefix can, rarely, simulate shorter), and the extension
//!   catches the common near-misses. The result is always a prefix that
//!   was simulated and fits.
//! - Every simulation plans with the start margin (`sim::START_MARGIN_S`),
//!   and every walltime leaves room for it.
//! - The simulation is the worker's own admission rule ([`crate::sim`]).
//! - The worker-level `admission_cores` / `admission_mem_bytes` are the
//!   simulated peaks, which are exact for first fit: with the capacity
//!   lowered to the peaks, the worker makes the same decisions (T4, U2).
//! - Long runs and tasks that need their own worker are packed alone
//!   ([`PackConfig::single`]).

use std::collections::HashSet;

use sls_schema::protocol::{PlanSettings, WorkerShape};

use crate::sim::{self, Capacity, Need, SimTask, Simulation};

pub const MIB: u64 = 1 << 20;
/// The share of the admission memory added to the worker overhead (S15).
pub const OVERHEAD_SHARE: f64 = 0.03;
/// Below this share of the makespan target (by the lower bound), tasks are
/// added without simulating (S20).
pub const SIMULATE_ABOVE: f64 = 0.9;
/// After the bisection, the next prefixes tried one by one.
pub const LINEAR_EXTENSION: usize = 4;
/// The seeded packing (P10) skips over the tasks that stop a worker's fill
/// at most this many times (the k-th skip passes 2^k tasks), while the
/// worker is not nearly full.
pub const MAX_SKIPS: usize = 12;

/// Bytes rounded up to whole MiB.
pub fn ceil_mib(bytes: u64) -> u64 {
    bytes.div_ceil(MIB) * MIB
}

/// Bytes rounded down to whole MiB.
pub fn floor_mib(bytes: u64) -> u64 {
    bytes / MIB * MIB
}

/// Seconds rounded up to whole minutes (at least one minute).
pub fn ceil_minutes(s: f64) -> f64 {
    ((s / 60.0).ceil() * 60.0).max(60.0)
}

/// What packing needs to know of a task.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub threads: u32,
    /// The fill and admission order key: median core-seconds (Q4),
    /// larger first.
    pub order_key: f64,
    /// The planned time (predicted mean + overhead, Q4).
    pub planned_time_s: f64,
    /// The admission memory (the kill limit, Q5); whole MiB.
    pub admission_mem_bytes: u64,
    pub time_limit_s: f64,
    pub mem_limit_bytes: u64,
}

/// How a worker's cores are chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cores {
    /// max(shape cores, largest threads): normal workers.
    Shape,
    /// The largest threads: with equal threads, tasks run one at a time
    /// (sequential fallback batches, Q6).
    Largest,
    /// One wave (calibration samples, rule 5 / Q3: one short worker): the
    /// capacity is the sum of the tasks' threads and admission memory,
    /// capped at `max_worker_cores` and the memory cap, and a prefix fits
    /// only if every task starts at time 0. Past the caps the sample is
    /// split into further one-wave workers.
    OneWave,
}

/// A planned worker: tasks (indices into the packed slice) in admission
/// order, and its size.
#[derive(Clone, Debug, PartialEq)]
pub struct Planned {
    pub tasks: Vec<usize>,
    /// The planned time per task as packed (clamped to the worker's time
    /// budget for single workers at the walltime cap).
    pub planned_time_s: Vec<f64>,
    /// The admission memory per task as packed.
    pub admission_mem_bytes: Vec<u64>,
    pub cores: u32,
    pub mem_bytes: u64,
    pub admission_cores: u32,
    pub admission_mem_bytes_total: u64,
    pub walltime_s: f64,
    /// The simulated makespan (0 for single workers: not simulated).
    pub makespan_s: f64,
    /// Closed because the next task did not fit the target or the task cap
    /// was reached (holding rule 1).
    pub full: bool,
}

/// The packing settings (from `hello`).
#[derive(Clone, Debug, PartialEq)]
pub struct PackConfig {
    pub target_s: f64,
    pub slack: f64,
    pub extra_s: f64,
    pub shapes: Vec<WorkerShape>,
    pub max_worker_cores: u32,
    pub max_worker_mem_bytes: u64,
    pub max_walltime_s: f64,
    pub max_tasks_per_worker: usize,
    pub fallback_tasks_per_worker: usize,
    pub grace_s: f64,
    pub overhead_base_bytes: u64,
    pub max_overhead_bytes: u64,
    pub io_buffer_bytes: u64,
}

impl From<&PlanSettings> for PackConfig {
    fn from(s: &PlanSettings) -> Self {
        PackConfig {
            target_s: s.target_worker_time_s,
            slack: s.slack,
            extra_s: s.walltime_extra_s,
            shapes: s.shapes.clone(),
            max_worker_cores: s.max_worker_cores,
            max_worker_mem_bytes: s.max_worker_mem_bytes,
            max_walltime_s: s.max_walltime_s,
            max_tasks_per_worker: s.max_tasks_per_worker.max(1) as usize,
            fallback_tasks_per_worker: s.fallback_tasks_per_worker.max(1) as usize,
            grace_s: s.grace_s,
            overhead_base_bytes: s.worker_overhead_base_bytes,
            max_overhead_bytes: s.max_worker_overhead_bytes,
            io_buffer_bytes: s.io_buffer_bytes,
        }
    }
}

/// The running sums of a growing prefix.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    core_s: f64,
    mem_s: f64,
    max_planned: f64,
    max_threads: u32,
    max_mem: u64,
    sum_threads: u32,
    sum_mem: u64,
}

impl PackConfig {
    /// The memory capacity cap: floor_MiB(500 GiB − `max_worker_overhead`)
    /// (V3), at least 1 MiB.
    pub fn mem_cap(&self) -> u64 {
        floor_mib(
            self.max_worker_mem_bytes
                .saturating_sub(self.max_overhead_bytes),
        )
        .max(MIB)
    }

    /// The largest makespan a worker may have: makespan × slack + extra ≤
    /// target.
    pub fn makespan_target(&self) -> f64 {
        (self.target_s - self.extra_s) / self.slack
    }

    /// Rule 4: planned × slack + extra > target.
    pub fn is_long(&self, planned_time_s: f64) -> bool {
        planned_time_s * self.slack + self.extra_s > self.target_s
    }

    /// The admission memory of a task as packed: whole MiB, at most the cap.
    pub fn admission_mem(&self, bytes: u64) -> u64 {
        ceil_mib(bytes).min(self.mem_cap())
    }

    /// The shape of a worker whose first (largest) task is `first`: the
    /// first shape that holds it, else the last one (the capacity then
    /// grows to the task).
    pub fn shape_for(&self, first: &Item) -> &WorkerShape {
        let mem = self.admission_mem(first.admission_mem_bytes);
        self.shapes
            .iter()
            .find(|s| s.cores >= first.threads && s.mem_bytes >= mem)
            .or(self.shapes.last())
            .expect("at least one shape (checked by hello)")
    }

    fn capacity(&self, shape: &WorkerShape, cores: Cores, sums: &Sums) -> Capacity {
        let (cores, mem) = match cores {
            Cores::Shape => (
                shape.cores.max(sums.max_threads),
                floor_mib(shape.mem_bytes).max(sums.max_mem),
            ),
            Cores::Largest => (sums.max_threads, sums.max_mem),
            Cores::OneWave => (
                sums.sum_threads
                    .min(self.max_worker_cores)
                    .max(sums.max_threads),
                sums.sum_mem,
            ),
        };
        Capacity {
            cores,
            mem_bytes: mem.min(self.mem_cap()),
        }
    }

    /// The walltime of a normal worker: makespan × slack + extra, at least
    /// enough for the planning budget (with the start margin) to cover the
    /// makespan, rounded up to whole minutes, at most `max_walltime`.
    pub fn normal_walltime(&self, makespan_s: f64) -> f64 {
        let w = (makespan_s * self.slack + self.extra_s).max(sim::walltime_for_budget(
            makespan_s + sim::START_MARGIN_S,
            self.grace_s,
        ));
        ceil_minutes(w).min(self.max_walltime_s)
    }

    /// The walltime of a long run or own worker: max(kill limit + grace +
    /// 60 s, planned + start margin + grace + 60 s), whole minutes, at most
    /// `max_walltime`.
    pub fn single_walltime(&self, time_limit_s: f64, planned_time_s: f64) -> f64 {
        let w = sim::walltime_for_budget(time_limit_s, self.grace_s).max(sim::walltime_for_budget(
            planned_time_s + sim::START_MARGIN_S,
            self.grace_s,
        ));
        ceil_minutes(w).min(self.max_walltime_s)
    }

    /// `worker_overhead` = base + min(tasks, cores) × 2 × io buffer + 3 % of
    /// the admission memory, at most `max_worker_overhead` (S15).
    pub fn worker_overhead(&self, tasks: usize, cores: u32, admission_mem_bytes: u64) -> u64 {
        let buffers = (tasks.min(cores as usize) as u64)
            .saturating_mul(2)
            .saturating_mul(self.io_buffer_bytes);
        let share = (admission_mem_bytes as f64 * OVERHEAD_SHARE).ceil() as u64;
        self.overhead_base_bytes
            .saturating_add(buffers)
            .saturating_add(share)
            .min(self.max_overhead_bytes)
    }

    /// `--mem` = admission memory + overhead, whole MiB, at most the
    /// maximum worker memory.
    pub fn worker_mem(&self, tasks: usize, cores: u32, admission_mem_bytes: u64) -> u64 {
        let overhead = self.worker_overhead(tasks, cores, admission_mem_bytes);
        ceil_mib(admission_mem_bytes.saturating_add(overhead))
            .min(floor_mib(self.max_worker_mem_bytes))
    }

    /// The simulation budget while packing: the budget of the longest
    /// walltime. A packed worker's own budget covers its makespan, so the
    /// worker makes the same decisions (no task is ever refused for time).
    fn packing_budget(&self) -> f64 {
        sim::plan_time_budget(self.max_walltime_s, self.grace_s)
    }

    fn sim_tasks(&self, items: &[Item], prefix: &[usize]) -> Vec<SimTask> {
        prefix
            .iter()
            .map(|&i| {
                let it = &items[i];
                SimTask {
                    need: Need {
                        threads: it.threads,
                        admission_mem_bytes: self.admission_mem(it.admission_mem_bytes),
                        planned_time_s: it.planned_time_s,
                    },
                    duration_s: it.planned_time_s,
                }
            })
            .collect()
    }

    /// Whether `prefix` fits one worker; its simulation.
    fn try_prefix(
        &self,
        items: &[Item],
        prefix: &[usize],
        shape: &WorkerShape,
        cores: Cores,
    ) -> (bool, Capacity, Simulation) {
        let mut sums = Sums::default();
        for &i in prefix {
            add(&mut sums, &items[i], self);
        }
        let cap = self.capacity(shape, cores, &sums);
        let tasks = self.sim_tasks(items, prefix);
        let simulation = sim::simulate(cap, self.packing_budget(), &tasks);
        let mut ok = simulation.starts.iter().all(Result::is_ok)
            && simulation.makespan_s * self.slack + self.extra_s <= self.target_s;
        if cores == Cores::OneWave {
            ok &= simulation.starts.iter().all(|s| *s == Ok(0.0));
        }
        (ok, cap, simulation)
    }

    /// Packs `items` into workers (plan §4.2). `max_tasks` is the task cap
    /// per worker. Every item is in exactly one worker. Long runs are not
    /// expected here (each would get a worker of its own anyway).
    pub fn pack(&self, items: &[Item], cores: Cores, max_tasks: usize) -> Vec<Planned> {
        let mut order: Vec<usize> = (0..items.len()).collect();
        // Largest median core-seconds first; ties keep the caller's order.
        order.sort_by(|&a, &b| {
            items[b]
                .order_key
                .total_cmp(&items[a].order_key)
                .then(a.cmp(&b))
        });
        self.pack_order(items, &order, cores, max_tasks)
    }

    /// Whether a worker's simulated makespan reaches the share
    /// [`SIMULATE_ABOVE`] of the makespan target (no point in skipping).
    fn nearly_full(&self, w: &Planned) -> bool {
        w.makespan_s >= SIMULATE_ABOVE * self.makespan_target()
    }

    /// One worker from the start of `rest` (in that order): the largest
    /// prefix that fits (see the module docs). `full`: it was closed by the
    /// target or the task cap, not by the end of `rest`.
    fn grow(&self, items: &[Item], rest: &[usize], cores: Cores, max_tasks: usize) -> Planned {
        let max_tasks = max_tasks.max(1);
        let target = self.makespan_target();
        let shape = self.shape_for(&items[rest[0]]).clone();
        let max_n = rest.len().min(max_tasks);
        // Grow while the lower bound stays within the target.
        let mut sums = Sums::default();
        let mut upper = 0;
        let mut below = 0;
        for (k, &i) in rest[..max_n].iter().enumerate() {
            add(&mut sums, &items[i], self);
            let cap = self.capacity(&shape, cores, &sums);
            let mut lb = (sums.core_s / f64::from(cap.cores.max(1))).max(sums.max_planned);
            if cap.mem_bytes > 0 {
                lb = lb.max(sums.mem_s / cap.mem_bytes as f64);
            }
            if k > 0 && lb > target {
                break;
            }
            upper = k + 1;
            if lb < SIMULATE_ABOVE * target {
                below = k + 1;
            }
        }
        // The largest prefix that fits, by bisection.
        let (mut lo, mut hi) = (1usize, upper + 1);
        let mut best = None;
        for candidate in [upper, below] {
            if candidate >= lo && candidate < hi {
                let r = self.try_prefix(items, &rest[..candidate], &shape, cores);
                if r.0 {
                    lo = candidate;
                    best = Some(r);
                } else {
                    hi = candidate;
                }
            }
            if lo + 1 >= hi {
                break;
            }
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let r = self.try_prefix(items, &rest[..mid], &shape, cores);
            if r.0 {
                lo = mid;
                best = Some(r);
            } else {
                hi = mid;
            }
        }
        // A short linear extension past the bisection (non-monotone
        // cases, see the module docs).
        // It keeps going while it finds fitting prefixes, so the
        // prefix after the chosen one always was tried and did not fit
        // (or its lower bound already exceeds the target).
        let mut candidate = lo + 2;
        while candidate <= upper && candidate <= lo + LINEAR_EXTENSION {
            let r = self.try_prefix(items, &rest[..candidate], &shape, cores);
            if r.0 {
                lo = candidate;
                best = Some(r);
            }
            candidate += 1;
        }
        let m = lo;
        // `best` is always the simulation of `lo`, if `lo` was tried.
        let (_, _, simulation) = match best {
            Some(r) => r,
            None => self.try_prefix(items, &rest[..m], &shape, cores),
        };
        let tasks: Vec<usize> = rest[..m].to_vec();
        let full = m == max_tasks || m < rest.len();
        let max_threads = tasks.iter().map(|&i| items[i].threads).max().unwrap_or(1);
        // Cores admission can never use are not requested (P5-3).
        let worker_cores = max_threads.max(simulation.peak_cores);
        let admission_cores = worker_cores;
        let admission_mem = simulation.peak_mem_bytes;
        let walltime_s = self.normal_walltime(simulation.makespan_s);
        Planned {
            planned_time_s: tasks.iter().map(|&i| items[i].planned_time_s).collect(),
            admission_mem_bytes: tasks
                .iter()
                .map(|&i| self.admission_mem(items[i].admission_mem_bytes))
                .collect(),
            mem_bytes: self.worker_mem(m, worker_cores, admission_mem),
            tasks,
            cores: worker_cores,
            admission_cores,
            admission_mem_bytes_total: admission_mem,
            walltime_s,
            makespan_s: simulation.makespan_s,
            full,
        }
    }

    /// Packs `items`, given oldest first, into at most `max_workers`
    /// workers (P10, under the worker cap): each worker is seeded with the
    /// oldest task not yet packed and filled largest first from the rest
    /// (the seed is admitted first). So the oldest tasks go out first, in
    /// full workers, and the packing stays close to largest first. Tasks
    /// not packed are not returned.
    pub fn pack_seeded(
        &self,
        items: &[Item],
        cores: Cores,
        max_tasks: usize,
        max_workers: usize,
    ) -> Vec<Planned> {
        let max_tasks = max_tasks.max(1);
        let mut by_size: Vec<usize> = (0..items.len()).collect();
        by_size.sort_by(|&a, &b| {
            items[b]
                .order_key
                .total_cmp(&items[a].order_key)
                .then(a.cmp(&b))
        });
        let mut used = vec![false; items.len()];
        let mut left = items.len();
        let mut workers = Vec::new();
        let mut seed = 0;
        // The first index of `by_size` that may be unused (they are taken
        // largest first, so the used ones gather at the front).
        let mut front = 0;
        while left > 0 && workers.len() < max_workers {
            while used[seed] {
                seed += 1;
            }
            while front < by_size.len() && used[by_size[front]] {
                front += 1;
            }
            // Tasks that stopped the fill are skipped for this worker, so
            // that a task that cannot share a worker with the seed does not
            // leave the seed alone (review P10R3-1): the k-th skip passes
            // over the stopping task and the 2^k - 1 candidates after it
            // (several distinct blockers are passed quickly; the skipped
            // tasks stay held for the next workers).
            let mut skipped: HashSet<usize> = HashSet::new();
            let candidates = |skipped: &HashSet<usize>| {
                let mut rest = Vec::with_capacity(max_tasks.min(left));
                rest.push(seed);
                rest.extend(
                    by_size[front..]
                        .iter()
                        .copied()
                        .filter(|&i| !used[i] && i != seed && !skipped.contains(&i))
                        .take(max_tasks - 1),
                );
                rest
            };
            let mut rest = candidates(&skipped);
            let mut w = self.grow(items, &rest, cores, max_tasks);
            let mut skips = 0;
            while w.tasks.len() < rest.len()
                && w.tasks.len() < max_tasks
                && skips < MAX_SKIPS
                && !self.nearly_full(&w)
            {
                let m = w.tasks.len();
                skipped.extend(rest[m..].iter().take(1 << skips));
                skips += 1;
                rest = candidates(&skipped);
                let next = self.grow(items, &rest, cores, max_tasks);
                if next.tasks.len() > w.tasks.len() {
                    w = next;
                }
            }
            // The chosen tasks admitted largest first (a long seed admitted
            // first could hold cores that wide tasks wait for), if they all
            // fit that way too.
            let mut sorted = w.tasks.clone();
            sorted.sort_by(|&a, &b| {
                items[b]
                    .order_key
                    .total_cmp(&items[a].order_key)
                    .then(a.cmp(&b))
            });
            if sorted != w.tasks {
                let alt = self.grow(items, &sorted, cores, sorted.len());
                if alt.tasks.len() == sorted.len() && alt.walltime_s <= w.walltime_s {
                    w = alt;
                }
            }
            w.full = w.tasks.len() == max_tasks || w.tasks.len() < left;
            for &i in &w.tasks {
                used[i] = true;
            }
            left -= w.tasks.len();
            workers.push(w);
        }
        workers
    }

    fn pack_order(
        &self,
        items: &[Item],
        order: &[usize],
        cores: Cores,
        max_tasks: usize,
    ) -> Vec<Planned> {
        let max_tasks = max_tasks.max(1);
        let mut workers = Vec::new();
        let mut pos = 0;
        while pos < order.len() {
            let rest = &order[pos..];
            let w = self.grow(items, rest, cores, max_tasks);
            let m = w.tasks.len();
            workers.push(w);
            pos += m;
        }
        workers
    }

    /// A worker of its own for one task (long run, rule 4; or a task that
    /// was interrupted twice, sized to its kill limit with `by_limit`).
    pub fn single(&self, item: &Item, by_limit: bool) -> Planned {
        let adm = self.admission_mem(if by_limit {
            item.mem_limit_bytes.max(item.admission_mem_bytes)
        } else {
            item.admission_mem_bytes
        });
        let walltime_s = self.single_walltime(item.time_limit_s, item.planned_time_s);
        // Only at the walltime cap can the planned time exceed the plan
        // budget: it is then clamped, so the worker still admits it.
        let budget = sim::plan_time_budget(walltime_s, self.grace_s);
        let planned = item.planned_time_s.min(budget.max(0.0));
        Planned {
            tasks: vec![0],
            planned_time_s: vec![planned],
            admission_mem_bytes: vec![adm],
            cores: item.threads,
            mem_bytes: self.worker_mem(1, item.threads, adm),
            admission_cores: item.threads,
            admission_mem_bytes_total: adm,
            walltime_s,
            makespan_s: 0.0,
            full: true,
        }
    }
}

fn add(sums: &mut Sums, it: &Item, cfg: &PackConfig) {
    let mem = cfg.admission_mem(it.admission_mem_bytes);
    sums.core_s += it.planned_time_s * f64::from(it.threads);
    sums.mem_s += it.planned_time_s * mem as f64;
    sums.max_planned = sums.max_planned.max(it.planned_time_s);
    sums.max_threads = sums.max_threads.max(it.threads);
    sums.max_mem = sums.max_mem.max(mem);
    sums.sum_threads = sums.sum_threads.saturating_add(it.threads);
    sums.sum_mem = sums.sum_mem.saturating_add(mem);
}

/// What packing assumes of the settings beyond their own validation
/// (checked at `hello`, P5-7):
/// - the target leaves room for the start margin, grace and the admission
///   margin within `max_walltime` (else normal workers could exceed it);
/// - the target exceeds `walltime_extra` (else every task is a long run);
/// - the task time cap is positive, and the worst-case overhead leaves
///   memory for tasks;
/// - every shape fits the caps.
pub fn check_settings(s: &PlanSettings) -> Result<(), String> {
    let room =
        s.max_walltime_s - s.grace_s - sls_admission::WALLTIME_MARGIN_S - sim::START_MARGIN_S;
    if s.target_worker_time_s > room {
        return Err(format!(
            "target_worker_time_s {} exceeds max_walltime_s - grace_s - {} - {} = {room}",
            s.target_worker_time_s,
            sls_admission::WALLTIME_MARGIN_S,
            sim::START_MARGIN_S
        ));
    }
    if s.target_worker_time_s <= s.walltime_extra_s {
        return Err(format!(
            "target_worker_time_s {} must exceed walltime_extra_s {}",
            s.target_worker_time_s, s.walltime_extra_s
        ));
    }
    let task_cap = s.max_walltime_s - s.grace_s - sls_admission::WALLTIME_MARGIN_S - s.term_lead_s;
    if task_cap <= 0.0 {
        return Err(format!("the task time cap {task_cap} s is not positive"));
    }
    if s.max_worker_overhead_bytes.saturating_add(MIB) > s.max_worker_mem_bytes {
        return Err("max_worker_overhead_bytes leaves no memory for tasks".into());
    }
    if s.worker_overhead_base_bytes > s.max_worker_overhead_bytes {
        return Err("worker_overhead_base_bytes exceeds max_worker_overhead_bytes".into());
    }
    let cfg = PackConfig::from(s);
    for shape in &s.shapes {
        if shape.mem_bytes > cfg.mem_cap() {
            return Err(format!(
                "shape memory {} exceeds max_worker_mem_bytes - max_worker_overhead_bytes",
                shape.mem_bytes
            ));
        }
    }
    Ok(())
}
