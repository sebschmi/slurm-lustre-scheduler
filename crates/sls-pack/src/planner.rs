//! The held set of `plan --serve` and the holding decision (plan §4.1):
//! which held tasks are packed, when, and why. Pure and deterministic: time
//! comes from the `pack` request, predictions from the caller, and whether
//! a group needs calibration from a [`CalibrationOracle`].
//!
//! **Packable** = not blocked by a conflict, past `not_before`, and not
//! waiting for a calibration sample. `packable_since` is set at the first
//! `pack` that sees the task packable and cleared when it stops being
//! packable; the changes are reported in `state_changes` for the plugin's
//! replay mirror.
//!
//! Each `pack`:
//! 1. completes calibrations whose sample was collected or whose
//!    `calibration_max_wait` passed (`calibration_done`);
//! 2. classifies the held tasks: long runs (rule 4) and tasks flagged
//!    `own_worker` get a worker of their own at once and bypass
//!    calibration; tasks of a (rule, version, factor group) that needs
//!    calibration (rule 5) are *pending* until the sample is drawn: they are
//!    packable (their age counts) but no other rule packs them; once the
//!    sample is drawn, the sample is packed at once into one short worker
//!    (Q3: one wave, every sample task starts at once; split only past
//!    the core and memory caps; fallback sample tasks one per worker) and
//!    the rest of the group *waits* (not packable) until the calibration
//!    is done: the sample is collected, `calibration_max_wait` passed, or
//!    the history shows the group needs no calibration (any sampling
//!    group; the sample tasks keep running). Except at the max wait, it is
//!    done only once the collected runs are in the predictions (no fit
//!    the oracle's `awaits_fit` names is due);
//! 3. draws the sample of a pending group when its oldest packable age
//!    reaches `hold_time`, or when rule 3 holds (`calibration_sampled`). A
//!    group whose need is still unknown (its history is being read) is
//!    assumed to need calibration once its oldest packable age reaches
//!    `hold_time` (with a warning), so it never waits without bound;
//! 4. packs the other packable tasks when rule 1 (the packing yields a
//!    full worker: filled to the target or to `max_tasks_per_worker`), rule
//!    2 (the oldest packable age ≥ `hold_time`) or rule 3 (no worker queued
//!    or running and `inbox_quiet`) fires. Rules 1–3 pack all of them (I1).
//!    Rule 1 is judged separately for shell tasks and for fallback tasks
//!    (Q6: a fallback worker is full when it holds
//!    `fallback_tasks_per_worker` tasks, so with the default 1 each fallback
//!    task leaves at once without flushing the shell tasks).
//!
//! A sample task counts as collected for its group's calibration when it
//! is collected, removed, or held here but blocked or with a `not_before`
//! more than `hold_time` away (it will not deliver a result soon).
//!
//! Own workers (`own_worker`, interrupted twice) carry the reason
//! `long_run`: like long runs they get a worker of their own sized to the
//! kill limit; the plugin knows the flag and names it in its message.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use sls_schema::protocol::{
    CalibrationGroup, CalibrationState, HeldState, Limits, PackReason, PackedTask, PackedWorker,
    PlanSettings, PlanTask, Prediction, Resampled, RunningSummary, StateChange, TaskFlags,
    TaskPrediction,
};
use sls_schema::{TaskId, Validate};

use crate::pack::{Cores, Item, PackConfig, Planned};

/// (rule, version hash, factor group).
pub type GroupKey = (String, String, Option<String>);

/// Whether a (rule, version, factor group) has fewer than
/// `calibration_runs` observations. `None`: not known yet (the history of
/// the rule is still being read); the group's tasks then stay pending.
pub trait CalibrationOracle {
    fn needs_calibration(&self, key: &GroupKey, calibration_runs: u32) -> Option<bool>;

    /// Whether the group's collected runs are not yet in the predictions
    /// and a fit that takes them in is due. A collected calibration then
    /// completes only after that fit (until `calibration_max_wait`), so the
    /// rest of the group is packed with limits learned from the whole
    /// sample (pilot S6).
    fn awaits_fit(&self, _key: &GroupKey) -> bool {
        false
    }
}

/// An oracle for tests and for `--no-history`: a fixed answer.
pub struct FixedOracle(pub Option<bool>);

impl CalibrationOracle for FixedOracle {
    fn needs_calibration(&self, _: &GroupKey, _: u32) -> Option<bool> {
        self.0
    }
}

/// The holding settings (from `hello`).
#[derive(Clone, Debug, PartialEq)]
pub struct HoldConfig {
    pub hold_time_s: f64,
    /// 0 disables rule 5.
    pub calibration_runs: u32,
    pub calibration_max_wait_s: f64,
}

impl From<&PlanSettings> for HoldConfig {
    fn from(s: &PlanSettings) -> Self {
        HoldConfig {
            hold_time_s: s.hold_time_s,
            calibration_runs: s.calibration_runs,
            calibration_max_wait_s: s.calibration_max_wait_s,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Held {
    task: PlanTask,
    prediction: Prediction,
    /// The prediction last sent to the plugin (None: send it again).
    sent: Option<Prediction>,
    packable_since: Option<f64>,
    /// What the plugin's mirror holds (`add`, then `state_changes`).
    reported: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
enum Group {
    Sampling {
        sample: Vec<TaskId>,
        outstanding: BTreeSet<TaskId>,
        started_at: f64,
        /// Re-sampled tasks (`collected` with `resampled`): while one is
        /// outstanding, the history's run count does not end the
        /// calibration (the crashed worker's interrupted runs are in the
        /// history as censored runs). Not replayed: after a co-process
        /// restart the history rule applies again.
        resampled: BTreeSet<TaskId>,
    },
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Long,
    Own,
    Normal,
    Sample,
    Waiting,
    Pending,
}

/// The level of a log message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Debug,
    Info,
    Warning,
    Error,
}

/// The answer to `pack`, without the model token.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PackOutcome {
    pub workers: Vec<PackedWorker>,
    pub changed_predictions: Vec<TaskPrediction>,
    pub state_changes: Vec<StateChange>,
    /// Log messages: one info per completed calibration, debug at the draw,
    /// a warning when a group's need is assumed, errors for dropped
    /// workers.
    pub messages: Vec<(Level, String)>,
}

/// What the last `pack` considered for packing (for tests of the pool
/// bounds, P10R2-4): long runs, own-worker tasks, shell and fallback tasks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolSizes {
    pub long: usize,
    pub own: usize,
    pub shell: usize,
    pub fallback: usize,
}

/// The held set.
#[derive(Clone, Debug)]
pub struct Planner {
    /// The packing settings of tasks without a constraint, or of a
    /// constraint without a pool.
    pub pack: PackConfig,
    /// The packing settings per Slurm constraint (`pools`).
    pools: BTreeMap<String, PackConfig>,
    pub hold: HoldConfig,
    tasks: BTreeMap<TaskId, Held>,
    groups: BTreeMap<GroupKey, Group>,
    /// State changes of a reply that was not delivered, sent first with
    /// the next `pack` ([`Planner::requeue`]).
    unsent: Vec<StateChange>,
    /// The pool sizes of the last `pack`.
    pub last_pool: PoolSizes,
}

fn group_key(task: &PlanTask) -> GroupKey {
    let f = &task.features;
    (
        f.rule.clone(),
        f.version_hash.clone(),
        f.factor_group.clone(),
    )
}

/// The oldest `limit` of `aged` (packable-since time, task id), in id
/// order (the packing's tie order): a capped `pack` never builds more than
/// it can hand out.
fn oldest_of(mut aged: Vec<(f64, &TaskId)>, limit: usize) -> Vec<(f64, &TaskId)> {
    if aged.len() > limit {
        aged.select_nth_unstable_by(limit, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
        aged.truncate(limit);
        aged.sort_by(|a, b| a.1.cmp(b.1));
    }
    aged
}

/// A borrowed [`GroupKey`].
type GroupRef<'a> = (&'a str, &'a str, Option<&'a str>);

fn group_ref(task: &PlanTask) -> GroupRef<'_> {
    let f = &task.features;
    (
        f.rule.as_str(),
        f.version_hash.as_str(),
        f.factor_group.as_deref(),
    )
}

/// Equal predictions, NaN fields included (an invalid prediction is
/// reported once, not at every `pack`).
fn same(a: &Prediction, b: &Prediction) -> bool {
    a == b || format!("{a:?}") == format!("{b:?}")
}

/// A deterministic pseudo-random order (FNV-1a of the task id): the
/// calibration sample is random, which estimates a version factor better
/// than a "diverse" one (eval report §5).
fn shuffle_key(id: &TaskId) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in id.as_str().bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl Planner {
    pub fn new(settings: &PlanSettings) -> Self {
        Planner {
            pack: PackConfig::from(settings),
            pools: BTreeMap::new(),
            hold: HoldConfig::from(settings),
            tasks: BTreeMap::new(),
            groups: BTreeMap::new(),
            unsent: Vec::new(),
            last_pool: PoolSizes::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    /// `pools`: the packing settings of the tasks with this constraint.
    pub fn set_pool(&mut self, constraint: &str, config: PackConfig) {
        self.pools.insert(constraint.to_owned(), config);
    }

    /// The packing settings of a task with this constraint.
    pub fn config(&self, constraint: Option<&str>) -> &PackConfig {
        constraint
            .and_then(|c| self.pools.get(c))
            .unwrap_or(&self.pack)
    }

    fn config_of(&self, id: &TaskId) -> &PackConfig {
        self.config(self.tasks[id].task.features.constraint.as_deref())
    }

    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    pub fn contains(&self, id: &TaskId) -> bool {
        self.tasks.contains_key(id)
    }

    /// The state of a known task.
    pub fn state(&self, id: &TaskId) -> Option<HeldState> {
        self.tasks.get(id).map(|h| h.task.state)
    }

    /// The ids in each state (for tests).
    pub fn ids(&self, state: HeldState) -> Vec<TaskId> {
        self.tasks
            .iter()
            .filter(|(_, h)| h.task.state == state)
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// A known task as added (with its current flags, `not_before` and
    /// escalated limits).
    pub fn task(&self, id: &TaskId) -> Option<&PlanTask> {
        self.tasks.get(id).map(|h| &h.task)
    }

    /// The current prediction of a task.
    pub fn prediction(&self, id: &TaskId) -> Option<&Prediction> {
        self.tasks.get(id).map(|h| &h.prediction)
    }

    /// The internal packable-since time of a task (for tests).
    pub fn packable_since(&self, id: &TaskId) -> Option<f64> {
        self.tasks.get(id).and_then(|h| h.packable_since)
    }

    /// `add`: new held tasks, or the replay of held and submitting tasks
    /// (a known id is replaced). The prediction is the one the `add` reply
    /// sends.
    pub fn add(&mut self, task: PlanTask, prediction: Prediction) {
        let since = task.packable_since;
        self.tasks.insert(
            task.task_id.clone(),
            Held {
                sent: Some(prediction.clone()),
                prediction,
                packable_since: since,
                reported: task.packable_since,
                task,
            },
        );
    }

    /// `update`: replaces flags, `not_before` and escalated limits, with the
    /// new prediction (sent with the next `pack`). Unknown id: false.
    pub fn update(
        &mut self,
        id: &TaskId,
        flags: TaskFlags,
        not_before: Option<f64>,
        escalated: Option<Limits>,
        prediction: Prediction,
    ) -> bool {
        let Some(h) = self.tasks.get_mut(id) else {
            return false;
        };
        h.task.flags = flags;
        h.task.not_before = not_before;
        h.task.escalated = escalated;
        h.prediction = prediction;
        true
    }

    /// Clears the `blocked` flag of these tasks (unknown ids are ignored).
    pub fn unblock(&mut self, ids: &[TaskId]) {
        for id in ids {
            if let Some(h) = self.tasks.get_mut(id) {
                h.task.flags.blocked = false;
            }
        }
    }

    /// Re-predicts tasks: `f` returns the new prediction of a task, or None
    /// to keep it.
    pub fn repredict(&mut self, mut f: impl FnMut(&PlanTask) -> Option<Prediction>) {
        for h in self.tasks.values_mut() {
            if let Some(p) = f(&h.task) {
                h.prediction = p;
            }
        }
    }

    fn forget_outstanding(&mut self, ids: &[TaskId]) {
        for g in self.groups.values_mut() {
            if let Group::Sampling { outstanding, .. } = g {
                for id in ids {
                    outstanding.remove(id);
                }
            }
        }
    }

    /// `remove`: forget tasks. A removed sample task counts as collected
    /// (it will never be).
    pub fn remove(&mut self, ids: &[TaskId]) {
        for id in ids {
            self.tasks.remove(id);
        }
        self.forget_outstanding(ids);
    }

    /// `submitted`: the tasks' workers were submitted; they are done here.
    pub fn submitted(&mut self, ids: &[TaskId]) {
        for id in ids {
            self.tasks.remove(id);
        }
    }

    /// `collected` without resampled tasks.
    pub fn collected(&mut self, ids: &[TaskId]) {
        self.collected_resampled(ids, &[]);
    }

    /// `collected`: rule 5 counts collected sample tasks, whatever their
    /// outcome, except the `resampled` ones (their worker ended abnormally
    /// before they ran to an end; Sebastian, 2026-12-08): an outstanding
    /// one is replaced by its re-held task in the sample, so the group
    /// keeps waiting (up to `calibration_max_wait`) and the re-held task is
    /// packed as a sample task again.
    pub fn collected_resampled(&mut self, ids: &[TaskId], resampled: &[Resampled]) {
        for r in resampled {
            for g in self.groups.values_mut() {
                if let Group::Sampling {
                    sample,
                    outstanding,
                    resampled,
                    ..
                } = g
                {
                    if outstanding.remove(&r.old_task_id) {
                        outstanding.insert(r.task_id.clone());
                        resampled.insert(r.task_id.clone());
                        for s in sample.iter_mut() {
                            if *s == r.old_task_id {
                                *s = r.task_id.clone();
                            }
                        }
                    }
                }
            }
        }
        self.forget_outstanding(ids);
    }

    /// `release`: back to held, with a new `not_before`. Returns the ids
    /// not known here (the plugin then sends `add`). The packable-since
    /// time is kept (the plugin's mirror keeps it too): the next `pack`
    /// clears it if the task is not packable (`not_before` in the future)
    /// and otherwise counts its age from the original time.
    pub fn release(&mut self, ids: &[TaskId], not_before: Option<f64>) -> Vec<TaskId> {
        let mut unknown = Vec::new();
        for id in ids {
            match self.tasks.get_mut(id) {
                Some(h) => {
                    h.task.state = HeldState::Held;
                    h.task.not_before = not_before;
                }
                None => unknown.push(id.clone()),
            }
        }
        unknown
    }

    /// `calibration`: the replayed calibration state.
    pub fn calibration(&mut self, groups: &[CalibrationGroup]) {
        for g in groups {
            let key = (
                g.rule.clone(),
                g.version_hash.clone(),
                g.factor_group.clone(),
            );
            let state = match g.state {
                CalibrationState::Sampling => Group::Sampling {
                    sample: g.sample.clone(),
                    outstanding: g.outstanding.iter().cloned().collect(),
                    started_at: g.started_at,
                    resampled: BTreeSet::new(),
                },
                CalibrationState::Done => Group::Done,
            };
            self.groups.insert(key, state);
        }
    }

    /// The calibration state as the plugin's mirror should hold it (for
    /// tests of the replay).
    pub fn calibration_groups(&self) -> Vec<CalibrationGroup> {
        self.groups
            .iter()
            .map(|((rule, version_hash, factor_group), g)| {
                let (state, sample, outstanding, started_at) = match g {
                    Group::Sampling {
                        sample,
                        outstanding,
                        started_at,
                        ..
                    } => (
                        CalibrationState::Sampling,
                        sample.clone(),
                        outstanding.iter().cloned().collect(),
                        *started_at,
                    ),
                    Group::Done => (CalibrationState::Done, Vec::new(), Vec::new(), 0.0),
                };
                CalibrationGroup {
                    rule: rule.clone(),
                    version_hash: version_hash.clone(),
                    factor_group: factor_group.clone(),
                    state,
                    sample,
                    outstanding,
                    started_at,
                }
            })
            .collect()
    }

    fn item(h: &Held) -> Item {
        Item {
            threads: h.task.features.threads,
            // Q4: the median, but at least the bound an escalated run is
            // known to exceed.
            order_key: h.prediction.time.median.max(
                h.task
                    .escalated
                    .as_ref()
                    .and_then(|e| e.time_exceeded_s)
                    .unwrap_or(0.0),
            ) * f64::from(h.task.features.threads),
            planned_time_s: h.prediction.planned_time_s,
            admission_mem_bytes: h.prediction.admission_mem_bytes,
            time_limit_s: h.prediction.time_limit_s,
            mem_limit_bytes: h.prediction.mem_limit_bytes,
        }
    }

    fn worker(&self, planned: Planned, ids: &[&TaskId], reason: PackReason) -> PackedWorker {
        // All tasks of a worker have the same constraint (`pack_pool`).
        let constraint = planned
            .tasks
            .first()
            .and_then(|&i| self.tasks[ids[i]].task.features.constraint.clone());
        let tasks = planned
            .tasks
            .iter()
            .enumerate()
            .map(|(order, &i)| {
                let id = ids[i];
                let p = &self.tasks[id].prediction;
                PackedTask {
                    task_id: id.clone(),
                    time_limit_s: p.time_limit_s,
                    mem_limit_bytes: p.mem_limit_bytes,
                    admission_mem_bytes: planned.admission_mem_bytes[order],
                    planned_time_s: planned.planned_time_s[order],
                    order: order as u32,
                }
            })
            .collect();
        PackedWorker {
            cores: planned.cores,
            mem_bytes: planned.mem_bytes,
            admission_cores: planned.admission_cores,
            admission_mem_bytes: planned.admission_mem_bytes_total,
            walltime_s: planned.walltime_s,
            reason,
            tasks,
            constraint,
        }
    }

    /// Packs `ids` (shell tasks into normal workers, fallback tasks into
    /// their own or sequential batches); tasks with different constraints
    /// never share a worker, and each constraint is packed with its pool's
    /// settings. Returns each worker with its task ids in admission order
    /// (its `tasks` are then 0..n).
    fn pack_pool<'a>(
        &self,
        ids: &[&'a TaskId],
        shell_cores: Cores,
        fallback_per_worker: usize,
    ) -> Vec<(Planned, Vec<&'a TaskId>)> {
        let constraint = |id: &TaskId| self.tasks[id].task.features.constraint.as_deref();
        let Some(first) = ids.first() else {
            return Vec::new();
        };
        let first = constraint(first);
        if ids.iter().all(|id| constraint(id) == first) {
            return self.pack_constraint(ids, self.config(first), shell_cores, fallback_per_worker);
        }
        let mut by_constraint: BTreeMap<Option<&str>, Vec<&'a TaskId>> = BTreeMap::new();
        for &id in ids {
            by_constraint.entry(constraint(id)).or_default().push(id);
        }
        by_constraint
            .into_iter()
            .flat_map(|(c, group)| {
                self.pack_constraint(&group, self.config(c), shell_cores, fallback_per_worker)
            })
            .collect()
    }

    /// [`Planner::pack_pool`] for tasks of one constraint.
    fn pack_constraint<'a>(
        &self,
        ids: &[&'a TaskId],
        cfg: &PackConfig,
        shell_cores: Cores,
        fallback_per_worker: usize,
    ) -> Vec<(Planned, Vec<&'a TaskId>)> {
        fn split<'a>(mut w: Planned, ids: &[&'a TaskId]) -> (Planned, Vec<&'a TaskId>) {
            let mine = w.tasks.iter().map(|&i| ids[i]).collect();
            w.tasks = (0..w.tasks.len()).collect();
            (w, mine)
        }
        let (fallback, shell): (Vec<&TaskId>, Vec<&TaskId>) = ids
            .iter()
            .partition(|id| self.tasks[**id].task.flags.fallback);
        let mut out = Vec::new();
        if !shell.is_empty() {
            let items: Vec<Item> = shell
                .iter()
                .map(|id| Self::item(&self.tasks[*id]))
                .collect();
            let max = cfg.max_tasks_per_worker;
            let planned = cfg.pack(&items, shell_cores, max);
            for w in planned {
                out.push(split(w, &shell));
            }
        }
        if !fallback.is_empty() {
            // Sequential batches: equal threads, cores = threads (Q6).
            let mut by_threads: BTreeMap<u32, Vec<&TaskId>> = BTreeMap::new();
            for id in fallback {
                by_threads
                    .entry(self.tasks[id].task.features.threads)
                    .or_default()
                    .push(id);
            }
            for group in by_threads.into_values() {
                let items: Vec<Item> = group
                    .iter()
                    .map(|id| Self::item(&self.tasks[*id]))
                    .collect();
                let planned = cfg.pack(&items, Cores::Largest, fallback_per_worker);
                for w in planned {
                    out.push(split(w, &group));
                }
            }
        }
        out
    }

    /// The `slots` workers that go out when more are due (P10). The held
    /// tasks are packed as without a cap (largest first, so every worker
    /// but the last of each kind is full); then:
    /// 1. calibration workers (they gate the rest of their group);
    /// 2. the worker with the globally oldest packable task, if that task
    ///    is **overdue**: packable for `hold_time` + `target_worker_time`
    ///    or longer (one full worker's walltime past the hold time);
    /// 3. full workers (long runs and own workers count as full);
    /// 4. partial workers;
    ///
    /// each by the packable-since time of its oldest task, ties in packing
    /// order. So every slot goes to a full worker unless the oldest task
    /// has waited too long (review P10R1-1, P10R4-1: no worker is ever cut
    /// down to fit an old task, so the packing cannot degenerate), and no
    /// task waits for ever: every task becomes the globally oldest in
    /// time, and once it is overdue its worker takes the next free slot.
    fn rank_capped(
        &self,
        kept: Vec<(PackedWorker, bool)>,
        slots: usize,
        now: f64,
    ) -> Vec<PackedWorker> {
        let starve_after = self.hold.hold_time_s + self.pack.target_s;
        let oldest_task = |w: &PackedWorker| {
            w.tasks
                .iter()
                .filter_map(|t| self.tasks.get(&t.task_id).and_then(|h| h.packable_since))
                .fold(f64::INFINITY, f64::min)
        };
        let mut keyed: Vec<(u8, f64, PackedWorker)> = kept
            .into_iter()
            .map(|(w, full)| {
                let oldest = oldest_task(&w);
                let class = if w.reason == PackReason::Calibration {
                    0
                } else if full {
                    2
                } else {
                    3
                };
                (class, oldest, w)
            })
            .collect();
        let global = keyed.iter().map(|k| k.1).fold(f64::INFINITY, f64::min);
        if now - global >= starve_after {
            if let Some(k) = keyed.iter_mut().find(|k| k.1 == global && k.0 > 0) {
                k.0 = 1;
            }
        }
        keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        keyed.truncate(slots);
        keyed.into_iter().map(|(_, _, w)| w).collect()
    }

    /// `pack`: the holding decision and the packing (plan §4.1, §4.2),
    /// without a limit on the number of workers.
    pub fn pack(
        &mut self,
        now: f64,
        running: &RunningSummary,
        inbox_quiet: bool,
        oracle: &dyn CalibrationOracle,
    ) -> PackOutcome {
        self.pack_capped(now, running, inbox_quiet, None, oracle)
    }

    /// `pack` with at most `max_new` workers (the plugin's worker cap,
    /// P10; `None`: no limit). The holding rules are unchanged. With a cap
    /// only a bounded pool of the oldest packable tasks is packed, as
    /// without a cap; when more workers are due than `max_new`,
    /// `rank_capped` chooses among them (calibration, an overdue
    /// oldest task, full, partial). The workers not chosen stay held and
    /// are packed again at the next `pack`. With `max_new` 0 nothing is
    /// packed and no calibration sample is drawn (its
    /// `calibration_max_wait` would run while it cannot be submitted); a
    /// sample is drawn only when the workers it needs fit the free slots
    /// (or it is overdue); calibrations still complete and packable-since
    /// times still advance.
    pub fn pack_capped(
        &mut self,
        now: f64,
        running: &RunningSummary,
        inbox_quiet: bool,
        max_new: Option<usize>,
        oracle: &dyn CalibrationOracle,
    ) -> PackOutcome {
        let slots = max_new.unwrap_or(usize::MAX);
        // Undelivered changes first, without those of tasks that are gone
        // or no longer held (R2-5).
        let tasks = &self.tasks;
        let unsent: Vec<StateChange> = std::mem::take(&mut self.unsent)
            .into_iter()
            .filter(|c| match c {
                StateChange::PackableSince { task_id, .. } => tasks
                    .get(task_id)
                    .is_some_and(|h| h.task.state == HeldState::Held),
                _ => true,
            })
            .collect();
        let mut out = PackOutcome {
            state_changes: unsent,
            ..PackOutcome::default()
        };
        let hold = self.hold.clone();

        // 1. Complete calibrations. A held sample task that is blocked or
        // far from its `not_before` counts as collected (P5-11).
        let tasks = &self.tasks;
        let stalled = |id: &TaskId| {
            tasks.get(id).is_some_and(|h| {
                h.task.state == HeldState::Held
                    && (h.task.flags.blocked
                        || h.task
                            .not_before
                            .is_some_and(|nb| nb - now > hold.hold_time_s))
            })
        };
        for ((rule, version_hash, factor_group), g) in self.groups.iter_mut() {
            if let Group::Sampling {
                outstanding,
                started_at,
                sample,
                resampled,
            } = g
            {
                let timed_out = now >= *started_at + hold.calibration_max_wait_s;
                let left = outstanding.iter().filter(|id| !stalled(id)).count();
                let key = (rule.clone(), version_hash.clone(), factor_group.clone());
                // The history shows enough runs (e.g. it was read only after
                // the need was assumed): done; a pure function of the
                // replayed state, so a restarted co-process agrees.
                // ... unless a re-sampled task is still outstanding (its
                // crashed attempt is in the history, Sebastian 2026-12-08).
                let not_needed = outstanding.is_disjoint(resampled)
                    && oracle.needs_calibration(&key, hold.calibration_runs) == Some(false);
                // Collected, but the sample is not in the predictions yet:
                // wait for the refit (bounded by the max wait).
                let collected = (left == 0 || not_needed) && !oracle.awaits_fit(&key);
                if collected || timed_out {
                    out.messages.push((
                        Level::Info,
                        format!(
                            "calibration of rule {rule} version {version_hash}{} done: {} of {} sample runs collected{}",
                            factor_group.as_deref().map(|f| format!(" group {f}")).unwrap_or_default(),
                            sample.len() - outstanding.len(),
                            sample.len(),
                            if collected && left == 0 {
                                ""
                            } else if collected {
                                " (the history shows enough runs)"
                            } else {
                                " (max wait reached)"
                            },
                        ),
                    ));
                    out.state_changes.push(StateChange::CalibrationDone {
                        rule: rule.clone(),
                        version_hash: version_hash.clone(),
                        factor_group: factor_group.clone(),
                        at: now,
                    });
                    *g = Group::Done;
                }
            }
        }

        // 2. Classify the held tasks. `classes` is aligned with the
        // iteration order of `tasks` (None: not held), and the groups are
        // looked up once per group with borrowed keys: no allocation per
        // task, since `pack` runs every status cycle over up to 10^6 held
        // tasks (P10).
        let rule3 = running.pending == 0 && running.running == 0 && inbox_quiet;
        let mut needs: BTreeMap<GroupKey, Option<bool>> = BTreeMap::new();
        let mut classes: Vec<Option<(Class, bool)>> = Vec::with_capacity(self.tasks.len());
        {
            enum Status<'a> {
                Fixed(Class),
                Sampling(&'a [TaskId]),
            }
            let mut cache: HashMap<GroupRef<'_>, Status<'_>> = HashMap::new();
            for (id, h) in &self.tasks {
                if h.task.state != HeldState::Held {
                    classes.push(None);
                    continue;
                }
                let base = !h.task.flags.blocked && h.task.not_before.is_none_or(|nb| nb <= now);
                let class = if h.prediction.validate().is_err() {
                    // Never packed (logged once, when it is not sent).
                    Class::Waiting
                } else if self.pack.is_long(h.prediction.planned_time_s) {
                    Class::Long
                } else if h.task.flags.own_worker {
                    Class::Own
                } else if hold.calibration_runs == 0 {
                    Class::Normal
                } else {
                    let gref = group_ref(&h.task);
                    let status = match cache.get(&gref) {
                        Some(status) => status,
                        None => {
                            let key = group_key(&h.task);
                            let status = match self.groups.get(&key) {
                                Some(Group::Done) => Status::Fixed(Class::Normal),
                                Some(Group::Sampling { sample, .. }) => Status::Sampling(sample),
                                None => {
                                    let need =
                                        oracle.needs_calibration(&key, hold.calibration_runs);
                                    needs.insert(key, need);
                                    Status::Fixed(if need == Some(false) {
                                        Class::Normal
                                    } else {
                                        Class::Pending
                                    })
                                }
                            };
                            cache.entry(gref).or_insert(status)
                        }
                    };
                    match status {
                        Status::Fixed(c) => *c,
                        Status::Sampling(sample) => {
                            if sample.contains(id) {
                                Class::Sample
                            } else {
                                Class::Waiting
                            }
                        }
                    }
                };
                classes.push(Some((class, base)));
            }
        }
        for (h, c) in self.tasks.values_mut().zip(&classes) {
            if let Some((class, base)) = c {
                if *base && *class != Class::Waiting {
                    h.packable_since.get_or_insert(now);
                } else {
                    h.packable_since = None;
                }
            }
        }

        // 3. Draw the samples of pending groups that are due (none at the
        // cap; oldest group first; a sample only when the workers it needs
        // fit the free slots, P10R1-2: a fallback sample takes one worker
        // per task, and its `calibration_max_wait` starts at the draw).
        let mut drawn: Vec<(GroupKey, Vec<TaskId>)> = Vec::new();
        // Slots that the workers of samples drawn earlier and not yet
        // submitted will take first (P10R2-5).
        let mut used = 0usize;
        if slots > 0 && slots < usize::MAX {
            let waiting: Vec<&TaskId> = self
                .tasks
                .iter()
                .zip(&classes)
                .filter(|(_, c)| matches!(c, Some((Class::Sample, _))))
                .map(|((id, _), _)| id)
                .collect();
            if !waiting.is_empty() {
                used = self.pack_pool(&waiting, Cores::OneWave, 1).len();
            }
        }
        if slots > 0 {
            let mut pending: HashMap<GroupRef<'_>, (f64, Vec<&TaskId>)> = HashMap::new();
            for ((id, h), c) in self.tasks.iter().zip(&classes) {
                if matches!(c, Some((Class::Pending, _))) {
                    if let Some(since) = h.packable_since {
                        let e = pending
                            .entry(group_ref(&h.task))
                            .or_insert((f64::INFINITY, Vec::new()));
                        e.0 = e.0.min(since);
                        e.1.push(id);
                    }
                }
            }
            let mut due_groups: Vec<(f64, GroupKey, Vec<&TaskId>)> = pending
                .into_iter()
                .map(|(k, (oldest, ids))| {
                    (
                        oldest,
                        (k.0.to_owned(), k.1.to_owned(), k.2.map(str::to_owned)),
                        ids,
                    )
                })
                .collect();
            due_groups.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (oldest, key, mut ids) in due_groups {
                if used >= slots {
                    break;
                }
                let need = needs.get(&key).copied().flatten();
                if need == Some(false) {
                    continue;
                }
                let due = now - oldest >= hold.hold_time_s;
                if !(due || (rule3 && need == Some(true))) {
                    continue;
                }
                // The sample: a pseudo-random choice, without sorting (or
                // cloning) the whole group, which waits here every cycle
                // while its sample does not fit the free slots (P10R2-2).
                let k = (hold.calibration_runs as usize).min(ids.len());
                let by_key =
                    |a: &&TaskId, b: &&TaskId| (shuffle_key(a), *a).cmp(&(shuffle_key(b), *b));
                if k < ids.len() {
                    ids.select_nth_unstable_by(k, by_key);
                    ids.truncate(k);
                }
                ids.sort_by(by_key);
                let needed = self.pack_pool(&ids, Cores::OneWave, 1).len().max(1);
                // More workers than free slots: wait for slots, but at
                // most `calibration_max_wait` past the hold time (a
                // sample larger than the cap itself could never fit;
                // its remaining workers then take the next slots).
                let overdue = now - oldest >= hold.hold_time_s + hold.calibration_max_wait_s;
                if used + needed > slots && !overdue {
                    continue;
                }
                used += needed;
                if need.is_none() && due {
                    // Once, at the draw (P10R2-3).
                    out.messages.push((
                        Level::Warning,
                        format!(
                            "rule {}: the history is not read after the hold time; assuming version {}{} needs calibration",
                            key.0,
                            key.1,
                            key.2
                                .as_deref()
                                .map(|f| format!(" group {f}"))
                                .unwrap_or_default()
                        ),
                    ));
                }
                drawn.push((key, ids.into_iter().cloned().collect()));
            }
        }
        for (key, mut sample) in drawn {
            sample.sort();
            out.messages.push((
                Level::Debug,
                format!(
                    "calibration of rule {} version {}{}: {} sample runs drawn",
                    key.0,
                    key.1,
                    key.2
                        .as_deref()
                        .map(|f| format!(" group {f}"))
                        .unwrap_or_default(),
                    sample.len()
                ),
            ));
            out.state_changes.push(StateChange::CalibrationSampled {
                rule: key.0.clone(),
                version_hash: key.1.clone(),
                factor_group: key.2.clone(),
                sample: sample.clone(),
                started_at: now,
            });
            let set: BTreeSet<&TaskId> = sample.iter().collect();
            let kref = (key.0.as_str(), key.1.as_str(), key.2.as_deref());
            for ((id, h), c) in self.tasks.iter_mut().zip(classes.iter_mut()) {
                if let Some((class, _)) = c {
                    if *class == Class::Pending && group_ref(&h.task) == kref {
                        if set.contains(id) {
                            *class = Class::Sample;
                        } else {
                            *class = Class::Waiting;
                            h.packable_since = None;
                        }
                    }
                }
            }
            self.groups.insert(
                key,
                Group::Sampling {
                    outstanding: sample.iter().cloned().collect(),
                    sample,
                    started_at: now,
                    resampled: BTreeSet::new(),
                },
            );
        }

        // 4. Workers (none at the cap: the packing would be thrown away,
        // and it is the expensive part with 10^5-10^6 held tasks).
        let mut workers: Vec<PackedWorker> = Vec::new();
        // Whether each worker is full (rule 1's sense; long runs, own
        // workers and samples count as full), aligned with `workers`.
        let mut full: Vec<bool> = Vec::new();
        let tasks = &self.tasks;
        // The packable tasks of a class with their packable-since times.
        let packable_aged = |class: Class| -> Vec<(f64, &TaskId)> {
            if slots == 0 {
                return Vec::new();
            }
            tasks
                .iter()
                .zip(&classes)
                .filter_map(|((id, h), c)| match (c, h.packable_since) {
                    (Some((cl, _)), Some(since)) if *cl == class => Some((since, id)),
                    _ => None,
                })
                .collect()
        };
        // Long runs and own workers: one worker each, so at most `slots`
        // of them (P10R1-5).
        let mut pool_sizes = PoolSizes::default();
        let long = oldest_of(packable_aged(Class::Long), slots);
        pool_sizes.long = long.len();
        for (_, id) in long {
            let w = self
                .config_of(id)
                .single(&Self::item(&self.tasks[id]), false);
            workers.push(self.worker(w, &[id], PackReason::LongRun));
            full.push(true);
        }
        let own = oldest_of(packable_aged(Class::Own), slots);
        pool_sizes.own = own.len();
        for (_, id) in own {
            let w = self
                .config_of(id)
                .single(&Self::item(&self.tasks[id]), true);
            workers.push(self.worker(w, &[id], PackReason::LongRun));
            full.push(true);
        }
        let sample: Vec<&TaskId> = packable_aged(Class::Sample)
            .into_iter()
            .map(|x| x.1)
            .collect();
        // Fallback sample tasks one per worker, so each one is short.
        for (w, ids) in self.pack_pool(&sample, Cores::OneWave, 1) {
            workers.push(self.worker(w, &ids, PackReason::Calibration));
            full.push(true);
        }
        // With a cap, only the oldest `slots` x `max_tasks_per_worker`
        // packable shell tasks (and `slots` x `fallback_tasks_per_worker`
        // fallback tasks, P10R1-6) are packed: they always make at least
        // `slots` workers, a full one among them, so the cost of a `pack`
        // with a free slot does not grow with all held tasks, and younger
        // tasks never displace older ones from the pool.
        let (fb_aged, shell_aged): (Vec<_>, Vec<_>) = packable_aged(Class::Normal)
            .into_iter()
            .partition(|(_, id)| self.tasks[*id].task.flags.fallback);
        let mut aged = oldest_of(
            shell_aged,
            slots.saturating_mul(self.pack.max_tasks_per_worker),
        );
        pool_sizes.shell = aged.len();
        let fb = oldest_of(
            fb_aged,
            slots.saturating_mul(self.pack.fallback_tasks_per_worker),
        );
        pool_sizes.fallback = fb.len();
        aged.extend(fb);
        self.last_pool = pool_sizes;
        let oldest = aged.iter().map(|a| a.0).fold(f64::INFINITY, f64::min);
        let normal: Vec<&TaskId> = aged.iter().map(|a| a.1).collect();
        if !normal.is_empty() {
            let rule2 = now - oldest >= hold.hold_time_s;
            let fb_per = self.pack.fallback_tasks_per_worker;
            let planned = self.pack_pool(&normal, Cores::Shape, fb_per);
            let (fb, shell): (Vec<_>, Vec<_>) = planned
                .into_iter()
                .partition(|(_, ids)| self.tasks[ids[0]].task.flags.fallback);
            for part in [shell, fb] {
                let rule1 = part.iter().any(|(w, _)| w.full);
                if !(rule1 || rule2 || rule3) {
                    continue;
                }
                for (w, ids) in part {
                    let reason = if w.full {
                        PackReason::Full
                    } else if rule2 {
                        PackReason::HoldTime
                    } else if rule3 {
                        PackReason::NothingMore
                    } else {
                        PackReason::Full
                    };
                    full.push(w.full);
                    workers.push(self.worker(w, &ids, reason));
                }
            }
        }
        // Never hand out an invalid worker: its tasks stay held (P5-6).
        let mut kept: Vec<(PackedWorker, bool)> = Vec::new();
        for (w, f) in workers.into_iter().zip(full) {
            match w.validate() {
                Ok(()) => kept.push((w, f)),
                Err(e) => out.messages.push((
                    Level::Error,
                    format!(
                        "internal error: dropped an invalid worker ({e}); its {} tasks stay held",
                        w.tasks.len()
                    ),
                )),
            }
        }
        if kept.len() > slots {
            kept = self
                .rank_capped(kept, slots, now)
                .into_iter()
                .map(|w| (w, true))
                .collect();
        }
        let workers: Vec<PackedWorker> = kept.into_iter().map(|(w, _)| w).collect();
        for w in &workers {
            for t in &w.tasks {
                let h = self.tasks.get_mut(&t.task_id).expect("packed task is held");
                h.task.state = HeldState::Submitting;
                // Packed tasks get no `packable_since` change; keep what
                // the mirror holds, so a released task continues the same
                // way here and after a replay.
                h.packable_since = h.reported;
            }
        }
        out.workers = workers;

        // 5. What the plugin's mirror needs, for the tasks still held.
        for (id, h) in self.tasks.iter_mut() {
            if h.task.state != HeldState::Held {
                continue;
            }
            if h.packable_since != h.reported {
                h.reported = h.packable_since;
                out.state_changes.push(StateChange::PackableSince {
                    task_id: id.clone(),
                    packable_since: h.packable_since,
                });
            }
            if !h.sent.as_ref().is_some_and(|s| same(s, &h.prediction)) {
                h.sent = Some(h.prediction.clone());
                // An invalid prediction is never sent (and not retried).
                match h.prediction.validate() {
                    Ok(()) => out.changed_predictions.push(TaskPrediction {
                        task_id: id.clone(),
                        prediction: h.prediction.clone(),
                    }),
                    Err(e) => out.messages.push((
                        Level::Error,
                        format!("internal error: task {id}: invalid prediction not sent: {e}"),
                    )),
                }
            }
        }
        // Each invalid state change is dropped alone (R2-2).
        let mut messages = Vec::new();
        out.state_changes.retain(|c| match c.validate() {
            Ok(()) => true,
            Err(e) => {
                messages.push((
                    Level::Error,
                    format!("internal error: invalid state change dropped: {e}"),
                ));
                false
            }
        });
        out.messages.append(&mut messages);
        out
    }

    /// Undoes the delivery of a `pack` reply that could not be sent: its
    /// workers' tasks are held again, its state changes go out first with
    /// the next `pack`, and its changed predictions are sent again.
    pub fn requeue(&mut self, out: PackOutcome) {
        for w in &out.workers {
            for t in &w.tasks {
                if let Some(h) = self.tasks.get_mut(&t.task_id) {
                    h.task.state = HeldState::Held;
                }
            }
        }
        for p in &out.changed_predictions {
            if let Some(h) = self.tasks.get_mut(&p.task_id) {
                h.sent = None;
            }
        }
        let mut changes = out.state_changes;
        changes.append(&mut self.unsent);
        self.unsent = changes;
    }
}
