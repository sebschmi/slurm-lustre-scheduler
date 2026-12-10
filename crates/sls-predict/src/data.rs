//! The observations of one rule, as the fit needs them: interned strings,
//! one entry per run, log-scale targets with their censoring.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use sls_schema::history::{HistoryOutcome, HistoryRecord};

/// y_time = ln(max(wall_s, 0.01)).
pub const TIME_FLOOR_S: f64 = 0.01;
/// y_mem = ln(max(peak_rss_bytes, 1024)).
pub const MEM_FLOOR_BYTES: f64 = 1024.0;

/// The two predicted targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// log wall seconds
    Time,
    /// log peak RSS bytes
    Mem,
}

impl Target {
    pub const ALL: [Target; 2] = [Target::Time, Target::Mem];

    pub const fn index(self) -> usize {
        match self {
            Target::Time => 0,
            Target::Mem => 1,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Target::Time => "time",
            Target::Mem => "mem",
        }
    }
}

/// One target of one run: the log value, or for a censored run the log of
/// the bound the true value exceeds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obs {
    pub y: f64,
    pub censored: bool,
    /// No observation of this target (`y` is meaningless): the run is left
    /// out of this target's fit.
    pub missing: bool,
}

/// The log-scale observations of a record, or `None` if the record says
/// nothing about resource use (`error`).
///
/// - `ok`: both exact.
/// - `time_limit`: time > max(wall, limit); memory > peak (cut short).
/// - `mem_limit`: memory > max(peak, limit); time > wall.
/// - `oom_killed` (kernel kill): memory > max(peak, limit) if peak ≥ the
///   run's own limit, else no memory information; time > wall.
/// - `interrupted`: both above the measured values.
pub fn observations(
    outcome: HistoryOutcome,
    wall_s: f64,
    peak_rss_bytes: u64,
    time_limit_s: f64,
    mem_limit_bytes: u64,
) -> Option<[Obs; 2]> {
    let wall = wall_s.max(TIME_FLOOR_S);
    let peak = (peak_rss_bytes as f64).max(MEM_FLOOR_BYTES);
    let exact = |v: f64| Obs {
        y: v.ln(),
        censored: false,
        missing: false,
    };
    let above = |v: f64| Obs {
        y: v.ln(),
        censored: true,
        missing: false,
    };
    let missing = Obs {
        y: 0.0,
        censored: false,
        missing: true,
    };
    match outcome {
        HistoryOutcome::Ok => Some([exact(wall), exact(peak)]),
        HistoryOutcome::TimeLimit => Some([above(wall.max(time_limit_s)), above(peak)]),
        HistoryOutcome::MemLimit => Some([above(wall), above(peak.max(mem_limit_bytes as f64))]),
        // Plan §3.4: a kernel OOM kill says the run needed more than its own
        // limit only if its peak reached that limit. Otherwise the run gives
        // no memory observation at all.
        HistoryOutcome::OomKilled if peak >= mem_limit_bytes as f64 => {
            Some([above(wall), above(peak.max(mem_limit_bytes as f64))])
        }
        HistoryOutcome::OomKilled => Some([above(wall), missing]),
        HistoryOutcome::Interrupted => Some([above(wall), above(peak)]),
        HistoryOutcome::Error => None,
    }
}

/// The observations of a history record (see [`observations`]).
pub fn record_observations(r: &HistoryRecord) -> Option<[Obs; 2]> {
    observations(
        r.outcome,
        r.wall_s,
        r.peak_rss_bytes,
        r.time_limit_s,
        r.mem_limit_bytes,
    )
}

/// Strings to dense ids. Id 0 is the empty string.
#[derive(Clone, Debug)]
pub(crate) struct Interner {
    index: HashMap<Box<str>, u32>,
    strings: Vec<Box<str>>,
}

impl Default for Interner {
    fn default() -> Self {
        let mut interner = Interner {
            index: HashMap::new(),
            strings: Vec::new(),
        };
        interner.intern("");
        interner
    }
}

impl Interner {
    pub(crate) fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.index.get(s) {
            return id;
        }
        let id = u32::try_from(self.strings.len()).expect("fewer than 2^32 strings");
        self.strings.push(s.into());
        self.index.insert(s.into(), id);
        id
    }

    pub(crate) fn index_of(&self, s: &str) -> Option<u32> {
        self.index.get(s).copied()
    }

    pub(crate) fn get(&self, id: u32) -> &str {
        &self.strings[id as usize]
    }
}

/// The raw parameters of a run: wildcards and params as (name, value) ids,
/// and the threads value id.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RawParams {
    pub(crate) wildcards: Vec<(u32, u32)>,
    pub(crate) params: Vec<(u32, u32)>,
    pub(crate) threads: u32,
}

/// One usable run.
#[derive(Clone, Debug)]
pub(crate) struct Run {
    pub(crate) raw: u32,
    pub(crate) input: u32,
    pub(crate) version: u32,
    pub(crate) factor_group: u32,
    pub(crate) obs: [Obs; 2],
    /// When the record was written (orders kills and later successes).
    pub(crate) at: f64,
}

/// The features of a stored run (see [`HistoryData::run_features`]).
pub(crate) struct RunFeatures {
    pub(crate) wildcards: Vec<(String, String)>,
    pub(crate) params: Vec<(String, String)>,
    pub(crate) threads: u32,
    pub(crate) input_key: String,
    pub(crate) version_hash: String,
    pub(crate) factor_group: String,
}

impl<'a> From<&'a RunFeatures> for crate::model::FeatureRef<'a> {
    fn from(f: &'a RunFeatures) -> Self {
        crate::model::FeatureRef {
            wildcards: &f.wildcards,
            params: &f.params,
            threads: f.threads,
            input_key: Some(&f.input_key),
            version_hash: &f.version_hash,
            factor_group: Some(&f.factor_group),
        }
    }
}

/// What [`HistoryData::add`] did with a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Added {
    /// A new usable run.
    Run,
    /// Already seen (same run id, worker, task id and worker attempt).
    Duplicate,
    /// Not used by the model (outcome `error`); its overhead still counts.
    Unusable,
    /// The record belongs to another rule.
    OtherRule,
}

/// The history of one rule in the form the fit uses. Records are added
/// incrementally and deduplicated on (run id, worker, task id, worker
/// attempt).
#[derive(Clone, Debug)]
pub struct HistoryData {
    rule: String,
    pub(crate) strings: Interner,
    /// Wildcard and param names in order of first appearance.
    pub(crate) wildcard_names: Vec<u32>,
    pub(crate) param_names: Vec<u32>,
    pub(crate) raw: Vec<RawParams>,
    raw_index: HashMap<RawParams, u32>,
    pub(crate) runs: Vec<Run>,
    pub(crate) has_input: bool,
    /// Per version id: the earliest `version_first_seen`.
    pub(crate) first_seen: HashMap<u32, f64>,
    seen: HashSet<u128>,
    /// Usable runs per (version, factor group).
    version_runs: HashMap<(u32, u32), usize>,
    overhead_sum: f64,
    overhead_n: u64,
}

fn key_hash(r: &HistoryRecord) -> u128 {
    let mut high = DefaultHasher::new();
    (
        1u8,
        r.run_id.as_str(),
        r.worker.as_str(),
        r.task_id.as_str(),
        r.worker_attempt(),
    )
        .hash(&mut high);
    let mut low = DefaultHasher::new();
    (
        2u8,
        r.task_id.as_str(),
        r.worker.as_str(),
        r.run_id.as_str(),
        r.worker_attempt(),
    )
        .hash(&mut low);
    (u128::from(high.finish()) << 64) | u128::from(low.finish())
}

impl HistoryData {
    pub fn new(rule: impl Into<String>) -> Self {
        HistoryData {
            rule: rule.into(),
            strings: Interner::default(),
            wildcard_names: Vec::new(),
            param_names: Vec::new(),
            raw: Vec::new(),
            raw_index: HashMap::new(),
            runs: Vec::new(),
            has_input: false,
            first_seen: HashMap::new(),
            seen: HashSet::new(),
            version_runs: HashMap::new(),
            overhead_sum: 0.0,
            overhead_n: 0,
        }
    }

    pub fn rule(&self) -> &str {
        &self.rule
    }

    /// The number of usable runs.
    pub fn len(&self) -> usize {
        self.runs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// The usable runs of a (version, factor group) so far (for
    /// calibration rule 5 in P5).
    pub fn version_runs(&self, version: &str, factor_group: Option<&str>) -> usize {
        let id = |s: &str| self.strings.index_of(s);
        id(version)
            .zip(id(factor_group.unwrap_or("")))
            .and_then(|k| self.version_runs.get(&k).copied())
            .unwrap_or(0)
    }

    /// The mean measured overhead of the rule's records, if any.
    pub fn overhead_mean(&self) -> Option<f64> {
        (self.overhead_n > 0).then(|| self.overhead_sum / self.overhead_n as f64)
    }

    pub(crate) fn overhead_stats(&self) -> (f64, u64) {
        (self.overhead_sum, self.overhead_n)
    }

    /// Adds one record (deduplicated).
    pub fn add(&mut self, r: &HistoryRecord) -> Added {
        if r.rule != self.rule {
            return Added::OtherRule;
        }
        if !self.seen.insert(key_hash(r)) {
            return Added::Duplicate;
        }
        if r.overhead_s.is_finite() && r.overhead_s >= 0.0 {
            self.overhead_sum += r.overhead_s;
            self.overhead_n += 1;
        }
        let Some(obs) = record_observations(r) else {
            return Added::Unusable;
        };
        let mut pairs = |list: &[(String, String)], names: &mut Vec<u32>| {
            list.iter()
                .map(|(k, v)| {
                    let k = self.strings.intern(k);
                    if !names.contains(&k) {
                        names.push(k);
                    }
                    (k, self.strings.intern(v))
                })
                .collect::<Vec<_>>()
        };
        let mut wildcard_names = std::mem::take(&mut self.wildcard_names);
        let mut param_names = std::mem::take(&mut self.param_names);
        let wildcards = pairs(&r.wildcards, &mut wildcard_names);
        let params = pairs(&r.params, &mut param_names);
        self.wildcard_names = wildcard_names;
        self.param_names = param_names;
        let raw = RawParams {
            wildcards,
            params,
            threads: self.strings.intern(&r.threads.to_string()),
        };
        let raw = match self.raw_index.get(&raw) {
            Some(&id) => id,
            None => {
                let id = u32::try_from(self.raw.len()).expect("fewer than 2^32 param sets");
                self.raw.push(raw.clone());
                self.raw_index.insert(raw, id);
                id
            }
        };
        self.has_input |= r.input_key.is_some();
        let input = self.strings.intern(r.input_key.as_deref().unwrap_or(""));
        let version = self.strings.intern(&r.version_hash);
        let factor_group = self.strings.intern(r.factor_group.as_deref().unwrap_or(""));
        *self
            .version_runs
            .entry((version, factor_group))
            .or_default() += 1;
        let first = self.first_seen.entry(version).or_insert(f64::INFINITY);
        *first = first.min(r.version_first_seen);
        self.runs.push(Run {
            raw,
            input,
            version,
            factor_group,
            obs,
            at: r.at,
        });
        Added::Run
    }

    /// Adds records; returns how many new usable runs were added.
    pub fn extend<'a>(&mut self, records: impl IntoIterator<Item = &'a HistoryRecord>) -> usize {
        records
            .into_iter()
            .filter(|r| self.add(r) == Added::Run)
            .count()
    }

    /// Per run: whether it belongs to a young version, which the fit holds
    /// out and calibrates instead (eval §6): the newest version (by first
    /// seen, then hash) of a factor group that has older versions, while it
    /// has fewer than `min_runs` runs.
    pub(crate) fn young_runs(&self, min_runs: usize) -> Vec<bool> {
        let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
        for r in &self.runs {
            *counts.entry((r.factor_group, r.version)).or_default() += 1;
        }
        let mut newest: HashMap<u32, (f64, &str, u32, usize)> = HashMap::new();
        let mut versions: HashMap<u32, usize> = HashMap::new();
        for (&(fg, v), &n) in &counts {
            *versions.entry(fg).or_default() += 1;
            let key = (self.first_seen[&v], self.strings.get(v), v, n);
            let e = newest.entry(fg).or_insert(key);
            if (key.0, key.1) > (e.0, e.1) {
                *e = key;
            }
        }
        let young: HashSet<(u32, u32)> = newest
            .iter()
            .filter(|(fg, k)| versions[*fg] >= 2 && k.3 < min_runs)
            .map(|(&fg, k)| (fg, k.2))
            .collect();
        self.runs
            .iter()
            .map(|r| young.contains(&(r.factor_group, r.version)))
            .collect()
    }

    /// The features of a run, owned.
    pub(crate) fn run_features(&self, i: usize) -> RunFeatures {
        let run = &self.runs[i];
        let raw = &self.raw[run.raw as usize];
        let pairs = |list: &[(u32, u32)]| {
            list.iter()
                .map(|&(k, v)| {
                    (
                        self.strings.get(k).to_owned(),
                        self.strings.get(v).to_owned(),
                    )
                })
                .collect()
        };
        RunFeatures {
            wildcards: pairs(&raw.wildcards),
            params: pairs(&raw.params),
            threads: self.strings.get(raw.threads).parse().unwrap_or(1),
            input_key: self.strings.get(run.input).to_owned(),
            version_hash: self.strings.get(run.version).to_owned(),
            factor_group: self.strings.get(run.factor_group).to_owned(),
        }
    }

    /// The column names: wildcards (`w:<name>`), then params (`p:<name>`),
    /// then `threads`.
    pub(crate) fn column_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .wildcard_names
            .iter()
            .map(|&n| format!("w:{}", self.strings.get(n)))
            .collect();
        names.extend(
            self.param_names
                .iter()
                .map(|&n| format!("p:{}", self.strings.get(n))),
        );
        names.push("threads".into());
        names
    }

    /// The value ids of a raw param set, one per column of
    /// [`Self::column_names`] (missing: the empty string).
    pub(crate) fn column_values(&self, raw: &RawParams) -> Vec<u32> {
        let mut values = Vec::with_capacity(self.wildcard_names.len() + self.param_names.len() + 1);
        for (names, list) in [
            (&self.wildcard_names, &raw.wildcards),
            (&self.param_names, &raw.params),
        ] {
            for name in names {
                values.push(list.iter().find(|(k, _)| k == name).map_or(0, |&(_, v)| v));
            }
        }
        values.push(raw.threads);
        values
    }
}
