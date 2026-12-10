//! A fitted model of one rule: the level dictionaries, the effects and
//! variances per target, the version calibration, prediction and the
//! `model.json` snapshot.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use sls_schema::history::{HistoryRecord, ModelFormat, ModelSnapshot};
use sls_schema::protocol::Features;

use crate::data::{record_observations, Obs, Target};

/// The floor of a calibration's prior variance (eval §6).
pub const CALIBRATION_TAU2_MIN: f64 = 1e-3;
/// From this many runs on, the calibration variance includes the
/// heterogeneity term (eval §6).
pub const HETEROGENEITY_MIN_N: usize = 10;

/// What a prediction is made from: borrowed from a task's features or from a
/// history record.
#[derive(Clone, Copy, Debug)]
pub struct FeatureRef<'a> {
    pub wildcards: &'a [(String, String)],
    pub params: &'a [(String, String)],
    pub threads: u32,
    pub input_key: Option<&'a str>,
    pub version_hash: &'a str,
    pub factor_group: Option<&'a str>,
}

impl<'a> From<&'a Features> for FeatureRef<'a> {
    fn from(f: &'a Features) -> Self {
        FeatureRef {
            wildcards: &f.wildcards,
            params: &f.params,
            threads: f.threads,
            input_key: f.input_key.as_deref(),
            version_hash: &f.version_hash,
            factor_group: f.factor_group.as_deref(),
        }
    }
}

impl<'a> From<&'a HistoryRecord> for FeatureRef<'a> {
    fn from(r: &'a HistoryRecord) -> Self {
        FeatureRef {
            wildcards: &r.wildcards,
            params: &r.params,
            threads: r.threads,
            input_key: r.input_key.as_deref(),
            version_hash: &r.version_hash,
            factor_group: r.factor_group.as_deref(),
        }
    }
}

impl FeatureRef<'_> {
    /// The value of a column (`w:<name>`, `p:<name>`, `threads`); missing
    /// columns have the empty value.
    fn column<'b>(&'b self, column: &str, threads: &'b str) -> &'b str {
        if column == "threads" {
            return threads;
        }
        let (list, name) = match column.split_at_checked(2) {
            Some(("w:", name)) => (self.wildcards, name),
            Some(("p:", name)) => (self.params, name),
            _ => return "",
        };
        list.iter()
            .find(|(k, _)| k == name)
            .map_or("", |(_, v)| v.as_str())
    }
}

/// A dictionary from keys to dense level codes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Dict<K: std::hash::Hash + Eq + Clone> {
    pub(crate) keys: Vec<K>,
    pub(crate) index: HashMap<K, u32>,
}

impl<K: std::hash::Hash + Eq + Clone> Dict<K> {
    pub(crate) fn from_keys(keys: Vec<K>) -> Self {
        let index = keys
            .iter()
            .enumerate()
            .map(|(i, k)| (k.clone(), i as u32))
            .collect();
        Dict { keys, index }
    }

    pub(crate) fn code(&mut self, key: K) -> u32 {
        if let Some(&c) = self.index.get(&key) {
            return c;
        }
        let c = self.keys.len() as u32;
        self.keys.push(key.clone());
        self.index.insert(key, c);
        c
    }

    pub(crate) fn get(&self, key: &K) -> Option<u32> {
        self.index.get(key).copied()
    }

    /// Lookup by a borrowed form of the key (`&str` for `String`, `&[u32]`
    /// for `Vec<u32>`), without allocating.
    pub(crate) fn get_by<Q>(&self, key: &Q) -> Option<u32>
    where
        K: std::borrow::Borrow<Q>,
        Q: std::hash::Hash + Eq + ?Sized,
    {
        self.index.get(key).copied()
    }

    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }
}

/// The level dictionaries of a fitted rule. Block order: one main block per
/// kept column, one pair block per pair of kept columns (lexicographic),
/// `u`; if `has_input`: `b`, `c`, `d`; then `v`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Levels {
    /// The kept parameter columns (`w:<name>`, `p:<name>`, `threads`).
    pub(crate) columns: Vec<String>,
    /// Per kept column: value → main level.
    pub(crate) values: Vec<Dict<String>>,
    /// Per pair block: (main level j, main level k) → pair level.
    pub(crate) pairs: Vec<Dict<(u32, u32)>>,
    /// Main levels of the kept columns → `u` level.
    pub(crate) param_sets: Dict<Vec<u32>>,
    pub(crate) has_input: bool,
    pub(crate) inputs: Dict<String>,
    pub(crate) factor_groups: Dict<String>,
    /// (input, factor group) → `c` level.
    pub(crate) c: Dict<(u32, u32)>,
    /// (input, param set) → `d` level.
    pub(crate) d: Dict<(u32, u32)>,
    pub(crate) versions: Dict<String>,
    /// (version, factor group) → `v` level.
    pub(crate) v: Dict<(u32, u32)>,
    /// The parameter columns that are not kept (constant over the fitted
    /// runs, or duplicates of a kept column) with their values seen, so
    /// that a never-seen value of them is noticed (Sebastian, 2026-12-08).
    /// Columns nested in the input are not listed.
    pub(crate) other_columns: Vec<(String, Vec<String>)>,
}

impl Levels {
    /// The number of blocks at the param-set level (mains, pairs, `u`).
    pub(crate) fn n_param_blocks(&self) -> usize {
        let k = self.columns.len();
        k + k * k.saturating_sub(1) / 2 + 1
    }

    pub(crate) fn pair_columns(&self) -> Vec<(usize, usize)> {
        let k = self.columns.len();
        (0..k)
            .flat_map(|j| (j + 1..k).map(move |l| (j, l)))
            .collect()
    }

    pub(crate) fn n_blocks(&self) -> usize {
        let k = self.columns.len();
        k + k * k.saturating_sub(1) / 2 + 1 + if self.has_input { 3 } else { 0 } + 1
    }

    pub(crate) fn v_block(&self) -> usize {
        self.n_blocks() - 1
    }

    /// The names of the blocks, for diagnostics.
    pub(crate) fn block_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.columns.iter().map(|c| format!("main:{c}")).collect();
        for (j, k) in self.pair_columns() {
            names.push(format!("pair:{}&{}", self.columns[j], self.columns[k]));
        }
        names.push("u".into());
        if self.has_input {
            names.extend(["b".into(), "c".into(), "d".into()]);
        }
        names.push("v".into());
        names
    }

    /// The level of each block for given features (`None`: unseen).
    pub(crate) fn query(&self, f: &FeatureRef<'_>) -> Vec<Option<u32>> {
        let mut out = Vec::with_capacity(self.n_blocks());
        let threads = f.threads.to_string();
        for (c, dict) in self.columns.iter().zip(&self.values) {
            out.push(dict.get_by(f.column(c, &threads)));
        }
        let k = self.columns.len();
        let mut pair = self.pairs.iter();
        for j in 0..k {
            for l in j + 1..k {
                let dict = pair.next().expect("one dictionary per pair");
                out.push(match (out[j], out[l]) {
                    (Some(a), Some(b)) => dict.get(&(a, b)),
                    _ => None,
                });
            }
        }
        let mains: Option<Vec<u32>> = out[..k].iter().copied().collect();
        let ps = mains.and_then(|codes| self.param_sets.get_by(codes.as_slice()));
        out.push(ps);
        let fg = self.factor_groups.get_by(f.factor_group.unwrap_or(""));
        if self.has_input {
            let input = self.inputs.get_by(f.input_key.unwrap_or(""));
            out.push(input);
            out.push(input.zip(fg).and_then(|k| self.c.get(&k)));
            out.push(input.zip(ps).and_then(|k| self.d.get(&k)));
        }
        let version = self.versions.get_by(f.version_hash);
        out.push(version.zip(fg).and_then(|k| self.v.get(&k)));
        out
    }

    /// The number of not-kept columns (`other_columns`) whose value the
    /// fitted runs never had.
    pub(crate) fn unseen_other_values(&self, f: &FeatureRef<'_>) -> usize {
        let threads = f.threads.to_string();
        self.other_columns
            .iter()
            .filter(|(c, seen)| {
                let v = f.column(c, &threads);
                !seen.iter().any(|s| s == v)
            })
            .count()
    }
}

/// The prior variance of a parameter value the fit never saw (main effect
/// of a never-seen level, per target: time, memory), at least the block's
/// own τ² (Sebastian, 2026-12-08). The numbers are the mean squared error of
/// predicting one value of a parameter from its other values on matched
/// runs (same other parameters, same input), pooled over the 24 varying
/// (group, column) cases of the evaluation data (`sls-predict-eval`):
/// 2.4 for log time and 0.9 for log memory, weighted by matched runs.
pub const TAU2_UNSEEN_VALUE: [f64; 2] = [2.5, 1.0];

/// The physically plausible range of a typical value of each target
/// (Sebastian, 2026-12-10: "allows for a one year long job, and for an
/// Exbibyte of ram"): time from 1 µs to one year (365.25 days), memory from
/// 1 byte to 1 EiB (2^60 bytes). On the log scale: time −13.8 … 17.3,
/// memory 0 … 41.6.
pub const PLAUSIBLE_TIME_S: (f64, f64) = (1e-6, 365.25 * 86_400.0);
pub const PLAUSIBLE_MEM_BYTES: (f64, f64) = (1.0, 1_152_921_504_606_846_976.0);

impl Target {
    /// [`PLAUSIBLE_TIME_S`] or [`PLAUSIBLE_MEM_BYTES`] on the log scale.
    pub fn plausible_log_range(self) -> (f64, f64) {
        let (lo, hi) = match self {
            Target::Time => PLAUSIBLE_TIME_S,
            Target::Mem => PLAUSIBLE_MEM_BYTES,
        };
        (lo.ln(), hi.ln())
    }

    /// The width W of [`Target::plausible_log_range`]: no two plausible
    /// values differ by more than W on the log scale (time 31.1, memory
    /// 41.6).
    pub fn plausible_log_width(self) -> f64 {
        let (lo, hi) = self.plausible_log_range();
        hi - lo
    }

    /// The target's name in messages.
    pub const fn label(self) -> &'static str {
        match self {
            Target::Time => "time",
            Target::Mem => "memory",
        }
    }
}

/// One block of one target. The runs per level are shared by both targets
/// (`RuleModel::block_n`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct BlockFit {
    pub(crate) tau2: f64,
    pub(crate) eff: Vec<f64>,
}

/// The posterior variance of a seen level: τ²σ²/(nτ² + σ²).
pub(crate) fn seen_variance(tau2: f64, sigma2: f64, n: f64) -> f64 {
    tau2 * sigma2 / (n * tau2 + sigma2)
}

/// The calibration of one (version, factor group) of one target (eval §6):
/// the residuals of its runs against the model without `v`, as running
/// sums, plus the variance the model expects for each run. Censored runs
/// are kept apart (residual bound, expected variance) and imputed when the
/// state is computed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Calibration {
    pub(crate) version: String,
    pub(crate) factor_group: String,
    /// Exact runs: count, Σr, Σr².
    pub(crate) n_exact: u64,
    pub(crate) sum_r: f64,
    pub(crate) sum_r2: f64,
    /// Σ expected variance over all runs, exact and censored.
    pub(crate) sum_expected: f64,
    /// Censored runs: (lower bound of the residual, expected variance).
    pub(crate) censored: Vec<(f64, f64)>,
    /// Cached (shift, variance), see [`TargetFit::refresh_calibrations`].
    #[serde(skip)]
    pub(crate) state: Option<(f64, f64)>,
}

/// The EM of censored calibration runs stops when δ moves less than this,
/// or after [`CALIBRATION_MAX_ROUNDS`] rounds.
pub const CALIBRATION_TOL: f64 = 1e-6;
pub const CALIBRATION_MAX_ROUNDS: usize = 500;

impl Calibration {
    pub(crate) fn new(version: &str, factor_group: &str) -> Self {
        Calibration {
            version: version.to_owned(),
            factor_group: factor_group.to_owned(),
            n_exact: 0,
            sum_r: 0.0,
            sum_r2: 0.0,
            sum_expected: 0.0,
            censored: Vec::new(),
            state: None,
        }
    }

    /// Adds a run: its residual (or residual bound) and expected variance.
    pub(crate) fn add(&mut self, r: f64, expected: f64, censored: bool) {
        self.sum_expected += expected;
        if censored {
            self.censored.push((r, expected));
        } else {
            self.n_exact += 1;
            self.sum_r += r;
            self.sum_r2 += r * r;
        }
        self.state = None;
    }

    pub(crate) fn n(&self) -> usize {
        self.n_exact as usize + self.censored.len()
    }
}

/// The fit of one target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct TargetFit {
    pub(crate) mu: f64,
    pub(crate) sigma2: f64,
    /// The prior variance of an unseen version's factor.
    pub(crate) tau2_v: f64,
    pub(crate) blocks: Vec<BlockFit>,
    pub(crate) calibrations: Vec<Calibration>,
    pub(crate) sweeps: u32,
    pub(crate) converged: bool,
    /// No run had an observation of this target: its fit is meaningless.
    #[serde(default)]
    pub(crate) empty: bool,
}

impl TargetFit {
    /// `None` if the fit is plausible for its target, else the offending
    /// values (for messages): the fit has diverged (pilot S7: mu 5e6,
    /// σ² 5e16, every mean e^∞). Plausible: mu (the typical value; the
    /// effects are centred on it) lies in [`Target::plausible_log_range`];
    /// an effect, the difference between a level's typical value and mu,
    /// is at most that range's width W in absolute value; and every
    /// variance (σ², τ²_v, a block's τ²) lies in [0, W²]. A non-finite
    /// value is never plausible.
    pub(crate) fn divergence(&self, target: Target) -> Option<String> {
        let (lo, hi) = target.plausible_log_range();
        let w = target.plausible_log_width();
        let mut bad = Vec::new();
        if !(lo..=hi).contains(&self.mu) {
            bad.push(format!("mu {} not in [{lo:.2}, {hi:.2}]", self.mu));
        }
        let var_ok = |x: f64| (0.0..=w * w).contains(&x);
        if !var_ok(self.sigma2) {
            bad.push(format!("sigma2 {} not in [0, {:.1}]", self.sigma2, w * w));
        }
        if !var_ok(self.tau2_v) {
            bad.push(format!("tau2_v {} not in [0, {:.1}]", self.tau2_v, w * w));
        }
        let mut bad_tau2 = self.blocks.iter().map(|b| b.tau2).filter(|&x| !var_ok(x));
        if let Some(x) = bad_tau2.next() {
            let more = bad_tau2.count();
            bad.push(format!(
                "a block tau2 {x} not in [0, {:.1}]{}",
                w * w,
                if more > 0 {
                    format!(" (+{more} more)")
                } else {
                    String::new()
                }
            ));
        }
        let mut bad_eff = self
            .blocks
            .iter()
            .flat_map(|b| &b.eff)
            .copied()
            .filter(|e| !(-w..=w).contains(e));
        if let Some(x) = bad_eff.next() {
            let more = bad_eff.count();
            bad.push(format!(
                "an effect {x} beyond ±{w:.2}{}",
                if more > 0 {
                    format!(" (+{more} more)")
                } else {
                    String::new()
                }
            ));
        }
        (!bad.is_empty()).then(|| bad.join(", "))
    }

    /// (shift, variance) from the sums over n runs: eval §6.
    fn calibration_from_sums(
        &self,
        n: usize,
        sum_r: f64,
        sum_r2: f64,
        sum_expected: f64,
    ) -> (f64, f64) {
        if n == 0 {
            return (0.0, self.tau2_v);
        }
        let tau2 = self.tau2_v.max(CALIBRATION_TAU2_MIN);
        let sigma2 = self.sigma2;
        let nf = n as f64;
        let mean = sum_r / nf;
        let delta = nf * tau2 / (nf * tau2 + sigma2) * mean;
        let dv = tau2 * sigma2 / (nf * tau2 + sigma2);
        let mut extra = 0.0;
        if n >= HETEROGENEITY_MIN_N {
            // mean((r − δ)²) from the sums
            let spread = sum_r2 / nf - 2.0 * delta * mean + delta * delta;
            extra = (spread - sum_expected / nf).max(0.0);
        }
        (delta, dv + extra)
    }

    /// (shift, variance) of a calibrated version. Censored runs are imputed
    /// by EM: with s² = expected + variance of the current state and
    /// a = (bound − δ)/s, a run contributes δ + s·λ(a) to Σr and that squared
    /// plus s²·Var[Z | Z > a] to Σr². It starts from the prior and iterates
    /// until |Δδ| < [`CALIBRATION_TOL`], at most [`CALIBRATION_MAX_ROUNDS`]
    /// rounds.
    pub(crate) fn calibration_state(&self, c: &Calibration) -> (f64, f64) {
        let n = c.n();
        if c.censored.is_empty() {
            return self.calibration_from_sums(n, c.sum_r, c.sum_r2, c.sum_expected);
        }
        let (mut delta, mut var) = (0.0, self.tau2_v);
        for _ in 0..CALIBRATION_MAX_ROUNDS {
            let (mut sr, mut sr2) = (c.sum_r, c.sum_r2);
            for &(bound, expected) in &c.censored {
                let s2 = expected + var;
                let sd = s2.sqrt();
                let a = (bound - delta) / sd;
                let r = delta + sd * crate::special::inverse_mills(a);
                sr += r;
                sr2 += r * r + s2 * crate::special::truncated_variance(a);
            }
            let (d, v) = self.calibration_from_sums(n, sr, sr2, c.sum_expected);
            let done = (d - delta).abs() < CALIBRATION_TOL;
            (delta, var) = (d, v);
            if done {
                break;
            }
        }
        (delta, var)
    }

    /// Recomputes the cached calibration states (after a fit, an observe
    /// or loading a snapshot).
    pub(crate) fn refresh_calibrations(&mut self) {
        let states: Vec<(f64, f64)> = self
            .calibrations
            .iter()
            .map(|c| self.calibration_state(c))
            .collect();
        for (c, s) in self.calibrations.iter_mut().zip(states) {
            c.state = Some(s);
        }
    }

    fn calibration(&self, version: &str, factor_group: &str) -> Option<&Calibration> {
        self.calibrations
            .iter()
            .find(|c| c.version == version && c.factor_group == factor_group)
    }

    /// mu and variance of everything except `v`.
    pub(crate) fn without_v(
        &self,
        block_n: &[Vec<f64>],
        levels: &[Option<u32>],
        v_block: usize,
    ) -> (f64, f64) {
        let mut mu = self.mu;
        let mut var = self.sigma2;
        for (b, (block, level)) in self.blocks.iter().zip(levels).enumerate() {
            if b == v_block {
                continue;
            }
            match level {
                Some(l) => {
                    mu += block.eff[*l as usize];
                    var += seen_variance(block.tau2, self.sigma2, block_n[b][*l as usize]);
                }
                None => var += block.tau2,
            }
        }
        (mu, var)
    }
}

/// A prediction of one target on the log scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogNormal {
    pub mu: f64,
    pub sd: f64,
}

impl LogNormal {
    pub fn median(&self) -> f64 {
        self.mu.exp()
    }

    pub fn mean(&self) -> f64 {
        (self.mu + self.sd * self.sd / 2.0).exp()
    }

    /// exp(mu + z_q·sd), not floored or capped.
    pub fn quantile(&self, q: f64) -> f64 {
        (self.mu + crate::special::quantile(q) * self.sd).exp()
    }
}

/// The model's prediction for one task.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelPrediction {
    pub time: LogNormal,
    pub mem: LogNormal,
    /// Lower bounds of the limits from censored runs of the same cell
    /// (seconds, bytes), already multiplied by [`CENSORED_FLOOR_FACTOR`].
    pub time_floor: Option<f64>,
    pub mem_floor: Option<f64>,
    /// The rule has no observation of this target yet (e.g. all its runs
    /// were OOM kills below their limit): `limits::prediction` uses the
    /// cold start for it.
    pub time_unobserved: bool,
    pub mem_unobserved: bool,
}

impl ModelPrediction {
    pub fn target(&self, t: Target) -> LogNormal {
        match t {
            Target::Time => self.time,
            Target::Mem => self.mem,
        }
    }
}

/// The fitted model of one rule.
#[derive(Clone, Debug)]
pub struct RuleModel {
    pub(crate) levels: Levels,
    /// Runs per level of every block (the same for both targets).
    /// Runs per level of every block, per target (they differ only when a
    /// run lacks a target, an OOM kill below its limit).
    pub(crate) block_n: [Vec<Vec<f64>>; 2],
    pub(crate) targets: [TargetFit; 2],
    /// Version hash → first seen.
    pub(crate) first_seen: HashMap<String, f64>,
    pub(crate) overhead_sum: f64,
    pub(crate) overhead_n: u64,
    /// Fitted cells with censored runs, by (param set, input, `v` level).
    pub(crate) censored_cells: HashMap<(u32, u32, u32), CensoredCell>,
    pub(crate) n_records: u64,
    pub(crate) token: String,
}

/// The largest censoring bounds of a fitted cell (natural scale: seconds,
/// bytes); its limits are at least [`CENSORED_FLOOR_FACTOR`] × these.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct CensoredCell {
    pub(crate) param_set: u32,
    /// The input level, or `u32::MAX` for a rule without input key.
    pub(crate) input: u32,
    pub(crate) version: u32,
    pub(crate) time: Option<f64>,
    pub(crate) mem: Option<f64>,
}

/// A seen cell's limits are at least this times its largest censoring
/// bound [plan choice].
pub const CENSORED_FLOOR_FACTOR: f64 = 1.1;

impl RuleModel {
    /// Predicts log time and log memory for the features.
    pub fn predict<'a>(&self, features: impl Into<FeatureRef<'a>>) -> ModelPrediction {
        let f = features.into();
        let levels = self.levels.query(&f);
        let fg = f.factor_group.unwrap_or("");
        let v_block = self.levels.v_block();
        let k = self.levels.columns.len();
        let other_unseen = self.levels.unseen_other_values(&f) as f64;
        let one = |t: &TargetFit, block_n: &[Vec<f64>], target: usize| {
            let (mut mu, mut var) = t.without_v(block_n, &levels, v_block);
            // Never-seen values: a wide prior instead of the block's τ²,
            // which is estimated from the seen values only.
            let floor = TAU2_UNSEEN_VALUE[target];
            for (block, level) in t.blocks[..k].iter().zip(&levels[..k]) {
                if level.is_none() {
                    var += (floor - block.tau2).max(0.0);
                }
            }
            var += other_unseen * floor;
            if let Some(c) = t.calibration(f.version_hash, fg) {
                let (d, dv) = c.state.unwrap_or_else(|| t.calibration_state(c));
                mu += d;
                var += dv;
            } else if let Some(l) = levels[v_block] {
                let block = &t.blocks[v_block];
                mu += block.eff[l as usize];
                var += seen_variance(block.tau2, t.sigma2, block_n[v_block][l as usize]);
            } else {
                var += t.tau2_v;
            }
            LogNormal { mu, sd: var.sqrt() }
        };
        let u = self.levels.n_param_blocks() - 1;
        let input = if self.levels.has_input {
            levels[u + 1]
        } else {
            Some(u32::MAX)
        };
        let cell = levels[u]
            .zip(input)
            .zip(levels[v_block])
            .and_then(|((p, i), v)| self.censored_cells.get(&(p, i, v)));
        ModelPrediction {
            time: one(&self.targets[0], &self.block_n[0], 0),
            mem: one(&self.targets[1], &self.block_n[1], 1),
            time_floor: cell.and_then(|c| c.time).map(|t| t * CENSORED_FLOOR_FACTOR),
            mem_floor: cell.and_then(|c| c.mem).map(|m| m * CENSORED_FLOOR_FACTOR),
            time_unobserved: self.targets[0].empty,
            mem_unobserved: self.targets[1].empty,
        }
    }

    /// Whether observations of this (version, factor group) between fits
    /// reach the predictions at once, through its version calibration. If
    /// not (the version is in the fit), only a refit takes them in.
    pub fn calibrates(&self, version: &str, factor_group: Option<&str>) -> bool {
        let fg = factor_group.unwrap_or("");
        self.targets
            .iter()
            .any(|t| t.calibration(version, fg).is_some())
    }

    /// Records observed after the fit: each one of a version that is
    /// calibrated or not in the fit updates that version's calibration
    /// (eval §6) without a refit. Returns the number used. A censored
    /// record is imputed (see [`TargetFit::calibration_state`]). The
    /// calibration states are refreshed once per call: pass batches.
    pub fn observe<'a>(&mut self, records: impl IntoIterator<Item = &'a HistoryRecord>) -> usize {
        let mut used = 0;
        let overhead_before = self.overhead_n;
        for r in records {
            if let Some(obs) = record_observations(r) {
                if self.observe_one(&FeatureRef::from(r), obs) {
                    used += 1;
                    self.first_seen
                        .entry(r.version_hash.clone())
                        .and_modify(|v| *v = v.min(r.version_first_seen))
                        .or_insert(r.version_first_seen);
                }
            }
            if r.overhead_s.is_finite() && r.overhead_s >= 0.0 {
                self.overhead_sum += r.overhead_s;
                self.overhead_n += 1;
            }
        }
        if used > 0 {
            self.refresh();
        } else if self.overhead_n != overhead_before {
            self.update_token();
        }
        used
    }

    /// Adds one observation to the calibration of its version, if that
    /// version is calibrated or not in the fit. Call [`Self::refresh`]
    /// afterwards.
    pub(crate) fn observe_one(&mut self, f: &FeatureRef<'_>, obs: [Obs; 2]) -> bool {
        let v_block = self.levels.v_block();
        let levels = self.levels.query(f);
        let fg = f.factor_group.unwrap_or("");
        let mut any = false;
        for ((t, o), block_n) in self.targets.iter_mut().zip(obs).zip(&self.block_n) {
            if o.missing {
                continue;
            }
            let pos = t
                .calibrations
                .iter()
                .position(|c| c.version == f.version_hash && c.factor_group == fg);
            if pos.is_none() && levels[v_block].is_some() {
                continue;
            }
            let (mu, var) = t.without_v(block_n, &levels, v_block);
            let pos = pos.unwrap_or_else(|| {
                t.calibrations.push(Calibration::new(f.version_hash, fg));
                t.calibrations.len() - 1
            });
            t.calibrations[pos].add(o.y - mu, var, o.censored);
            any = true;
        }
        any
    }

    /// Recomputes the calibration states and the token.
    pub(crate) fn refresh(&mut self) {
        for t in &mut self.targets {
            t.refresh_calibrations();
        }
        self.update_token();
    }

    /// Opaque; changes whenever predictions may change (refit, observe).
    pub fn token(&self) -> &str {
        &self.token
    }

    /// The number of records the fit used.
    pub fn n_records(&self) -> u64 {
        self.n_records
    }

    /// The rule's mean measured overhead, if any record had one.
    pub fn overhead_mean(&self) -> Option<f64> {
        (self.overhead_n > 0).then(|| self.overhead_sum / self.overhead_n as f64)
    }

    /// The sweeps of each target's fit and whether it converged.
    pub fn sweeps(&self) -> [(u32, bool); 2] {
        [
            (self.targets[0].sweeps, self.targets[0].converged),
            (self.targets[1].sweeps, self.targets[1].converged),
        ]
    }

    /// Diagnostics: kept columns, block names, and per target mu, σ², τ²
    /// per block and τ²_v.
    pub fn summary(&self) -> serde_json::Value {
        let target = |t: &TargetFit| {
            serde_json::json!({
                "mu": t.mu,
                "sigma2": t.sigma2,
                "tau2": t.blocks.iter().map(|b| b.tau2).collect::<Vec<_>>(),
                "tau2_v": t.tau2_v,
                "sweeps": t.sweeps,
                "converged": t.converged,
            })
        };
        serde_json::json!({
            "columns": self.levels.columns,
            "blocks": self.levels.block_names(),
            "overhead_mean": self.overhead_mean(),
            "targets": {"time": target(&self.targets[0]), "mem": target(&self.targets[1])},
        })
    }

    pub(crate) fn update_token(&mut self) {
        // FNV-1a over everything that predictions depend on cheaply: the
        // record count, mu/σ², the calibration sums and the overhead.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |x: u64| {
            for b in x.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        eat(self.n_records);
        for t in &self.targets {
            eat(t.mu.to_bits());
            eat(t.sigma2.to_bits());
            eat(t.tau2_v.to_bits());
            eat(t.sweeps.into());
            for c in &t.calibrations {
                eat(c.n_exact);
                eat(c.sum_r.to_bits());
                eat(c.sum_r2.to_bits());
                eat(c.sum_expected.to_bits());
                eat(c.censored.len() as u64);
            }
        }
        eat(self.overhead_sum.to_bits());
        eat(self.overhead_n);
        self.token = format!("{h:016x}");
    }
}

// ---------------------------------------------------------------------------
// Snapshot: the `model` object of `model.json`.

/// Version of the `model` object's layout (inside `sls-model` version 1).
pub const MODEL_LAYOUT: u32 = 1;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    layout: u32,
    columns: Vec<String>,
    values: Vec<Vec<String>>,
    pairs: Vec<Vec<(u32, u32)>>,
    param_sets: Vec<Vec<u32>>,
    has_input: bool,
    inputs: Vec<String>,
    factor_groups: Vec<String>,
    c: Vec<(u32, u32)>,
    d: Vec<(u32, u32)>,
    versions: Vec<String>,
    v: Vec<(u32, u32)>,
    /// Absent in snapshots written before 2026-12-08.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    other_columns: Vec<(String, Vec<String>)>,
    first_seen: Vec<(String, f64)>,
    overhead_sum: f64,
    overhead_n: u64,
    block_n: Vec<Vec<f64>>,
    /// Only if it differs from `block_n`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    block_n_mem: Option<Vec<Vec<f64>>>,
    censored_cells: Vec<CensoredCell>,
    time: TargetFit,
    mem: TargetFit,
}

/// A snapshot that cannot be used.
#[derive(Debug)]
pub struct SnapshotError(pub String);

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unusable model snapshot: {}", self.0)
    }
}

impl std::error::Error for SnapshotError {}

impl RuleModel {
    /// The `model.json` document of this model.
    pub fn to_snapshot(&self, rule: &str, fitted_at: f64) -> ModelSnapshot {
        let l = &self.levels;
        let mut first_seen: Vec<(String, f64)> = self
            .first_seen
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        first_seen.sort_by(|a, b| a.0.cmp(&b.0));
        let wire = Wire {
            layout: MODEL_LAYOUT,
            columns: l.columns.clone(),
            values: l.values.iter().map(|d| d.keys.clone()).collect(),
            pairs: l.pairs.iter().map(|d| d.keys.clone()).collect(),
            param_sets: l.param_sets.keys.clone(),
            has_input: l.has_input,
            inputs: l.inputs.keys.clone(),
            factor_groups: l.factor_groups.keys.clone(),
            c: l.c.keys.clone(),
            d: l.d.keys.clone(),
            versions: l.versions.keys.clone(),
            v: l.v.keys.clone(),
            other_columns: l.other_columns.clone(),
            first_seen,
            overhead_sum: self.overhead_sum,
            overhead_n: self.overhead_n,
            block_n: self.block_n[0].clone(),
            block_n_mem: (self.block_n[1] != self.block_n[0]).then(|| self.block_n[1].clone()),
            censored_cells: {
                let mut cells: Vec<CensoredCell> = self.censored_cells.values().cloned().collect();
                cells.sort_by_key(|c| (c.param_set, c.input, c.version));
                cells
            },
            time: self.targets[0].clone(),
            mem: self.targets[1].clone(),
        };
        let serde_json::Value::Object(model) =
            serde_json::to_value(&wire).expect("the model serializes")
        else {
            unreachable!("a struct serializes to an object")
        };
        ModelSnapshot {
            format: ModelFormat,
            version: sls_schema::V1::default(),
            rule: rule.to_owned(),
            fitted_at,
            n_records: self.n_records,
            model_token: self.token.clone(),
            model,
        }
    }

    /// Restores a model from `model.json`.
    pub fn from_snapshot(snapshot: &ModelSnapshot) -> Result<RuleModel, SnapshotError> {
        let wire: Wire = serde_json::from_value(serde_json::Value::Object(snapshot.model.clone()))
            .map_err(|e| SnapshotError(e.to_string()))?;
        if wire.layout != MODEL_LAYOUT {
            return Err(SnapshotError(format!("layout {}", wire.layout)));
        }
        let levels = Levels {
            columns: wire.columns,
            values: wire.values.into_iter().map(Dict::from_keys).collect(),
            pairs: wire.pairs.into_iter().map(Dict::from_keys).collect(),
            param_sets: Dict::from_keys(wire.param_sets),
            has_input: wire.has_input,
            inputs: Dict::from_keys(wire.inputs),
            factor_groups: Dict::from_keys(wire.factor_groups),
            c: Dict::from_keys(wire.c),
            d: Dict::from_keys(wire.d),
            versions: Dict::from_keys(wire.versions),
            v: Dict::from_keys(wire.v),
            other_columns: wire.other_columns,
        };
        let mut model = RuleModel {
            block_n: {
                let mem = wire.block_n_mem.unwrap_or_else(|| wire.block_n.clone());
                [wire.block_n, mem]
            },
            censored_cells: wire
                .censored_cells
                .into_iter()
                .map(|c| ((c.param_set, c.input, c.version), c))
                .collect(),
            targets: [wire.time, wire.mem],
            first_seen: wire.first_seen.into_iter().collect(),
            overhead_sum: wire.overhead_sum,
            overhead_n: wire.overhead_n,
            n_records: snapshot.n_records,
            token: snapshot.model_token.clone(),
            levels,
        };
        model.check().map_err(SnapshotError)?;
        for (t, target) in model.targets.iter().zip(Target::ALL) {
            if t.empty {
                continue;
            }
            if let Some(why) = t.divergence(target) {
                return Err(SnapshotError(format!(
                    "rule {}: the {} fit has diverged ({why})",
                    snapshot.rule,
                    target.label()
                )));
            }
        }
        // Snapshots written before `empty` existed: no run counted in the
        // target's `v` block means no observation.
        let v = model.levels.v_block();
        for (t, n) in model.targets.iter_mut().zip(&model.block_n) {
            t.empty |= n[v].iter().sum::<f64>() == 0.0;
            t.refresh_calibrations();
        }
        Ok(model)
    }

    /// Consistency of the dictionaries and the block sizes.
    fn check(&self) -> Result<(), String> {
        let l = &self.levels;
        if l.values.len() != l.columns.len() || l.pairs.len() != l.pair_columns().len() {
            return Err("column dictionaries do not match the columns".into());
        }
        let mut sizes: Vec<usize> = l.values.iter().map(Dict::len).collect();
        sizes.extend(l.pairs.iter().map(Dict::len));
        sizes.push(l.param_sets.len());
        if l.has_input {
            sizes.extend([l.inputs.len(), l.c.len(), l.d.len()]);
        }
        sizes.push(l.v.len());
        if self
            .block_n
            .iter()
            .any(|bn| bn.len() != sizes.len() || bn.iter().zip(&sizes).any(|(n, &s)| n.len() != s))
        {
            return Err("block counts do not match the dictionaries".into());
        }
        for t in &self.targets {
            if t.blocks.len() != sizes.len() {
                return Err("wrong number of blocks".into());
            }
            for (b, &size) in t.blocks.iter().zip(&sizes) {
                if b.eff.len() != size {
                    return Err("block size does not match its dictionary".into());
                }
            }
        }
        let k = l.columns.len() as u32;
        let bad_ps = l.param_sets.keys.iter().any(|ps| ps.len() as u32 != k);
        let bad_c =
            l.c.keys
                .iter()
                .any(|&(i, g)| i as usize >= l.inputs.len() || g as usize >= l.factor_groups.len());
        let bad_d =
            l.d.keys
                .iter()
                .any(|&(i, p)| i as usize >= l.inputs.len() || p as usize >= l.param_sets.len());
        let bad_v =
            l.v.keys.iter().any(|&(v, g)| {
                v as usize >= l.versions.len() || g as usize >= l.factor_groups.len()
            });
        if bad_ps || bad_c || bad_d || bad_v {
            return Err("level key out of range".into());
        }
        Ok(())
    }
}
