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
}

impl Levels {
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
}

/// One block of one target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct BlockFit {
    pub(crate) tau2: f64,
    /// Records per level.
    pub(crate) n: Vec<f64>,
    pub(crate) eff: Vec<f64>,
}

/// The posterior variance of a seen level: τ²σ²/(nτ² + σ²).
pub(crate) fn seen_variance(tau2: f64, sigma2: f64, n: f64) -> f64 {
    tau2 * sigma2 / (n * tau2 + sigma2)
}

/// The calibration of one (version, factor group) of one target: the
/// residuals of its runs against the model without `v` and the variance
/// the model expects for each (eval §6).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Calibration {
    pub(crate) version: String,
    pub(crate) factor_group: String,
    pub(crate) residuals: Vec<f64>,
    pub(crate) expected: Vec<f64>,
    /// Cached (shift, variance), see [`TargetFit::refresh_calibrations`].
    #[serde(skip)]
    pub(crate) state: Option<(f64, f64)>,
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
}

impl TargetFit {
    /// (shift, variance) of a calibrated version: eval §6.
    pub(crate) fn calibration_state(&self, c: &Calibration) -> (f64, f64) {
        let n = c.residuals.len();
        if n == 0 {
            return (0.0, self.tau2_v);
        }
        let tau2 = self.tau2_v.max(CALIBRATION_TAU2_MIN);
        let sigma2 = self.sigma2;
        let nf = n as f64;
        let mean = c.residuals.iter().sum::<f64>() / nf;
        let delta = nf * tau2 / (nf * tau2 + sigma2) * mean;
        let dv = tau2 * sigma2 / (nf * tau2 + sigma2);
        let mut extra = 0.0;
        if n >= HETEROGENEITY_MIN_N {
            let expected = c.expected.iter().sum::<f64>() / nf;
            let spread = c.residuals.iter().map(|r| (r - delta).powi(2)).sum::<f64>() / nf;
            extra = (spread - expected).max(0.0);
        }
        (delta, dv + extra)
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
    pub(crate) fn without_v(&self, levels: &[Option<u32>], v_block: usize) -> (f64, f64) {
        let mut mu = self.mu;
        let mut var = self.sigma2;
        for (b, (block, level)) in self.blocks.iter().zip(levels).enumerate() {
            if b == v_block {
                continue;
            }
            match level {
                Some(l) => {
                    mu += block.eff[*l as usize];
                    var += seen_variance(block.tau2, self.sigma2, block.n[*l as usize]);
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
    pub(crate) targets: [TargetFit; 2],
    /// Version hash → first seen.
    pub(crate) first_seen: HashMap<String, f64>,
    pub(crate) overhead_sum: f64,
    pub(crate) overhead_n: u64,
    pub(crate) n_records: u64,
    pub(crate) token: String,
}

impl RuleModel {
    /// Predicts log time and log memory for the features.
    pub fn predict<'a>(&self, features: impl Into<FeatureRef<'a>>) -> ModelPrediction {
        let f = features.into();
        let levels = self.levels.query(&f);
        let fg = f.factor_group.unwrap_or("");
        let v_block = self.levels.v_block();
        let one = |t: &TargetFit| {
            let (mut mu, mut var) = t.without_v(&levels, v_block);
            if let Some(c) = t.calibration(f.version_hash, fg) {
                let (d, dv) = c.state.unwrap_or_else(|| t.calibration_state(c));
                mu += d;
                var += dv;
            } else if let Some(l) = levels[v_block] {
                let block = &t.blocks[v_block];
                mu += block.eff[l as usize];
                var += seen_variance(block.tau2, t.sigma2, block.n[l as usize]);
            } else {
                var += t.tau2_v;
            }
            LogNormal { mu, sd: var.sqrt() }
        };
        ModelPrediction {
            time: one(&self.targets[0]),
            mem: one(&self.targets[1]),
        }
    }

    /// Records observed after the fit: each one of a version that is
    /// calibrated or not in the fit updates that version's calibration
    /// (eval §6) without a refit. Returns the number used. A censored
    /// record contributes its bound.
    pub fn observe<'a>(&mut self, records: impl IntoIterator<Item = &'a HistoryRecord>) -> usize {
        let mut used = 0;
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
        for (t, o) in self.targets.iter_mut().zip(obs) {
            let pos = t
                .calibrations
                .iter()
                .position(|c| c.version == f.version_hash && c.factor_group == fg);
            if pos.is_none() && levels[v_block].is_some() {
                continue;
            }
            let (mu, var) = t.without_v(&levels, v_block);
            let pos = pos.unwrap_or_else(|| {
                t.calibrations.push(Calibration {
                    version: f.version_hash.to_owned(),
                    factor_group: fg.to_owned(),
                    residuals: Vec::new(),
                    expected: Vec::new(),
                    state: None,
                });
                t.calibrations.len() - 1
            });
            t.calibrations[pos].residuals.push(o.y - mu);
            t.calibrations[pos].expected.push(var);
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
        // record count, mu/σ² and the calibration residual sums.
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
                eat(c.residuals.len() as u64);
                eat(c.residuals.iter().sum::<f64>().to_bits());
                eat(c.expected.iter().sum::<f64>().to_bits());
            }
        }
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
    first_seen: Vec<(String, f64)>,
    overhead_sum: f64,
    overhead_n: u64,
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
            first_seen,
            overhead_sum: self.overhead_sum,
            overhead_n: self.overhead_n,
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
        };
        let mut model = RuleModel {
            targets: [wire.time, wire.mem],
            first_seen: wire.first_seen.into_iter().collect(),
            overhead_sum: wire.overhead_sum,
            overhead_n: wire.overhead_n,
            n_records: snapshot.n_records,
            token: snapshot.model_token.clone(),
            levels,
        };
        model.check().map_err(SnapshotError)?;
        for t in &mut model.targets {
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
        for t in &self.targets {
            if t.blocks.len() != sizes.len() {
                return Err("wrong number of blocks".into());
            }
            for (b, &size) in t.blocks.iter().zip(&sizes) {
                if b.n.len() != size || b.eff.len() != size {
                    return Err("block size does not match its dictionary".into());
                }
            }
            for c in &t.calibrations {
                if c.residuals.len() != c.expected.len() {
                    return Err("calibration lengths differ".into());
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
