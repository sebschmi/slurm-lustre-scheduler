//! All rules together, as the `plan --serve` co-process (P5) uses them:
//! history in, background fits, observations between fits, predictions,
//! snapshots and the model token.
//!
//! Fitting is a pure function of a [`FitJob`], which owns an `Arc` of the
//! rule's data and the previous model: take a job with
//! [`Predictor::fit_job`], run [`FitJob::run`] on any thread, and hand the
//! result back with [`Predictor::install`]. Observations that arrive
//! meanwhile are replayed onto the new model.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use sls_schema::history::{HistoryRecord, ModelSnapshot};
use sls_schema::protocol::{Features, Limits, Prediction};

use crate::data::{Added, HistoryData, Target};
use crate::fit::{fit_with_warnings, FitOptions};
use crate::limits::{apply_escalation, implausible, prediction, PredictSettings};
use crate::model::{RuleModel, SnapshotError};

#[derive(Clone, Debug)]
struct RuleState {
    data: Arc<HistoryData>,
    model: Option<Arc<RuleModel>>,
    /// Records observed since the data the installed model was fitted on;
    /// `recent[0]` is observation number `recent_base` of this rule.
    recent: Vec<HistoryRecord>,
    recent_base: usize,
    /// Bumped by every change of `data`.
    generation: u64,
    /// The data generation of the installed model.
    installed_generation: u64,
}

impl RuleState {
    fn new(rule: &str) -> Self {
        RuleState {
            data: Arc::new(HistoryData::new(rule)),
            model: None,
            recent: Vec::new(),
            recent_base: 0,
            generation: 0,
            installed_generation: 0,
        }
    }
}

/// A fit to run on any thread.
#[derive(Clone, Debug)]
pub struct FitJob {
    pub rule: String,
    data: Arc<HistoryData>,
    warm: Option<Arc<RuleModel>>,
    /// The number of observations and the generation when the job was
    /// taken.
    recent_end: usize,
    generation: u64,
    pub options: FitOptions,
}

/// A finished fit, to hand to [`Predictor::install`].
#[derive(Debug)]
pub struct FitResult {
    pub rule: String,
    model: Option<RuleModel>,
    recent_end: usize,
    generation: u64,
    /// The divergences the fit handled ([`crate::fit::fit_with_warnings`]):
    /// `plan --serve` logs them as warnings.
    pub warnings: Vec<String>,
}

impl FitJob {
    /// Fits (warm-started from the previous model, if any).
    pub fn run(self) -> FitResult {
        let mut warnings = Vec::new();
        let model = fit_with_warnings(
            &self.data,
            self.warm.as_deref(),
            &self.options,
            &mut warnings,
        );
        FitResult {
            rule: self.rule,
            model,
            recent_end: self.recent_end,
            generation: self.generation,
            warnings,
        }
    }

    /// The number of usable runs the fit sees.
    pub fn n_runs(&self) -> usize {
        self.data.len()
    }
}

/// A target whose model prediction is not plausible and falls back to the
/// cold start ([`Predictor::predict_escalated_noting`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Fallback {
    pub rule: String,
    pub target: Target,
    /// The token of the rule's model that made the prediction.
    pub model_token: String,
    /// The warning: rule, target and the offending values.
    pub message: String,
}

/// The predictor of all rules.
#[derive(Clone, Debug, Default)]
pub struct Predictor {
    /// The settings of tasks without a constraint, or of a constraint
    /// without a pool.
    pub settings: PredictSettings,
    /// The settings per Slurm constraint (`pools`: their memory caps).
    pools: BTreeMap<String, PredictSettings>,
    rules: HashMap<String, RuleState>,
}

impl Predictor {
    pub fn new(settings: PredictSettings) -> Self {
        Predictor {
            settings,
            pools: BTreeMap::new(),
            rules: HashMap::new(),
        }
    }

    /// `pools`: the settings of the tasks with this constraint.
    pub fn set_pool(&mut self, constraint: &str, settings: PredictSettings) {
        self.pools.insert(constraint.to_owned(), settings);
    }

    /// The settings of a task: its constraint's pool, else the defaults.
    pub fn settings_for(&self, features: &Features) -> &PredictSettings {
        features
            .constraint
            .as_deref()
            .and_then(|c| self.pools.get(c))
            .unwrap_or(&self.settings)
    }

    fn state(&mut self, rule: &str) -> &mut RuleState {
        self.rules
            .entry(rule.to_owned())
            .or_insert_with(|| RuleState::new(rule))
    }

    /// Adds history records (deduplicated) without touching the models;
    /// returns the new usable runs per rule. Use at start-up, then fit.
    pub fn add_history<'a>(
        &mut self,
        records: impl IntoIterator<Item = &'a HistoryRecord>,
    ) -> BTreeMap<String, usize> {
        let mut added = BTreeMap::new();
        for r in records {
            let st = self.state(&r.rule);
            if Arc::make_mut(&mut st.data).add(r) == Added::Run {
                st.generation += 1;
                *added.entry(r.rule.clone()).or_insert(0) += 1;
            }
        }
        added
    }

    /// Installs a rule's stored history that was read and indexed off this
    /// thread (the start-up of `plan --serve`): `data` (its rule is
    /// `data.rule()`) becomes the rule's data, plus the records observed so
    /// far, which stay queued for replay onto the next fit. Returns the
    /// number of usable runs added. Use it once per rule, before the first
    /// fit; otherwise [`Predictor::add_history`].
    pub fn add_history_data(&mut self, mut data: HistoryData) -> usize {
        let st = self.state(data.rule());
        let before = st.data.len();
        for r in &st.recent {
            data.add(r);
        }
        let added = data.len().saturating_sub(before);
        st.data = Arc::new(data);
        st.generation += 1;
        added
    }

    /// Installs a model restored off this thread
    /// ([`RuleModel::from_snapshot`]) if the rule has no model yet; the
    /// records observed so far are replayed onto it. Returns whether it was
    /// installed.
    pub fn install_snapshot_model(&mut self, rule: &str, mut model: RuleModel) -> bool {
        let st = self.state(rule);
        if st.model.is_some() {
            return false;
        }
        model.observe(st.recent.iter());
        st.model = Some(Arc::new(model));
        true
    }

    /// New records while running (`observe`): added to the data, and each
    /// rule's current model takes them into its version calibration at
    /// once (one refresh per rule and call: pass batches). Returns the rules
    /// with new data (to refit).
    pub fn observe<'a>(
        &mut self,
        records: impl IntoIterator<Item = &'a HistoryRecord>,
    ) -> Vec<String> {
        let mut batches: BTreeMap<String, Vec<&'a HistoryRecord>> = BTreeMap::new();
        for r in records {
            let st = self.state(&r.rule);
            let added = Arc::make_mut(&mut st.data).add(r);
            if matches!(added, Added::Run | Added::Unusable) {
                st.generation += 1;
                st.recent.push(r.clone());
                batches.entry(r.rule.clone()).or_default().push(r);
            }
        }
        for (rule, batch) in &batches {
            if let Some(m) = &mut self.state(rule).model {
                Arc::make_mut(m).observe(batch.iter().copied());
            }
        }
        batches.into_keys().collect()
    }

    /// A fit job for a rule (None: no such rule).
    pub fn fit_job(&self, rule: &str, options: FitOptions) -> Option<FitJob> {
        let st = self.rules.get(rule)?;
        Some(FitJob {
            rule: rule.to_owned(),
            data: Arc::clone(&st.data),
            warm: st.model.clone(),
            recent_end: st.recent_base + st.recent.len(),
            generation: st.generation,
            options,
        })
    }

    /// Installs a finished fit; records observed after the job was taken
    /// are replayed onto it. A result older than the installed model is
    /// dropped. Returns whether the data changed since the installed
    /// model's (then another refit is due).
    pub fn install(&mut self, result: FitResult) -> bool {
        let st = self.state(&result.rule);
        if st.model.is_some() && result.generation < st.installed_generation {
            return st.generation != st.installed_generation;
        }
        let Some(mut model) = result.model else {
            return st.generation != st.installed_generation;
        };
        // The observations before `recent_end` were in the job's data.
        let fitted = result
            .recent_end
            .saturating_sub(st.recent_base)
            .min(st.recent.len());
        st.recent.drain(..fitted);
        st.recent_base += fitted;
        model.observe(st.recent.iter());
        st.model = Some(Arc::new(model));
        st.installed_generation = result.generation;
        st.generation != st.installed_generation
    }

    /// Fits all rules now, on this thread.
    pub fn fit_all(&mut self, options: FitOptions) {
        let mut rules: Vec<String> = self.rules.keys().cloned().collect();
        rules.sort();
        for rule in rules {
            if let Some(job) = self.fit_job(&rule, options) {
                let result = job.run();
                self.install(result);
            }
        }
    }

    /// The usable runs of a (rule, version, factor group) seen so far:
    /// history and observations (calibration rule 5).
    pub fn version_runs(&self, rule: &str, version: &str, factor_group: Option<&str>) -> usize {
        self.rules
            .get(rule)
            .map_or(0, |s| s.data.version_runs(version, factor_group))
    }

    /// Whether runs of a (rule, version, factor group) that are in the data
    /// are not yet in the predictions: the rule has data but no model, or
    /// a usable record observed since the installed model's fit belongs to
    /// a version the model does not calibrate (a version in the fit, which
    /// only a refit takes in). A calibration is complete only once its
    /// sample is in the predictions (pilot S6: the rest of a new version
    /// was packed with a model fitted on half of its sample).
    pub fn awaits_refit(&self, rule: &str, version: &str, factor_group: Option<&str>) -> bool {
        let Some(st) = self.rules.get(rule) else {
            return false;
        };
        let Some(model) = st.model.as_deref() else {
            return !st.data.is_empty();
        };
        st.recent.iter().any(|r| {
            r.version_hash == version
                && r.factor_group.as_deref() == factor_group
                && crate::data::record_observations(r).is_some()
                && !model.calibrates(version, factor_group)
        })
    }

    /// The current model of a rule.
    pub fn model(&self, rule: &str) -> Option<&RuleModel> {
        self.rules.get(rule)?.model.as_deref()
    }

    /// The prediction for a task with escalated limits (plan §3.5, S9; see
    /// [`crate::limits::apply_escalation`]).
    pub fn predict_escalated(&self, features: &Features, escalated: Option<&Limits>) -> Prediction {
        self.predict_escalated_noting(features, escalated, &mut Vec::new())
    }

    /// [`Predictor::predict_escalated`], and appends a [`Fallback`] for
    /// every target whose model prediction is not plausible and is
    /// predicted as a cold start instead ([`crate::limits::implausible`]).
    pub fn predict_escalated_noting(
        &self,
        features: &Features,
        escalated: Option<&Limits>,
        fallbacks: &mut Vec<Fallback>,
    ) -> Prediction {
        let mut p = self.predict_noting(features, fallbacks);
        if let Some(e) = escalated {
            apply_escalation(
                &mut p,
                e,
                self.overhead_mean(&features.rule),
                self.settings_for(features),
            );
        }
        p
    }

    fn overhead_mean(&self, rule: &str) -> Option<f64> {
        let st = self.rules.get(rule)?;
        st.model
            .as_deref()
            .and_then(RuleModel::overhead_mean)
            .or_else(|| st.data.overhead_mean())
    }

    /// The prediction for a task (cold start if the rule has no model).
    pub fn predict(&self, features: &Features) -> Prediction {
        self.predict_noting(features, &mut Vec::new())
    }

    fn predict_noting(&self, features: &Features, fallbacks: &mut Vec<Fallback>) -> Prediction {
        let model = self
            .rules
            .get(&features.rule)
            .and_then(|s| s.model.as_deref());
        let mp = model.map(|m| m.predict(features));
        if let (Some(m), Some(p)) = (model, &mp) {
            for (t, x, unobserved) in [
                (Target::Time, p.time, p.time_unobserved),
                (Target::Mem, p.mem, p.mem_unobserved),
            ] {
                if !unobserved && implausible(x, t) {
                    let (lo, hi) = t.plausible_log_range();
                    fallbacks.push(Fallback {
                        rule: features.rule.clone(),
                        target: t,
                        model_token: m.token().to_owned(),
                        message: format!(
                            "rule {}: the {} prediction is not plausible (log median {}, \
                             log sd {}; plausible log median {lo:.2} to {hi:.2}); \
                             predicted as a cold start (declared resources)",
                            features.rule,
                            t.label(),
                            x.mu,
                            x.sd
                        ),
                    });
                }
            }
        }
        prediction(
            mp,
            &features.resources,
            self.overhead_mean(&features.rule),
            self.settings_for(features),
        )
    }

    /// Opaque; changes whenever any rule's predictions may change.
    pub fn token(&self) -> String {
        let mut parts: Vec<(&str, &str)> = self
            .rules
            .iter()
            .filter_map(|(r, s)| s.model.as_ref().map(|m| (r.as_str(), m.token())))
            .collect();
        parts.sort_unstable();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for (r, t) in parts {
            for b in r.bytes().chain([0]).chain(t.bytes()).chain([0]) {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        format!("{h:016x}")
    }

    /// The `model.json` of a rule's current model.
    pub fn snapshot(&self, rule: &str, fitted_at: f64) -> Option<ModelSnapshot> {
        self.model(rule).map(|m| m.to_snapshot(rule, fitted_at))
    }

    /// Restores a rule's model from `model.json` (e.g. to predict before the
    /// first fit has finished); it also serves as the warm start.
    pub fn load_snapshot(&mut self, snapshot: &ModelSnapshot) -> Result<(), SnapshotError> {
        let model = RuleModel::from_snapshot(snapshot)?;
        self.state(&snapshot.rule).model = Some(Arc::new(model));
        Ok(())
    }
}
