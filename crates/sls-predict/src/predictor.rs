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
use sls_schema::protocol::{Features, Prediction};

use crate::data::{Added, HistoryData};
use crate::fit::{fit, FitOptions};
use crate::limits::{prediction, PredictSettings};
use crate::model::{RuleModel, SnapshotError};

#[derive(Clone, Debug)]
struct RuleState {
    data: Arc<HistoryData>,
    model: Option<Arc<RuleModel>>,
    /// Records observed since the data the current model was fitted on.
    recent: Vec<HistoryRecord>,
    /// Bumped by every change of `data`.
    generation: u64,
}

impl RuleState {
    fn new(rule: &str) -> Self {
        RuleState {
            data: Arc::new(HistoryData::new(rule)),
            model: None,
            recent: Vec::new(),
            generation: 0,
        }
    }
}

/// A fit to run on any thread.
#[derive(Clone, Debug)]
pub struct FitJob {
    pub rule: String,
    data: Arc<HistoryData>,
    warm: Option<Arc<RuleModel>>,
    /// `recent.len()` and the generation when the job was taken.
    recent_len: usize,
    generation: u64,
    pub options: FitOptions,
}

/// A finished fit, to hand to [`Predictor::install`].
#[derive(Debug)]
pub struct FitResult {
    pub rule: String,
    model: Option<RuleModel>,
    recent_len: usize,
    generation: u64,
}

impl FitJob {
    /// Fits (warm-started from the previous model, if any).
    pub fn run(self) -> FitResult {
        let model = fit(&self.data, self.warm.as_deref(), &self.options);
        FitResult {
            rule: self.rule,
            model,
            recent_len: self.recent_len,
            generation: self.generation,
        }
    }

    /// The number of usable runs the fit sees.
    pub fn n_runs(&self) -> usize {
        self.data.len()
    }
}

/// The predictor of all rules.
#[derive(Clone, Debug, Default)]
pub struct Predictor {
    pub settings: PredictSettings,
    rules: HashMap<String, RuleState>,
}

impl Predictor {
    pub fn new(settings: PredictSettings) -> Self {
        Predictor {
            settings,
            rules: HashMap::new(),
        }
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

    /// New records while running (`observe`): added to the data, and each
    /// rule's current model takes them into its version calibration at
    /// once. Returns the rules with new data (to refit).
    pub fn observe<'a>(
        &mut self,
        records: impl IntoIterator<Item = &'a HistoryRecord>,
    ) -> Vec<String> {
        let mut changed = Vec::new();
        for r in records {
            let st = self.state(&r.rule);
            let added = Arc::make_mut(&mut st.data).add(r);
            if matches!(added, Added::Run | Added::Unusable) {
                st.generation += 1;
                st.recent.push(r.clone());
                if let Some(m) = &mut st.model {
                    Arc::make_mut(m).observe([r]);
                }
                if !changed.contains(&r.rule) {
                    changed.push(r.rule.clone());
                }
            }
        }
        changed
    }

    /// A fit job for a rule (None: no such rule).
    pub fn fit_job(&self, rule: &str, options: FitOptions) -> Option<FitJob> {
        let st = self.rules.get(rule)?;
        Some(FitJob {
            rule: rule.to_owned(),
            data: Arc::clone(&st.data),
            warm: st.model.clone(),
            recent_len: st.recent.len(),
            generation: st.generation,
            options,
        })
    }

    /// Installs a finished fit; records observed after the job was taken
    /// are replayed onto it. Returns whether the data changed meanwhile
    /// (then another refit is due).
    pub fn install(&mut self, result: FitResult) -> bool {
        let st = self.state(&result.rule);
        let stale = st.generation != result.generation;
        let Some(mut model) = result.model else {
            return stale;
        };
        // The first `recent_len` records were in the job's data.
        let fitted = result.recent_len.min(st.recent.len());
        st.recent.drain(..fitted);
        model.observe(st.recent.iter());
        st.model = Some(Arc::new(model));
        stale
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

    /// The current model of a rule.
    pub fn model(&self, rule: &str) -> Option<&RuleModel> {
        self.rules.get(rule)?.model.as_deref()
    }

    /// The prediction for a task (cold start if the rule has no model).
    pub fn predict(&self, features: &Features) -> Prediction {
        let st = self.rules.get(&features.rule);
        let model = st.and_then(|s| s.model.as_deref());
        let overhead = model
            .and_then(RuleModel::overhead_mean)
            .or_else(|| st.and_then(|s| s.data.overhead_mean()));
        prediction(
            model.map(|m| m.predict(features)),
            &features.resources,
            overhead,
            &self.settings,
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
