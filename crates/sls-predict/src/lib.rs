//! Resource prediction for slurm-lustre-scheduler (plan §5): the run
//! history, the additive model with shrunk group means fitted by
//! backfitting on two-level sufficient statistics, kill limits and planned
//! times, cold start, and retry escalation.
//!
//! The model of a rule, per target (log wall seconds, log peak RSS):
//!
//! y = mu + Σ main[column] + Σ pair[column pair] + u[param set]
//!     + b[input] + c[input × factor group] + d[input × param set]
//!     + v[version × factor group] + ε
//!
//! The newest version of a factor group is held out of the fit while it has
//! fewer than [`fit::YOUNG_VERSION_RUNS`] runs: its runs calibrate its
//! factor against the model fitted without them (eval report §6), exactly as
//! runs observed between fits do. Afterwards it is fitted like the others
//! and still calibrated (heterogeneity term) while it is the newest.
//!
//! It is specified exactly by the numpy reference `tests/reference/model.py`;
//! the parity test checks agreement within 1e-9.
//!
//! Entry points: [`HistoryData`] + [`fit()`] → [`RuleModel`] (predict,
//! observe, snapshot), [`limits::prediction`] for limits and planned times,
//! [`Predictor`] for all rules with background fits, [`store`] for reading
//! and compacting `history/<rule>/`, [`import`] for `import-history`.

pub mod data;
pub mod fit;
pub mod import;
pub mod limits;
pub mod model;
pub mod predictor;
pub mod special;
pub mod store;

pub use data::{Added, HistoryData, Target};
pub use fit::{fit, fit_with_warnings, FitOptions};
pub use limits::{
    apply_escalation, escalate, implausible, prediction, Escalation, EscalationError, LimitKind,
    PredictSettings, LIMIT_ESCALATION_FACTOR,
};
pub use model::{FeatureRef, LogNormal, ModelPrediction, RuleModel, SnapshotError};
pub use predictor::{Fallback, FitJob, FitResult, Predictor};
