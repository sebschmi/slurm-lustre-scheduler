//! From predictions to kill limits, planned times and admission memory
//! (plan §5.1, §4.2), cold start, and retry escalation (plan §5.4).

use sls_schema::protocol::{
    AdmissionMemory, ColdStartResources, Distribution, Limits, PlanSettings, PlanTimeStatistic,
    Prediction,
};

use crate::data::Target;
use crate::model::{LogNormal, ModelPrediction, CENSORED_FLOOR_FACTOR};
use crate::special;

/// The log-scale sd of a cold-start time prediction.
pub const COLD_START_SD_TIME: f64 = 1.5;
/// The log-scale sd of a cold-start memory prediction.
pub const COLD_START_SD_MEM: f64 = 1.0;
/// The planned overhead of a task before the rule has measurements.
pub const DEFAULT_OVERHEAD_S: f64 = 0.5;
/// The design's escalation factor: only the failed limit is raised.
pub const LIMIT_ESCALATION_FACTOR: f64 = 2.0;
/// The part of the worker walltime that is not available to a task's time
/// limit beyond grace and `term_lead` (plan §4.2: "− grace − 60 s − term_lead").
pub const TASK_TIME_CAP_MARGIN_S: f64 = 60.0;

/// What prediction needs from the settings.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictSettings {
    pub time_quantile: f64,
    pub mem_quantile: f64,
    pub time_floor_s: f64,
    pub mem_floor_bytes: u64,
    /// The task time cap (plan §4.2).
    pub time_cap_s: f64,
    /// The task memory cap (plan §4.2, T4).
    pub mem_cap_bytes: u64,
    pub cold_start_runtime_s: f64,
    /// Snakemake's default `mem_mb`, for jobs without memory.
    pub default_mem_bytes: u64,
    pub plan_time_statistic: PlanTimeStatistic,
    pub admission_memory: AdmissionMemory,
    /// Limit hits at or above the declared value, per limit, after which a
    /// run is an error; 0 = unlimited.
    pub max_limit_retries: u32,
}

impl Default for PredictSettings {
    /// The plan's defaults: q 0.99 / 0.8, floors 60 s / 0.25 GiB, caps for
    /// an 11 h 30 min walltime (signal grace 300 s, term lead 45 s) and a
    /// 500 GiB worker with 19 GiB maximum overhead.
    fn default() -> Self {
        PredictSettings {
            time_quantile: 0.99,
            mem_quantile: 0.8,
            time_floor_s: 60.0,
            mem_floor_bytes: 1 << 28,
            time_cap_s: 41_400.0 - 300.0 - TASK_TIME_CAP_MARGIN_S - 45.0,
            mem_cap_bytes: (500 << 30) - (19 << 30),
            cold_start_runtime_s: 3600.0,
            default_mem_bytes: 1000 << 20,
            plan_time_statistic: PlanTimeStatistic::Mean,
            admission_memory: AdmissionMemory::Limit,
            max_limit_retries: 0,
        }
    }
}

impl From<&PlanSettings> for PredictSettings {
    fn from(s: &PlanSettings) -> Self {
        PredictSettings {
            time_quantile: s.time_quantile,
            mem_quantile: s.mem_quantile,
            time_floor_s: s.time_floor_s,
            mem_floor_bytes: s.mem_floor_bytes,
            time_cap_s: (s.max_walltime_s - s.grace_s - TASK_TIME_CAP_MARGIN_S - s.term_lead_s)
                .max(0.0),
            mem_cap_bytes: s
                .max_worker_mem_bytes
                .saturating_sub(s.max_worker_overhead_bytes),
            cold_start_runtime_s: s.cold_start_runtime_s,
            default_mem_bytes: s.default_mem_bytes,
            plan_time_statistic: s.plan_time_statistic,
            admission_memory: s.admission_memory,
            max_limit_retries: s.max_limit_retries,
        }
    }
}

/// exp(mu + z_q·sd), raised to the floor, then lowered to the cap.
pub fn limit(p: LogNormal, q: f64, floor: f64, cap: f64) -> f64 {
    let x = (p.mu + special::quantile(q) * p.sd).exp();
    x.max(floor).min(cap)
}

/// The declared (or default) runtime and memory of a cold start.
fn cold_values(resources: &ColdStartResources, s: &PredictSettings) -> (f64, u64) {
    let runtime = resources
        .runtime_s
        .filter(|r| r.is_finite() && *r > 0.0)
        .unwrap_or(s.cold_start_runtime_s);
    let mem = resources
        .mem_bytes
        .filter(|&m| m > 0)
        .unwrap_or(s.default_mem_bytes)
        .max(1);
    (runtime, mem)
}

/// The cold-start prediction: the job's declared resources are the
/// kill-limit quantile, mu = ln(value) − z_q·sd.
pub fn cold_start(resources: &ColdStartResources, s: &PredictSettings) -> ModelPrediction {
    let (runtime, mem) = cold_values(resources, s);
    let at = |value: f64, q: f64, sd: f64| LogNormal {
        mu: value.ln() - special::quantile(q) * sd,
        sd,
    };
    ModelPrediction {
        time: at(runtime, s.time_quantile, COLD_START_SD_TIME),
        mem: at(mem as f64, s.mem_quantile, COLD_START_SD_MEM),
        time_floor: None,
        mem_floor: None,
        time_unobserved: false,
        mem_unobserved: false,
    }
}

pub(crate) const MIB: u64 = 1 << 20;

/// The memory cap in whole MiB (at least 1 MiB): limits never exceed it,
/// and a hit at it is a hit at the cap.
pub fn mem_cap_whole_mib(s: &PredictSettings) -> u64 {
    (s.mem_cap_bytes / MIB).max(1) * MIB
}

/// A memory limit in whole MiB (protocol rule): rounded up, at most the cap
/// rounded down to whole MiB, at least 1 MiB. An absolute slack of 0.5
/// byte absorbs float noise in values that are whole MiB.
fn limit_bytes(x: f64, cap: u64) -> u64 {
    let cap_mib = (cap / MIB).max(1);
    let mib = ((x - 0.5) / MIB as f64).ceil().max(0.0) as u64;
    mib.clamp(1, cap_mib) * MIB
}

/// Bytes rounded up to whole MiB, in integers.
fn whole_mib_up(bytes: u64) -> u64 {
    bytes.div_ceil(MIB) * MIB
}

/// Whether a model prediction of a target is unusable, so that
/// [`prediction`] falls back to the cold start for it: its median is
/// outside the target's plausible range ([`Target::plausible_log_range`]:
/// 1 µs to one year, 1 byte to 1 EiB), or its sd or mean is not finite.
pub fn implausible(x: LogNormal, target: Target) -> bool {
    let (lo, hi) = target.plausible_log_range();
    !((lo..=hi).contains(&x.mu) && x.sd.is_finite() && x.mean().is_finite())
}

/// The prediction for a task: limits, planned time, admission memory and
/// the distributions. `model` is `None` for a cold start. `overhead_mean`
/// is the rule's mean measured overhead (0.5 s without data).
pub fn prediction(
    model: Option<ModelPrediction>,
    resources: &ColdStartResources,
    overhead_mean: Option<f64>,
    s: &PredictSettings,
) -> Prediction {
    let cold = model.is_none();
    let cp = cold_start(resources, s);
    let mut p = model.unwrap_or(cp);
    // A target without any observation in the rule's history (e.g. every
    // run so far an OOM kill below its limit) is predicted as a cold start.
    // So is a target whose prediction is not plausible (a diverged model):
    // a last line of defence, `fit` and `from_snapshot` already reject one.
    let cold_time = cold || p.time_unobserved || implausible(p.time, Target::Time);
    let cold_mem = cold || p.mem_unobserved || implausible(p.mem, Target::Mem);
    if cold_time {
        p.time = cp.time;
        p.time_floor = None;
    }
    if cold_mem {
        p.mem = cp.mem;
        p.mem_floor = None;
    }
    let cap_mib = mem_cap_whole_mib(s);
    // Cold targets use the declared values themselves, without the log
    // round trip.
    let (runtime, mem) = cold_values(resources, s);
    let time_limit_s = if cold_time {
        runtime.max(s.time_floor_s).min(s.time_cap_s)
    } else {
        let time = limit(p.time, s.time_quantile, s.time_floor_s, s.time_cap_s);
        time.max(p.time_floor.unwrap_or(0.0)).min(s.time_cap_s)
    };
    let mem_limit_bytes = if cold_mem {
        whole_mib_up(mem.max(s.mem_floor_bytes))
            .min(cap_mib)
            .max(MIB)
    } else {
        let mem = limit(
            p.mem,
            s.mem_quantile,
            s.mem_floor_bytes as f64,
            s.mem_cap_bytes as f64,
        )
        .max(p.mem_floor.unwrap_or(0.0));
        limit_bytes(mem, s.mem_cap_bytes)
    };
    let overhead = overhead_mean.unwrap_or(DEFAULT_OVERHEAD_S);
    let mut planned = match s.plan_time_statistic {
        PlanTimeStatistic::Mean => p.time.mean(),
        PlanTimeStatistic::Median => p.time.median(),
    };
    // A cell with an unresolved time kill: the run takes longer than that
    // bound (consistent with the planned time after an escalation).
    if let Some(floor) = p.time_floor {
        let bound = floor / CENSORED_FLOOR_FACTOR;
        planned = planned.max(lognormal_mean_above(p.time.mu, p.time.sd, bound));
    }
    let admission_mem_bytes = match s.admission_memory {
        AdmissionMemory::Limit => mem_limit_bytes,
        AdmissionMemory::Median => limit_bytes(p.mem.median(), mem_limit_bytes),
    };
    let dist = |p: LogNormal| Distribution {
        mean: p.mean(),
        median: p.median(),
        sd_log: p.sd,
    };
    Prediction {
        time_limit_s,
        mem_limit_bytes,
        planned_time_s: planned.min(time_limit_s) + overhead,
        admission_mem_bytes,
        time: dist(p.time),
        mem: dist(p.mem),
        cold_start: cold,
    }
}

/// E[T | T > bound] for log T ~ N(mu, sd²).
pub fn lognormal_mean_above(mu: f64, sd: f64, bound: f64) -> f64 {
    if sd.is_nan() || sd <= 0.0 || bound.is_nan() || bound <= 0.0 {
        return mu.exp().max(bound);
    }
    let a = (bound.ln() - mu) / sd;
    let tail = special::sf(a);
    let ratio = special::sf(a - sd) / tail;
    let m = (mu + sd * sd / 2.0).exp() * ratio;
    if tail > 0.0 && m.is_finite() {
        m.max(bound)
    } else {
        bound
    }
}

// ---------------------------------------------------------------------------
// Escalation (plan §5.4).

/// The limit a task hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitKind {
    Time,
    Mem,
}

/// Why a task cannot be retried with a higher limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscalationError {
    /// The limit that was hit was already at the cap.
    AtCap,
    /// `max_limit_retries` hits of that limit already.
    TooManyRetries,
}

impl std::fmt::Display for EscalationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EscalationError::AtCap => write!(f, "the limit was hit at its cap"),
            EscalationError::TooManyRetries => write!(f, "too many limit retries"),
        }
    }
}

impl std::error::Error for EscalationError {}

/// The new limit after a hit: 2 × max(old, peak), clamped to the cap. A hit
/// at the cap is an error. The new limit is always larger than the old one
/// (at least 2 s or 2 B), so that retries end at the cap.
pub fn escalate(old_limit: f64, measured_peak: f64, cap: f64) -> Result<f64, EscalationError> {
    if old_limit >= cap {
        return Err(EscalationError::AtCap);
    }
    Ok((LIMIT_ESCALATION_FACTOR * old_limit.max(measured_peak).max(1.0)).min(cap))
}

/// The escalation state of one (rule, outputs) for the run.
///
/// Each hit doubles only the limit that was hit (2 × max(old, peak)),
/// clamped to the cap; never a jump to the declared resources. Hits of a
/// limit below the job's declared value are not limited (each at least
/// doubles the limit, so there are at most log2(declared / first) + 1 of
/// them). Hits at or above it are not limited either by default: doubling
/// ends at the cap, where a hit is an error. `max_limit_retries` (0:
/// unlimited) optionally limits them, time and memory separately (pilot S7).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Escalation {
    pub limits: Limits,
    /// Time limit hits so far.
    pub time_retries: u32,
    /// Memory limit hits (incl. kernel OOM kills) so far.
    pub mem_retries: u32,
    /// Time limit hits at or above the declared runtime (the limited ones).
    pub time_retries_above: u32,
    /// Memory limit hits at or above the declared memory (the limited ones).
    pub mem_retries_above: u32,
}

impl Escalation {
    /// Limit hits so far, time and memory.
    pub fn retries(&self) -> u32 {
        self.time_retries + self.mem_retries
    }

    /// Records a limit hit of the task that ran with `old_limit` and reached
    /// `peak` (seconds or bytes). Only the failed limit is raised, by
    /// doubling. `declared`: the job's declared value of that limit (None:
    /// every hit is limited).
    pub fn on_limit_hit(
        &mut self,
        kind: LimitKind,
        old_limit: f64,
        peak: f64,
        declared: Option<f64>,
        s: &PredictSettings,
    ) -> Result<(), EscalationError> {
        let limited = declared.is_none_or(|d| old_limit >= d);
        let above = match kind {
            LimitKind::Time => self.time_retries_above,
            LimitKind::Mem => self.mem_retries_above,
        };
        if limited && s.max_limit_retries > 0 && above >= s.max_limit_retries {
            return Err(EscalationError::TooManyRetries);
        }
        match kind {
            LimitKind::Time => {
                let new = escalate(old_limit, peak, s.time_cap_s)?;
                self.limits.time_limit_s = Some(new);
                self.limits.time_exceeded_s = Some(old_limit.max(peak));
                self.time_retries += 1;
                self.time_retries_above += u32::from(limited);
            }
            LimitKind::Mem => {
                let cap = mem_cap_whole_mib(s);
                let new = escalate(old_limit, peak, cap as f64)?;
                self.limits.mem_limit_bytes = Some(limit_bytes(new, cap));
                self.limits.mem_exceeded_bytes = Some(old_limit.max(peak).ceil().max(1.0) as u64);
                self.mem_retries += 1;
                self.mem_retries_above += u32::from(limited);
            }
        }
        Ok(())
    }
}

/// Applies escalated limits to a prediction: each limit becomes the max of
/// the escalated value and the current prediction (S9). With
/// `AdmissionMemory::Limit`, the admission memory follows the memory limit.
///
/// After a time escalation the run is known to take longer than
/// L = `time_exceeded_s` = max(the limit it hit, its wall time). The
/// planned time becomes min(new limit, max(planned, E[T | T > L], L)) +
/// overhead, with the prediction's log-normal time distribution and the
/// rule's mean overhead (`overhead_mean`, as for [`prediction`]). A
/// `time_limit_s` without `time_exceeded_s` is a floor only (the limit of
/// the previous attempt, which was killed for memory or interrupted; pilot
/// S4): it raises the limit, not the planned time.
pub fn apply_escalation(
    p: &mut Prediction,
    escalated: &Limits,
    overhead_mean: Option<f64>,
    s: &PredictSettings,
) {
    if let Some(t) = escalated.time_limit_s {
        p.time_limit_s = p.time_limit_s.max(t);
    }
    if let Some(hit) = escalated.time_exceeded_s {
        let overhead = overhead_mean.unwrap_or(DEFAULT_OVERHEAD_S);
        let planned = (p.planned_time_s - overhead).max(0.0);
        let above = lognormal_mean_above(p.time.median.ln(), p.time.sd_log, hit);
        p.planned_time_s = planned.max(above).max(hit).min(p.time_limit_s) + overhead;
    }
    if let Some(m) = escalated.mem_limit_bytes {
        p.mem_limit_bytes = p.mem_limit_bytes.max(m);
        if s.admission_memory == AdmissionMemory::Limit {
            p.admission_mem_bytes = p.mem_limit_bytes;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> PredictSettings {
        PredictSettings::default()
    }

    #[test]
    fn escalation_doubles_the_larger_of_limit_and_peak() {
        assert_eq!(escalate(10.0, 4.0, 1e9), Ok(20.0));
        assert_eq!(escalate(10.0, 12.0, 1e9), Ok(24.0));
    }

    #[test]
    fn escalate_only_the_failed_limit() {
        let s = settings();
        let mut e = Escalation::default();
        e.on_limit_hit(LimitKind::Time, 100.0, 100.0, None, &s)
            .unwrap();
        assert_eq!(e.limits.time_limit_s, Some(200.0));
        assert_eq!(e.limits.mem_limit_bytes, None);
        e.on_limit_hit(LimitKind::Mem, 1e9, 1.5e9, None, &s)
            .unwrap();
        assert_eq!(e.limits.time_limit_s, Some(200.0));
        assert_eq!(e.limits.mem_limit_bytes, Some(2862 << 20)); // 3e9 B up to whole MiB
        assert_eq!((e.time_retries, e.mem_retries, e.retries()), (1, 1, 2));
    }

    #[test]
    fn escalation_at_cap_is_error() {
        let s = settings();
        // Beyond the cap: clamped.
        assert_eq!(
            escalate(0.6 * s.time_cap_s, 0.0, s.time_cap_s),
            Ok(s.time_cap_s)
        );
        // A hit at the cap: error.
        assert_eq!(
            escalate(s.time_cap_s, s.time_cap_s, s.time_cap_s),
            Err(EscalationError::AtCap)
        );
        let mut e = Escalation::default();
        let cap = s.mem_cap_bytes as f64;
        e.on_limit_hit(LimitKind::Mem, 0.7 * cap, 0.7 * cap, None, &s)
            .unwrap();
        assert_eq!(e.limits.mem_limit_bytes, Some(s.mem_cap_bytes));
        assert_eq!(
            e.on_limit_hit(LimitKind::Mem, cap, cap, None, &s),
            Err(EscalationError::AtCap)
        );
    }

    /// The default (0) does not limit hits at all: from any start, even 0,
    /// doubling reaches the cap after finitely many hits, and a hit at the
    /// cap ends it.
    #[test]
    fn unlimited_by_default_ends_at_the_cap() {
        let s = settings();
        assert_eq!(s.max_limit_retries, 0);
        for kind in [LimitKind::Time, LimitKind::Mem] {
            let mut e = Escalation::default();
            let mut limit = 0.0;
            let mut hits = 0;
            let err = loop {
                match e.on_limit_hit(kind, limit, 0.0, Some(1.0), &s) {
                    Ok(()) => {}
                    Err(err) => break err,
                }
                let next = match kind {
                    LimitKind::Time => e.limits.time_limit_s.unwrap(),
                    LimitKind::Mem => e.limits.mem_limit_bytes.unwrap() as f64,
                };
                assert!(next > limit);
                limit = next;
                hits += 1;
                assert!(hits < 64);
            };
            assert_eq!(err, EscalationError::AtCap);
        }
    }

    /// The optional limit counts only hits at or above the declared value,
    /// time and memory separately.
    #[test]
    fn max_limit_retries_counts_hits_above_the_declared_value() {
        let s = PredictSettings {
            max_limit_retries: 2,
            ..settings()
        };
        let mut e = Escalation::default();
        // Below the declared 1000 s: not limited (60, 120, 240, 480, 960).
        let mut limit = 60.0;
        while limit < 1000.0 {
            e.on_limit_hit(LimitKind::Time, limit, limit, Some(1000.0), &s)
                .unwrap();
            limit = e.limits.time_limit_s.unwrap();
        }
        assert_eq!((e.time_retries, e.time_retries_above), (5, 0));
        for _ in 0..2 {
            e.on_limit_hit(LimitKind::Time, limit, limit, Some(1000.0), &s)
                .unwrap();
            limit = e.limits.time_limit_s.unwrap();
        }
        assert_eq!(
            e.on_limit_hit(LimitKind::Time, limit, limit, Some(1000.0), &s),
            Err(EscalationError::TooManyRetries)
        );
        // The memory budget is untouched by the time hits.
        e.on_limit_hit(LimitKind::Mem, 1e9, 1e9, None, &s).unwrap();
        assert_eq!(e.mem_retries_above, 1);
    }

    /// Pilot S7, job 4542 (declared mem_mb 400000): four memory hits from the
    /// 256 MiB floor, one time hit at the 60 s floor, then a kernel OOM kill
    /// (a memory hit) at the worker's 8043 MiB. With 5 retries shared by
    /// time and memory, the kernel kills after the time hit were an error;
    /// now memory keeps doubling until it exceeds the 9.8 GB peak.
    #[test]
    fn pilot_s7_job_4542_keeps_doubling_memory() {
        const MIB: f64 = (1u64 << 20) as f64;
        let s = settings();
        let declared_mem = Some(400_000.0 * MIB);
        let declared_time = Some(3600.0);
        let mut e = Escalation::default();
        let mut mem = 256.0 * MIB;
        for peak_mib in [363.5, 902.0, 1816.0, 3654.5] {
            e.on_limit_hit(LimitKind::Mem, mem, peak_mib * MIB, declared_mem, &s)
                .unwrap();
            mem = e.limits.mem_limit_bytes.unwrap() as f64;
        }
        assert_eq!(mem, 7309.0 * MIB);
        e.on_limit_hit(LimitKind::Time, 60.0, 61.0, declared_time, &s)
            .unwrap();
        assert_eq!(e.limits.time_limit_s, Some(122.0));
        e.on_limit_hit(LimitKind::Mem, mem, 8043.0 * MIB, declared_mem, &s)
            .unwrap();
        mem = e.limits.mem_limit_bytes.unwrap() as f64;
        assert_eq!(mem, 16086.0 * MIB);
        assert!(mem > 9.8e9);
        assert_eq!((e.time_retries, e.mem_retries), (1, 5));
        assert_eq!((e.time_retries_above, e.mem_retries_above), (0, 0));
    }

    #[test]
    fn escalated_limit_max_with_prediction() {
        let s = settings();
        let mut p = prediction(None, &ColdStartResources::default(), None, &s);
        let predicted_time = p.time_limit_s;
        let esc = Limits {
            time_limit_s: Some(predicted_time / 2.0),
            mem_limit_bytes: Some(p.mem_limit_bytes * 3),
            ..Limits::default()
        };
        apply_escalation(&mut p, &esc, None, &s);
        assert_eq!(p.time_limit_s, predicted_time);
        assert_eq!(p.mem_limit_bytes, esc.mem_limit_bytes.unwrap());
        assert_eq!(p.admission_mem_bytes, p.mem_limit_bytes);
    }

    #[test]
    fn cold_start_from_declared_resources() {
        let s = settings();
        let r = ColdStartResources {
            runtime_s: Some(7200.0),
            mem_bytes: Some(4 << 30),
        };
        let p = prediction(None, &r, None, &s);
        assert!(p.cold_start);
        assert!((p.time_limit_s - 7200.0).abs() < 1e-6);
        assert_eq!(p.mem_limit_bytes, 4 << 30);
        assert!((p.time.sd_log - COLD_START_SD_TIME).abs() < 1e-15);
        assert!((p.mem.sd_log - COLD_START_SD_MEM).abs() < 1e-15);
        // Clamped to the caps.
        let r = ColdStartResources {
            runtime_s: Some(1e9),
            mem_bytes: Some(u64::MAX / 2),
        };
        let p = prediction(None, &r, None, &s);
        assert_eq!(p.time_limit_s, s.time_cap_s);
        assert_eq!(p.mem_limit_bytes, s.mem_cap_bytes);
    }

    #[test]
    fn cold_start_without_runtime() {
        let s = settings();
        let p = prediction(None, &ColdStartResources::default(), None, &s);
        assert!((p.time_limit_s - s.cold_start_runtime_s).abs() < 1e-6);
        assert_eq!(p.mem_limit_bytes, s.default_mem_bytes);
    }

    #[test]
    fn limits_quantiles_floors_caps() {
        let s = settings();
        let tiny = ModelPrediction {
            time: LogNormal { mu: -5.0, sd: 0.1 },
            mem: LogNormal { mu: 5.0, sd: 0.1 },
            time_floor: None,
            mem_floor: None,
            time_unobserved: false,
            mem_unobserved: false,
        };
        let p = prediction(Some(tiny), &ColdStartResources::default(), None, &s);
        assert_eq!(p.time_limit_s, 60.0);
        assert_eq!(p.mem_limit_bytes, 1 << 28);
        let mid = ModelPrediction {
            time: LogNormal { mu: 8.0, sd: 0.5 },
            mem: LogNormal { mu: 22.0, sd: 0.5 },
            time_floor: None,
            mem_floor: None,
            time_unobserved: false,
            mem_unobserved: false,
        };
        let p = prediction(Some(mid), &ColdStartResources::default(), None, &s);
        let want_t = (8.0 + 2.326_347_874_040_841 * 0.5f64).exp();
        let want_m = (22.0 + 0.841_621_233_572_914_3 * 0.5f64).exp();
        assert!((p.time_limit_s - want_t).abs() / want_t < 1e-12);
        assert!(p.mem_limit_bytes % MIB == 0);
        assert!(
            p.mem_limit_bytes as f64 >= want_m && p.mem_limit_bytes as f64 - want_m < MIB as f64
        );
        assert!(!p.cold_start);
    }

    #[test]
    fn planned_time_adds_mean_overhead() {
        let s = settings();
        let m = ModelPrediction {
            time: LogNormal { mu: 5.0, sd: 0.6 },
            mem: LogNormal { mu: 20.0, sd: 0.5 },
            time_floor: None,
            mem_floor: None,
            time_unobserved: false,
            mem_unobserved: false,
        };
        let r = ColdStartResources::default();
        let mean = (5.0f64 + 0.18).exp();
        let p = prediction(Some(m), &r, None, &s);
        assert!((p.planned_time_s - (mean + DEFAULT_OVERHEAD_S)).abs() < 1e-9);
        let p = prediction(Some(m), &r, Some(3.0), &s);
        assert!((p.planned_time_s - (mean + 3.0)).abs() < 1e-9);
        // The overhead is not added to the limit.
        assert!((p.time_limit_s - (5.0 + 2.326_347_874_040_841 * 0.6f64).exp()).abs() < 1e-9);
    }
}
