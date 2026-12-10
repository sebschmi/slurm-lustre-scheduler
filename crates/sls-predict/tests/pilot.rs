//! Findings of the turso pilot (#28).

mod common;

use common::{record, Rng};
use sls_predict::limits::{apply_escalation, prediction, PredictSettings};
use sls_predict::{fit, FitOptions, HistoryData};
use sls_schema::history::HistoryOutcome;
use sls_schema::protocol::{ColdStartResources, Limits};

/// Pilot S4: a task killed at its memory limit after 0.5 s (its first
/// attempt had 300 s). The killed run is a censored observation (time >
/// 0.5 s), so the model may predict a short time; the retry keeps the
/// attempt's time limit as a floor, which does not raise its planned time
/// (only a time escalation, `time_exceeded_s`, does).
#[test]
fn retry_after_a_memory_kill_keeps_the_attempts_time_limit() {
    let mut r = record(0, &[], None, "v1", 1.0, 0.5, 318 << 20);
    r.outcome = HistoryOutcome::MemLimit;
    r.time_limit_s = 300.0;
    r.mem_limit_bytes = 256 << 20;
    let mut d = HistoryData::new("r");
    d.extend(std::slice::from_ref(&r));
    let m = fit(&d, None, &FitOptions::default()).unwrap();
    let s = PredictSettings::default();
    let resources = ColdStartResources {
        runtime_s: Some(300.0),
        mem_bytes: Some(200 << 20),
    };
    let q = record(1, &[], None, "v1", 1.0, 1.0, 1);
    let mut p = prediction(Some(m.predict(&q)), &resources, None, &s);
    // The model alone would shrink the time limit (the pilot's 60 s).
    assert!(p.time_limit_s < 300.0, "{}", p.time_limit_s);
    let planned = p.planned_time_s;
    let floors = Limits {
        time_limit_s: Some(300.0),
        mem_limit_bytes: Some(636 << 20),
        time_exceeded_s: None,
        mem_exceeded_bytes: Some(318 << 20),
    };
    apply_escalation(&mut p, &floors, None, &s);
    assert_eq!(p.time_limit_s, 300.0);
    assert!(p.mem_limit_bytes >= 636 << 20);
    assert_eq!(p.planned_time_s, planned);
}

/// Pilot S7: 9018 tsalign runs in ~8800 cells (one run per input and
/// param set), so the pooled within-cell variance had only 188 degrees of
/// freedom, against 200+ censored runs. Each censored run in a cell of its
/// own added its whole conditional variance Var[y | y > bound] (≈ the
/// predictive variance, > σ²) to the sum of squares without a degree of
/// freedom: σ² grew by a constant factor per sweep, warm starts carried it
/// on, and the model reached mu 5e6, σ² 5e16 (log scale), every planned
/// mean e^∞, and `plan` refused the tasks. Only (n − 1)/n of a cell's
/// conditional variances is within-cell variance.
fn single_run_censored_cells() -> HistoryData {
    let mut rng = Rng(7);
    let mut recs = Vec::new();
    let mut i = 0;
    // 120 inputs with two exact runs each: df 120 (pooled branch).
    for input in 0..120 {
        let base = 0.3 * rng.normal();
        for _ in 0..2 {
            let t = (base + 0.1 * rng.normal()).exp();
            recs.push(record(
                i,
                &[],
                Some(&format!("in{input}")),
                "v1",
                1.0,
                t,
                64 << 20,
            ));
            i += 1;
        }
    }
    // 400 inputs with one run each, killed far below its time (interrupted
    // after 1 % of it): censored, in a cell without another run.
    for input in 120..520 {
        let t = (0.3 * rng.normal()).exp();
        let mut r = record(
            i,
            &[],
            Some(&format!("in{input}")),
            "v1",
            1.0,
            0.01 * t,
            64 << 20,
        );
        r.outcome = HistoryOutcome::Interrupted;
        recs.push(r);
        i += 1;
    }
    let mut d = HistoryData::new("r");
    d.extend(&recs);
    d
}

fn sigma2(m: &sls_predict::RuleModel, target: &str) -> f64 {
    m.summary()["targets"][target]["sigma2"].as_f64().unwrap()
}

#[test]
fn censored_runs_in_single_run_cells_do_not_inflate_sigma2() {
    let d = single_run_censored_cells();
    let m = fit(&d, None, &FitOptions::default()).unwrap();
    let s2 = sigma2(&m, "time");
    // The exact runs have a within-cell sd of 0.1 (σ² 0.01, floor 0.05);
    // before the fix σ² was ~1e10 after 200 sweeps.
    assert!(s2 < 0.2, "sigma2 {s2}");
    assert!(m.sweeps()[0].1, "the time fit converges: {:?}", m.sweeps());
    // Warm starts stay put.
    let mut w = m;
    for _ in 0..3 {
        w = fit(&d, Some(&w), &FitOptions::default()).unwrap();
    }
    let s2w = sigma2(&w, "time");
    assert!((s2w - s2).abs() < 1e-3, "{s2w} vs {s2}");
    let q = record(10_000, &[], Some("in3"), "v1", 1.0, 1.0, 1);
    let p = prediction(
        Some(w.predict(&q)),
        &ColdStartResources::default(),
        w.overhead_mean(),
        &PredictSettings::default(),
    );
    assert!(
        p.time.mean.is_finite() && p.time.mean < 10.0,
        "{:?}",
        p.time
    );
    assert!(!p.cold_start);
}

/// The pilot S7 `model.json` (time mu 5108586, σ² 4.8e16) must neither be
/// restored (it would answer every task with an infinite mean until the
/// first fit) nor warm-start a fit (warm starts from it diverged further).
#[test]
fn a_diverged_model_is_neither_restored_nor_a_warm_start() {
    let d = single_run_censored_cells();
    let cold = fit(&d, None, &FitOptions::default()).unwrap();
    let mut snap = cold.to_snapshot("r", 0.0);
    let time = snap.model.get_mut("time").unwrap().as_object_mut().unwrap();
    time.insert("mu".into(), 5_108_586.382_812_364.into());
    time.insert("sigma2".into(), 4.848_261_794_179_818_4e16.into());
    let err = sls_predict::RuleModel::from_snapshot(&snap).unwrap_err();
    assert!(err.to_string().contains("diverged"), "{err}");
    // A diverged target that is marked unusable (`empty`) is restored and
    // predicted as a cold start; a fit does not start from it.
    snap.model["time"]
        .as_object_mut()
        .unwrap()
        .insert("empty".into(), true.into());
    let restored = sls_predict::RuleModel::from_snapshot(&snap).unwrap();
    let q = record(10_000, &[], Some("in3"), "v1", 1.0, 1.0, 1);
    let res = ColdStartResources {
        runtime_s: Some(600.0),
        mem_bytes: None,
    };
    let p = prediction(
        Some(restored.predict(&q)),
        &res,
        None,
        &PredictSettings::default(),
    );
    assert_eq!(p.time_limit_s, 600.0);
    assert!(p.time.mean.is_finite());
    let warm = fit(&d, Some(&restored), &FitOptions::default()).unwrap();
    assert_eq!(sigma2(&warm, "time"), sigma2(&cold, "time"));
    assert_eq!(
        warm.summary()["targets"]["time"]["mu"],
        cold.summary()["targets"]["time"]["mu"]
    );
}

/// Last line of defence: a model prediction that is not finite is
/// predicted as a cold start instead of a prediction `plan` must refuse.
#[test]
fn a_non_finite_model_prediction_falls_back_to_the_cold_start() {
    let m = sls_predict::ModelPrediction {
        time: sls_predict::LogNormal { mu: 5e6, sd: 2.2e8 },
        mem: sls_predict::LogNormal {
            mu: f64::NAN,
            sd: 1.0,
        },
        time_floor: None,
        mem_floor: None,
        time_unobserved: false,
        mem_unobserved: false,
    };
    let res = ColdStartResources {
        runtime_s: Some(600.0),
        mem_bytes: Some(2 << 30),
    };
    let p = prediction(Some(m), &res, Some(0.5), &PredictSettings::default());
    assert_eq!(p.time_limit_s, 600.0);
    assert_eq!(p.mem_limit_bytes, 2 << 30);
    assert!(p.time.mean.is_finite() && p.mem.mean.is_finite());
    assert!(p.planned_time_s.is_finite());
    assert!(sls_schema::Validate::validate(&p).is_ok());
}
