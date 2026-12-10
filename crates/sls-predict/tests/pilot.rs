//! Findings of the turso pilot (#28).

mod common;

use common::{record, Rng};
use sls_predict::limits::{apply_escalation, prediction, PredictSettings};
use sls_predict::{fit, fit_with_warnings, FitOptions, HistoryData, Predictor, Target};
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
    let mut warnings = Vec::new();
    let warm =
        fit_with_warnings(&d, Some(&restored), &FitOptions::default(), &mut warnings).unwrap();
    assert_eq!(
        warnings,
        [
            "rule r: the previous time fit has diverged (mu 5108586.382812364 not in \
          [-13.82, 17.27], sigma2 48482617941798184 not in [0, 966.1]); fitting cold \
          instead of warm-starting from it"
        ]
    );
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

/// The plausible range (Sebastian, 2026-12-10: up to a one-year job and
/// 1 EiB of memory; down to 1 µs and 1 byte).
#[test]
fn plausible_ranges() {
    let (lo, hi) = Target::Time.plausible_log_range();
    assert!((lo - 1e-6f64.ln()).abs() < 1e-12 && (hi - 31_557_600f64.ln()).abs() < 1e-12);
    assert!((hi - 17.267).abs() < 1e-3 && (lo + 13.816).abs() < 1e-3);
    let (lo, hi) = Target::Mem.plausible_log_range();
    assert_eq!(lo, 0.0);
    assert!((hi - 60.0 * 2f64.ln()).abs() < 1e-12);
    assert!((Target::Time.plausible_log_width() - 31.083).abs() < 1e-3);
    assert!((Target::Mem.plausible_log_width() - 41.589).abs() < 1e-3);
}

/// `model.json` is restored only with plausible parameters, per target:
/// mu in the range, every effect within ±W, every variance in [0, W²].
#[test]
fn plausible_bounds_of_a_restored_model() {
    let d = single_run_censored_cells();
    let m = fit(&d, None, &FitOptions::default()).unwrap();
    let snap = m.to_snapshot("r", 0.0);
    let restores = |target: &str, f: &dyn Fn(&mut serde_json::Value)| {
        let mut s = snap.clone();
        f(&mut s.model[target]);
        sls_predict::RuleModel::from_snapshot(&s)
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    let ln_year = 31_557_600f64.ln();
    let ln_eib = 60.0 * 2f64.ln();
    let set = |k: &'static str, v: f64| move |t: &mut serde_json::Value| t[k] = v.into();
    assert!(restores("time", &set("mu", ln_year - 1e-9)).is_ok());
    let err = restores("time", &set("mu", ln_year + 1e-9)).unwrap_err();
    assert!(
        err.contains("rule r: the time fit has diverged (mu"),
        "{err}"
    );
    assert!(restores("time", &set("mu", 1e-6f64.ln() + 1e-9)).is_ok());
    assert!(restores("time", &set("mu", 1e-6f64.ln() - 1e-9)).is_err());
    // A typical memory of 1 EiB is plausible, a typical time of e^41 s not.
    assert!(restores("mem", &set("mu", ln_eib - 1e-9)).is_ok());
    let err = restores("mem", &set("mu", ln_eib + 1e-9)).unwrap_err();
    assert!(err.contains("the memory fit has diverged"), "{err}");
    assert!(restores("time", &set("mu", 41.0)).is_err());
    assert!(restores("mem", &set("mu", -1e-9)).is_err());
    let w = Target::Time.plausible_log_width();
    assert!(restores("time", &set("sigma2", w * w)).is_ok());
    assert!(restores("time", &set("sigma2", w * w + 1e-6)).is_err());
    assert!(restores("time", &set("tau2_v", -1e-9)).is_err());
    assert!(restores("time", &set("sigma2", f64::NAN)).is_err());
    let eff = |e: f64| move |t: &mut serde_json::Value| t["blocks"][0]["eff"][0] = e.into();
    assert!(restores("time", &eff(-w)).is_ok());
    let err = restores("time", &eff(-w - 1e-6)).unwrap_err();
    assert!(err.contains("an effect"), "{err}");
    let tau2 = |x: f64| move |t: &mut serde_json::Value| t["blocks"][0]["tau2"] = x.into();
    assert!(restores("time", &tau2(w * w)).is_ok());
    assert!(restores("time", &tau2(w * w + 1e-6)).is_err());
    // The memory bounds are wider.
    let wm = Target::Mem.plausible_log_width();
    assert!(restores("mem", &set("sigma2", w * w + 1.0)).is_ok());
    assert!(restores("mem", &set("sigma2", wm * wm + 1e-6)).is_err());
}

/// Runs of 16 to 74 years: the fit is not plausible. Warm-started, it is
/// redone cold; that diverges too, so the time is predicted as a cold
/// start. Each step is a warning naming the rule, target and values.
#[test]
fn an_implausible_fit_is_redone_cold_then_left_to_the_cold_start() {
    let recs: Vec<_> = (0..40)
        .map(|i| {
            let level = (i % 4).to_string();
            record(
                i,
                &[("a", &level)],
                None,
                "v1",
                1.0,
                5e8 * (1 + i % 4) as f64,
                1 << 30,
            )
        })
        .collect();
    let normal: Vec<_> = recs
        .iter()
        .map(|r| {
            let mut r = r.clone();
            r.wall_s /= 1e8;
            r
        })
        .collect();
    let mut warm_data = HistoryData::new("r");
    warm_data.extend(&normal);
    let mut warnings = Vec::new();
    let warm = fit_with_warnings(&warm_data, None, &FitOptions::default(), &mut warnings).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    let mut d = HistoryData::new("r");
    d.extend(&recs);
    let m = fit_with_warnings(&d, Some(&warm), &FitOptions::default(), &mut warnings).unwrap();
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(
        warnings[0].starts_with("rule r: the warm-started time fit has diverged (mu ")
            && warnings[0].contains("not in [-13.82, 17.27]")
            && warnings[0].ends_with("; refitting cold"),
        "{warnings:?}"
    );
    assert!(
        warnings[1].starts_with("rule r: the cold time fit has diverged (mu ")
            && warnings[1].ends_with("its time is predicted as a cold start (declared resources)"),
        "{warnings:?}"
    );
    let snap = m.to_snapshot("r", 0.0);
    assert_eq!(snap.model["time"]["empty"], true);
    assert_eq!(snap.model["mem"]["empty"], false);
    let q = record(10_000, &[("a", "1")], None, "v1", 1.0, 1.0, 1);
    let res = ColdStartResources {
        runtime_s: Some(600.0),
        mem_bytes: None,
    };
    let p = prediction(Some(m.predict(&q)), &res, None, &PredictSettings::default());
    assert_eq!(p.time_limit_s, 600.0);
}

/// A sane model whose prediction for a task is not plausible (typical time
/// just under a year, every effect +1): the time falls back to the cold
/// start, and the predictor reports it.
#[test]
fn an_implausible_prediction_is_reported() {
    let recs: Vec<_> = (0..40)
        .map(|i| {
            let level = (i % 4).to_string();
            record(
                i,
                &[("a", &level)],
                None,
                "v1",
                1.0,
                (1 + i % 4) as f64,
                1 << 30,
            )
        })
        .collect();
    let mut d = HistoryData::new("r");
    d.extend(&recs);
    let m = fit(&d, None, &FitOptions::default()).unwrap();
    let mut snap = m.to_snapshot("r", 0.0);
    let t = &mut snap.model["time"];
    t["mu"] = 17.2.into();
    for b in t["blocks"].as_array_mut().unwrap() {
        for e in b["eff"].as_array_mut().unwrap() {
            *e = 1.0.into();
        }
    }
    let mut pr = Predictor::new(PredictSettings::default());
    pr.load_snapshot(&snap).unwrap();
    let q = record(10_000, &[("a", "1")], None, "v1", 1.0, 1.0, 1);
    let features = sls_schema::protocol::Features {
        rule: q.rule.clone(),
        version_hash: q.version_hash.clone(),
        version_first_seen: q.version_first_seen,
        factor_group: None,
        wildcards: q.wildcards.clone(),
        params: Vec::new(),
        threads: 1,
        input_key: None,
        resources: ColdStartResources {
            runtime_s: Some(600.0),
            mem_bytes: None,
        },
        constraint: None,
    };
    let mut fallbacks = Vec::new();
    let p = pr.predict_escalated_noting(&features, None, &mut fallbacks);
    assert_eq!(p.time_limit_s, 600.0);
    assert!(!p.cold_start);
    assert_eq!(fallbacks.len(), 1, "{fallbacks:?}");
    let f = &fallbacks[0];
    assert_eq!((f.rule.as_str(), f.target), ("r", Target::Time));
    assert_eq!(f.model_token, pr.model("r").unwrap().token());
    assert!(
        f.message
            .starts_with("rule r: the time prediction is not plausible (log median ")
            && f.message.contains("plausible log median -13.82 to 17.27")
            && f.message
                .ends_with("predicted as a cold start (declared resources)"),
        "{}",
        f.message
    );
    // The plain prediction is the same, without the report.
    assert_eq!(pr.predict(&features), p);
}
