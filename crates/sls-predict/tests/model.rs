//! Behaviour of the model (plan §5.1): blocks, shrinkage, unseen levels,
//! censoring, version calibration, column handling, warm start, snapshots.

mod common;

use common::{record, record_level_fit, Rng};
use proptest::prelude::*;
use sls_predict::{fit, FitOptions, HistoryData, RuleModel};
use sls_schema::history::{HistoryOutcome, HistoryRecord};

const A: [f64; 4] = [0.0, 1.0, 2.0, -1.0];
const B: [f64; 3] = [0.0, 0.5, -0.5];

/// y = 1 + A + B + interaction(A=1,B=1: +1.5) + input + version + noise.
fn synthetic(
    rng: &mut Rng,
    n: u64,
    inputs: u64,
    version: (&str, f64, f64),
    skip: Option<(usize, usize)>,
) -> Vec<HistoryRecord> {
    let input_eff: Vec<f64> = (0..inputs)
        .map(|i| ((i * 37 % 11) as f64 - 5.0) / 5.0)
        .collect();
    let mut out = Vec::new();
    let mut i = 0;
    while (out.len() as u64) < n {
        i += 1;
        let a = rng.below(4) as usize;
        let b = rng.below(3) as usize;
        if skip == Some((a, b)) {
            continue;
        }
        let inp = rng.below(inputs) as usize;
        let inter = if a == 1 && b == 1 { 1.5 } else { 0.0 };
        let y = 1.0 + A[a] + B[b] + inter + input_eff[inp] + version.2 + 0.2 * rng.normal();
        let mem = (20.0 + 0.5 * A[a] + 0.3 * input_eff[inp] + 0.1 * rng.normal()).exp();
        out.push(record(
            i + 1_000_000 * u64::from(version.0.as_bytes()[1]),
            &[("a", &format!("a{a}")), ("b", &format!("b{b}"))],
            Some(&format!("in{inp}")),
            version.0,
            version.1,
            y.exp(),
            mem as u64,
        ));
    }
    out
}

fn fitted(records: &[HistoryRecord]) -> RuleModel {
    let mut data = HistoryData::new("r");
    data.extend(records);
    fit(&data, None, &FitOptions::default()).unwrap()
}

fn query(a: usize, b: usize, input: &str, version: &str) -> HistoryRecord {
    record(
        0,
        &[("a", &format!("a{a}")), ("b", &format!("b{b}"))],
        Some(input),
        version,
        1.0,
        1.0,
        1,
    )
}

#[test]
fn unseen_parameter_set_gets_estimate() {
    let mut rng = Rng(1);
    let recs = synthetic(&mut rng, 2000, 20, ("v1", 1.0, 0.0), Some((2, 2)));
    let m = fitted(&recs);
    let p = m.predict(&query(2, 2, "in3", "v1"));
    // Truth: 1 + 2 − 0.5 + input(3) = 2.5 + (3·37 % 11 − 5)/5 = 2.5 − 0.8.
    let truth = 2.5 + ((3 * 37 % 11) as f64 - 5.0) / 5.0;
    assert!((p.time.mu - truth).abs() < 0.3, "{} vs {truth}", p.time.mu);
    // The unseen param set is less certain than a seen one.
    let seen = m.predict(&query(2, 1, "in3", "v1"));
    assert!(p.time.sd > seen.time.sd);
}

#[test]
fn pairwise_terms_fitted() {
    let mut rng = Rng(2);
    let recs = synthetic(&mut rng, 3000, 20, ("v1", 1.0, 0.0), None);
    let m = fitted(&recs);
    let s = m.summary();
    let blocks: Vec<String> = serde_json::from_value(s["blocks"].clone()).unwrap();
    let pair = blocks.iter().position(|b| b == "pair:w:a&w:b").unwrap();
    let tau2 = s["targets"]["time"]["tau2"][pair].as_f64().unwrap();
    assert!(tau2 > 0.05, "pair tau2 {tau2}");
    // The interaction is predicted.
    let with = m.predict(&query(1, 1, "in0", "v1")).time.mu;
    let without = m.predict(&query(1, 0, "in0", "v1")).time.mu;
    assert!((with - without - 2.0).abs() < 0.2, "{}", with - without);
}

#[test]
fn new_input_gets_mean_and_wider_interval() {
    let mut rng = Rng(3);
    let recs = synthetic(&mut rng, 2000, 20, ("v1", 1.0, 0.0), None);
    let m = fitted(&recs);
    let new = m.predict(&query(0, 0, "never", "v1"));
    let seen = m.predict(&query(0, 0, "in4", "v1"));
    assert!(new.time.sd > seen.time.sd && new.mem.sd > seen.mem.sd);
    // The mean over inputs: input effects average about 0.
    let mean_input: f64 = (0..20)
        .map(|i| ((i * 37 % 11) as f64 - 5.0) / 5.0)
        .sum::<f64>()
        / 20.0;
    assert!(
        (new.time.mu - (1.0 + mean_input)).abs() < 0.25,
        "{}",
        new.time.mu
    );
}

#[test]
fn interval_wider_for_unseen_levels() {
    // A single unseen level adds exactly its block's τ² instead of the
    // seen-level variance.
    let mut rng = Rng(4);
    let recs = synthetic(&mut rng, 500, 10, ("v1", 1.0, 0.0), None);
    let m = fitted(&recs);
    let seen = m.predict(&query(0, 0, "in1", "v1"));
    let unseen_version = m.predict(&query(0, 0, "in1", "v9"));
    // An unseen version adds tau2_v (≥ 0.25) on top.
    let tau2_v = m.summary()["targets"]["time"]["tau2_v"].as_f64().unwrap();
    assert!(tau2_v >= 0.25);
    let added = unseen_version.time.sd.powi(2) - seen.time.sd.powi(2);
    assert!(
        added > tau2_v - 0.01 && added <= tau2_v + 1e-12,
        "{added} vs {tau2_v}"
    );
}

#[test]
fn version_factor_calibration() {
    // v2 runs are half as long (−0.69 in log); 30 observed runs move the
    // prediction for v2 most of the way there, without a refit.
    let mut rng = Rng(5);
    let recs = synthetic(&mut rng, 2000, 20, ("v1", 1.0, 0.0), None);
    let mut m = fitted(&recs);
    let before = m.predict(&query(0, 0, "in2", "v2"));
    let token = m.token().to_owned();
    let new = synthetic(&mut rng, 30, 20, ("v2", 2.0, -0.69), None);
    assert_eq!(m.observe(&new), 30);
    assert_ne!(m.token(), token);
    let after = m.predict(&query(0, 0, "in2", "v2"));
    let shift = after.time.mu - before.time.mu;
    assert!((shift + 0.69).abs() < 0.15, "shift {shift}");
    assert!(after.time.sd < before.time.sd);
    // A refit with the new runs: v2 is the newest version of its group and
    // stays calibrated.
    let mut all = recs.clone();
    all.extend(new);
    let m2 = fitted(&all);
    let refit = m2.predict(&query(0, 0, "in2", "v2"));
    assert!((refit.time.mu - before.time.mu + 0.69).abs() < 0.15);
}

#[test]
fn version_margin_includes_residual_spread() {
    // v2 changes runs unevenly (a0: ×e, others: ×1/e). The calibration
    // variance must include that spread (heterogeneity term).
    let mut rng = Rng(6);
    let recs = synthetic(&mut rng, 2000, 20, ("v1", 1.0, 0.0), None);
    let base = fitted(&recs);
    let mut even = base.clone();
    let mut uneven = base;
    let mut a = synthetic(&mut rng, 40, 20, ("v2", 2.0, 0.0), None);
    for r in &mut a {
        r.wall_s *= std::f64::consts::E.powf(-0.5);
    }
    let mut b = a.clone();
    for r in &mut b {
        let factor = if r.wildcards[0].1 == "a0" { 1.0 } else { -1.0 };
        r.wall_s *= std::f64::consts::E.powf(0.5 + factor);
    }
    even.observe(&a);
    uneven.observe(&b);
    let q = query(2, 2, "in1", "v2");
    let sd_even = even.predict(&q).time.sd;
    let sd_uneven = uneven.predict(&q).time.sd;
    assert!(sd_uneven > sd_even + 0.2, "{sd_uneven} vs {sd_even}");
}

#[test]
fn censored_imputation() {
    // 30 % of the runs hit a time limit at 0.6 × their true time. Treating
    // the bounds as exact would bias mu down by about 0.3 × 0.51; the
    // Tobit E-step recovers the uncensored fit.
    let mut rng = Rng(7);
    let recs = synthetic(&mut rng, 3000, 20, ("v1", 1.0, 0.0), None);
    let exact = fitted(&recs);
    let mut censored = recs.clone();
    let mut naive = recs.clone();
    for (i, r) in censored.iter_mut().enumerate() {
        if i % 10 < 3 {
            r.outcome = HistoryOutcome::TimeLimit;
            r.time_limit_s = r.wall_s * 0.6;
            r.wall_s = r.time_limit_s;
            naive[i].wall_s = r.wall_s;
        }
    }
    let c = fitted(&censored);
    let n = fitted(&naive);
    let q = query(0, 0, "in1", "v1");
    let (e, c, n) = (
        exact.predict(&q).time.mu,
        c.predict(&q).time.mu,
        n.predict(&q).time.mu,
    );
    assert!((c - e).abs() < 0.05, "censored {c} vs exact {e}");
    assert!(e - n > 0.1, "naive {n} vs exact {e}");
}

#[test]
fn input_key_not_a_parameter() {
    let mut rng = Rng(8);
    let mut recs = synthetic(&mut rng, 600, 15, ("v1", 1.0, 0.0), None);
    // A wildcard that names the input: same partition as the input key.
    for r in &mut recs {
        let input = r.input_key.clone().unwrap();
        r.wildcards.push(("sample".into(), format!("s-{input}")));
    }
    let m = fitted(&recs);
    let s = m.summary();
    assert_eq!(s["columns"], serde_json::json!(["w:a", "w:b"]));
    let blocks: Vec<String> = serde_json::from_value(s["blocks"].clone()).unwrap();
    assert_eq!(blocks.iter().filter(|b| b.as_str() == "b").count(), 1);
    assert!(!blocks.iter().any(|b| b.contains("sample")));
}

#[test]
fn duplicate_columns_dropped() {
    let mut rng = Rng(9);
    let mut recs = synthetic(&mut rng, 600, 15, ("v1", 1.0, 0.0), None);
    for (i, r) in recs.iter_mut().enumerate() {
        let a = r.wildcards[0].1.clone();
        r.wildcards.push(("a_copy".into(), format!("copy-{a}")));
        r.wildcards.push(("constant".into(), "x".into()));
        r.params.push(("p".into(), "same".into()));
        r.threads = 1 + (i % 2) as u32;
    }
    let m = fitted(&recs);
    assert_eq!(
        m.summary()["columns"],
        serde_json::json!(["w:a", "w:b", "threads"])
    );
}

#[test]
fn two_level_fit_equals_record_fit() {
    let mut rng = Rng(10);
    let mut recs = synthetic(&mut rng, 400, 12, ("v1", 1.0, 0.0), None);
    recs.extend(synthetic(&mut rng, 100, 12, ("v2", 2.0, 0.3), None));
    for (i, r) in recs.iter_mut().enumerate() {
        if i % 7 == 0 {
            r.outcome = HistoryOutcome::TimeLimit;
            r.time_limit_s = r.wall_s * 0.7;
            r.wall_s = r.time_limit_s;
        }
        if i % 31 == 0 {
            r.outcome = HistoryOutcome::Error;
        }
    }
    check_two_level(&recs, 30);
}

fn check_two_level(recs: &[HistoryRecord], sweeps: u32) {
    let mut data = HistoryData::new("r");
    data.extend(recs);
    let m = fit(&data, None, &FitOptions::fixed(sweeps)).unwrap();
    let (mu, sigma2, tau2) = record_level_fit(recs, sweeps as usize);
    let s = &m.summary()["targets"]["time"];
    let close = |a: f64, b: f64, what: &str| {
        assert!(
            (a - b).abs() <= 1e-9 * b.abs().max(1.0),
            "{what}: {a} vs {b}"
        );
    };
    close(s["mu"].as_f64().unwrap(), mu, "mu");
    close(s["sigma2"].as_f64().unwrap(), sigma2, "sigma2");
    let got: Vec<f64> = serde_json::from_value(s["tau2"].clone()).unwrap();
    assert_eq!(got.len(), tau2.len());
    for (g, w) in got.iter().zip(&tau2) {
        close(*g, *w, "tau2");
    }
}

#[test]
fn warm_start_converges_to_the_same_fit() {
    let mut rng = Rng(11);
    let recs = synthetic(&mut rng, 1500, 20, ("v1", 1.0, 0.0), None);
    let more = synthetic(&mut rng, 100, 20, ("v1", 1.0, 0.0), None);
    let mut data = HistoryData::new("r");
    data.extend(&recs);
    let first = fit(&data, None, &FitOptions::default()).unwrap();
    data.extend(&more);
    let cold = fit(&data, None, &FitOptions::default()).unwrap();
    let warm = fit(&data, Some(&first), &FitOptions::default()).unwrap();
    assert!(warm.sweeps()[0].0 <= cold.sweeps()[0].0);
    let q = query(3, 2, "in7", "v1");
    let (a, b) = (cold.predict(&q), warm.predict(&q));
    assert!((a.time.mu - b.time.mu).abs() < 1e-4 && (a.mem.sd - b.mem.sd).abs() < 1e-4);
    assert_ne!(first.token(), warm.token());
}

#[test]
fn snapshot_round_trip_and_unseen_rule_data() {
    let mut rng = Rng(12);
    let recs = synthetic(&mut rng, 300, 10, ("v1", 1.0, 0.0), None);
    let m = fitted(&recs);
    let snap = m.to_snapshot("r", 5.0);
    assert_eq!(snap.n_records, 300);
    let back = RuleModel::from_snapshot(&snap).unwrap();
    let q = query(1, 2, "unseen", "v1");
    assert_eq!(back.predict(&q), m.predict(&q));
    // A corrupted snapshot is refused, not trusted.
    let mut bad = snap.clone();
    bad.model.insert("pairs".into(), serde_json::json!([]));
    assert!(RuleModel::from_snapshot(&bad).is_err());
}

#[test]
fn error_records_are_not_used() {
    let mut rng = Rng(13);
    let mut recs = synthetic(&mut rng, 100, 5, ("v1", 1.0, 0.0), None);
    for r in &mut recs {
        r.outcome = HistoryOutcome::Error;
    }
    let mut data = HistoryData::new("r");
    data.extend(&recs);
    assert!(data.is_empty());
    assert!(fit(&data, None, &FitOptions::default()).is_none());
    // Duplicates are dropped.
    let mut data = HistoryData::new("r");
    recs[0].outcome = HistoryOutcome::Ok;
    assert_eq!(data.extend([&recs[0], &recs[0]]), 1);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// The two-level fit equals the record-level fit on random designs.
    #[test]
    fn two_level_equals_record_level_on_random_data(seed in any::<u64>(), n in 20u64..150, inputs in 1u64..8) {
        let mut rng = Rng(seed);
        let mut recs = Vec::new();
        for i in 0..n {
            let a = rng.below(3);
            let b = rng.below(2);
            let v = if rng.below(4) == 0 { "v2" } else { "v1" };
            let mut r = record(
                i,
                &[("a", &format!("a{a}")), ("b", &format!("b{b}"))],
                Some(&format!("in{}", rng.below(inputs))),
                v,
                if v == "v1" { 1.0 } else { 2.0 },
                (rng.normal() + a as f64).exp(),
                1 << 20,
            );
            if rng.below(6) == 0 {
                r.outcome = HistoryOutcome::Interrupted;
            }
            recs.push(r);
        }
        check_two_level(&recs, 12);
    }
}
