//! Tests from P4 review round 3 (O1–O5).

mod common;

use common::{record, Rng};
use sls_predict::limits::{prediction, PredictSettings};
use sls_predict::{fit, FitOptions, HistoryData, RuleModel};
use sls_schema::history::{HistoryOutcome, HistoryRecord};
use sls_schema::protocol::ColdStartResources;

const GIB: f64 = (1u64 << 30) as f64;

fn fitted(recs: &[HistoryRecord]) -> RuleModel {
    let mut d = HistoryData::new("r");
    d.extend(recs);
    fit(&d, None, &FitOptions::default()).unwrap()
}

fn mem_limit(m: &RuleModel, q: &HistoryRecord) -> f64 {
    prediction(
        Some(m.predict(q)),
        &ColdStartResources::default(),
        None,
        &PredictSettings::default(),
    )
    .mem_limit_bytes as f64
}

/// O1: retries are fresh draws (within-cell noise), so a retry may succeed
/// below the bound that killed the first attempt. Any later exact run
/// resolves the kill; the limit stays near the 0.8 quantile.
#[test]
fn ratchet_with_fresh_retries() {
    let sd = 0.3;
    let mut rng = Rng(42);
    let m = (2.0 * GIB).ln();
    let q08 = (m + 0.8416 * sd).exp();
    let mut recs: Vec<HistoryRecord> = Vec::new();
    let mut i = 0u64;
    for _ in 0..50 {
        recs.push(record(
            i,
            &[("a", "x")],
            None,
            "v1",
            1.0,
            100.0,
            (m + sd * rng.normal()).exp() as u64,
        ));
        i += 1;
    }
    let q = record(0, &[("a", "x")], None, "v1", 1.0, 1.0, 1);
    let mut model = fitted(&recs);
    let mut kills = 0;
    for run in 0..400 {
        if run % 20 == 0 {
            model = fitted(&recs);
        }
        let lim = mem_limit(&model, &q) as u64;
        let peak = (m + sd * rng.normal()).exp() as u64;
        if peak > lim {
            kills += 1;
            let mut r = record(i, &[("a", "x")], None, "v1", 1.0, 50.0, lim);
            r.outcome = HistoryOutcome::MemLimit;
            r.mem_limit_bytes = lim;
            recs.push(r);
            i += 1;
            let mut p2 = (m + sd * rng.normal()).exp() as u64;
            while p2 > 2 * lim {
                p2 = (m + sd * rng.normal()).exp() as u64;
            }
            recs.push(record(i, &[("a", "x")], None, "v1", 1.0, 100.0, p2));
        } else {
            recs.push(record(i, &[("a", "x")], None, "v1", 1.0, 100.0, peak));
        }
        i += 1;
    }
    let ratio = mem_limit(&fitted(&recs), &q) / q08;
    assert!(kills > 30, "{kills}");
    assert!((0.9..1.1).contains(&ratio), "limit / q0.8 = {ratio}");
}

/// O5: an exact run with the same `at` (an import without times) resolves
/// the kill too.
#[test]
fn equal_at_resolves_a_kill() {
    let mut rng = Rng(3);
    let mut recs = Vec::new();
    for i in 0..100u64 {
        let mut r = record(
            i,
            &[("a", "x")],
            None,
            "v1",
            1.0,
            100.0,
            (GIB * (0.3 * rng.normal()).exp()) as u64,
        );
        r.at = 1.8e9;
        recs.push(r);
    }
    let mut r = record(
        200,
        &[("a", "x")],
        None,
        "v1",
        1.0,
        50.0,
        (1.8 * GIB) as u64,
    );
    r.outcome = HistoryOutcome::MemLimit;
    r.mem_limit_bytes = (1.8 * GIB) as u64;
    r.at = 1.8e9;
    recs.push(r);
    let m = fitted(&recs);
    let q = record(0, &[("a", "x")], None, "v1", 1.0, 1.0, 1);
    assert_eq!(m.predict(&q).mem_floor, None);
}

/// O2/O3: OOM kills below the run's own limit are missing memory values:
/// the memory fit, its σ² and the limits do not depend on how many there are.
#[test]
fn oom_below_limit_is_missing() {
    let mut out = Vec::new();
    for k in [0u64, 50, 200] {
        let mut rng = Rng(1);
        let mut recs = Vec::new();
        for i in 0..200u64 {
            let peak = (GIB * (0.3 * rng.normal()).exp()) as u64;
            recs.push(record(
                i,
                &[("a", "x")],
                Some(&format!("in{}", i % 20)),
                "v1",
                1.0,
                100.0,
                peak,
            ));
        }
        for j in 0..k {
            let mut r = record(
                1000 + j,
                &[("a", "x")],
                Some(&format!("in{}", j % 20)),
                "v1",
                1.0,
                30.0,
                1 << 29,
            );
            r.outcome = HistoryOutcome::OomKilled;
            r.mem_limit_bytes = 8 << 30;
            recs.push(r);
        }
        let m = fitted(&recs);
        let q = record(0, &[("a", "x")], Some("in3"), "v1", 1.0, 1.0, 1);
        let p = m.predict(&q);
        out.push((p.mem.mu, p.mem.sd));
        // The snapshot keeps the per-target counts.
        let back = RuleModel::from_snapshot(&m.to_snapshot("r", 0.0)).unwrap();
        assert_eq!(back.predict(&q), m.predict(&q));
    }
    for (mu, sd) in &out[1..] {
        assert!(
            (mu - out[0].0).abs() < 1e-9 && (sd - out[0].1).abs() < 1e-9,
            "{out:?}"
        );
    }
}

/// O4: many all-censored cells and one exact run elsewhere: the fit
/// converges within the sweep cap and does not depend on it.
#[test]
fn censored_cells_with_one_exact_anchor_converge() {
    let mut recs = Vec::new();
    for i in 0..100u64 {
        let mut r = record(
            i,
            &[("a", "x")],
            Some(&format!("in{}", i % 10)),
            "v1",
            1.0,
            3600.0,
            1 << 30,
        );
        r.outcome = HistoryOutcome::TimeLimit;
        r.time_limit_s = 3600.0;
        recs.push(r);
    }
    recs.push(record(
        500,
        &[("a", "x")],
        Some("other"),
        "v1",
        1.0,
        100.0,
        1 << 30,
    ));
    let m = fitted(&recs);
    for (sweeps, converged) in m.sweeps() {
        assert!(converged && sweeps < 200, "{sweeps}");
    }
    let mut d = HistoryData::new("r");
    d.extend(&recs);
    let long = fit(
        &d,
        None,
        &FitOptions {
            max_sweeps: 2000,
            ..FitOptions::default()
        },
    )
    .unwrap();
    for inp in ["in1", "other", "new"] {
        let q = record(0, &[("a", "x")], Some(inp), "v1", 1.0, 1.0, 1);
        assert_eq!(long.predict(&q), m.predict(&q), "{inp}");
    }
    // The censored cells are imputed at most at 2x their bound.
    let q = record(0, &[("a", "x")], Some("in1"), "v1", 1.0, 1.0, 1);
    assert!(m.predict(&q).time.median() <= 7200.0 * 1.0001);
}
