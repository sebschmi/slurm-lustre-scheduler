//! Tests from P4 review round 2 (N1–N6, all-censored fits).

mod common;

use common::{record, Rng};
use sls_predict::import::{check_undated, history_versions, read_csv, write_imported};
use sls_predict::limits::{
    apply_escalation, lognormal_mean_above, prediction, LimitKind, PredictSettings,
};
use sls_predict::{fit, Escalation, FitOptions, HistoryData, Predictor, RuleModel};
use sls_schema::history::{HistoryOutcome, HistoryRecord};
use sls_schema::protocol::{ColdStartResources, Limits};
use sls_schema::RunId;

const GIB: f64 = (1u64 << 30) as f64;

fn limits(m: &RuleModel, q: &HistoryRecord) -> sls_schema::protocol::Prediction {
    prediction(
        Some(m.predict(q)),
        &ColdStartResources::default(),
        None,
        &PredictSettings::default(),
    )
}

fn fitted(recs: &[HistoryRecord]) -> RuleModel {
    let mut d = HistoryData::new("r");
    d.extend(recs);
    fit(&d, None, &FitOptions::default()).unwrap()
}

/// N1: a repeated cell run with its predicted memory limit; kills are
/// retried at 2x and succeed. Resolved kills must not ratchet the limit
/// above the 0.8 quantile.
#[test]
fn censored_floor_does_not_ratchet() {
    let mut rng = Rng(42);
    let m = (2.0 * GIB).ln();
    let q08 = (m + 0.8416 * 0.3).exp();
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
            (m + 0.3 * rng.normal()).exp() as u64,
        ));
        i += 1;
    }
    let q = record(0, &[("a", "x")], None, "v1", 1.0, 1.0, 1);
    let mut model = fitted(&recs);
    let mut kills = 0;
    for run in 0..300 {
        if run % 20 == 0 {
            model = fitted(&recs);
        }
        let lim = limits(&model, &q).mem_limit_bytes;
        let peak = (m + 0.3 * rng.normal()).exp() as u64;
        if peak > lim {
            kills += 1;
            let mut r = record(i, &[("a", "x")], None, "v1", 1.0, 50.0, lim);
            r.outcome = HistoryOutcome::MemLimit;
            r.mem_limit_bytes = lim;
            recs.push(r);
            i += 1;
        }
        recs.push(record(i, &[("a", "x")], None, "v1", 1.0, 100.0, peak));
        i += 1;
    }
    let lim = limits(&fitted(&recs), &q).mem_limit_bytes as f64;
    assert!(kills > 20);
    assert!(
        lim < 1.15 * q08,
        "limit {:.2} GiB vs q0.8 {:.2} GiB",
        lim / GIB,
        q08 / GIB
    );
    assert!(lim > 0.9 * q08);
    // An unresolved kill (no later run above it) still floors the cell.
    let mut r = record(i, &[("a", "x")], None, "v1", 1.0, 50.0, (8.0 * GIB) as u64);
    r.outcome = HistoryOutcome::MemLimit;
    r.mem_limit_bytes = (8.0 * GIB) as u64;
    recs.push(r);
    let lim = limits(&fitted(&recs), &q).mem_limit_bytes as f64;
    assert!(lim >= 1.1 * 8.0 * GIB - 1.0, "{}", lim / GIB);
}

/// N2: a kernel OOM kill below the run's own limit says nothing about its
/// memory; at or above the limit it is censored there.
#[test]
fn oom_killed_below_limit_is_no_memory_information() {
    let mut rng = Rng(1);
    let mut recs = Vec::new();
    for i in 0..200u64 {
        let peak = (GIB * (0.1 * rng.normal()).exp()) as u64;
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
    let q = record(0, &[("a", "x")], Some("in3"), "v1", 1.0, 1.0, 1);
    let before = fitted(&recs).predict(&q);
    let mut low = recs.clone();
    let mut r = record(1000, &[("a", "x")], Some("in3"), "v1", 1.0, 30.0, 1 << 29);
    r.outcome = HistoryOutcome::OomKilled;
    r.mem_limit_bytes = 8 << 30;
    low.push(r.clone());
    let m = fitted(&low);
    let after = m.predict(&q);
    assert!(
        (after.mem.mu - before.mem.mu).abs() < 0.02,
        "{} vs {}",
        after.mem.mu,
        before.mem.mu
    );
    assert_eq!(after.mem_floor, None);
    // Its time is censored at the wall time (it did not finish).
    assert!(after.time_floor.is_some());
    // At the limit: censored at the limit, which floors the cell.
    let mut high = recs.clone();
    r.peak_rss_bytes = 4 << 30;
    r.mem_limit_bytes = 4 << 30;
    high.push(r);
    let p = fitted(&high).predict(&q);
    assert!(p.mem_floor.unwrap() >= 1.1 * 4.0 * GIB - 1.0);
}

fn killed(i: u64, rng: &mut Rng, bound: f64) -> HistoryRecord {
    let mut r = record(
        i,
        &[("a", "x")],
        Some(&format!("in{}", rng.below(50))),
        "v2",
        2.0,
        bound,
        1 << 30,
    );
    r.outcome = HistoryOutcome::TimeLimit;
    r.time_limit_s = bound;
    r
}

/// N3: the calibration EM is iterated to convergence: the result does not
/// depend on how the runs were batched, the killed runs push the median
/// above their bound, and more kills push it further.
#[test]
fn calibration_em_converges() {
    let mut rng = Rng(11);
    let base: Vec<HistoryRecord> = (0..1000u64)
        .map(|i| {
            record(
                i,
                &[("a", "x")],
                Some(&format!("in{}", rng.below(50))),
                "v1",
                1.0,
                (4.0 + 0.3 * rng.normal()).exp(),
                1 << 30,
            )
        })
        .collect();
    let q = record(1, &[("a", "x")], Some("in3"), "v2", 2.0, 1.0, 1);
    let mut medians = Vec::new();
    for n in [5u64, 20, 100] {
        let kills: Vec<_> = (0..n).map(|k| killed(5000 + k, &mut rng, 150.0)).collect();
        let mut one = Predictor::new(PredictSettings::default());
        one.add_history(&base);
        one.fit_all(FitOptions::default());
        let mut split = one.clone();
        one.observe(&kills);
        for chunk in kills.chunks(3) {
            split.observe(chunk);
        }
        let a = one.model("r").unwrap().predict(&q);
        let b = split.model("r").unwrap().predict(&q);
        assert!((a.time.mu - b.time.mu).abs() < 1e-5 && (a.time.sd - b.time.sd).abs() < 1e-5);
        assert!(a.time.median() > 150.0);
        medians.push(a.time.median());
    }
    assert!(
        medians[0] < medians[1] && medians[1] < medians[2],
        "{medians:?}"
    );
}

/// N4: the planned time of a cell with an unresolved time kill is at least
/// E[T | T > bound].
#[test]
fn planned_time_respects_an_unresolved_time_kill() {
    let mut rng = Rng(4);
    let mut recs: Vec<HistoryRecord> = (0..300u64)
        .map(|i| {
            record(
                i,
                &[("a", "x")],
                Some(&format!("in{}", i % 30)),
                "v1",
                1.0,
                (4.0 + 0.3 * rng.normal()).exp(),
                1 << 30,
            )
        })
        .collect();
    let mut r = record(999, &[("a", "x")], Some("in3"), "v1", 1.0, 400.0, 1 << 30);
    r.outcome = HistoryOutcome::TimeLimit;
    r.time_limit_s = 400.0;
    recs.push(r);
    let m = fitted(&recs);
    let q = record(1, &[("a", "x")], Some("in3"), "v1", 1.0, 1.0, 1);
    let mp = m.predict(&q);
    let p = prediction(
        Some(mp),
        &ColdStartResources::default(),
        Some(0.0),
        &PredictSettings::default(),
    );
    let above = lognormal_mean_above(mp.time.mu, mp.time.sd, 400.0);
    assert!(
        p.planned_time_s >= above.min(p.time_limit_s) - 1e-9,
        "{} vs {above}",
        p.planned_time_s
    );
    assert!(p.planned_time_s > 400.0);
}

/// N5: the escalation carries the bound that was hit, and the planned time
/// uses it (here the escalated limit is capped, so escalated / 2 would be
/// wrong).
#[test]
fn escalation_carries_the_exceeded_bound() {
    let s = PredictSettings {
        time_cap_s: 1000.0,
        ..PredictSettings::default()
    };
    let mut e = Escalation::default();
    e.on_limit_hit(LimitKind::Time, 700.0, 705.0, None, &s)
        .unwrap();
    assert_eq!(e.limits.time_limit_s, Some(1000.0));
    assert_eq!(e.limits.time_exceeded_s, Some(705.0));
    e.on_limit_hit(LimitKind::Mem, 1.5 * GIB, 1.6 * GIB, None, &s)
        .unwrap();
    assert_eq!(e.limits.mem_exceeded_bytes, Some((1.6 * GIB).ceil() as u64));
    assert!(sls_schema::Validate::validate(&e.limits).is_ok());
    let m = sls_predict::ModelPrediction {
        time: sls_predict::LogNormal { mu: 4.0, sd: 0.3 },
        mem: sls_predict::LogNormal { mu: 20.0, sd: 0.3 },
        time_floor: None,
        mem_floor: None,
        time_unobserved: false,
        mem_unobserved: false,
    };
    let mut p = prediction(Some(m), &ColdStartResources::default(), Some(0.0), &s);
    apply_escalation(&mut p, &e.limits, Some(0.0), &s);
    let above = lognormal_mean_above(4.0, 0.3, 705.0);
    assert!((p.planned_time_s - above.min(1000.0)).abs() < 1e-9);
    // Without the field: a floor only (pilot S4), the planned time stays.
    let mut p = prediction(Some(m), &ColdStartResources::default(), Some(0.0), &s);
    let planned = p.planned_time_s;
    apply_escalation(
        &mut p,
        &Limits {
            time_limit_s: Some(1000.0),
            ..Limits::default()
        },
        Some(0.0),
        &s,
    );
    assert_eq!(p.planned_time_s, planned);
    assert_eq!(p.time_limit_s, 1000.0);
}

/// N6: the undated-version check sees the versions already in the history;
/// files are skipped one by one.
#[test]
fn import_checks_history_versions_and_skips_per_file() {
    let dir = tempfile::tempdir().unwrap();
    let dated = "rule,version_hash,version_first_seen,wall_s,peak_rss_bytes\nalign,v1,100,1,1024\n";
    let undated = "rule,version_hash,wall_s,peak_rss_bytes\nalign,v2,1,1024\n";
    let hash = |s: &str| sls_predict::import::content_hash([s.as_bytes()]);
    let run1 = RunId::from_parts(1_800_000_000, hash(dated));
    let (recs, u) = read_csv(dated.as_bytes(), &run1, 0.0).unwrap();
    assert!(u.is_empty());
    write_imported(dir.path(), &recs, &run1, 0.0).unwrap();
    let run2 = RunId::from_parts(1_800_000_100, hash(undated));
    let (recs2, u2) = read_csv(undated.as_bytes(), &run2, 0.0).unwrap();
    assert_eq!(u2.len(), 1);
    // Alone it would be fine, with the history it is not.
    assert!(check_undated(&recs2, &u2, &Default::default()).is_ok());
    let existing = history_versions(dir.path(), ["align".to_owned()]);
    assert!(check_undated(&recs2, &u2, &existing).is_err());
    // The dated file again (another time stamp): skipped; a new file is not.
    let run3 = RunId::from_parts(1_800_000_200, hash(dated));
    let (recs3, _) = read_csv(dated.as_bytes(), &run3, 0.0).unwrap();
    assert_eq!(
        write_imported(dir.path(), &recs3, &run3, 0.0).unwrap()[0].1,
        None
    );
    let other = "rule,version_hash,version_first_seen,wall_s,peak_rss_bytes\nalign,v1,100,2,1024\n";
    let run4 = RunId::from_parts(1_800_000_300, hash(other));
    let (recs4, _) = read_csv(other.as_bytes(), &run4, 0.0).unwrap();
    assert!(write_imported(dir.path(), &recs4, &run4, 0.0).unwrap()[0]
        .1
        .is_some());
}

/// All runs censored: the fit converges well within the sweep cap, so the
/// result does not depend on it; each run is imputed at most at 2x its bound.
#[test]
fn all_censored_fit_converges() {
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
    let m = fitted(&recs);
    for (sweeps, converged) in m.sweeps() {
        assert!(converged && sweeps < 200, "{sweeps}");
    }
    let mut d = HistoryData::new("r");
    d.extend(&recs);
    let capped = fit(
        &d,
        None,
        &FitOptions {
            max_sweeps: 1000,
            ..FitOptions::default()
        },
    )
    .unwrap();
    let q = record(1, &[("a", "x")], Some("in1"), "v1", 1.0, 1.0, 1);
    assert_eq!(capped.predict(&q), m.predict(&q));
    assert!((m.predict(&q).time.mu - (7200.0f64).ln()).abs() < 0.01);
}
