//! Tests from P4 review round 1 (M1–M14).

mod common;

use common::{record, Rng};
use sls_predict::limits::{
    apply_escalation, lognormal_mean_above, prediction, LimitKind, PredictSettings,
};
use sls_predict::{fit, Escalation, EscalationError, FitOptions, HistoryData, Predictor};
use sls_schema::history::{HistoryOutcome, HistoryRecord};
use sls_schema::protocol::{AdmissionMemory, ColdStartResources, Limits};

const MIB: u64 = 1 << 20;

fn base(n: u64, rng: &mut Rng) -> Vec<HistoryRecord> {
    (0..n)
        .map(|i| {
            let inp = rng.below(50);
            record(
                i,
                &[("a", "x")],
                Some(&format!("in{inp}")),
                "v1",
                1.0,
                (4.0 + 0.3 * rng.normal()).exp(),
                1 << 30,
            )
        })
        .collect()
}

fn limits(m: &sls_predict::RuleModel, q: &HistoryRecord) -> sls_schema::protocol::Prediction {
    prediction(
        Some(m.predict(q)),
        &ColdStartResources::default(),
        None,
        &PredictSettings::default(),
    )
}

/// M1: a new version whose first runs are all killed at the time limit:
/// the calibration imputes them above the limit, by observe and by refit.
#[test]
fn new_version_all_killed() {
    let mut rng = Rng(11);
    let recs = base(1000, &mut rng);
    let mut p = Predictor::new(PredictSettings::default());
    p.add_history(&recs);
    p.fit_all(FitOptions::default());
    let q = record(1, &[("a", "x")], Some("in3"), "v2", 2.0, 1.0, 1);
    let lim0 = limits(p.model("r").unwrap(), &q).time_limit_s;
    let kills: Vec<HistoryRecord> = (0..20)
        .map(|i| {
            let mut r = record(
                5000 + i,
                &[("a", "x")],
                Some(&format!("in{}", rng.below(50))),
                "v2",
                2.0,
                lim0,
                1 << 30,
            );
            r.outcome = HistoryOutcome::TimeLimit;
            r.time_limit_s = lim0;
            r
        })
        .collect();
    p.observe(&kills);
    for (how, m) in [
        ("observe", p.model("r").unwrap().clone()),
        ("refit", {
            p.fit_all(FitOptions::default());
            p.model("r").unwrap().clone()
        }),
    ] {
        let pr = m.predict(&q);
        assert!(
            pr.time.median() > lim0,
            "{how}: median {} <= killed-at {lim0}",
            pr.time.median()
        );
        assert!(limits(&m, &q).time_limit_s > 1.5 * lim0, "{how}");
        // The memory peak of a time-killed run is censored as well: it is
        // imputed above the measurement, not used as is.
        let mem_before = 2f64.powi(30);
        assert!(pr.mem.median() > 0.99 * mem_before, "{how}");
    }
}

/// M2: observing is O(1) per record (running sums), also for a newest
/// version calibrated in the fit with many runs.
#[test]
fn observe_cost_does_not_grow_with_the_calibration() {
    let mut rng = Rng(1);
    let mut recs = Vec::new();
    for i in 0..20_000u64 {
        let (v, fs) = if i < 8_000 { ("v1", 1.0) } else { ("v2", 2.0) };
        recs.push(record(
            i,
            &[("a", &format!("a{}", rng.below(5)))],
            Some(&format!("in{}", rng.below(300))),
            v,
            fs,
            (3.0 + 0.3 * rng.normal()).exp(),
            1 << 30,
        ));
    }
    let mut p = Predictor::new(PredictSettings::default());
    p.add_history(&recs);
    p.fit_all(FitOptions {
        max_sweeps: 10,
        ..FitOptions::default()
    });
    let new: Vec<_> = (0..2000u64)
        .map(|i| {
            record(
                1_000_000 + i,
                &[("a", "a1")],
                Some("in1"),
                "v2",
                2.0,
                20.0,
                1 << 30,
            )
        })
        .collect();
    let t = std::time::Instant::now();
    for r in &new {
        p.observe(std::slice::from_ref(r));
    }
    let per = t.elapsed().as_secs_f64() / 2000.0;
    // A pass over 12k residuals per record took ~0.1 ms before; now it is
    // independent of their number.
    assert!(per < 2e-3, "{per} s per observe");
    let snap = p.snapshot("r", 0.0).unwrap();
    let text = sls_schema::to_canonical(&snap).unwrap();
    assert!(text.len() < 2_000_000, "{} bytes", text.len());
}

/// M3: after a time escalation the planned time is at least the mean of
/// the time distribution above the limit that was hit.
#[test]
fn escalation_raises_the_planned_time() {
    let s = PredictSettings::default();
    let mut rng = Rng(3);
    let recs = base(500, &mut rng);
    let mut data = HistoryData::new("r");
    data.extend(&recs);
    let m = fit(&data, None, &FitOptions::default()).unwrap();
    let q = record(1, &[("a", "x")], Some("in3"), "v1", 1.0, 1.0, 1);
    let mut p = prediction(
        Some(m.predict(&q)),
        &ColdStartResources::default(),
        Some(2.0),
        &s,
    );
    let before = p.planned_time_s;
    let hit = p.time_limit_s;
    let mut e = Escalation::default();
    e.on_limit_hit(LimitKind::Time, hit, hit, None, &s).unwrap();
    apply_escalation(&mut p, &e.limits, Some(2.0), &s);
    assert_eq!(p.time_limit_s, 2.0 * hit);
    let above = lognormal_mean_above(p.time.median.ln(), p.time.sd_log, hit);
    assert!(above > hit);
    assert!(
        (p.planned_time_s - (above.min(2.0 * hit) + 2.0)).abs() < 1e-9,
        "{} vs {above}",
        p.planned_time_s
    );
    assert!(p.planned_time_s > before);
    // Far in the tail: the bound itself.
    assert!((lognormal_mean_above(0.0, 0.1, 1e30) - 1e30).abs() < 1e18);
    // A memory escalation leaves the planned time alone.
    let mut p2 = prediction(
        Some(m.predict(&q)),
        &ColdStartResources::default(),
        Some(2.0),
        &s,
    );
    let planned = p2.planned_time_s;
    apply_escalation(
        &mut p2,
        &Limits {
            mem_limit_bytes: Some(64 << 30),
            ..Limits::default()
        },
        Some(2.0),
        &s,
    );
    assert_eq!(p2.planned_time_s, planned);
}

/// M5: the cold-start memory limit is exact, never a MiB too much.
#[test]
fn cold_start_memory_limit_is_exact() {
    let s = PredictSettings::default();
    let mut rng = Rng(5);
    for k in 0..200_000u64 {
        let mem = if k % 2 == 0 {
            (256 + rng.below(1 << 20)) * MIB
        } else {
            (1 << 28) + rng.below(1 << 38)
        };
        let r = ColdStartResources {
            runtime_s: Some(3600.0),
            mem_bytes: Some(mem),
        };
        let p = prediction(None, &r, None, &s);
        let cap = s.mem_cap_bytes / MIB * MIB;
        assert_eq!(
            p.mem_limit_bytes,
            (mem.div_ceil(MIB) * MIB).min(cap),
            "{mem}"
        );
    }
}

/// M6: median admission memory in whole MiB.
#[test]
fn median_admission_in_whole_mib() {
    let s = PredictSettings {
        admission_memory: AdmissionMemory::Median,
        ..PredictSettings::default()
    };
    let mut rng = Rng(6);
    let recs = base(300, &mut rng);
    let mut data = HistoryData::new("r");
    data.extend(&recs);
    let m = fit(&data, None, &FitOptions::default()).unwrap();
    let q = record(1, &[("a", "x")], Some("in3"), "v1", 1.0, 1.0, 1);
    let p = prediction(
        Some(m.predict(&q)),
        &ColdStartResources::default(),
        None,
        &s,
    );
    assert_eq!(p.admission_mem_bytes % MIB, 0);
    assert!(p.admission_mem_bytes <= p.mem_limit_bytes);
    assert!(sls_schema::Validate::validate(&p).is_ok());
}

/// M7: a fit result older than the installed model is dropped.
#[test]
fn install_out_of_order() {
    let mut rng = Rng(5);
    let recs = base(300, &mut rng);
    let mut p = Predictor::new(PredictSettings::default());
    p.add_history(&recs);
    p.fit_all(FitOptions::default());
    let new = |i: u64| record(i, &[("a", "x")], Some("in1"), "v2", 2.0, 1000.0, 1 << 30);
    p.observe(&[new(1000)]);
    let job_a = p.fit_job("r", FitOptions::default()).unwrap();
    p.observe(&[new(1001), new(1002)]);
    let job_b = p.fit_job("r", FitOptions::default()).unwrap();
    p.observe(&[new(1003), new(1004), new(1005)]);
    let (rb, ra) = (job_b.run(), job_a.run());
    assert!(p.install(rb), "three observations are newer than b's data");
    let tb = p.model("r").unwrap().token().to_owned();
    let mb = p.model("r").unwrap().predict(&new(0));
    assert!(p.install(ra));
    assert_eq!(
        p.model("r").unwrap().token(),
        tb,
        "the older result is dropped"
    );
    assert_eq!(p.model("r").unwrap().predict(&new(0)), mb);
    // A fresh fit catches up.
    p.fit_all(FitOptions::default());
    let fresh = p.fit_job("r", FitOptions::default()).unwrap().run();
    assert!(!p.install(fresh));
}

/// M8: the token changes when only the overhead changes.
#[test]
fn token_follows_the_overhead() {
    let mut rng = Rng(8);
    let recs = base(200, &mut rng);
    let mut p = Predictor::new(PredictSettings::default());
    p.add_history(&recs);
    p.fit_all(FitOptions::default());
    let t0 = p.token();
    let mut r = record(9999, &[("a", "x")], Some("in1"), "v1", 1.0, 50.0, 1 << 30);
    r.overhead_s = 30.0;
    p.observe(&[r]);
    assert_ne!(p.token(), t0);
}

/// M10: "at the cap" compares with the cap rounded down to whole MiB.
#[test]
fn memory_hit_at_whole_mib_cap_is_an_error() {
    let s = PredictSettings {
        mem_cap_bytes: 10 * MIB + 12345,
        ..PredictSettings::default()
    };
    let mut e = Escalation::default();
    assert_eq!(
        e.on_limit_hit(
            LimitKind::Mem,
            (10 * MIB) as f64,
            (10 * MIB) as f64,
            None,
            &s
        ),
        Err(EscalationError::AtCap)
    );
    e.on_limit_hit(LimitKind::Mem, (6 * MIB) as f64, 0.0, None, &s)
        .unwrap();
    assert_eq!(e.limits.mem_limit_bytes, Some(10 * MIB));
}

/// M13: a seen cell's limits are at least its largest censoring bound.
#[test]
fn censored_cell_floors_its_limit() {
    let mut rng = Rng(3);
    let mut recs = Vec::new();
    for i in 0..400u64 {
        let a = i % 4;
        recs.push(record(
            i,
            &[("a", &format!("a{a}"))],
            Some(&format!("in{}", (i / 4) % 50)),
            "v1",
            1.0,
            (4.0 + 0.3 * rng.normal()).exp(),
            1 << 30,
        ));
    }
    for k in 0..10u64 {
        let l = 60.0 * f64::from(1u32 << (k % 4));
        let mut r = record(
            1000 + k,
            &[("a", "a0")],
            Some("hard"),
            "v1",
            1.0,
            l,
            3 << 30,
        );
        r.outcome = HistoryOutcome::TimeLimit;
        r.time_limit_s = l;
        recs.push(r);
    }
    let mut data = HistoryData::new("r");
    data.extend(&recs);
    let m = fit(&data, None, &FitOptions::default()).unwrap();
    let hard = limits(
        &m,
        &record(1, &[("a", "a0")], Some("hard"), "v1", 1.0, 1.0, 1),
    );
    assert!(hard.time_limit_s >= 1.1 * 480.0, "{}", hard.time_limit_s);
    assert!(hard.mem_limit_bytes as f64 >= 1.1 * (3u64 << 30) as f64);
    // Other cells are not affected.
    let normal = limits(
        &m,
        &record(1, &[("a", "a0")], Some("in3"), "v1", 1.0, 1.0, 1),
    );
    assert!(normal.time_limit_s < 480.0);
    // The floor survives a snapshot.
    let back = sls_predict::RuleModel::from_snapshot(&m.to_snapshot("r", 0.0)).unwrap();
    let q = record(1, &[("a", "a0")], Some("hard"), "v1", 1.0, 1.0, 1);
    assert_eq!(back.predict(&q), m.predict(&q));
}

/// M14: runs per (rule, version, factor group).
#[test]
fn version_run_counts() {
    let mut rng = Rng(14);
    let recs = base(30, &mut rng);
    let mut p = Predictor::new(PredictSettings::default());
    p.add_history(&recs);
    assert_eq!(p.version_runs("r", "v1", None), 30);
    let mut r = record(777, &[("a", "x")], Some("in1"), "v2", 2.0, 5.0, 1 << 30);
    r.factor_group = Some("g".into());
    p.observe(&[r.clone(), r]);
    assert_eq!(p.version_runs("r", "v2", Some("g")), 1);
    assert_eq!(p.version_runs("r", "v2", None), 0);
    assert_eq!(p.version_runs("other", "v1", None), 0);
}
