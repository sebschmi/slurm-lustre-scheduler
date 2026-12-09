//! Sebastian (2026-12-08): a parameter value the fit never saw gets a wide
//! prior (`TAU2_UNSEEN_VALUE`, at least the block's own τ²), also for a
//! column that was constant over the fitted runs (pilot S6: `no_ts` was
//! `yes` in all 9 runs of the first fit). Seen values are unchanged.

mod common;

use common::{record, Rng};
use sls_predict::model::TAU2_UNSEEN_VALUE;
use sls_predict::{fit, FitOptions, HistoryData};
use sls_schema::history::HistoryRecord;

fn run(i: u64, a: &str, c: &str, rng: &mut Rng) -> HistoryRecord {
    let base = if a == "x" { 4.0 } else { 5.0 };
    record(
        i,
        &[("a", a), ("c", c)],
        Some(&format!("in{}", i % 5)),
        "v1",
        1.0,
        (base + 0.1 * rng.normal()).exp(),
        ((20.0 + 0.1 * rng.normal()).exp()) as u64,
    )
}

#[test]
fn unseen_values_get_a_wide_prior_and_seen_ones_do_not() {
    let mut rng = Rng(7);
    let recs: Vec<HistoryRecord> = (0..60)
        .map(|i| run(i, if i % 2 == 0 { "x" } else { "y" }, "k", &mut rng))
        .collect();
    let mut data = HistoryData::new("r");
    data.extend(&recs);
    let model = fit(&data, None, &FitOptions::default()).unwrap();
    let seen = model.predict(&run(100, "x", "k", &mut rng));
    let new_a = model.predict(&run(105, "z", "k", &mut rng));
    let new_c = model.predict(&run(110, "x", "other", &mut rng));
    let both = model.predict(&run(115, "z", "other", &mut rng));
    let var = |p: sls_predict::model::LogNormal| p.sd * p.sd;
    for (t, (s, a, c, b)) in [
        (0, (seen.time, new_a.time, new_c.time, both.time)),
        (1, (seen.mem, new_a.mem, new_c.mem, both.mem)),
    ] {
        let floor = TAU2_UNSEEN_VALUE[t];
        // Seen values: as before (no prior added), a narrow interval.
        assert!(var(s) < 0.2, "seen var {}", var(s));
        // An unseen value of a kept column: at least the floor (its block's
        // τ² is replaced by it).
        assert!(var(a) >= var(s) + floor - 0.05, "{} vs {}", var(a), var(s));
        // An unseen value of a constant column: + the floor, same median.
        assert!(
            (var(c) - var(s) - floor).abs() < 1e-9,
            "{} vs {}",
            var(c),
            var(s)
        );
        assert!((c.mu - s.mu).abs() < 1e-12);
        // Both: the two add up.
        assert!(var(b) >= var(a) + floor - 1e-9);
    }
    // The memory limit (q 0.8) of an unseen value is well above the seen
    // one's: exp(0.84 * (sqrt(1 + v) - sqrt(v))) ≈ 2x here.
    let q = |p: sls_predict::model::LogNormal| p.quantile(0.8);
    assert!(q(new_c.mem) > 1.8 * q(seen.mem));
    assert!(new_c.time.quantile(0.99) > 20.0 * seen.time.quantile(0.99));
}

/// model.json keeps the watched columns: a restored model predicts the
/// same for unseen values.
#[test]
fn snapshot_keeps_the_watched_columns() {
    let mut rng = Rng(8);
    let recs: Vec<HistoryRecord> = (0..40)
        .map(|i| run(i, if i % 2 == 0 { "x" } else { "y" }, "k", &mut rng))
        .collect();
    let mut data = HistoryData::new("r");
    data.extend(&recs);
    let model = fit(&data, None, &FitOptions::default()).unwrap();
    let snap = model.to_snapshot("r", 1.0);
    let back = sls_predict::RuleModel::from_snapshot(&snap).unwrap();
    for q in [run(50, "x", "other", &mut rng), run(51, "z", "k", &mut rng)] {
        assert_eq!(back.predict(&q), model.predict(&q));
    }
}
