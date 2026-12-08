//! Pilot S6: a new code version's calibration sample came back in two
//! workers. The model was fitted on the first one (9 runs with a cheap
//! parameter level) and the other 11 runs were only observed: a version in
//! the fit takes new runs in only through a refit, so the rest of the
//! version was predicted at the floors. `awaits_refit` tells the planner
//! to wait for that refit.

mod common;

use common::record;
use sls_predict::{FitOptions, PredictSettings, Predictor};
use sls_schema::history::HistoryRecord;

const MIB: u64 = 1 << 20;

fn run(i: u64, no_ts: &str, version: &str, first_seen: f64) -> HistoryRecord {
    let (wall, peak) = if no_ts == "yes" {
        (0.1, 4 * MIB)
    } else {
        (3.0 + (i % 3) as f64, (600 + 100 * (i % 4)) * MIB)
    };
    record(
        i,
        &[
            ("no_ts", no_ts),
            ("min", if i % 2 == 0 { "none" } else { "lookahead" }),
        ],
        Some(&format!("seed{}", i % 6)),
        version,
        first_seen,
        wall,
        peak,
    )
}

fn mem_q08_mib(p: &Predictor, r: &HistoryRecord) -> f64 {
    let m = p.model("r").expect("fitted").predict(r);
    (m.mem.mu + 0.8416 * m.mem.sd).exp() / MIB as f64
}

#[test]
fn a_sample_observed_after_the_fit_awaits_a_refit() {
    let cheap: Vec<HistoryRecord> = (0..9).map(|i| run(i, "yes", "v1", 1.0)).collect();
    let costly: Vec<HistoryRecord> = (9..20).map(|i| run(i, "no", "v1", 1.0)).collect();
    let mut p = Predictor::new(PredictSettings::default());
    // No model yet, but data: a fit is awaited.
    p.observe(&cheap);
    assert!(p.awaits_refit("r", "v1", None));
    p.fit_all(FitOptions::default());
    assert!(!p.awaits_refit("r", "v1", None));
    // The second part of the sample: the model does not take it in.
    p.observe(&costly);
    assert!(p.awaits_refit("r", "v1", None));
    assert!(!p.awaits_refit("r", "v2", None), "another version");
    assert!(!p.awaits_refit("other", "v1", None), "another rule");
    let probe = run(21, "no", "v1", 1.0);
    let stale = mem_q08_mib(&p, &probe);
    assert!(stale < 64.0, "the stale model predicts {stale} MiB");
    p.fit_all(FitOptions::default());
    assert!(!p.awaits_refit("r", "v1", None));
    let fresh = mem_q08_mib(&p, &probe);
    assert!(fresh > 500.0, "the refitted model predicts {fresh} MiB");
}

/// A young version (an older one exists) is calibrated by `observe` at
/// once: nothing to wait for.
#[test]
fn a_calibrated_young_version_needs_no_refit() {
    let old: Vec<HistoryRecord> = (0..60)
        .map(|i| run(i, if i % 2 == 0 { "yes" } else { "no" }, "v1", 1.0))
        .collect();
    let mut p = Predictor::new(PredictSettings::default());
    p.add_history(&old);
    p.fit_all(FitOptions::default());
    let new: Vec<HistoryRecord> = (100..120)
        .map(|i| run(i, if i % 2 == 0 { "yes" } else { "no" }, "v2", 2.0))
        .collect();
    p.observe(&new);
    assert!(!p.awaits_refit("r", "v2", None));
}
