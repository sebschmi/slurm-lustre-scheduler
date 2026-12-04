//! Findings of the turso pilot (#28).

mod common;

use common::record;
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
