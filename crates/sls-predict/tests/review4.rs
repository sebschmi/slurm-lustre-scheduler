//! Tests from P4 review round 4.

mod common;

use common::{record, Rng};
use sls_predict::limits::{prediction, PredictSettings};
use sls_predict::{fit, FitOptions, HistoryData, RuleModel};
use sls_schema::history::{HistoryOutcome, HistoryRecord};
use sls_schema::protocol::ColdStartResources;

/// A rule whose runs so far were all OOM kills below their own limit has
/// no memory observation: its memory is predicted as a cold start, its
/// time still from the model; also after a snapshot without the mark.
#[test]
fn unobserved_memory_target_uses_the_cold_start() {
    let mut rng = Rng(2);
    let recs: Vec<HistoryRecord> = (0..40u64)
        .map(|i| {
            let mut r = record(
                i,
                &[("a", "x")],
                Some(&format!("in{}", i % 5)),
                "v1",
                1.0,
                (5.0 + 0.2 * rng.normal()).exp(),
                1 << 28,
            );
            r.outcome = HistoryOutcome::OomKilled;
            r.mem_limit_bytes = 4 << 30;
            r
        })
        .collect();
    let mut d = HistoryData::new("r");
    d.extend(&recs);
    let m = fit(&d, None, &FitOptions::default()).unwrap();
    let q = record(0, &[("a", "x")], Some("in1"), "v1", 1.0, 1.0, 1);
    let s = PredictSettings::default();
    let resources = ColdStartResources {
        runtime_s: Some(7200.0),
        mem_bytes: Some(3 << 30),
    };
    let check = |m: &RuleModel| {
        let mp = m.predict(&q);
        assert!(mp.mem_unobserved && !mp.time_unobserved);
        let p = prediction(Some(mp), &resources, None, &s);
        let cold = prediction(None, &resources, None, &s);
        assert_eq!(p.mem_limit_bytes, cold.mem_limit_bytes);
        assert_eq!(p.mem_limit_bytes, 3 << 30);
        assert_eq!(p.admission_mem_bytes, cold.admission_mem_bytes);
        assert_eq!(p.mem, cold.mem);
        // Time comes from the model (censored at ~150 s), not the 7200 s cold start.
        assert!(p.time_limit_s < 7200.0, "{}", p.time_limit_s);
        assert!(!p.cold_start);
    };
    check(&m);
    let mut snap = m.to_snapshot("r", 0.0);
    check(&RuleModel::from_snapshot(&snap).unwrap());
    // An older snapshot without the mark: inferred from the counts.
    for t in ["time", "mem"] {
        snap.model
            .get_mut(t)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove("empty");
    }
    check(&RuleModel::from_snapshot(&snap).unwrap());
}
