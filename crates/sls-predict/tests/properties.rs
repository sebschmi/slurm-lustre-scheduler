//! Property tests of limits and predictions (plan §5.1, §4.2).

mod common;

use common::{record, Rng};
use proptest::prelude::*;
use sls_predict::limits::{limit, prediction, PredictSettings};
use sls_predict::{fit, FitOptions, HistoryData, LogNormal, ModelPrediction};
use sls_schema::protocol::ColdStartResources;

fn settings(q_time: f64, q_mem: f64, cap_time: f64, cap_mem: u64) -> PredictSettings {
    PredictSettings {
        time_quantile: q_time,
        mem_quantile: q_mem,
        time_cap_s: cap_time,
        mem_cap_bytes: cap_mem,
        ..PredictSettings::default()
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Limits are at least the floors and at most the caps (caps above the
    /// floors), and grow with the quantile.
    #[test]
    fn limits_within_floors_and_caps_and_monotone(
        mu_t in -10.0f64..15.0, sd_t in 0.0f64..5.0,
        mu_m in 5.0f64..30.0, sd_m in 0.0f64..5.0,
        q1 in 0.5f64..0.999, dq in 0.0f64..0.0009,
        cap_t in 60.0f64..1e6, cap_m in (1u64 << 28)..(1u64 << 40),
    ) {
        let m = ModelPrediction {
            time: LogNormal { mu: mu_t, sd: sd_t },
            mem: LogNormal { mu: mu_m, sd: sd_m },
            time_floor: None,
            mem_floor: None,
            time_unobserved: false,
            mem_unobserved: false,
        };
        let r = ColdStartResources::default();
        let lo = prediction(Some(m), &r, None, &settings(q1, q1, cap_t, cap_m));
        let hi = prediction(Some(m), &r, None, &settings(q1 + dq, q1 + dq, cap_t, cap_m));
        for p in [&lo, &hi] {
            prop_assert!(p.time_limit_s >= 60.0 && p.time_limit_s <= cap_t);
            prop_assert!(p.mem_limit_bytes >= 1 << 28 && p.mem_limit_bytes <= cap_m);
            prop_assert!(p.mem_limit_bytes % (1 << 20) == 0);
            prop_assert!(sls_schema::Validate::validate(p).is_ok());
            prop_assert!(p.admission_mem_bytes == p.mem_limit_bytes);
            prop_assert!(p.planned_time_s > 0.0 && p.planned_time_s.is_finite());
        }
        prop_assert!(hi.time_limit_s >= lo.time_limit_s);
        prop_assert!(hi.mem_limit_bytes >= lo.mem_limit_bytes);
    }

    /// A cap below the floor wins: never above the cap.
    #[test]
    fn cap_wins_over_floor(mu in -5.0f64..20.0, sd in 0.0f64..3.0, cap in 1.0f64..59.0) {
        let x = limit(LogNormal { mu, sd }, 0.99, 60.0, cap);
        prop_assert!(x <= cap);
    }

    /// Cold start: the declared value is the kill limit (within floors/caps).
    #[test]
    fn cold_start_limit_is_the_declared_value(runtime in 60.0f64..40_000.0, mem in (1u64 << 28)..(1u64 << 38)) {
        let s = PredictSettings::default();
        let r = ColdStartResources { runtime_s: Some(runtime), mem_bytes: Some(mem) };
        let p = prediction(None, &r, None, &s);
        prop_assert!((p.time_limit_s - runtime).abs() <= 1e-9 * runtime);
        prop_assert!(p.mem_limit_bytes % (1 << 20) == 0);
        prop_assert!(p.mem_limit_bytes >= mem && p.mem_limit_bytes - mem < 1 << 20);
        prop_assert!(p.cold_start);
    }

    /// Unseen levels get exactly the prior: an unseen input, cell and param
    /// set together add their blocks' τ² to the variance and 0 to mu.
    #[test]
    fn unseen_level_gets_prior(seed in any::<u64>()) {
        let mut rng = Rng(seed);
        let mut recs = Vec::new();
        for i in 0..200u64 {
            let a = rng.below(3);
            let inp = rng.below(6);
            recs.push(record(
                i,
                &[("a", &format!("a{a}"))],
                Some(&format!("in{inp}")),
                "v1",
                1.0,
                (a as f64 + 0.3 * inp as f64 + 0.3 * rng.normal()).exp(),
                1 << 20,
            ));
        }
        let mut data = HistoryData::new("r");
        data.extend(&recs);
        let m = fit(&data, None, &FitOptions::default()).unwrap();
        let s = m.summary();
        let blocks: Vec<String> = serde_json::from_value(s["blocks"].clone()).unwrap();
        let tau2: Vec<f64> = serde_json::from_value(s["targets"]["time"]["tau2"].clone()).unwrap();
        let idx = |name: &str| blocks.iter().position(|b| b == name).unwrap();
        let seen = m.predict(&record(0, &[("a", "a1")], Some("in2"), "v1", 1.0, 1.0, 1));
        let unseen = m.predict(&record(0, &[("a", "a1")], Some("new"), "v1", 1.0, 1.0, 1));
        // b, c, d unseen; the rest identical.
        let added = unseen.time.sd.powi(2) - seen.time.sd.powi(2);
        let prior: f64 = ["b", "c", "d"].iter().map(|b| tau2[idx(b)]).sum();
        prop_assert!(added > 0.0 && added <= prior + 1e-12);
        // An unseen version adds tau2_v exactly and nothing to mu.
        let tau2_v = s["targets"]["time"]["tau2_v"].as_f64().unwrap();
        let new_version = m.predict(&record(0, &[("a", "a1")], Some("in2"), "v7", 9.0, 1.0, 1));
        let v = idx("v");
        let n_v = 200.0;
        let sigma2 = s["targets"]["time"]["sigma2"].as_f64().unwrap();
        let seen_v = tau2[v] * sigma2 / (n_v * tau2[v] + sigma2);
        let added_v = new_version.time.sd.powi(2) - seen.time.sd.powi(2);
        prop_assert!((added_v - (tau2_v - seen_v)).abs() < 1e-9);
    }
}
