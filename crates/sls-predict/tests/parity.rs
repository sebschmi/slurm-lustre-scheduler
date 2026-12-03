//! Exact parity with the numpy reference model `tests/reference/model.py`
//! (plan §5.1 Validation): the same fixed number of sweeps (50) on fixtures
//! cut from the evaluation dataset; predictions within 1e-9 relative.
//! The fixtures are made by `tests/reference/make_fixtures.py`.

use std::path::PathBuf;

use serde_json::Value;
use sls_predict::{fit, FitOptions, HistoryData, RuleModel};
use sls_schema::history::{HistoryRecord, ModelSnapshot};
use sls_schema::jsonl::read_self_describing;

const TOLERANCE: f64 = 1e-9;

fn fixture_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/reference/fixtures")
        .join(name)
}

fn records(name: &str, file: &str) -> Vec<HistoryRecord> {
    let bytes = std::fs::read(fixture_dir(name).join(file)).unwrap();
    let read = read_self_describing::<HistoryRecord>(&bytes);
    assert!(read.errors.is_empty());
    assert!(read.torn.is_empty());
    read.lines
}

/// |got − want| ≤ 1e-9 · max(|want|, scale).
fn close(what: &str, got: f64, want: f64, scale: f64) {
    let err = (got - want).abs() / scale.max(want.abs());
    assert!(err <= TOLERANCE, "{what}: {got} vs {want} (rel {err:e})");
}

fn fitted(name: &str) -> (RuleModel, Value) {
    let expected: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_dir(name).join("expected.json")).unwrap(),
    )
    .unwrap();
    let recs = records(name, "records.jsonl");
    let mut data = HistoryData::new(recs[0].rule.clone());
    data.extend(&recs);
    let sweeps = expected["sweeps"].as_u64().unwrap() as u32;
    let model = fit(&data, None, &FitOptions::fixed(sweeps)).unwrap();
    (model, expected)
}

fn check_internals(name: &str, model: &RuleModel, expected: &Value) {
    let got = model.summary();
    let want = &expected["internals"];
    assert_eq!(got["columns"], want["columns"], "{name}: kept columns");
    assert_eq!(got["blocks"], want["blocks"], "{name}: blocks");
    close(
        "overhead",
        got["overhead_mean"].as_f64().unwrap(),
        want["overhead_mean"].as_f64().unwrap(),
        1.0,
    );
    for t in ["time", "mem"] {
        let (g, w) = (&got["targets"][t], &want["targets"][t]);
        assert_eq!(g["sweeps"], w["sweeps"]);
        for key in ["mu", "sigma2", "tau2_v"] {
            close(
                &format!("{name} {t} {key}"),
                g[key].as_f64().unwrap(),
                w[key].as_f64().unwrap(),
                1.0,
            );
        }
        let (gt, wt) = (g["tau2"].as_array().unwrap(), w["tau2"].as_array().unwrap());
        assert_eq!(gt.len(), wt.len());
        for (b, (x, y)) in gt.iter().zip(wt).enumerate() {
            close(
                &format!("{name} {t} tau2[{b}] {}", want["blocks"][b]),
                x.as_f64().unwrap(),
                y.as_f64().unwrap(),
                1e-3,
            );
        }
    }
}

fn check_predictions(name: &str, model: &RuleModel, expected: &Value) {
    let queries = records(name, "queries.jsonl");
    let preds = expected["predictions"].as_array().unwrap();
    assert_eq!(queries.len(), preds.len());
    let q = [
        expected["q_time"].as_f64().unwrap(),
        expected["q_mem"].as_f64().unwrap(),
    ];
    for (i, (query, want)) in queries.iter().zip(preds).enumerate() {
        let got = model.predict(query);
        for (k, (t, p)) in [("time", got.time), ("mem", got.mem)]
            .into_iter()
            .enumerate()
        {
            let w = &want[t];
            let what = |s: &str| format!("{name} query {i} {t} {s}");
            close(&what("mu"), p.mu, w["mu"].as_f64().unwrap(), 1.0);
            close(&what("sd"), p.sd, w["sd"].as_f64().unwrap(), 0.0);
            close(
                &what("median"),
                p.median(),
                w["median"].as_f64().unwrap(),
                0.0,
            );
            close(&what("mean"), p.mean(), w["mean"].as_f64().unwrap(), 0.0);
            close(
                &what("quantile"),
                p.quantile(q[k]),
                w["quantile"].as_f64().unwrap(),
                0.0,
            );
        }
    }
}

fn parity(name: &str) {
    let (mut model, expected) = fitted(name);
    check_internals(name, &model, &expected);
    let observed = records(name, "observed.jsonl");
    model.observe(&observed);
    check_predictions(name, &model, &expected);
    // model.json round trip: the restored model predicts exactly the same.
    let snap = model.to_snapshot("tsalign", 1.0);
    let text = sls_schema::to_canonical(&snap).unwrap();
    let back: ModelSnapshot = sls_schema::parse_enveloped(&text).unwrap();
    let restored = RuleModel::from_snapshot(&back).unwrap();
    assert_eq!(restored.token(), model.token());
    for q in records(name, "queries.jsonl") {
        assert_eq!(restored.predict(&q), model.predict(&q));
    }
}

#[test]
fn parity_with_reference_model_versions() {
    parity("versions");
}

#[test]
fn parity_with_reference_model_no_input() {
    parity("no_input");
}

#[test]
fn parity_with_reference_model_columns() {
    parity("columns");
}
