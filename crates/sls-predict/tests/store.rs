//! History store (plan §5.3), import-history and the multi-rule predictor.

mod common;

use std::fs;
use std::io::Write;

use common::{record, run_id, Rng};
use sls_predict::import::{records_from_csv, write_imported};
use sls_predict::store::{
    compact, read_pointer, read_rule_history, run_file_name, COMPACTED_POINTER,
};
use sls_predict::{FitOptions, PredictSettings, Predictor};
use sls_schema::history::HistoryRecord;
use sls_schema::jsonl::to_line;
use sls_schema::protocol::{ColdStartResources, Features};
use sls_schema::{RunId, TaskId, WorkerName};

fn write_records(path: &std::path::Path, records: &[HistoryRecord], torn_tail: bool) {
    let mut f = fs::File::create(path).unwrap();
    for r in records {
        f.write_all(&to_line(r).unwrap()).unwrap();
    }
    if torn_tail {
        f.write_all(b"{\"format\":\"sls-hist").unwrap();
    }
}

fn of_run(r: &HistoryRecord, run: &RunId, task: u64) -> HistoryRecord {
    let mut r = r.clone();
    r.run_id = run.clone();
    r.worker = WorkerName::new(run, 0);
    r.task_id = TaskId::new(task, 1);
    r
}

#[test]
fn reading_is_tolerant_and_deduplicates() {
    let dir = tempfile::tempdir().unwrap();
    let run_a = RunId::from_parts(1_800_000_000, 1);
    let run_b = RunId::from_parts(1_800_000_100, 2);
    let missing = RunId::from_parts(1_800_000_200, 3);
    let base = record(1, &[("a", "x")], None, "v1", 1.0, 2.0, 1 << 20);
    let a: Vec<_> = (0..3).map(|i| of_run(&base, &run_a, i)).collect();
    let b: Vec<_> = (0..2).map(|i| of_run(&base, &run_b, i)).collect();
    write_records(&dir.path().join(run_file_name(&run_a)), &a, true);
    write_records(&dir.path().join(run_file_name(&run_b)), &b, false);
    // run_b's records are also in a compacted file (as after a crash
    // between rename and unlink): read once.
    let writer = RunId::from_parts(1_800_000_300, 4);
    sls_predict::store::add_compacted_file(dir.path(), "r", "compacted-x", &b, &writer, 9.0)
        .unwrap();
    let (records, report) = read_rule_history(dir.path(), &[run_a.clone(), run_b, missing]);
    assert_eq!(records.len(), 5);
    assert_eq!(report.files, 3);
    assert_eq!(report.missing, 1);
    assert_eq!(report.torn_lines, 1);
    assert_eq!(report.duplicates, 2);
    assert!(report.bad_files.is_empty());
    // Run files first: their records come before the compacted ones.
    assert_eq!(records[0].run_id, run_a);
}

#[test]
fn compaction_merges_drops_old_versions_and_obsolete() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let runs: Vec<RunId> = (0..4)
        .map(|i| RunId::from_parts(1_800_000_000 + i, i))
        .collect();
    // Four versions, one run each.
    for (i, run) in runs.iter().enumerate() {
        let r = record(
            0,
            &[("a", "x")],
            None,
            &format!("v{i}"),
            i as f64,
            2.0,
            1 << 20,
        );
        write_records(
            &d.join(run_file_name(run)),
            &[of_run(&r, run, 0), of_run(&r, run, 1)],
            false,
        );
    }
    let w1 = RunId::from_parts(1_900_000_000, 9);
    let rep = compact(d, "r", &runs[..2], &w1, 10.0).unwrap();
    assert_eq!(rep.records, 4);
    let first = rep.written.clone().unwrap();
    assert!(!d.join(run_file_name(&runs[0])).exists());
    let p = read_pointer(d).unwrap().unwrap();
    assert_eq!(p.files, vec![first.clone()]);
    assert!(p.obsolete.is_empty());
    // Second compaction: 4 versions → the 3 newest are kept; the first
    // compacted file is obsolete but still there.
    let w2 = RunId::from_parts(1_900_000_100, 10);
    let rep = compact(d, "r", &runs[2..], &w2, 20.0).unwrap();
    assert_eq!(rep.dropped_old_versions, 2);
    assert_eq!(rep.records, 6);
    let p = read_pointer(d).unwrap().unwrap();
    assert_eq!(p.obsolete, vec![first.clone()]);
    assert!(d.join(&first).exists());
    let (records, _) = read_rule_history(d, &[]);
    assert_eq!(records.len(), 6);
    assert!(records.iter().all(|r| r.version_hash != "v0"));
    // Third compaction (nothing new but a run ended without records):
    // the obsolete file is deleted now.
    let w3 = RunId::from_parts(1_900_000_200, 11);
    let rep = compact(d, "r", &[RunId::from_parts(1_800_000_009, 99)], &w3, 30.0).unwrap();
    assert!(rep.deleted.contains(&first));
    assert!(!d.join(&first).exists());
    assert!(d.join(COMPACTED_POINTER).exists());
    assert_eq!(read_rule_history(d, &[]).0.len(), 6);
    // No ended run: nothing happens.
    assert_eq!(compact(d, "r", &[], &w3, 40.0).unwrap().written, None);
}

#[test]
fn import_history_round_trip() {
    let csv = "rule,version_hash,version_first_seen,input_key,factor_group,wall_s,peak_rss_bytes,outcome,wildcard:k,wildcard:method,param:mode,threads\n\
               align,v1,100,in1,astar,2.5,1048576,ok,3,astar,fast,2\n\
               align,v1,100,in2,,7.0,2097152,time_limit,4,chain,fast,1\n\
               count,v9,50,,,0.1,4096,,,,,\n";
    let run = run_id();
    let records = records_from_csv(csv.as_bytes(), &run, 1000.0).unwrap();
    assert_eq!(records.len(), 3);
    assert_eq!(
        records[0].wildcards,
        vec![("k".into(), "3".into()), ("method".into(), "astar".into())]
    );
    assert_eq!(records[0].params, vec![("mode".into(), "fast".into())]);
    assert_eq!(records[0].threads, 2);
    assert_eq!(records[1].factor_group, None);
    assert_eq!(
        records[1].outcome,
        sls_schema::history::HistoryOutcome::TimeLimit
    );
    let dir = tempfile::tempdir().unwrap();
    let written = write_imported(dir.path(), &records, &run, 1000.0).unwrap();
    assert_eq!(written.len(), 2);
    let (back, report) = read_rule_history(&dir.path().join("align"), &[]);
    assert_eq!(report.files, 1);
    assert_eq!(back, records[..2].to_vec());
    // A second import adds a file next to the first.
    let run2 = RunId::from_parts(1_800_000_500, 5);
    let more = records_from_csv(csv.as_bytes(), &run2, 2000.0).unwrap();
    write_imported(dir.path(), &more, &run2, 2000.0).unwrap();
    assert_eq!(read_rule_history(&dir.path().join("align"), &[]).0.len(), 4);
    // Errors name the row.
    let bad = "rule,version_hash,wall_s,peak_rss_bytes\nalign,v1,abc,1\n";
    let e = records_from_csv(bad.as_bytes(), &run, 0.0).unwrap_err();
    assert_eq!(e.row, 1);
    let bad = "rule,version_hash,wall_s,peak_rss_bytes,colour\n";
    assert_eq!(
        records_from_csv(bad.as_bytes(), &run, 0.0).unwrap_err().row,
        0
    );
    let bad = "rule,version_hash,wall_s,peak_rss_bytes\n../x,v1,1,1\n";
    assert!(records_from_csv(bad.as_bytes(), &run, 0.0).is_err());
}

fn features(r: &HistoryRecord) -> Features {
    Features {
        rule: r.rule.clone(),
        version_hash: r.version_hash.clone(),
        version_first_seen: r.version_first_seen,
        factor_group: r.factor_group.clone(),
        wildcards: r.wildcards.clone(),
        params: r.params.clone(),
        threads: r.threads,
        input_key: r.input_key.clone(),
        resources: ColdStartResources::default(),
        constraint: None,
    }
}

#[test]
fn predictor_background_fit_and_observe() {
    let mut rng = Rng(21);
    let recs: Vec<HistoryRecord> = (0..300)
        .map(|i| {
            let a = rng.below(3);
            record(
                i,
                &[("a", &format!("a{a}"))],
                None,
                "v1",
                1.0,
                (2.0 + a as f64 + 0.2 * rng.normal()).exp(),
                1 << 22,
            )
        })
        .collect();
    let mut p = Predictor::new(PredictSettings::default());
    let q = features(&recs[0]);
    assert!(p.predict(&q).cold_start);
    assert_eq!(p.add_history(&recs)["r"], 300);
    p.fit_all(FitOptions::default());
    let warm = p.predict(&q);
    assert!(!warm.cold_start);
    let token = p.token();
    // A background fit while new records arrive.
    let job = p.fit_job("r", FitOptions::default()).unwrap();
    let handle = std::thread::spawn(move || job.run());
    let new: Vec<HistoryRecord> = (0..30)
        .map(|i| {
            let mut r = record(1000 + i, &[("a", "a0")], None, "v2", 2.0, 1.0, 1 << 22);
            r.wall_s = (2.0 - 1.0 + 0.2 * rng.normal()).exp();
            r
        })
        .collect();
    assert_eq!(p.observe(&new), vec!["r".to_owned()]);
    assert_ne!(p.token(), token);
    let calibrated = p.model("r").unwrap().predict(&new[0]).time.mu;
    let stale = p.install(handle.join().unwrap());
    assert!(stale, "data changed during the fit");
    // The observed records were replayed onto the installed model.
    let replayed = p.model("r").unwrap().predict(&new[0]).time.mu;
    assert!(
        (replayed - calibrated).abs() < 0.05,
        "{replayed} vs {calibrated}"
    );
    // A refit includes them; the snapshot restores the model.
    p.fit_all(FitOptions::default());
    let snap = p.snapshot("r", 3.0).unwrap();
    let mut p2 = Predictor::new(PredictSettings::default());
    p2.load_snapshot(&snap).unwrap();
    assert_eq!(p2.predict(&q), p.predict(&q));
    assert_eq!(p2.token(), p.token());
}

#[test]
fn compaction_carries_unreadable_lines_over() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let run = RunId::from_parts(1_800_000_000, 7);
    let r = record(0, &[("a", "x")], None, "v1", 1.0, 2.0, 1 << 20);
    write_records(&d.join(run_file_name(&run)), &[of_run(&r, &run, 0)], false);
    // A line of a future format version: valid JSON, not readable here.
    let future = br#"{"format":"sls-history","version":99,"whatever":1}"#;
    let mut f = fs::OpenOptions::new()
        .append(true)
        .open(d.join(run_file_name(&run)))
        .unwrap();
    f.write_all(future).unwrap();
    f.write_all(b"\n").unwrap();
    drop(f);
    let (records, report) = read_rule_history(d, std::slice::from_ref(&run));
    assert_eq!(records.len(), 1);
    assert_eq!(report.bad_lines.len(), 1);
    let w = RunId::from_parts(1_900_000_000, 1);
    let rep = compact(d, "r", &[run], &w, 1.0).unwrap();
    assert_eq!(rep.carried_lines, 1);
    // Twice compacted, still exactly one copy.
    let w2 = RunId::from_parts(1_900_000_100, 2);
    compact(d, "r", &[RunId::from_parts(1_800_000_009, 9)], &w2, 2.0).unwrap();
    let p = read_pointer(d).unwrap().unwrap();
    let text = fs::read(d.join(&p.files[0])).unwrap();
    let count = text.windows(future.len()).filter(|w| *w == future).count();
    assert_eq!(count, 1);
    assert_eq!(read_rule_history(d, &[]).0.len(), 1);
}

#[test]
fn import_refuses_undated_versions_and_skips_repeated_data() {
    let run = run_id();
    let undated = "rule,version_hash,wall_s,peak_rss_bytes\nalign,v1,1,1024\nalign,v2,2,1024\n";
    let e = records_from_csv(undated.as_bytes(), &run, 0.0).unwrap_err();
    assert!(e.message.contains("version_first_seen"), "{e}");
    // One version without a date is fine.
    let one = "rule,version_hash,wall_s,peak_rss_bytes\nalign,v1,1,1024\nalign,v1,2,1024\n";
    assert_eq!(
        records_from_csv(one.as_bytes(), &run, 0.0).unwrap().len(),
        2
    );
    // The same data (same content hash in the run id) is imported once.
    let hash = sls_predict::import::content_hash([one.as_bytes()]);
    let dir = tempfile::tempdir().unwrap();
    let run1 = RunId::from_parts(1_800_000_000, hash);
    let recs = records_from_csv(one.as_bytes(), &run1, 0.0).unwrap();
    let w = write_imported(dir.path(), &recs, &run1, 0.0).unwrap();
    assert!(w[0].1.is_some());
    let run2 = RunId::from_parts(1_800_009_999, hash);
    let recs = records_from_csv(one.as_bytes(), &run2, 0.0).unwrap();
    let w = write_imported(dir.path(), &recs, &run2, 0.0).unwrap();
    assert_eq!(w[0].1, None);
    assert_eq!(read_rule_history(&dir.path().join("align"), &[]).0.len(), 2);
}

/// `plan --serve` reads the history and restores the snapshot off its main
/// thread: the prebuilt data and model are installed with the records
/// observed meanwhile (P5).
#[test]
fn history_and_snapshot_built_off_thread() {
    let mut rng = Rng(5);
    let recs: Vec<HistoryRecord> = (0..200)
        .map(|i| {
            let a = rng.below(2);
            record(
                i,
                &[("a", &format!("a{a}"))],
                None,
                "v1",
                1.0,
                (1.0 + a as f64 + 0.1 * rng.normal()).exp(),
                1 << 22,
            )
        })
        .collect();
    let mut reference = Predictor::new(PredictSettings::default());
    reference.add_history(&recs);
    reference.fit_all(FitOptions::default());
    let snap = reference.snapshot("r", 1.0).unwrap();

    let mut p = Predictor::new(PredictSettings::default());
    // Observed before the history arrives (one of them also in the history).
    let observed = vec![recs[0].clone(), {
        let mut r = record(500, &[("a", "a0")], None, "v1", 1.0, 3.0, 1 << 22);
        r.task_id = sls_schema::TaskId::new(500, 1);
        r
    }];
    p.observe(&observed);
    let model = sls_predict::RuleModel::from_snapshot(&snap).unwrap();
    assert!(p.install_snapshot_model("r", model.clone()));
    assert!(!p.predict(&features(&recs[0])).cold_start);
    // A second snapshot does not replace an installed model.
    assert!(!p.install_snapshot_model("r", model));
    let mut data = sls_predict::HistoryData::new("r");
    data.extend(&recs);
    assert_eq!(p.add_history_data(data), 199);
    assert_eq!(p.version_runs("r", "v1", None), 201);
    p.fit_all(FitOptions::default());
    let mut all = Predictor::new(PredictSettings::default());
    all.add_history(recs.iter().chain(&observed[1..]));
    all.fit_all(FitOptions::default());
    // The same data: the same fit (up to the convergence tolerance; this
    // one was warm-started from the snapshot).
    let (a, b) = (
        p.predict(&features(&recs[0])),
        all.predict(&features(&recs[0])),
    );
    assert!(
        (a.time.mean / b.time.mean - 1.0).abs() < 1e-4,
        "{a:?} vs {b:?}"
    );
    assert!(
        (a.mem.mean / b.mem.mean - 1.0).abs() < 1e-4,
        "{a:?} vs {b:?}"
    );
}

/// P1 H6: a compactor announces its new file in the pointer (under
/// `obsolete`) before writing it, so a crash cannot leak the file: the next
/// compaction deletes it and its temporary file.
#[test]
fn compaction_announces_its_file_and_cleans_up_after_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let run = RunId::from_parts(1_800_000_000, 1);
    let r = record(0, &[("a", "x")], None, "v1", 1.0, 2.0, 1 << 20);
    write_records(&d.join(run_file_name(&run)), &[of_run(&r, &run, 0)], false);
    let w = RunId::from_parts(1_900_000_000, 1);
    compact(d, "r", std::slice::from_ref(&run), &w, 1.0).unwrap();
    let good = read_pointer(d).unwrap().unwrap();
    // A crashed compactor: it announced `compacted-crash.jsonl`, wrote its
    // temporary file and maybe the file itself, then died.
    let crashed = "compacted-crash.jsonl".to_owned();
    let p = sls_schema::history::HistoryCompacted {
        obsolete: vec![crashed.clone()],
        ..good.clone()
    };
    fs::write(
        d.join(COMPACTED_POINTER),
        sls_schema::to_canonical(&p).unwrap(),
    )
    .unwrap();
    fs::write(d.join(&crashed), b"partial").unwrap();
    fs::write(d.join(format!(".{crashed}.tmp")), b"partial").unwrap();
    // Readers ignore it (not in `files`).
    assert_eq!(read_rule_history(d, &[]).0.len(), 1);
    // The next compaction (even without new data) deletes both.
    let w2 = RunId::from_parts(1_900_000_100, 2);
    let rep = compact(d, "r", std::slice::from_ref(&run), &w2, 2.0).unwrap();
    assert_eq!(rep.written, None);
    assert!(rep.deleted.contains(&crashed));
    assert!(!d.join(&crashed).exists());
    assert!(!d.join(format!(".{crashed}.tmp")).exists());
    let p = read_pointer(d).unwrap().unwrap();
    assert_eq!(p.files, good.files);
    assert!(p.obsolete.is_empty());
    assert_eq!(read_rule_history(d, &[]).0.len(), 1);
}

/// Every pointer a compaction writes names the file it is about to write
/// before the file exists (observed by stopping after the announcement).
#[test]
fn compaction_pointer_lists_new_file_first() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let run = RunId::from_parts(1_800_000_000, 1);
    let r = record(0, &[("a", "x")], None, "v1", 1.0, 2.0, 1 << 20);
    write_records(&d.join(run_file_name(&run)), &[of_run(&r, &run, 0)], false);
    // Make the write of the compacted file fail: its temporary file name is
    // a directory, so the announcement is the last thing that happens.
    let w = RunId::from_parts(1_900_000_000, 1);
    let name = format!("compacted-{w}.jsonl");
    fs::create_dir(d.join(format!(".{name}.tmp"))).unwrap();
    assert!(compact(d, "r", std::slice::from_ref(&run), &w, 1.0).is_err());
    let p = read_pointer(d).unwrap().unwrap();
    assert!(p.files.is_empty());
    assert_eq!(p.obsolete, vec![name.clone()]);
    // The run file is still there: nothing was lost.
    assert_eq!(read_rule_history(d, std::slice::from_ref(&run)).0.len(), 1);
    fs::remove_dir(d.join(format!(".{name}.tmp"))).unwrap();
    let w2 = RunId::from_parts(1_900_000_100, 2);
    let rep = compact(d, "r", std::slice::from_ref(&run), &w2, 2.0).unwrap();
    assert!(rep.written.is_some());
    assert_eq!(read_rule_history(d, &[]).0.len(), 1);
    assert!(!d.join(run_file_name(&run)).exists());
}

/// Without a run file of an ended run, compaction rewrites nothing (the
/// ended runs are every run that ever ended), but deletes the stale
/// `model.json` temporary files of ended runs.
#[test]
fn compaction_without_new_runs_only_cleans_up() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let run = RunId::from_parts(1_800_000_000, 1);
    let r = record(0, &[("a", "x")], None, "v1", 1.0, 2.0, 1 << 20);
    write_records(&d.join(run_file_name(&run)), &[of_run(&r, &run, 0)], false);
    let w = RunId::from_parts(1_900_000_000, 1);
    compact(d, "r", std::slice::from_ref(&run), &w, 1.0).unwrap();
    let before = fs::read(d.join(COMPACTED_POINTER)).unwrap();
    let stale = sls_predict::store::model_tmp_name(&run);
    fs::write(d.join(&stale), b"{").unwrap();
    let live = RunId::from_parts(1_800_000_500, 5);
    fs::write(d.join(sls_predict::store::model_tmp_name(&live)), b"{").unwrap();
    let w2 = RunId::from_parts(1_900_000_100, 2);
    let rep = compact(d, "r", std::slice::from_ref(&run), &w2, 2.0).unwrap();
    assert_eq!(rep.written, None);
    assert_eq!(rep.deleted, vec![stale.clone()]);
    assert!(!d.join(&stale).exists());
    // A run that has not ended keeps its temporary file.
    assert!(d.join(sls_predict::store::model_tmp_name(&live)).exists());
    assert_eq!(fs::read(d.join(COMPACTED_POINTER)).unwrap(), before);
}

/// P7R6-3: an import merges no run files, so the pointer keeps the time of
/// the last merging compaction (0 without one): compaction still looks at
/// the runs that ended before the import.
#[test]
fn import_keeps_the_time_of_the_last_merge() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let r = record(0, &[("a", "x")], None, "v1", 1.0, 2.0, 1 << 20);
    let w = RunId::from_parts(1_900_000_000, 1);
    sls_predict::store::add_compacted_file(d, "r", "imported-a", std::slice::from_ref(&r), &w, 5.0)
        .unwrap();
    assert_eq!(read_pointer(d).unwrap().unwrap().written_at, 0.0);
    let run = RunId::from_parts(1_800_000_000, 7);
    write_records(&d.join(run_file_name(&run)), &[of_run(&r, &run, 0)], false);
    compact(d, "r", std::slice::from_ref(&run), &w, 100.0).unwrap();
    assert_eq!(read_pointer(d).unwrap().unwrap().written_at, 100.0);
    sls_predict::store::add_compacted_file(d, "r", "imported-b", &[r], &w, 200.0).unwrap();
    assert_eq!(read_pointer(d).unwrap().unwrap().written_at, 100.0);
}
