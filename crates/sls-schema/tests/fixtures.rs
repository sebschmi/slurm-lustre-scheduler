//! Golden fixtures in `schemas/fixtures/`: every valid fixture is accepted
//! and re-serializes to the same bytes (canonical form); every invalid
//! fixture is refused with the error kind named by its directory. The
//! Python mirror runs the same checks (tests/python/test_formats.py).

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use sls_schema::batch::{Batch, TaskKind};
use sls_schema::check::check_bytes;
use sls_schema::history::{dedup_history, HistoryRecord};
use sls_schema::index::{open_runs, ActiveLine, Liveness, RunIndexHeader, RunIndexLine};
use sls_schema::jsonl::{append_line, read_self_describing, read_with_header, to_line};
use sls_schema::manifest::{ManifestHeader, ManifestLine, ManifestSummary, Outcome};
use sls_schema::protocol::{HelloReply, HelloRequest, PlanReply, PlanRequest};
use sls_schema::{parse_enveloped, ErrorKind, Format, RunId, TaskId, Validate};

/// The canonical text of a valid value.
fn to_canonical<T: serde::Serialize + Validate>(value: &T) -> String {
    sls_schema::to_canonical(value).unwrap()
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../schemas/fixtures")
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no fixtures in {}", dir.display());
    files
}

fn read(name: &str) -> Vec<u8> {
    fs::read(fixtures().join(name)).unwrap()
}

/// The format a fixture is named after: `<format>[--<what>].<ext>`.
fn named_format(path: &Path) -> Option<Format> {
    let stem = path.file_stem()?.to_str()?;
    let name = stem.split("--").next()?;
    Format::from_name(name)
}

#[test]
fn valid_fixtures_are_accepted_and_canonical() {
    for path in files(&fixtures().join("valid")) {
        let bytes = fs::read(&path).unwrap();
        let summary = check_bytes(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(
            Some(summary.format),
            named_format(&path),
            "{}",
            path.display()
        );
        let text = String::from_utf8(bytes).unwrap();
        let originals: Vec<&str> = text
            .split('\n')
            .enumerate()
            .filter(|(i, line)| !line.trim().is_empty() && !summary.torn.contains(&(i + 1)))
            .map(|(_, line)| line)
            .collect();
        assert_eq!(
            summary.canonical,
            originals,
            "{}: not in canonical form",
            path.display()
        );
    }
}

#[test]
fn invalid_fixtures_are_refused_with_their_kind() {
    let mut count = 0;
    for kind in [
        ErrorKind::Json,
        ErrorKind::Format,
        ErrorKind::Version,
        ErrorKind::Schema,
        ErrorKind::Semantic,
    ] {
        for path in files(&fixtures().join("invalid").join(kind.name())) {
            let bytes = fs::read(&path).unwrap();
            match check_bytes(&bytes) {
                Ok(summary) => panic!("{} was accepted: {summary:?}", path.display()),
                Err(e) => assert_eq!(e.kind, kind, "{}: {e}", path.display()),
            }
            count += 1;
        }
    }
    assert!(count >= 40, "only {count} invalid fixtures");
}

#[test]
fn reject_unknown_version() {
    let e = check_bytes(&read("invalid/version/sls-batch--version-2.json")).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Version);
    assert!(
        e.message.contains("sls-batch version 2 is not supported"),
        "{e}"
    );
    let e = check_bytes(&read("invalid/version/sls-manifest--version-2.jsonl")).unwrap_err();
    assert_eq!((e.kind, e.line), (ErrorKind::Version, Some(1)));
    // A later self-describing line with another version.
    let e = check_bytes(&read(
        "invalid/version/sls-active--second-line-version-2.jsonl",
    ))
    .unwrap_err();
    assert_eq!((e.kind, e.line), (ErrorKind::Version, Some(2)));
    // The typed parser refuses it too.
    let text = String::from_utf8(read("valid/sls-batch.json")).unwrap();
    let e = parse_enveloped::<Batch>(&text.replace("\"version\":1", "\"version\":2")).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Version);
}

#[test]
fn batch_round_trip() {
    let text = String::from_utf8(read("valid/sls-batch.json")).unwrap();
    let batch: Batch = parse_enveloped(&text).unwrap();
    assert_eq!(to_canonical(&batch) + "\n", text);
    assert_eq!(batch.worker.walltime_s, 2700.0);
    let ordered: Vec<&str> = batch
        .tasks_in_order()
        .iter()
        .map(|t| t.task_id.as_str())
        .collect();
    assert_eq!(ordered, ["7-2", "12-1"]);
    assert_eq!(batch.tasks[1].kind, TaskKind::Fallback);
    assert!(batch.tasks[0].outputs[1].is_directory);
    let again: Batch = parse_enveloped(&to_canonical(&batch)).unwrap();
    assert_eq!(again, batch);

    let text = String::from_utf8(read("valid/sls-batch--script-file.json")).unwrap();
    let batch: Batch = parse_enveloped(&text).unwrap();
    assert!(batch.tasks[0].args.is_none() && batch.tasks[0].script_file.is_some());
    assert!(batch.worker.memory_events_path.is_some());
}

fn manifest(name: &str) -> sls_schema::jsonl::JsonlWithHeader<ManifestHeader, ManifestLine> {
    read_with_header::<ManifestHeader, ManifestLine>(&read(name)).unwrap()
}

#[test]
fn manifest_last_line_wins() {
    let m = manifest("valid/sls-manifest--last-line-wins.jsonl");
    let summary = ManifestSummary::from_lines(&m.lines);
    let last = &summary.tasks[&TaskId::new(12, 1)];
    assert!(matches!(
        last,
        ManifestLine::Finished {
            outcome: Outcome::Interrupted,
            ..
        }
    ));
    assert!(summary.worker_done.is_some());

    let m = manifest("valid/sls-manifest.jsonl");
    let summary = ManifestSummary::from_lines(&m.lines);
    assert_eq!(summary.tasks.len(), 4);
    assert!(matches!(
        summary.tasks[&TaskId::new(7, 2)],
        ManifestLine::Finished {
            outcome: Outcome::Ok,
            ..
        }
    ));
    assert!(matches!(
        summary.tasks[&TaskId::new(13, 1)],
        ManifestLine::NotStarted { .. }
    ));
}

#[test]
fn manifest_torn_last_line_ignored() {
    let m = manifest("valid/sls-manifest--torn-last-line.jsonl");
    assert!(m.header.is_some());
    assert_eq!(m.lines.len(), 2);
    assert_eq!(m.torn, vec![4]);
    let summary = ManifestSummary::from_lines(&m.lines);
    assert!(matches!(
        summary.tasks[&TaskId::new(12, 1)],
        ManifestLine::Started { .. }
    ));
    assert!(summary.worker_done.is_none());

    // A complete line without its newline is torn too (its write did not
    // finish), and a file with only a torn line has no header.
    let mut bytes = read("valid/sls-manifest.jsonl");
    bytes.pop();
    let m = read_with_header::<ManifestHeader, ManifestLine>(&bytes).unwrap();
    assert_eq!((m.lines.len(), m.torn.clone()), (6, vec![8]));
    let m = read_with_header::<ManifestHeader, ManifestLine>(b"{\"format\":\"sls-man").unwrap();
    assert_eq!((m.header, m.torn), (None, vec![1]));
    let m = read_with_header::<ManifestHeader, ManifestLine>(b"").unwrap();
    assert_eq!((m.header, m.torn.len()), (None, 0));
}

#[test]
fn torn_line_in_the_middle_is_skipped() {
    // A dead run's torn line, then a recovering run's appended line.
    let bytes = read("valid/sls-run-index--torn-then-appended.jsonl");
    let index = read_with_header::<RunIndexHeader, RunIndexLine>(&bytes).unwrap();
    assert_eq!(index.torn, vec![3]);
    assert_eq!(index.lines.len(), 2);
    assert!(matches!(
        &index.lines[1],
        RunIndexLine::Ended {
            recovered_by: Some(_),
            ..
        }
    ));
}

#[test]
fn append_line_repairs_a_torn_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("active.jsonl");
    let run: RunId = "20261201T143005Z-0123456789abcdef".parse().unwrap();
    let line = |event: &str, at: f64| -> ActiveLine {
        serde_json::from_value(serde_json::json!({
            "format": "sls-active", "version": 1, "event": event, "run_id": run, "at": at
        }))
        .unwrap()
    };
    let open = || {
        fs::OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(&path)
            .unwrap()
    };
    append_line(&open(), &line("start", 1.0)).unwrap();
    // A crashed writer leaves half a line.
    let torn = to_line(&line("start", 2.0)).unwrap();
    open().write_all(&torn[..20]).unwrap();
    append_line(&open(), &line("end", 3.0)).unwrap();
    let bytes = fs::read(&path).unwrap();
    assert!(bytes.ends_with(b"\n"));
    let read = read_self_describing::<ActiveLine>(&bytes);
    assert_eq!(read.torn, vec![2]);
    assert_eq!(read.lines, vec![line("start", 1.0), line("end", 3.0)]);
    assert!(open_runs(&read.lines).is_empty());
}

#[test]
fn index_round_trip() {
    let bytes = read("valid/sls-run-index.jsonl");
    let index = read_with_header::<RunIndexHeader, RunIndexLine>(&bytes).unwrap();
    assert_eq!(index.lines.len(), 15);
    let mut text = to_canonical(index.header.as_ref().unwrap()) + "\n";
    for line in &index.lines {
        text += &(to_canonical(line) + "\n");
    }
    assert_eq!(text.as_bytes(), bytes.as_slice());
    let active = read_self_describing::<ActiveLine>(&read("valid/sls-active.jsonl"));
    assert_eq!(
        open_runs(&active.lines),
        vec!["20261201T143005Z-0123456789abcdef"
            .parse::<RunId>()
            .unwrap()]
    );
    assert!(check_bytes(&read("valid/sls-tasks.json")).is_ok());
}

#[test]
fn index_header_has_liveness_mode() {
    let bytes = read("valid/sls-run-index.jsonl");
    let index = read_with_header::<RunIndexHeader, RunIndexLine>(&bytes).unwrap();
    assert_eq!(index.header.unwrap().liveness, Liveness::Flock);
    let bytes = read("valid/sls-run-index--torn-then-appended.jsonl");
    let index = read_with_header::<RunIndexHeader, RunIndexLine>(&bytes).unwrap();
    assert_eq!(index.header.unwrap().liveness, Liveness::Heartbeat);
    // The mode is required.
    let text = String::from_utf8(read("valid/sls-run-index.jsonl")).unwrap();
    let header = text
        .lines()
        .next()
        .unwrap()
        .replace(",\"liveness\":\"flock\"", "");
    let e = parse_enveloped::<RunIndexHeader>(&header).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Schema);
    assert!(e.message.contains("liveness"), "{e}");
}

#[test]
fn history_record_round_trip() {
    let bytes = read("valid/sls-history.jsonl");
    let records = read_self_describing::<HistoryRecord>(&bytes).lines;
    assert_eq!(records.len(), 3);
    let text: String = records.iter().map(|r| to_canonical(r) + "\n").collect();
    assert_eq!(text.as_bytes(), bytes.as_slice());
    assert_eq!(records[0].wildcards[0], ("cost".into(), "linear".into()));
    assert!(records[1].outcome.is_censored());
    for name in ["valid/sls-history-compacted.json", "valid/sls-model.json"] {
        assert!(check_bytes(&read(name)).is_ok(), "{name}");
    }
}

#[test]
fn history_dedup_key() {
    let bytes = read("valid/sls-history.jsonl");
    let records = read_self_describing::<HistoryRecord>(&bytes).lines;
    let unique = dedup_history(records.clone());
    assert_eq!(unique.len(), 2);
    assert_eq!(unique[0], records[0]);
    // The key is (run_id, worker, task_id): another task id is another record.
    let mut other = records[0].clone();
    other.task_id = TaskId::new(12, 2);
    assert_eq!(dedup_history([records[0].clone(), other]).len(), 2);
}

#[test]
fn protocol_messages_round_trip() {
    let bytes = read("valid/sls-plan-request.jsonl");
    let requests = read_with_header::<HelloRequest, PlanRequest>(&bytes)
        .unwrap()
        .strict()
        .unwrap();
    let hello = requests.header.unwrap();
    assert_eq!(hello.id, 0);
    let ids: Vec<u64> = requests.lines.iter().map(PlanRequest::id).collect();
    assert_eq!(ids, (1..=13).collect::<Vec<_>>());
    let mut text = to_canonical(&hello) + "\n";
    text += &requests
        .lines
        .iter()
        .map(|r| to_canonical(r) + "\n")
        .collect::<String>();
    assert_eq!(text.as_bytes(), bytes.as_slice());
    let PlanRequest::Add { tasks, .. } = &requests.lines[0] else {
        panic!("not add")
    };
    // T11: replay carries the state.
    assert_eq!(tasks[1].state, sls_schema::protocol::HeldState::Submitting);
    assert!(matches!(
        &requests.lines[9],
        PlanRequest::Collected { task_ids, .. } if task_ids.len() == 2
    ));

    let bytes = read("valid/sls-plan-reply.jsonl");
    let replies = read_with_header::<HelloReply, PlanReply>(&bytes)
        .unwrap()
        .strict()
        .unwrap();
    let hello = replies.header.unwrap();
    let mut text = to_canonical(&hello) + "\n";
    text += &replies
        .lines
        .iter()
        .map(|r| to_canonical(r) + "\n")
        .collect::<String>();
    assert_eq!(text.as_bytes(), bytes.as_slice());
    // U7: pack replies carry the admission values per worker.
    let PlanReply::Pack { workers, .. } = &replies.lines[3] else {
        panic!("not pack")
    };
    assert_eq!(
        (workers[0].admission_cores, workers[0].admission_mem_bytes),
        (3, 5_368_709_120)
    );
    assert_eq!(replies.lines[8].id(), None);
}

#[test]
fn plan_streams_start_with_hello_only() {
    // A first line that is not hello is a format error, even with an
    // envelope; a later hello is not a request line.
    for (name, kind) in [
        (
            "invalid/format/sls-plan-request--enveloped-add-first.jsonl",
            ErrorKind::Format,
        ),
        (
            "invalid/format/sls-plan-reply--enveloped-ack-first.jsonl",
            ErrorKind::Format,
        ),
        (
            "invalid/format/sls-plan-request--add-first.jsonl",
            ErrorKind::Format,
        ),
        (
            "invalid/schema/sls-plan-request--hello-as-event.jsonl",
            ErrorKind::Schema,
        ),
        (
            "invalid/schema/sls-plan-reply--hello-as-event.jsonl",
            ErrorKind::Schema,
        ),
    ] {
        let e = check_bytes(&read(name)).unwrap_err();
        assert_eq!(e.kind, kind, "{name}: {e}");
    }
    let e = check_bytes(&read(
        "invalid/format/sls-plan-request--enveloped-add-first.jsonl",
    ))
    .unwrap_err();
    assert!(e.message.contains("must be hello"), "{e}");
}

#[test]
fn kill_limits_are_whole_mib() {
    let text = String::from_utf8(read("valid/sls-batch--rounded-limit.json")).unwrap();
    let batch: Batch = parse_enveloped(&text).unwrap();
    assert_eq!(batch.tasks[1].mem_limit_bytes, 1002 << 20);
    let e = check_bytes(&read("invalid/semantic/sls-batch--limit-not-mib.json")).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Semantic);
    assert!(
        e.message
            .contains("mem_limit_bytes must be a whole number of MiB"),
        "{e}"
    );
}

/// Floats are written by Rust's shortest round-trip formatter; the Python
/// mirror reproduces it from `schemas/fixtures/floats.txt`.
#[test]
fn float_formatting_fixture() {
    let text = fs::read_to_string(fixtures().join("floats.txt")).unwrap();
    for line in text.lines() {
        let value: f64 = line.parse().unwrap();
        assert_eq!(serde_json::to_string(&value).unwrap(), line);
    }
}

fn manifest_text() -> String {
    String::from_utf8(read("valid/sls-manifest.jsonl")).unwrap()
}

#[test]
fn invalid_lines_are_reported_and_skipped() {
    // One bad event line (unknown event) in the middle of a manifest.
    let mut lines: Vec<String> = manifest_text().lines().map(str::to_owned).collect();
    lines.insert(3, r#"{"event":"paused","task_id":"7-2","at":1.0}"#.into());
    let bytes = (lines.join("\n") + "\n").into_bytes();
    let m = read_with_header::<ManifestHeader, ManifestLine>(&bytes).unwrap();
    assert!(m.header.is_some());
    assert_eq!(m.lines.len(), 7, "the other lines are still read");
    assert_eq!(m.errors.len(), 1);
    assert_eq!(
        (m.errors[0].kind, m.errors[0].line),
        (ErrorKind::Schema, Some(4))
    );
    let e = m.strict().unwrap_err();
    assert_eq!(e.line, Some(4));
    // Self-describing files: one line with an unknown version.
    let text = String::from_utf8(read("valid/sls-active.jsonl")).unwrap();
    let text = text.replacen("\"version\":1", "\"version\":2", 1);
    let read = read_self_describing::<ActiveLine>(text.as_bytes());
    assert_eq!(read.lines.len(), 2);
    assert_eq!(
        (read.errors[0].kind, read.errors[0].line),
        (ErrorKind::Version, Some(1))
    );
    // A header that is JSON but invalid still fails the whole read.
    let bad_header = manifest_text().replacen("\"version\":1", "\"version\":2", 1);
    let e = read_with_header::<ManifestHeader, ManifestLine>(bad_header.as_bytes()).unwrap_err();
    assert_eq!((e.kind, e.line), (ErrorKind::Version, Some(1)));
}

#[test]
fn torn_header() {
    let text = manifest_text();
    let (header, rest) = text.split_once('\n').unwrap();
    // The header write was torn, then (impossible for one writer, but
    // possible after a foreign append) more lines follow.
    let bytes = format!("{}\n{rest}", &header[..30]).into_bytes();
    let m = read_with_header::<ManifestHeader, ManifestLine>(&bytes).unwrap();
    assert_eq!(m.header, None);
    assert_eq!(m.torn, vec![1]);
    assert_eq!(m.lines.len(), 7);
    assert_eq!(m.errors.len(), 1);
    assert_eq!(
        (m.errors[0].kind, m.errors[0].line),
        (ErrorKind::Format, Some(1))
    );
    assert!(m.errors[0].message.contains("header line is torn"));
    // Only a torn header (the worker died while writing it): no error.
    let m = read_with_header::<ManifestHeader, ManifestLine>(&header.as_bytes()[..30]).unwrap();
    assert_eq!((m.header, m.torn, m.errors), (None, vec![1], vec![]));
    let m =
        read_with_header::<ManifestHeader, ManifestLine>(format!("{}\n", &header[..30]).as_bytes())
            .unwrap();
    assert_eq!((m.header, m.torn, m.errors), (None, vec![1], vec![]));
    // `check` cannot detect the format of such a file and says why.
    let e = check_bytes(&bytes).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Json);
    assert!(e.message.contains("torn header"), "{e}");
}

fn open_append(path: &Path) -> fs::File {
    fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)
        .unwrap()
}

#[test]
fn writers_validate() {
    let text = String::from_utf8(read("valid/sls-batch.json")).unwrap();
    let mut batch: Batch = parse_enveloped(&text).unwrap();
    batch.tasks[0].threads = 0;
    let e = sls_schema::to_canonical(&batch).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Semantic);
    assert!(to_line(&batch).is_err());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.jsonl");
    let bytes = read("valid/sls-history.jsonl");
    let mut record = read_self_describing::<HistoryRecord>(&bytes).lines[0].clone();
    record.attempt = 0;
    let e = append_line(&open_append(&path), &record).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!(fs::read(&path).unwrap(), b"");
}

#[test]
fn append_line_checks_its_preconditions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("active.jsonl");
    let record =
        read_self_describing::<ActiveLine>(&read("valid/sls-active.jsonl")).lines[0].clone();
    let write_only = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path)
        .unwrap();
    let e = append_line(&write_only, &record).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
    let no_append = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let e = append_line(&no_append, &record).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
    append_line(&open_append(&path), &record).unwrap();
}

#[test]
fn concurrent_appenders_do_not_interleave() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.jsonl");
    let bytes = read("valid/sls-history.jsonl");
    let template = read_self_describing::<HistoryRecord>(&bytes).lines[0].clone();
    let (writers, per_writer) = (8u64, 200u64);
    std::thread::scope(|scope| {
        for w in 0..writers {
            let (path, template) = (&path, &template);
            scope.spawn(move || {
                // Each writer has its own open file description, like a
                // separate process.
                let file = open_append(path);
                for i in 0..per_writer {
                    let mut record = template.clone();
                    record.task_id = TaskId::new(w * 1000 + i, 1);
                    append_line(&file, &record).unwrap();
                }
            });
        }
    });
    let read = read_self_describing::<HistoryRecord>(&fs::read(&path).unwrap());
    assert_eq!((read.torn.len(), read.errors.len()), (0, 0));
    assert_eq!(read.lines.len() as u64, writers * per_writer);
    assert_eq!(dedup_history(read.lines).len() as u64, writers * per_writer);
}

#[test]
fn args_null_with_script_file_is_accepted() {
    let text = String::from_utf8(read("valid/sls-batch--script-file.json")).unwrap();
    let with_null = text.replace("\"script_file\":", "\"args\":null,\"script_file\":");
    let batch: Batch = parse_enveloped(&with_null).unwrap();
    assert_eq!(to_canonical(&batch) + "\n", text);
}
