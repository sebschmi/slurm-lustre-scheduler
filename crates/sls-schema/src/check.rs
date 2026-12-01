//! `slurm-lustre-scheduler check <file>`: detects the format of a file from
//! its envelope, validates it and summarizes it.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::batch::Batch;
use crate::common::{
    detect_format, parse_enveloped, to_canonical, Enveloped, Error, ErrorKind, Format, Layout, Line,
};
use crate::history::{dedup_history, HistoryCompacted, HistoryRecord, ModelSnapshot};
use crate::index::{open_runs, ActiveLine, Claim, RunIndexHeader, RunIndexLine, WorkerTasks};
use crate::jsonl::{read_self_describing, read_with_header, JsonlWithHeader};
use crate::manifest::{ManifestHeader, ManifestLine, ManifestSummary};
use crate::protocol::{PlanReply, PlanRequest};

/// The result of a successful check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    pub format: Format,
    /// Human-readable lines.
    pub lines: Vec<String>,
    /// The 1-based numbers of torn lines that were skipped (JSONL only).
    pub torn: Vec<usize>,
    /// The canonical JSON text of every parsed document or line, in file
    /// order (torn and blank lines left out).
    pub canonical: Vec<String>,
}

impl Summary {
    fn new(format: Format) -> Self {
        Summary {
            format,
            lines: Vec::new(),
            torn: Vec::new(),
            canonical: Vec::new(),
        }
    }
}

/// The canonical text of a value that was read (and so validated).
fn canon<T: serde::Serialize + crate::common::Validate>(value: &T) -> String {
    to_canonical(value).expect("values that were read are valid")
}

/// Detects the format of the file contents `bytes` and validates them
/// strictly: any invalid line makes the file invalid.
pub fn check_bytes(bytes: &[u8]) -> Result<Summary, Error> {
    let format = detect(bytes)?;
    match format.layout() {
        Layout::Document => {
            let text = std::str::from_utf8(bytes)
                .map_err(|e| Error::new(ErrorKind::Json, format!("not UTF-8: {e}")))?;
            check_document(format, text)
        }
        Layout::JsonlWithHeader | Layout::JsonlSelfDescribing => check_jsonl(format, bytes),
    }
}

/// The format named by the envelope of the whole file (a JSON document or a
/// one-line JSONL file), else by its first line.
fn detect(bytes: &[u8]) -> Result<Format, Error> {
    let whole = serde_json::from_slice::<serde_json::Value>(bytes);
    if let Ok(value) = &whole {
        return detect_format(value);
    }
    let first = bytes
        .split(|&b| b == b'\n')
        .find(|line| !crate::jsonl::is_blank(line));
    let Some(first) = first else {
        return Err(Error::new(ErrorKind::Json, "the file is empty"));
    };
    match serde_json::from_slice::<serde_json::Value>(first) {
        Ok(value) => {
            let format = detect_format(&value).map_err(|e| e.at_line(1))?;
            if format.layout() == Layout::Document {
                // A document with trailing data: report the whole-file error.
                let e = whole.expect_err("checked above");
                return Err(Error::new(ErrorKind::Json, e.to_string()));
            }
            Ok(format)
        }
        Err(_) => {
            let e = whole.expect_err("checked above");
            Err(Error::new(
                ErrorKind::Json,
                format!(
                    "cannot detect the format (the first line is not JSON; a torn header?): {e}"
                ),
            ))
        }
    }
}

fn check_document(format: Format, text: &str) -> Result<Summary, Error> {
    let mut summary = Summary::new(format);
    let line = match format {
        Format::Batch => {
            let batch: Batch = parse_enveloped(text)?;
            summary.canonical.push(canon(&batch));
            let w = &batch.worker;
            format!(
                "worker {}: {} tasks, {} cores ({} admitted), {} bytes ({} admitted), walltime {} s",
                w.name,
                batch.tasks.len(),
                w.cores,
                w.admission_cores,
                w.mem_bytes,
                w.admission_mem_bytes,
                w.walltime_s
            )
        }
        Format::Tasks => {
            let tasks: WorkerTasks = parse_enveloped(text)?;
            summary.canonical.push(canon(&tasks));
            format!("worker {}: {} tasks", tasks.worker, tasks.tasks.len())
        }
        Format::HistoryCompacted => {
            let c: HistoryCompacted = parse_enveloped(text)?;
            summary.canonical.push(canon(&c));
            format!(
                "rule {}: {} compacted files, written by {}",
                c.rule,
                c.files.len(),
                c.written_by
            )
        }
        Format::Claim => {
            let c: Claim = parse_enveloped(text)?;
            summary.canonical.push(canon(&c));
            format!(
                "{} claim on {:?} by {} (pid {} on {})",
                enum_name(&c.purpose),
                c.target,
                c.claimant,
                c.pid,
                c.host
            )
        }
        Format::Model => {
            let m: ModelSnapshot = parse_enveloped(text)?;
            summary.canonical.push(canon(&m));
            format!(
                "rule {}: {} records, token {:?}",
                m.rule, m.n_records, m.model_token
            )
        }
        _ => unreachable!("not a document format: {format}"),
    };
    summary.lines.push(line);
    Ok(summary)
}

fn counts<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for name in names {
        *counts.entry(name).or_default() += 1;
    }
    let mut text = String::new();
    for (i, (name, count)) in counts.iter().enumerate() {
        if i > 0 {
            text.push_str(", ");
        }
        let _ = write!(text, "{name} {count}");
    }
    if text.is_empty() {
        text.push_str("none");
    }
    text
}

/// The tag (`event`/`op`) of a line, for summaries.
fn tag<T: serde::Serialize>(line: &T, field: &str) -> String {
    serde_json::to_value(line)
        .ok()
        .and_then(|v| v.get(field).and_then(|t| t.as_str().map(str::to_owned)))
        .unwrap_or_default()
}

fn read_headed<H: Enveloped, L: Line>(
    summary: &mut Summary,
    bytes: &[u8],
) -> Result<Option<(H, Vec<L>)>, Error> {
    let JsonlWithHeader {
        header,
        lines,
        torn,
        ..
    } = read_with_header::<H, L>(bytes)?.strict()?;
    summary.torn = torn;
    if let Some(header) = &header {
        summary.canonical.push(canon(header));
    }
    summary.canonical.extend(lines.iter().map(canon));
    Ok(header.map(|h| (h, lines)))
}

fn check_jsonl(format: Format, bytes: &[u8]) -> Result<Summary, Error> {
    let mut summary = Summary::new(format);
    match format {
        Format::Manifest => {
            if let Some((header, lines)) =
                read_headed::<ManifestHeader, ManifestLine>(&mut summary, bytes)?
            {
                let state = ManifestSummary::from_lines(&lines);
                summary.lines.push(format!(
                    "worker {}: {} event lines ({}), {} tasks",
                    header.worker,
                    lines.len(),
                    counts(lines.iter().map(|l| event_name(l))),
                    state.tasks.len()
                ));
                let last: Vec<String> = state
                    .tasks
                    .values()
                    .map(|l| match l {
                        ManifestLine::Finished { outcome, .. } => {
                            format!("finished {}", enum_name(outcome))
                        }
                        other => event_name(other).to_owned(),
                    })
                    .collect();
                summary.lines.push(format!(
                    "last line per task: {}",
                    counts(last.iter().map(String::as_str))
                ));
                summary.lines.push(match &state.worker_done {
                    Some(ManifestLine::WorkerDone { reason, .. }) => {
                        format!("worker_done: {}", enum_name(reason))
                    }
                    _ => "no worker_done line (the worker did not finish cleanly)".into(),
                });
            } else {
                summary.lines.push("no complete line".into());
            }
        }
        Format::RunIndex => {
            if let Some((header, lines)) =
                read_headed::<RunIndexHeader, RunIndexLine>(&mut summary, bytes)?
            {
                let tags: Vec<String> = lines.iter().map(|l| tag(l, "event")).collect();
                summary.lines.push(format!(
                    "run {} on {} (pid {}), liveness {}: {} event lines ({})",
                    header.run_id,
                    header.host,
                    header.pid,
                    enum_name(&header.liveness),
                    lines.len(),
                    counts(tags.iter().map(String::as_str))
                ));
            } else {
                summary.lines.push("no complete line".into());
            }
        }
        Format::PlanRequest => {
            if let Some((first, lines)) =
                read_headed::<PlanRequest, PlanRequest>(&mut summary, bytes)?
            {
                if !matches!(first, PlanRequest::Hello { .. }) {
                    return Err(
                        Error::new(ErrorKind::Schema, "the first request is not hello").at_line(1),
                    );
                }
                let tags: Vec<String> = std::iter::once(&first)
                    .chain(&lines)
                    .map(|l| tag(l, "op"))
                    .collect();
                summary.lines.push(format!(
                    "{} requests ({})",
                    tags.len(),
                    counts(tags.iter().map(String::as_str))
                ));
            } else {
                summary.lines.push("no complete line".into());
            }
        }
        Format::PlanReply => {
            if let Some((first, lines)) = read_headed::<PlanReply, PlanReply>(&mut summary, bytes)?
            {
                if !matches!(first, PlanReply::Hello { .. }) {
                    return Err(
                        Error::new(ErrorKind::Schema, "the first reply is not hello").at_line(1),
                    );
                }
                let tags: Vec<String> = std::iter::once(&first)
                    .chain(&lines)
                    .map(|l| tag(l, "op"))
                    .collect();
                summary.lines.push(format!(
                    "{} replies ({})",
                    tags.len(),
                    counts(tags.iter().map(String::as_str))
                ));
            } else {
                summary.lines.push("no complete line".into());
            }
        }
        Format::Active => {
            let read = read_self_describing::<ActiveLine>(bytes).strict()?;
            summary.torn = read.torn;
            summary.canonical = read.lines.iter().map(canon).collect();
            let open = open_runs(&read.lines);
            let runs: std::collections::BTreeSet<_> =
                read.lines.iter().map(|l| &l.run_id).collect();
            summary.lines.push(format!(
                "{} lines, {} runs, {} without end{}",
                read.lines.len(),
                runs.len(),
                open.len(),
                if open.is_empty() {
                    String::new()
                } else {
                    format!(
                        ": {}",
                        open.iter()
                            .map(|r| r.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }
            ));
        }
        Format::History => {
            let read = read_self_describing::<HistoryRecord>(bytes).strict()?;
            summary.torn = read.torn;
            summary.canonical = read.lines.iter().map(canon).collect();
            let total = read.lines.len();
            let records = dedup_history(read.lines);
            summary.lines.push(format!(
                "{total} records, {} unique by (run_id, worker, task_id); rules: {}",
                records.len(),
                counts(records.iter().map(|r| r.rule.as_str()))
            ));
        }
        _ => unreachable!("not a JSONL format: {format}"),
    }
    if !summary.torn.is_empty() {
        summary.lines.push(format!(
            "torn lines skipped: {}",
            summary
                .torn
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    Ok(summary)
}

/// The serialized name of a unit enum value.
fn enum_name<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn event_name(line: &ManifestLine) -> &'static str {
    match line {
        ManifestLine::Started { .. } => "started",
        ManifestLine::Finished { .. } => "finished",
        ManifestLine::NotStarted { .. } => "not_started",
        ManifestLine::Interrupted { .. } => "interrupted",
        ManifestLine::WorkerDone { .. } => "worker_done",
    }
}
