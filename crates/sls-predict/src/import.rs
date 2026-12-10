//! `import-history`: existing runtime and memory measurements (CSV) to
//! history records, so a pipeline can start with warm predictions.
//!
//! The CSV has a header. Columns (unknown columns are an error):
//!
//! | column | required | meaning |
//! |---|---|---|
//! | `rule` | yes | rule name |
//! | `version_hash` | yes | code version of the rule |
//! | `wall_s` | yes | wall time (s) |
//! | `peak_rss_bytes` | yes | peak memory (bytes) |
//! | `version_first_seen` | no* | Unix seconds; orders versions (default: `at`; *required for a rule with several versions) |
//! | `at` | no | when the run ended, Unix seconds (default: now) |
//! | `factor_group`, `input_key` | no | empty: none |
//! | `threads` | no | default 1 |
//! | `outcome` | no | `ok` (default), `time_limit`, `mem_limit`, `oom_killed`, `interrupted`, `error` |
//! | `overhead_s` | no | default 0 |
//! | `time_limit_s`, `mem_limit_bytes` | no | the limits the run had (default: the measurement, at least 1) |
//! | `host` | no | default `imported` |
//! | `constraint` | no | the Slurm `--constraint` the run had; empty: none |
//! | `wildcard:<name>` | no | a (non-input) wildcard, in rule order |
//! | `param:<name>` | no | a param |

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read};
use std::path::Path;

use sls_schema::history::{HistoryFormat, HistoryOutcome, HistoryRecord};
use sls_schema::{RunId, TaskId, Validate, WorkerName, V1};

/// An error in the imported file.
#[derive(Debug)]
pub struct ImportError {
    /// 1-based data row (0: the header).
    pub row: usize,
    pub message: String,
}

impl std::fmt::Display for ImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.row == 0 {
            write!(f, "header: {}", self.message)
        } else {
            write!(f, "row {}: {}", self.row, self.message)
        }
    }
}

impl std::error::Error for ImportError {}

enum Column {
    Field(&'static str),
    Wildcard(String),
    Param(String),
}

const FIELDS: [&str; 16] = [
    "rule",
    "version_hash",
    "wall_s",
    "peak_rss_bytes",
    "version_first_seen",
    "at",
    "factor_group",
    "input_key",
    "threads",
    "outcome",
    "overhead_s",
    "time_limit_s",
    "mem_limit_bytes",
    "host",
    "constraint",
    "attempt",
];

fn parse_outcome(s: &str) -> Option<HistoryOutcome> {
    Some(match s {
        "" | "ok" => HistoryOutcome::Ok,
        "time_limit" => HistoryOutcome::TimeLimit,
        "mem_limit" => HistoryOutcome::MemLimit,
        "oom_killed" => HistoryOutcome::OomKilled,
        "interrupted" => HistoryOutcome::Interrupted,
        "error" => HistoryOutcome::Error,
        _ => return None,
    })
}

/// Reads the CSV; every row becomes one record of the run `run_id`
/// (worker `sls-<run_id>-0`, task id `<row>-1`).
pub fn records_from_csv(
    input: impl Read,
    run_id: &RunId,
    now: f64,
) -> Result<Vec<HistoryRecord>, ImportError> {
    let (records, undated) = read_csv(input, run_id, now)?;
    check_undated(&records, &undated, &BTreeMap::new())
        .map_err(|message| ImportError { row: 0, message })?;
    Ok(records)
}

/// (rule, version) pairs whose rows had no `version_first_seen`.
pub type Undated = BTreeSet<(String, String)>;

/// Versions are ordered by first seen: without it, the order of several
/// versions of a rule would be made up. Fails if an undated version's rule
/// has another version among `records` or in `existing` (rule → versions
/// already in the history).
pub fn check_undated(
    records: &[HistoryRecord],
    undated: &Undated,
    existing: &BTreeMap<String, BTreeSet<String>>,
) -> Result<(), String> {
    for (rule, version) in undated {
        let mut versions: BTreeSet<&str> = records
            .iter()
            .filter(|r| &r.rule == rule)
            .map(|r| r.version_hash.as_str())
            .collect();
        versions.extend(existing.get(rule).into_iter().flatten().map(String::as_str));
        if versions.len() > 1 {
            return Err(format!(
                "rule {rule:?} has {} versions (with the history) but version {version:?} has \
                 rows without version_first_seen; give it for every row",
                versions.len()
            ));
        }
    }
    Ok(())
}

/// The versions of each given rule already in `history_dir/<rule>/`
/// (compacted files).
pub fn history_versions(
    history_dir: &Path,
    rules: impl IntoIterator<Item = String>,
) -> BTreeMap<String, BTreeSet<String>> {
    rules
        .into_iter()
        .map(|rule| {
            let (records, _) = crate::store::read_rule_history(&history_dir.join(&rule), &[]);
            let versions = records.into_iter().map(|r| r.version_hash).collect();
            (rule, versions)
        })
        .collect()
}

/// Reads the CSV like [`records_from_csv`], without the version check;
/// returns the records and the undated (rule, version) pairs.
pub fn read_csv(
    input: impl Read,
    run_id: &RunId,
    now: f64,
) -> Result<(Vec<HistoryRecord>, Undated), ImportError> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_reader(input);
    let header = reader
        .headers()
        .map_err(|e| ImportError {
            row: 0,
            message: e.to_string(),
        })?
        .clone();
    let mut columns = Vec::new();
    for name in &header {
        let column = if let Some(w) = name.strip_prefix("wildcard:") {
            Column::Wildcard(w.to_owned())
        } else if let Some(p) = name.strip_prefix("param:") {
            Column::Param(p.to_owned())
        } else if let Some(f) = FIELDS.iter().find(|f| **f == name) {
            Column::Field(f)
        } else {
            return Err(ImportError {
                row: 0,
                message: format!("unknown column {name:?}"),
            });
        };
        columns.push(column);
    }
    for required in ["rule", "version_hash", "wall_s", "peak_rss_bytes"] {
        if !header.iter().any(|h| h == required) {
            return Err(ImportError {
                row: 0,
                message: format!("missing column {required:?}"),
            });
        }
    }
    let worker = WorkerName::new(run_id, 0);
    let mut out = Vec::new();
    let mut undated = Undated::new();
    for (i, row) in reader.records().enumerate() {
        let row_no = i + 1;
        let err = |message: String| ImportError {
            row: row_no,
            message,
        };
        let row = row.map_err(|e| err(e.to_string()))?;
        let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
        let mut wildcards = Vec::new();
        let mut params = Vec::new();
        for (column, value) in columns.iter().zip(row.iter()) {
            match column {
                Column::Field(f) => {
                    fields.insert(f, value);
                }
                Column::Wildcard(w) => wildcards.push((w.clone(), value.to_owned())),
                Column::Param(p) => params.push((p.clone(), value.to_owned())),
            }
        }
        let text = |name: &str| fields.get(name).copied().unwrap_or("");
        let number = |name: &str| -> Result<Option<f64>, ImportError> {
            match text(name) {
                "" => Ok(None),
                t => t
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .map(Some)
                    .ok_or_else(|| err(format!("{name}: not a number: {t:?}"))),
            }
        };
        let integer = |name: &str| -> Result<Option<u64>, ImportError> {
            Ok(number(name)?.map(|v| v.max(0.0).round() as u64))
        };
        let wall_s = number("wall_s")?.ok_or_else(|| err("wall_s is empty".into()))?;
        let peak =
            integer("peak_rss_bytes")?.ok_or_else(|| err("peak_rss_bytes is empty".into()))?;
        let at = number("at")?.unwrap_or(now);
        let outcome = parse_outcome(text("outcome"))
            .ok_or_else(|| err(format!("outcome {:?}", text("outcome"))))?;
        let optional = |name: &str| Some(text(name).to_owned()).filter(|s| !s.is_empty());
        let record = HistoryRecord {
            worker_attempt: None,
            format: HistoryFormat,
            version: V1::default(),
            at,
            run_id: run_id.clone(),
            worker: worker.clone(),
            task_id: TaskId::new(row_no as u64, 1),
            rule: text("rule").to_owned(),
            version_hash: text("version_hash").to_owned(),
            version_first_seen: match number("version_first_seen")? {
                Some(t) => t,
                None => {
                    undated.insert((text("rule").to_owned(), text("version_hash").to_owned()));
                    at
                }
            },
            factor_group: optional("factor_group"),
            wildcards,
            params,
            threads: integer("threads")?.map_or(1, |t| t.clamp(1, u64::from(u32::MAX)) as u32),
            input_key: optional("input_key"),
            attempt: integer("attempt")?.map_or(1, |t| t.clamp(1, u64::from(u32::MAX)) as u32),
            outcome,
            wall_s,
            overhead_s: number("overhead_s")?.unwrap_or(0.0),
            peak_rss_bytes: peak,
            time_limit_s: number("time_limit_s")?.unwrap_or(wall_s.max(1.0)),
            mem_limit_bytes: integer("mem_limit_bytes")?.unwrap_or(peak.max(1)),
            slurm_job_id: None,
            host: optional("host").unwrap_or_else(|| "imported".into()),
            constraint: optional("constraint"),
        };
        record.validate().map_err(err)?;
        if !is_rule_dir_name(&record.rule) {
            return Err(err(format!(
                "rule {:?} is not a valid directory name",
                record.rule
            )));
        }
        out.push(record);
    }
    Ok((out, undated))
}

/// FNV-1a of the imported bytes: the random part of the import's run id,
/// so that importing the same data twice is detected.
pub fn content_hash<'a>(parts: impl IntoIterator<Item = &'a [u8]>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &b in part.iter().chain(&[0xff]) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// A rule name that can be a directory of `history/`.
pub fn is_rule_dir_name(rule: &str) -> bool {
    !rule.is_empty() && rule != "." && rule != ".." && !rule.contains(['/', '\0'])
}

/// Writes the records into `history_dir/<rule>/`, one compacted file per
/// rule named `imported-<run_id>.jsonl`, registered in `compacted.json`,
/// while holding the rule's compaction lock (an error if it is busy).
/// A rule whose compacted history already has records of an import with
/// the same random part of the run id (the content hash, see
/// [`content_hash`]) is skipped: the same data was imported before.
/// Returns (rule, file name or `None` if skipped, records) per rule.
pub fn write_imported(
    history_dir: &Path,
    records: &[HistoryRecord],
    run_id: &RunId,
    now: f64,
) -> io::Result<Vec<(String, Option<String>, usize)>> {
    let suffix = run_id
        .as_str()
        .rsplit_once('-')
        .map(|(_, r)| format!("-{r}"))
        .unwrap_or_default();
    let mut by_rule: BTreeMap<&str, Vec<HistoryRecord>> = BTreeMap::new();
    for r in records {
        by_rule.entry(&r.rule).or_default().push(r.clone());
    }
    let mut out = Vec::new();
    for (rule, recs) in by_rule {
        let dir = history_dir.join(rule);
        let Some(_lock) = crate::store::try_lock_rule_dir(&dir)? else {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "{}: compaction lock is busy (is a pipeline running?)",
                    dir.display()
                ),
            ));
        };
        let (existing, _) = crate::store::read_rule_history(&dir, &[]);
        if existing
            .iter()
            .any(|r| r.run_id.as_str().ends_with(&suffix))
        {
            out.push((rule.to_owned(), None, recs.len()));
            continue;
        }
        let name = crate::store::add_compacted_file(
            &dir,
            rule,
            &format!("imported-{run_id}"),
            &recs,
            run_id,
            now,
        )?;
        out.push((rule.to_owned(), Some(name), recs.len()));
    }
    Ok(out)
}
