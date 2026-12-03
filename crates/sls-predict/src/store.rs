//! Reading the history store `history/<rule>/` and compacting it (plan
//! §5.3). No directory is ever listed: run files are named by the run ids
//! (from `runs/active.jsonl`), compacted files by `compacted.json`.
//!
//! Locking is the caller's job (P7): compaction must run only while
//! holding `flock(LOCK_EX|LOCK_NB)` on `history/<rule>/.compacting` (or the
//! heartbeat-mode claim file).

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use sls_schema::history::{HistoryCompacted, HistoryCompactedFormat, HistoryRecord};
use sls_schema::jsonl::{read_self_describing, to_line};
use sls_schema::{parse_enveloped, to_canonical, RunId, V1};

/// The pointer file to the compacted history of a rule.
pub const COMPACTED_POINTER: &str = "compacted.json";
/// The lock file of compaction (taken by the caller).
pub const COMPACTION_LOCK: &str = ".compacting";
/// Compaction keeps the records of this many most recent versions.
pub const KEEP_VERSIONS: usize = 3;

/// The file of a run's history records.
pub fn run_file_name(run_id: &RunId) -> String {
    format!("{run_id}.jsonl")
}

/// What a tolerant read found besides the records.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReadReport {
    /// Files read.
    pub files: usize,
    /// Named files that do not exist (skipped).
    pub missing: usize,
    /// Torn lines skipped.
    pub torn_lines: usize,
    /// Files that could not be read (path, error).
    pub bad_files: Vec<(PathBuf, String)>,
    /// Lines that are JSON but not valid records, e.g. of an unknown
    /// version (path, error); skipped by readers.
    pub bad_lines: Vec<(PathBuf, String)>,
    /// The text of those lines (without the newline), for compaction to
    /// carry them over verbatim.
    pub bad_line_text: Vec<Vec<u8>>,
    /// Records dropped as duplicates.
    pub duplicates: usize,
}

/// One history file as read: the valid records, the number of torn lines,
/// and the invalid lines (error, text), which are skipped.
pub type FileRead = (Vec<HistoryRecord>, usize, Vec<(sls_schema::Error, Vec<u8>)>);

/// Reads one history file. `Ok(None)`: it does not exist. Torn and invalid
/// lines are skipped.
pub fn read_history_file(path: &Path) -> io::Result<Option<FileRead>> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let read = read_self_describing::<HistoryRecord>(&bytes);
    let lines: Vec<&[u8]> = bytes.split(|&b| b == b'\n').collect();
    let invalid = read
        .errors
        .into_iter()
        .map(|e| {
            let text = e
                .line
                .and_then(|n| lines.get(n.wrapping_sub(1)))
                .map(|l| l.to_vec())
                .unwrap_or_default();
            (e, text)
        })
        .collect();
    Ok(Some((read.lines, read.torn.len(), invalid)))
}

/// Reads `compacted.json`; `Ok(None)` if there is none.
pub fn read_pointer(rule_dir: &Path) -> io::Result<Option<HistoryCompacted>> {
    let path = rule_dir.join(COMPACTED_POINTER);
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    parse_enveloped::<HistoryCompacted>(&text)
        .map(Some)
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {e}", path.display()),
            )
        })
}

fn read_into(path: &Path, out: &mut Vec<HistoryRecord>, report: &mut ReadReport) {
    match read_history_file(path) {
        Ok(None) => report.missing += 1,
        Ok(Some((records, torn, errors))) => {
            report.files += 1;
            report.torn_lines += torn;
            for (e, text) in errors {
                report.bad_lines.push((path.to_owned(), e.to_string()));
                report.bad_line_text.push(text);
            }
            out.extend(records);
        }
        Err(e) => report.bad_files.push((path.to_owned(), e.to_string())),
    }
}

/// Keeps the first record per (run id, worker, task id); returns the number
/// dropped.
fn dedup(records: &mut Vec<HistoryRecord>) -> usize {
    let before = records.len();
    let kept = sls_schema::history::dedup_history(std::mem::take(records));
    *records = kept;
    before - records.len()
}

/// Reads the history of a rule: the run files of `run_ids` first, then the
/// files named by `compacted.json` (S18); deduplicated. Missing files and
/// torn lines are tolerated; an unreadable pointer or file is reported and
/// skipped.
pub fn read_rule_history(rule_dir: &Path, run_ids: &[RunId]) -> (Vec<HistoryRecord>, ReadReport) {
    let mut records = Vec::new();
    let mut report = ReadReport::default();
    for run in run_ids {
        read_into(
            &rule_dir.join(run_file_name(run)),
            &mut records,
            &mut report,
        );
    }
    match read_pointer(rule_dir) {
        Ok(Some(pointer)) => {
            for name in &pointer.files {
                read_into(&rule_dir.join(name), &mut records, &mut report);
            }
        }
        Ok(None) => {}
        Err(e) => report
            .bad_files
            .push((rule_dir.join(COMPACTED_POINTER), e.to_string())),
    }
    report.duplicates = dedup(&mut records);
    (records, report)
}

/// Keeps the records of the `keep` most recent versions (by first seen,
/// then hash); returns the number dropped.
pub fn drop_old_versions(records: &mut Vec<HistoryRecord>, keep: usize) -> usize {
    let mut first: HashMap<&str, f64> = HashMap::new();
    for r in records.iter() {
        let e = first
            .entry(r.version_hash.as_str())
            .or_insert(f64::INFINITY);
        *e = e.min(r.version_first_seen);
    }
    let mut versions: Vec<(f64, &str)> = first.into_iter().map(|(h, t)| (t, h)).collect();
    versions.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(a.1)));
    let kept: BTreeSet<String> = versions
        .iter()
        .take(keep)
        .map(|(_, h)| (*h).to_owned())
        .collect();
    let before = records.len();
    records.retain(|r| kept.contains(&r.version_hash));
    before - records.len()
}

fn fsync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

/// Writes `bytes` to `dir/name` by write + fsync + rename of a temporary
/// file `dir/.<name>.tmp`.
fn write_atomic(dir: &Path, name: &str, bytes: &[u8]) -> io::Result<()> {
    let tmp = dir.join(format!(".{name}.tmp"));
    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, dir.join(name))?;
    fsync_dir(dir)
}

fn invalid(e: sls_schema::Error) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

/// The JSONL bytes of records (validated).
fn lines(records: &[HistoryRecord]) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for r in records {
        bytes.extend(to_line(r).map_err(invalid)?);
    }
    Ok(bytes)
}

fn write_pointer(rule_dir: &Path, pointer: &HistoryCompacted) -> io::Result<()> {
    let text = to_canonical(pointer).map_err(invalid)?;
    write_atomic(rule_dir, COMPACTED_POINTER, text.as_bytes())
}

/// A file name in `dir` that does not exist yet: `<stem>.jsonl`, else
/// `<stem>-<n>.jsonl`.
fn fresh_name(dir: &Path, stem: &str) -> String {
    let mut name = format!("{stem}.jsonl");
    let mut n = 1;
    while dir.join(&name).exists() {
        name = format!("{stem}-{n}.jsonl");
        n += 1;
    }
    name
}

/// The temporary file of [`write_atomic`] for `name`.
fn tmp_name(name: &str) -> String {
    format!(".{name}.tmp")
}

/// Unlinks `dir/name`; `Ok(false)` if it did not exist.
fn unlink(dir: &Path, name: &str) -> io::Result<bool> {
    match fs::remove_file(dir.join(name)) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// The temporary `model.json` file that `plan --serve` of a run writes
/// (`write + rename`); a crashed co-process may leave it behind.
pub fn model_tmp_name(run_id: &RunId) -> String {
    format!(".model.json.{run_id}.tmp")
}

/// Announces a compacted file before it is written (docs/formats.md, P1
/// H6): the pointer lists `name` under `obsolete`, so if the writer
/// crashes before the file is in `files`, the next compaction deletes it
/// (and its temporary file).
fn announce(
    rule_dir: &Path,
    rule: &str,
    files: &[String],
    name: &str,
    writer: &RunId,
    now: f64,
) -> io::Result<()> {
    write_pointer(
        rule_dir,
        &HistoryCompacted {
            format: HistoryCompactedFormat,
            version: V1::default(),
            rule: rule.to_owned(),
            files: files.to_vec(),
            obsolete: vec![name.to_owned()],
            written_at: now,
            written_by: writer.clone(),
        },
    )
}

/// Deletes the files the pointer lists as obsolete (and their temporary
/// files); returns the deleted names.
fn delete_obsolete(rule_dir: &Path, pointer: &HistoryCompacted) -> io::Result<Vec<String>> {
    let mut deleted = Vec::new();
    for name in &pointer.obsolete {
        if unlink(rule_dir, name)? {
            deleted.push(name.clone());
        }
        unlink(rule_dir, &tmp_name(name))?;
    }
    Ok(deleted)
}

/// Writes `records` as a new history file in `rule_dir` and adds it to
/// `compacted.json` (creating it if needed). Used by `import-history`.
/// The caller holds the compaction lock. The new file is announced in the
/// pointer before it is written ([`announce`]).
pub fn add_compacted_file(
    rule_dir: &Path,
    rule: &str,
    stem: &str,
    records: &[HistoryRecord],
    writer: &RunId,
    now: f64,
) -> io::Result<String> {
    fs::create_dir_all(rule_dir)?;
    let name = fresh_name(rule_dir, stem);
    let bytes = lines(records)?;
    let old = read_pointer(rule_dir)?;
    if let Some(old) = &old {
        delete_obsolete(rule_dir, old)?;
    }
    // This merges no run files: the time of the last merging compaction
    // carries over (0 if there was none), since compaction skips runs that
    // ended well before it (P7 review P7R6-3).
    let merged_at = old.as_ref().map_or(0.0, |o| o.written_at);
    let mut files = old.map(|o| o.files).unwrap_or_default();
    announce(rule_dir, rule, &files, &name, writer, now)?;
    write_atomic(rule_dir, &name, &bytes)?;
    files.push(name.clone());
    write_pointer(
        rule_dir,
        &HistoryCompacted {
            format: HistoryCompactedFormat,
            version: V1::default(),
            rule: rule.to_owned(),
            files,
            obsolete: Vec::new(),
            written_at: merged_at,
            written_by: writer.clone(),
        },
    )?;
    Ok(name)
}

/// Takes `flock(LOCK_EX|LOCK_NB)` on `rule_dir/.compacting` (created if
/// needed). `Ok(None)`: another process holds it. The lock lasts while the
/// returned file is open. (Heartbeat-mode claim files are P7's.)
pub fn try_lock_rule_dir(rule_dir: &Path) -> io::Result<Option<File>> {
    use std::os::unix::io::AsRawFd;
    fs::create_dir_all(rule_dir)?;
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(rule_dir.join(COMPACTION_LOCK))?;
    // SAFETY: flock on a valid, open descriptor.
    let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        return Ok(Some(f));
    }
    let e = io::Error::last_os_error();
    if e.raw_os_error() == Some(libc::EWOULDBLOCK) {
        Ok(None)
    } else {
        Err(e)
    }
}

/// What a compaction did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompactionReport {
    pub read: ReadReport,
    /// The new compacted file, if one was written.
    pub written: Option<String>,
    pub records: usize,
    pub dropped_old_versions: usize,
    /// Files deleted: obsolete compacted files and merged run files.
    pub deleted: Vec<String>,
    /// Invalid lines carried over verbatim.
    pub carried_lines: usize,
}

/// Compacts the history of a rule (plan §5.3), as the holder of the
/// compaction lock:
/// 1. deletes the files the current pointer lists as obsolete (the
///    compacted files replaced by the previous compaction, so a reader that
///    still held the previous pointer found them until now, and files of a
///    crashed compactor), and the stale `model.json` temporary files of the
///    ended runs ([`model_tmp_name`]);
/// 2. if no run file of the ended runs `ended` exists, stops here (no
///    rewrite: `ended` is every run that ever ended);
/// 3. announces the new file in the pointer under `obsolete` (H6);
/// 4. merges the current compacted files and the existing run files
///    (deduplicated), drops the versions older than the latest
///    [`KEEP_VERSIONS`], writes the result (write, fsync, rename);
/// 5. points `compacted.json` at it (write + rename); the previous
///    compacted files become `obsolete`;
/// 6. unlinks the merged run files.
pub fn compact(
    rule_dir: &Path,
    rule: &str,
    ended: &[RunId],
    writer: &RunId,
    now: f64,
) -> io::Result<CompactionReport> {
    let mut report = CompactionReport::default();
    let old = read_pointer(rule_dir)?;
    if let Some(old) = &old {
        report.deleted = delete_obsolete(rule_dir, old)?;
    }
    for run in ended {
        if unlink(rule_dir, &model_tmp_name(run))? {
            report.deleted.push(model_tmp_name(run));
        }
    }
    let mut present = Vec::new();
    for run in ended {
        match fs::metadata(rule_dir.join(run_file_name(run))) {
            Ok(_) => present.push(run.clone()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    let old_files = old.as_ref().map(|o| o.files.clone()).unwrap_or_default();
    if present.is_empty() {
        if old.as_ref().is_some_and(|o| !o.obsolete.is_empty()) {
            write_pointer(
                rule_dir,
                &HistoryCompacted {
                    format: HistoryCompactedFormat,
                    version: V1::default(),
                    rule: rule.to_owned(),
                    files: old_files,
                    obsolete: Vec::new(),
                    written_at: now,
                    written_by: writer.clone(),
                },
            )?;
        }
        return Ok(report);
    }
    let name = fresh_name(rule_dir, &format!("compacted-{writer}"));
    announce(rule_dir, rule, &old_files, &name, writer, now)?;
    let (mut records, read) = read_rule_history(rule_dir, &present);
    if let Some((path, e)) = read.bad_files.first() {
        // Never drop records we could not read.
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {e}", path.display()),
        ));
    }
    report.read = read;
    report.dropped_old_versions = drop_old_versions(&mut records, KEEP_VERSIONS);
    report.records = records.len();
    let mut bytes = lines(&records)?;
    // Lines this build cannot read (say, of a newer format version) are
    // carried over verbatim, once each, so that they are never lost.
    let mut carried = std::collections::BTreeSet::new();
    for text in &report.read.bad_line_text {
        if !text.is_empty() && carried.insert(text.clone()) {
            bytes.extend_from_slice(text);
            bytes.push(b'\n');
        }
    }
    report.carried_lines = carried.len();
    write_atomic(rule_dir, &name, &bytes)?;
    let pointer = HistoryCompacted {
        format: HistoryCompactedFormat,
        version: V1::default(),
        rule: rule.to_owned(),
        files: vec![name.clone()],
        obsolete: old_files,
        written_at: now,
        written_by: writer.clone(),
    };
    write_pointer(rule_dir, &pointer)?;
    for run in &present {
        let f = run_file_name(run);
        if unlink(rule_dir, &f)? {
            report.deleted.push(f);
        }
    }
    fsync_dir(rule_dir)?;
    report.written = Some(name);
    Ok(report)
}
