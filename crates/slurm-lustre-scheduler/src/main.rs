//! `slurm-lustre-scheduler`: the one binary behind the `slurm-lustre`
//! Snakemake executor plugin. CLI glue only; the work is done by the
//! `sls-*` library crates.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};

/// Exit code of subcommands that are not implemented yet: `EX_UNAVAILABLE`
/// from sysexits.h (clap uses 2 for usage errors).
const EXIT_NOT_IMPLEMENTED: u8 = 69;

/// Exit code of `check` for an invalid or unreadable file.
const EXIT_INVALID: u8 = 1;

#[derive(Debug, Parser)]
#[command(name = "slurm-lustre-scheduler", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// The prediction and packing co-process of the executor plugin.
    Plan {
        /// Serve the JSON-lines protocol on stdin/stdout.
        #[arg(long)]
        serve: bool,
        /// Do not read the history: cold-start predictions only (used after
        /// repeated crashes).
        #[arg(long)]
        no_history: bool,
    },
    /// Run the batch in a worker directory (inside a Slurm job).
    Run {
        /// The worker directory that contains `batch.json`.
        worker_dir: PathBuf,
    },
    /// Validate a file of any slurm-lustre-scheduler format (for debugging).
    /// The format is detected from its `format`/`version` envelope. Exit
    /// status 0: valid, 1: invalid.
    Check {
        /// Print one JSON object per file (valid, format, error kind and
        /// line, torn lines, canonical lines) instead of a summary.
        #[arg(long)]
        json: bool,
        /// The files to validate.
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Import existing runtime and memory measurements into the history, so
    /// a pipeline can start with warm predictions.
    /// The CSV columns are listed in the sls-predict `import` module docs:
    /// rule, version_hash, wall_s, peak_rss_bytes (required), and
    /// version_first_seen, at, factor_group, input_key, threads, outcome,
    /// overhead_s, time_limit_s, mem_limit_bytes, host, attempt,
    /// wildcard:<name>, param:<name> (optional).
    ImportHistory {
        /// The plugin's state directory (setting `state_dir`); the records go
        /// to `<state-dir>/history/<rule>/`.
        #[arg(long, default_value = ".snakemake/slurm-lustre")]
        state_dir: PathBuf,
        /// Only check the files and print what would be imported.
        #[arg(long)]
        dry_run: bool,
        /// CSV files with one run per row.
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
}

impl Command {
    fn name(&self) -> &'static str {
        match self {
            Command::Plan { .. } => "plan",
            Command::Run { .. } => "run",
            Command::Check { .. } => "check",
            Command::ImportHistory { .. } => "import-history",
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match &cli.command {
        Command::Check { json, files } => {
            let mut all_valid = true;
            for file in files {
                all_valid &= check(file, *json);
            }
            if all_valid {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(EXIT_INVALID)
            }
        }
        Command::ImportHistory {
            state_dir,
            dry_run,
            files,
        } => import_history(state_dir, *dry_run, files),
        Command::Run { worker_dir } => {
            ExitCode::from(u8::try_from(sls_worker::run(worker_dir)).unwrap_or(1))
        }
        _ => {
            eprintln!(
                "slurm-lustre-scheduler {}: not implemented yet",
                cli.command.name()
            );
            ExitCode::from(EXIT_NOT_IMPLEMENTED)
        }
    }
}

/// `import-history`: CSV measurements → history records of a new run id.
fn import_history(state_dir: &Path, dry_run: bool, files: &[PathBuf]) -> ExitCode {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    // The random part of the run id is a hash of the imported bytes, so a
    // second import of the same data is recognised and skipped.
    let mut contents = Vec::new();
    for file in files {
        match std::fs::read(file) {
            Ok(bytes) => contents.push(bytes),
            Err(e) => {
                eprintln!("{}: {e}", file.display());
                return ExitCode::from(EXIT_INVALID);
            }
        }
    }
    let hash = sls_predict::import::content_hash(contents.iter().map(Vec::as_slice));
    let run_id = sls_schema::RunId::from_parts(now.as_secs(), hash);
    let mut records = Vec::new();
    for (file, bytes) in files.iter().zip(&contents) {
        match sls_predict::import::records_from_csv(bytes.as_slice(), &run_id, now.as_secs_f64()) {
            Ok(mut r) => records.append(&mut r),
            Err(e) => {
                eprintln!("{}: {e}", file.display());
                return ExitCode::from(EXIT_INVALID);
            }
        }
    }
    // Task ids must be unique across the files of one import.
    for (i, r) in records.iter_mut().enumerate() {
        r.task_id = sls_schema::TaskId::new(i as u64 + 1, 1);
    }
    let history = state_dir.join("history");
    if dry_run {
        let mut by_rule = std::collections::BTreeMap::<&str, usize>::new();
        for r in &records {
            *by_rule.entry(&r.rule).or_default() += 1;
        }
        for (rule, n) in by_rule {
            println!("{rule}: {n} records (dry run, nothing written)");
        }
        return ExitCode::SUCCESS;
    }
    match sls_predict::import::write_imported(&history, &records, &run_id, now.as_secs_f64()) {
        Ok(written) => {
            for (rule, name, n) in written {
                match name {
                    Some(name) => println!(
                        "{rule}: {n} records -> {}",
                        history.join(&rule).join(name).display()
                    ),
                    None => println!("{rule}: already imported, skipped {n} records"),
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("import-history: {e}");
            ExitCode::from(EXIT_INVALID)
        }
    }
}

/// `check <file>`: prints a summary to stdout if the file is valid, else
/// the error to stderr; with `--json`, one JSON object to stdout. Returns
/// whether the file is valid.
fn check(file: &Path, json: bool) -> bool {
    let shown = file.display();
    let result = std::fs::read(file)
        .map_err(|e| sls_schema::Error::new(sls_schema::ErrorKind::Io, e.to_string()))
        .and_then(|bytes| sls_schema::check::check_bytes(&bytes));
    if json {
        let object = match &result {
            Ok(summary) => serde_json::json!({
                "file": shown.to_string(),
                "valid": true,
                "format": summary.format.name(),
                "torn": summary.torn,
                "canonical": summary.canonical,
            }),
            Err(error) => serde_json::json!({
                "file": shown.to_string(),
                "valid": false,
                "kind": error.kind.name(),
                "line": error.line,
                "message": error.message,
            }),
        };
        println!("{object}");
        return result.is_ok();
    }
    match result {
        Ok(summary) => {
            println!(
                "{shown}: valid {} version {}",
                summary.format,
                summary.format.version()
            );
            for line in &summary.lines {
                println!("  {line}");
            }
            true
        }
        Err(error) => {
            eprintln!("{shown}: invalid: {error}");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn subcommands_parse() {
        let cli = Cli::try_parse_from(["slurm-lustre-scheduler", "plan", "--serve"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Plan {
                serve: true,
                no_history: false
            }
        ));
        let cli =
            Cli::try_parse_from(["slurm-lustre-scheduler", "plan", "--serve", "--no-history"])
                .unwrap();
        assert!(matches!(
            cli.command,
            Command::Plan {
                serve: true,
                no_history: true
            }
        ));
        let cli =
            Cli::try_parse_from(["slurm-lustre-scheduler", "import-history", "a.csv"]).unwrap();
        assert_eq!(cli.command.name(), "import-history");
        assert!(Cli::try_parse_from(["slurm-lustre-scheduler", "import-history"]).is_err());
        let cli = Cli::try_parse_from(["slurm-lustre-scheduler", "run", "some/dir"]).unwrap();
        assert_eq!(cli.command.name(), "run");
        let cli = Cli::try_parse_from(["slurm-lustre-scheduler", "check", "batch.json"]).unwrap();
        assert_eq!(cli.command.name(), "check");
    }
}
