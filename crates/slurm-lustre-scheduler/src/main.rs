//! `slurm-lustre-scheduler`: the one binary behind the `slurm-lustre`
//! Snakemake executor plugin. CLI glue only; the work is done by the
//! `sls-*` library crates.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

/// Exit code of subcommands that are not implemented yet: `EX_UNAVAILABLE`
/// from sysexits.h (clap uses 2 for usage errors).
const EXIT_NOT_IMPLEMENTED: u8 = 69;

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
    Check {
        /// The file to validate.
        file: PathBuf,
    },
    /// Import existing runtime and memory measurements into the history, so
    /// a pipeline can start with warm predictions.
    ImportHistory {
        /// Arguments of the import (defined in part P4).
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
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
    eprintln!(
        "slurm-lustre-scheduler {}: not implemented yet",
        cli.command.name()
    );
    ExitCode::from(EXIT_NOT_IMPLEMENTED)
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
        let cli = Cli::try_parse_from(["slurm-lustre-scheduler", "import-history"]).unwrap();
        assert_eq!(cli.command.name(), "import-history");
        let cli = Cli::try_parse_from(["slurm-lustre-scheduler", "run", "some/dir"]).unwrap();
        assert_eq!(cli.command.name(), "run");
        let cli = Cli::try_parse_from(["slurm-lustre-scheduler", "check", "batch.json"]).unwrap();
        assert_eq!(cli.command.name(), "check");
    }
}
