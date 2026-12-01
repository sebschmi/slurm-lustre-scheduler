//! `slurm-lustre-scheduler`: the one binary behind the `slurm-lustre`
//! Snakemake executor plugin. CLI glue only; the work is done by the
//! `sls-*` library crates.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

/// Exit code of subcommands that are not implemented yet.
const EXIT_NOT_IMPLEMENTED: u8 = 2;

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
}

impl Command {
    fn name(&self) -> &'static str {
        match self {
            Command::Plan { .. } => "plan",
            Command::Run { .. } => "run",
            Command::Check { .. } => "check",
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
        assert!(matches!(cli.command, Command::Plan { serve: true }));
        let cli = Cli::try_parse_from(["slurm-lustre-scheduler", "run", "some/dir"]).unwrap();
        assert_eq!(cli.command.name(), "run");
        let cli = Cli::try_parse_from(["slurm-lustre-scheduler", "check", "batch.json"]).unwrap();
        assert_eq!(cli.command.name(), "check");
    }
}
