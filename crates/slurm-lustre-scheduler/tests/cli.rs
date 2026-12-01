//! Tests of the built binary.

use std::process::Command;

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_slurm-lustre-scheduler"))
}

#[test]
fn version_prints_the_package_version() {
    let output = binary().arg("--version").output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        stdout.trim(),
        format!("slurm-lustre-scheduler {}", env!("CARGO_PKG_VERSION"))
    );
}

/// EX_UNAVAILABLE: distinct from clap's usage-error code 2.
const EXIT_NOT_IMPLEMENTED: i32 = 69;

#[test]
fn stub_subcommands_exit_with_ex_unavailable() {
    for args in [
        &["plan", "--serve"][..],
        &["plan", "--serve", "--no-history"][..],
        &["run", "worker-dir"][..],
        &["check", "batch.json"][..],
        &["import-history"][..],
        &["import-history", "--from", "x.parquet"][..],
    ] {
        let output = binary().args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(EXIT_NOT_IMPLEMENTED), "{args:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("not implemented yet"), "{args:?}: {stderr}");
    }
}

#[test]
fn usage_errors_keep_clap_exit_code_2() {
    let output = binary().arg("no-such-subcommand").output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    let output = binary().args(["plan", "--no-such-flag"]).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
}
