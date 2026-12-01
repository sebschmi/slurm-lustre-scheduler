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

#[test]
fn stub_subcommands_exit_with_code_2() {
    for args in [
        &["plan", "--serve"][..],
        &["run", "worker-dir"][..],
        &["check", "batch.json"][..],
    ] {
        let output = binary().args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("not implemented yet"), "{args:?}: {stderr}");
    }
}
