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
    ] {
        let output = binary().args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(EXIT_NOT_IMPLEMENTED), "{args:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("not implemented yet"), "{args:?}: {stderr}");
    }
}

#[test]
fn import_history_writes_compacted_files() {
    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("runs.csv");
    std::fs::write(
        &csv,
        "rule,version_hash,wall_s,peak_rss_bytes,wildcard:k\nalign,v1,2.5,1048576,3\nalign,v1,3.5,2048,4\n",
    )
    .unwrap();
    let state = dir.path().join("state");
    let output = binary()
        .args(["import-history", "--state-dir"])
        .arg(&state)
        .arg(&csv)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let pointer = state.join("history/align/compacted.json");
    let check = binary().arg("check").arg(&pointer).output().unwrap();
    assert!(check.status.success(), "{check:?}");
    let text = std::fs::read_to_string(&pointer).unwrap();
    let pointer: serde_json::Value = serde_json::from_str(&text).unwrap();
    let file = state
        .join("history/align")
        .join(pointer["files"][0].as_str().unwrap());
    let check = binary().arg("check").arg(&file).output().unwrap();
    assert!(check.status.success(), "{check:?}");
    // The same data again: recognised and skipped.
    let output = binary()
        .args(["import-history", "--state-dir"])
        .arg(&state)
        .arg(&csv)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("already imported"));
    // A bad file is refused with exit 1 and nothing written.
    std::fs::write(&csv, "rule,wall_s\nalign,1\n").unwrap();
    let output = binary()
        .args(["import-history", "--state-dir"])
        .arg(dir.path().join("other"))
        .arg(&csv)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(!dir.path().join("other").exists());
}

#[test]
fn usage_errors_keep_clap_exit_code_2() {
    let output = binary().arg("no-such-subcommand").output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    let output = binary().args(["plan", "--no-such-flag"]).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
}

fn fixtures() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../schemas/fixtures")
}

#[test]
fn check_accepts_fixtures_and_rejects_garbage() {
    let mut valid = 0;
    for entry in std::fs::read_dir(fixtures().join("valid")).unwrap() {
        let path = entry.unwrap().path();
        let output = binary().arg("check").arg(&path).output().unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert_eq!(
            output.status.code(),
            Some(0),
            "{}: {stdout}",
            path.display()
        );
        let name = path.file_name().unwrap().to_str().unwrap();
        let format = name.split(['.', '-']).take(2).collect::<Vec<_>>().join("-");
        assert!(stdout.contains(&format!("valid {format}")), "{stdout}");
        valid += 1;
    }
    assert!(valid >= 10);

    let output = binary()
        .arg("check")
        .arg(fixtures().join("valid/sls-manifest--torn-last-line.jsonl"))
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("torn lines skipped: 4"), "{stdout}");

    for (name, kind) in [
        ("invalid/json/not-json.json", "json"),
        ("invalid/format/unknown-format.json", "format"),
        ("invalid/version/sls-batch--version-2.json", "version"),
        ("invalid/schema/sls-batch--unknown-field.json", "schema"),
        (
            "invalid/semantic/sls-batch--args-and-script.json",
            "semantic",
        ),
        ("does-not-exist.json", "io"),
    ] {
        let output = binary()
            .arg("check")
            .arg(fixtures().join(name))
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains(&format!("invalid: {kind}: ")),
            "{name}: {stderr}"
        );
    }
    let output = binary()
        .arg("check")
        .arg(fixtures().join("invalid/version/sls-manifest--version-2.jsonl"))
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("invalid: line 1: version: sls-manifest version 2 is not supported"),
        "{stderr}"
    );
}

#[test]
fn check_json_reports_every_file() {
    let output = binary()
        .args(["check", "--json"])
        .arg(fixtures().join("valid/sls-manifest--torn-last-line.jsonl"))
        .arg(fixtures().join("invalid/semantic/sls-batch--args-and-script.json"))
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "one file is invalid");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let results: Vec<serde_json::Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["valid"], true);
    assert_eq!(results[0]["format"], "sls-manifest");
    assert_eq!(results[0]["torn"], serde_json::json!([4]));
    assert_eq!(results[0]["canonical"].as_array().unwrap().len(), 3);
    assert_eq!(results[1]["valid"], false);
    assert_eq!(results[1]["kind"], "semantic");
}
