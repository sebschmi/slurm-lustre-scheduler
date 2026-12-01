"""Plugin settings given in Snakemake profiles (review C1).

Snakemake's profile loader drops YAML mappings for plugin keys and turns an
empty string into the profile directory's path. Per-rule settings are
therefore quoted strings, empty values are written as ``none``, and the plugin
reports mappings and empty strings it finds in the profiles.
"""

from pathlib import Path

import pytest

from conftest import wheel_installed
from snakemake_executor_plugin_slurm_lustre.profile_check import (
    check_profiles,
    problems_in_profile,
    profile_config_files,
)
from test_smoke import run_snakemake

pytest.importorskip("snakemake")

SNAKEFILE = 'rule a:\n    output: "a.txt"\n    shell: "touch {output}"\n'


def make_workflow(tmp_path: Path, profile_lines: str, fake_binary: Path) -> Path:
    workdir = tmp_path / "workflow"
    (workdir / "profile").mkdir(parents=True)
    (workdir / "Snakefile").write_text(SNAKEFILE)
    binary = "" if wheel_installed() else f"slurm-lustre-binary: {fake_binary}\n"
    (workdir / "profile" / "config.yaml").write_text(
        "executor: slurm-lustre\njobs: 1\n" + binary + profile_lines
    )
    return workdir


def run_with_profile(tmp_path: Path, profile_lines: str, fake_binary: Path) -> str:
    workdir = make_workflow(tmp_path, profile_lines, fake_binary)
    result = run_snakemake(["--profile", "profile"], workdir)
    assert result.returncode != 0
    assert not (workdir / "a.txt").exists()
    return result.stdout + result.stderr


def test_string_form_reaches_the_plugin(tmp_path: Path, fake_binary: Path) -> None:
    # The rule name check (C2) proves that the value arrived.
    output = run_with_profile(
        tmp_path,
        'slurm-lustre-input-wildcards: "nosuchrule:x,y;a:z"\n',
        fake_binary,
    )
    assert "input_wildcards: nosuchrule" in output, output


def test_valid_string_form_and_none_sentinel(tmp_path: Path, fake_binary: Path) -> None:
    output = run_with_profile(
        tmp_path,
        'slurm-lustre-input-wildcards: "a:x"\n'
        "slurm-lustre-shared-dirs-ok: none\n"
        "slurm-lustre-version-inputs: none\n"
        "slurm-lustre-fatal-pending-reasons: none\n",
        fake_binary,
    )
    assert "cannot run jobs yet" in output, output


def test_mapping_is_reported(tmp_path: Path, fake_binary: Path) -> None:
    output = run_with_profile(
        tmp_path,
        "slurm-lustre-input-wildcards:\n  a: [x, y]\n",
        fake_binary,
    )
    assert "slurm-lustre-input-wildcards is a YAML mapping" in output, output
    assert "cannot run jobs yet" not in output


def test_empty_string_is_reported(tmp_path: Path, fake_binary: Path) -> None:
    output = run_with_profile(
        tmp_path, 'slurm-lustre-shared-dirs-ok: ""\n', fake_binary
    )
    assert "slurm-lustre-shared-dirs-ok is an empty string" in output, output


def test_problems_in_profile() -> None:
    parsed = {
        "jobs": 1,
        "resources": {"mem_mb": 1},
        "slurm-lustre-input-wildcards": {"a": "x"},
        "slurm-lustre-shared-dirs-ok": "",
        "slurm-lustre-version-inputs": "a:b",
    }
    problems = problems_in_profile(parsed, "p.yaml")
    assert len(problems) == 2
    assert problems_in_profile(["not", "a", "mapping"], "p.yaml") == []


def test_profile_files_are_resolved(tmp_path: Path) -> None:
    (tmp_path / "prof").mkdir()
    (tmp_path / "prof" / "config.yaml").write_text("jobs: 1\n")
    (tmp_path / "profiles" / "default").mkdir(parents=True)
    (tmp_path / "profiles" / "default" / "config.yaml").write_text("jobs: 1\n")
    (tmp_path / "Snakefile").write_text(SNAKEFILE)
    files = profile_config_files(["--profile", "prof", "--jobs", "1"], tmp_path)
    assert [f.resolve() for f in files] == [
        (tmp_path / "prof" / "config.yaml").resolve(),
        (tmp_path / "profiles" / "default" / "config.yaml").resolve(),
    ]
    files = profile_config_files(["--workflow-profile", "none"], tmp_path)
    assert files == []


def test_workflow_profile_mapping_is_reported(tmp_path: Path) -> None:
    from snakemake_interface_common.exceptions import WorkflowError

    (tmp_path / "profiles" / "default").mkdir(parents=True)
    (tmp_path / "profiles" / "default" / "config.yaml").write_text(
        "slurm-lustre-version-factor-by:\n  a: m\n"
    )
    (tmp_path / "Snakefile").write_text(SNAKEFILE)
    with pytest.raises(WorkflowError, match="version-factor-by is a YAML mapping"):
        check_profiles([], tmp_path)
