"""Smoke tests through the real Snakemake command line.

They run against the installed wheel in CI (SLS_REQUIRE_WHEEL=1) and against
the source tree otherwise (with a fake binary).
"""

import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import pytest

import snakemake_executor_plugin_slurm_lustre as plugin
from conftest import wheel_installed
from snakemake_executor_plugin_slurm_lustre.settings import ExecutorSettings

pytest.importorskip("snakemake")


def run_snakemake(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    # Make the plugin importable when it is not installed (source tree).
    package_parent = str(Path(plugin.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (package_parent, env.get("PYTHONPATH")) if p
    )
    return subprocess.run(
        [sys.executable, "-m", "snakemake", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_help_lists_every_setting(tmp_path: Path) -> None:
    result = run_snakemake(["--executor", "slurm-lustre", "--help"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "slurm-lustre executor plugin settings" in result.stdout
    for thefield in fields(ExecutorSettings):
        option = "--slurm-lustre-" + thefield.name.replace("_", "-")
        assert option in result.stdout, option


def test_executor_starts_and_refuses_to_run_jobs(
    tmp_path: Path, fake_binary: Path
) -> None:
    """The executor is created (settings, self-test against the real Snakemake
    objects, binary check) and then reports that it cannot run jobs yet."""
    workdir = tmp_path / "workflow"
    workdir.mkdir()
    (workdir / "Snakefile").write_text(
        'rule a:\n    output: "a.txt"\n    shell: "touch {output}"\n'
    )
    args = ["--executor", "slurm-lustre", "--jobs", "1", "--slurm-lustre-hold-time=7"]
    if not wheel_installed():
        args += ["--slurm-lustre-binary", str(fake_binary)]
    result = run_snakemake(args, workdir)
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "internal attributes are missing" not in output, output
    assert "Cannot find the slurm-lustre-scheduler" not in output, output
    assert "cannot run jobs yet" in output, output
    assert not (workdir / "a.txt").exists()
