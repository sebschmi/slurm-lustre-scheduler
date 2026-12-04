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
from conftest import plugin_ran, wheel_installed
from snakemake_executor_plugin_slurm_lustre.settings import ExecutorSettings

pytest.importorskip("snakemake")


def plugin_env() -> dict[str, str]:
    env = dict(os.environ)
    # The tests choose their profiles themselves.
    env.pop("SNAKEMAKE_PROFILE", None)
    # Make the plugin importable when it is not installed (source tree).
    package_parent = str(Path(plugin.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (package_parent, env.get("PYTHONPATH")) if p
    )
    return env


def run_snakemake(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = plugin_env()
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


def run_one_rule_workflow(
    tmp_path: Path, fake_binary: Path, extra_args: list[str]
) -> tuple[subprocess.CompletedProcess[str], str, Path]:
    workdir = tmp_path / "workflow"
    workdir.mkdir()
    (workdir / "Snakefile").write_text(
        'rule a:\n    output: "a.txt"\n    resources: gpu=1\n'
        '    shell: "touch {output}"\n'
    )
    args = ["--executor", "slurm-lustre", "--jobs", "1", *extra_args]
    if not wheel_installed():
        args += ["--slurm-lustre-binary", str(fake_binary)]
    result = run_snakemake(args, workdir)
    return result, result.stdout + result.stderr, workdir


def test_executor_starts_and_runs_jobs(tmp_path: Path, fake_binary: Path) -> None:
    """The executor is created (settings, refusals, self-test against the real
    Snakemake objects, binary check) and runs the job: it requests a GPU, so
    the plugin refuses it (no Slurm call is needed)."""
    result, output, workdir = run_one_rule_workflow(
        tmp_path, fake_binary, ["--slurm-lustre-hold-time=7"]
    )
    assert result.returncode != 0, output
    assert "internal attributes are missing" not in output, output
    assert "Cannot find the slurm-lustre-scheduler" not in output, output
    assert plugin_ran(output), output
    assert not (workdir / "a.txt").exists()


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--immediate-submit", "--notemp"], "does not support --immediate-submit"),
        # Without input-output, Snakemake itself already demands a storage
        # provider; that case is covered by tests/python/test_refusals.py.
        (
            ["--shared-fs-usage", "input-output", "software-deployment"],
            "needs a shared file system for persistence",
        ),
    ],
)
def test_unsupported_modes_are_refused(
    tmp_path: Path, fake_binary: Path, extra_args: list[str], message: str
) -> None:
    result, output, workdir = run_one_rule_workflow(tmp_path, fake_binary, extra_args)
    assert result.returncode != 0, output
    assert message in output, output
    assert not (workdir / "a.txt").exists()


FIRST_CYCLE_SCRIPT = """
import sys, time
from snakemake_executor_plugin_slurm_lustre import executor as ex, settings

# Start status cycles after 1 s and run them every second (default: 5 s).
settings.common_settings.init_seconds_before_status_checks = 1

original = ex.Executor._first_cycle

def first_cycle(self):
    result = original(self)
    print("SCHEDULER-CHECKED", self._scheduler_checked, flush=True)
    return result

def run_jobs(self, jobs):
    # Keep Snakemake alive past the first status cycles.
    time.sleep(2.5)
    raise ex.WorkflowError("stop here")

ex.Executor._first_cycle = first_cycle
ex.Executor.run_jobs = run_jobs
from snakemake.cli import main
sys.argv = ["snakemake", *sys.argv[1:]]
main()
"""


def test_scheduler_selftest_runs_in_the_first_status_cycle(
    tmp_path: Path, fake_binary: Path
) -> None:
    """The scheduler part of the self-test passes against Snakemake's real
    JobScheduler in the first status cycle."""
    workdir = tmp_path / "workflow"
    workdir.mkdir()
    (workdir / "Snakefile").write_text(
        'rule a:\n    output: "a.txt"\n    resources: gpu=1\n'
        '    shell: "touch {output}"\n'
    )
    script = tmp_path / "first_cycle.py"
    script.write_text(FIRST_CYCLE_SCRIPT)
    args = ["--executor", "slurm-lustre", "--jobs", "1"]
    args += ["--seconds-between-status-checks", "1"]
    if not wheel_installed():
        args += ["--slurm-lustre-binary", str(fake_binary)]
    env = plugin_env()
    result = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    output = result.stdout + result.stderr
    assert "SCHEDULER-CHECKED True" in output, output
    assert "internal attributes are missing" not in output, output


NODE_LOCAL_SCRIPT = """
import sys
from snakemake_executor_plugin_slurm_lustre import executor as ex, interpreter

# As if this Snakemake ran on a venv built on the login node's /usr/bin/python3.
ex.interpreter_warning = lambda: interpreter.interpreter_warning(
    "/venv/bin/python3",
    "/usr/lib/sls-test/python3",
    mountinfo=None,
    read_mountinfo=False,
)
from snakemake.cli import main
sys.argv = ["snakemake", *sys.argv[1:]]
main()
"""


@pytest.mark.parametrize("silenced", [False, True])
def test_node_local_python_warning(
    tmp_path: Path, fake_binary: Path, silenced: bool
) -> None:
    """Pilot S4 (#28): a node-local interpreter gets one start-up warning;
    the setting ignore_node_local_python silences it."""
    workdir = tmp_path / "workflow"
    workdir.mkdir()
    (workdir / "Snakefile").write_text(
        'rule a:\n    output: "a.txt"\n    resources: gpu=1\n'
        '    shell: "touch {output}"\n'
    )
    script = tmp_path / "node_local.py"
    script.write_text(NODE_LOCAL_SCRIPT)
    args = ["--executor", "slurm-lustre", "--jobs", "1"]
    if silenced:
        args += ["--slurm-lustre-ignore-node-local-python"]
    if not wheel_installed():
        args += ["--slurm-lustre-binary", str(fake_binary)]
    result = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=workdir,
        env=plugin_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    output = result.stdout + result.stderr
    assert plugin_ran(output), output
    expected = 0 if silenced else 1
    assert (
        output.count("/usr/lib/sls-test/python3, which looks node-local") == expected
    ), output
