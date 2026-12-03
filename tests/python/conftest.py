"""Shared fixtures of the Python tests.

The tests run against the installed plugin if it is installed (CI wheel job),
otherwise against the source tree (run pytest with PYTHONPATH=python).
Set SLS_REQUIRE_WHEEL=1 to fail instead of skip the tests that need the
installed wheel (with its binary). Set SLS_SNAKEMAKE=fork or =stock to check
that the intended Snakemake is installed (CI; test_selftest.py).
"""

import os
import stat
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

# The writers check what they write by reading it back (P9: off by default
# for speed). Set before the plugin is imported, and inherited by the
# Snakemake processes the tests start.
os.environ["SLS_VALIDATE_WRITES"] = "1"

import pytest

from snakemake_executor_plugin_slurm_lustre._version import DIST_NAME, __version__
from snakemake_executor_plugin_slurm_lustre.binary import BINARY_NAME


def installed_snakemake() -> str | None:
    """The installed Snakemake's version, or None."""
    try:
        return distribution("snakemake").version
    except PackageNotFoundError:
        return None


def pytest_report_header() -> str:
    """Which Snakemake the tests run on (the fork or stock, P11)."""
    from snakemake_executor_plugin_slurm_lustre.selftest import snakemake_is_fork

    version = installed_snakemake()
    if version is None:
        return "snakemake: not installed"
    return f"snakemake: {version} ({'fork' if snakemake_is_fork(version) else 'stock'})"


def wheel_installed() -> bool:
    try:
        distribution(DIST_NAME)
    except PackageNotFoundError:
        return False
    return True


#: What the plugin prints when it got as far as running jobs: the test
#: workflows request a GPU, so the job is refused without any Slurm call;
#: with a fake binary (no wheel), plan --serve cannot start.
PLUGIN_RAN_MARKERS = ("slurm-lustre refuses the job", "slurm-lustre could not start")


def plugin_ran(output: str) -> bool:
    return any(marker in output for marker in PLUGIN_RAN_MARKERS)


@pytest.fixture
def require_wheel() -> None:
    if not wheel_installed():
        if os.environ.get("SLS_REQUIRE_WHEEL") == "1":
            pytest.fail(f"{DIST_NAME} is not installed but SLS_REQUIRE_WHEEL=1")
        pytest.skip(f"{DIST_NAME} is not installed (wheel tests)")


def write_fake_binary(directory: Path, output: str, exit_code: int = 0) -> Path:
    """Write an executable script named like the binary that prints
    ``output`` for --version."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / BINARY_NAME
    path.write_text(f"#!/bin/sh\nprintf '%s\\n' '{output}'\nexit {exit_code}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def fake_binary(tmp_path: Path) -> Path:
    """A fake binary in a fake scripts dir that reports the plugin version."""
    return write_fake_binary(tmp_path / "scripts", f"{BINARY_NAME} {__version__}")


@pytest.fixture(autouse=True)
def no_global_snakemake_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests must not depend on the user's $SNAKEMAKE_PROFILE."""
    monkeypatch.delenv("SNAKEMAKE_PROFILE", raising=False)
