"""Tests of locating and checking the slurm-lustre-scheduler binary."""

import os
from pathlib import Path

import pytest
from snakemake_interface_common.exceptions import WorkflowError

from conftest import write_fake_binary
from snakemake_executor_plugin_slurm_lustre._version import __version__
from snakemake_executor_plugin_slurm_lustre.binary import (
    BINARY_NAME,
    binary_version,
    check_binary,
    default_scripts_dirs,
    find_binary,
    locate_binary,
    versions_match,
)


def test_finds_the_binary_in_the_scripts_dir(fake_binary: Path, tmp_path: Path) -> None:
    other = tmp_path / "empty"
    other.mkdir()
    found = find_binary(scripts_dirs=[other, fake_binary.parent], search_path=False)
    assert found == fake_binary
    assert found.is_absolute()


def test_scripts_dir_comes_before_path(
    fake_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on_path = write_fake_binary(tmp_path / "on-path", f"{BINARY_NAME} {__version__}")
    monkeypatch.setenv("PATH", str(on_path.parent))
    assert find_binary(scripts_dirs=[fake_binary.parent]) == fake_binary
    assert find_binary(scripts_dirs=[tmp_path / "missing"]) == on_path


def test_missing_binary_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    with pytest.raises(WorkflowError, match="Cannot find the slurm-lustre-scheduler"):
        find_binary(scripts_dirs=[tmp_path])


def test_non_executable_file_is_ignored(tmp_path: Path) -> None:
    (tmp_path / BINARY_NAME).write_text("not executable")
    with pytest.raises(WorkflowError, match="Cannot find"):
        find_binary(scripts_dirs=[tmp_path], search_path=False)


def test_override(fake_binary: Path, tmp_path: Path) -> None:
    assert find_binary(override=fake_binary, scripts_dirs=[]) == fake_binary
    with pytest.raises(WorkflowError, match="setting binary"):
        find_binary(override=tmp_path / "nope", scripts_dirs=[fake_binary.parent])


def test_default_scripts_dirs_include_the_environment() -> None:
    import sysconfig

    dirs = default_scripts_dirs()
    assert dirs[0] == Path(sysconfig.get_path("scripts"))


def test_version_check(fake_binary: Path) -> None:
    assert binary_version(fake_binary) == __version__
    check_binary(fake_binary, __version__)
    assert locate_binary(scripts_dirs=[fake_binary.parent]) == fake_binary


def test_version_mismatch(tmp_path: Path) -> None:
    binary = write_fake_binary(tmp_path, f"{BINARY_NAME} 0.0.1")
    with pytest.raises(WorkflowError, match=r"has version 0\.0\.1"):
        check_binary(binary, "0.2.0")


@pytest.mark.parametrize(
    ("output", "exit_code"),
    [("something else 1.0", 0), (f"{BINARY_NAME} 1.0", 1), ("", 0)],
)
def test_unexpected_version_output(tmp_path: Path, output: str, exit_code: int) -> None:
    binary = write_fake_binary(tmp_path, output, exit_code)
    with pytest.raises(WorkflowError, match="Unexpected output"):
        binary_version(binary)


def test_versions_match_across_cargo_and_python_spelling() -> None:
    assert versions_match("0.1.0", "0.1.0")
    assert versions_match("0.1.0-alpha.1", "0.1.0a1")
    assert not versions_match("0.1.0", "0.1.1")


def test_installed_binary_matches_the_plugin(require_wheel: None) -> None:
    binary = locate_binary()
    assert binary.name == BINARY_NAME
    assert os.access(binary, os.X_OK)
