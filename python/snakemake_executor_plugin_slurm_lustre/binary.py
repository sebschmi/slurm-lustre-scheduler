"""Locate the ``slurm-lustre-scheduler`` binary shipped in this plugin's wheel.

maturin (``bindings = "bin"``) installs the binary into the scripts directory
of the environment the wheel is installed into. The plugin looks there first,
then on ``PATH``, checks that the binary's version equals the plugin's, and
passes the absolute path on (to ``sbatch`` job scripts and the planner).
"""

import os
import shutil
import subprocess
import sysconfig
from collections.abc import Iterable, Sequence
from pathlib import Path

from packaging.version import InvalidVersion, Version
from snakemake_interface_common.exceptions import WorkflowError

from ._version import __version__

BINARY_NAME = "slurm-lustre-scheduler"
VERSION_TIMEOUT_S = 30.0


def default_scripts_dirs() -> list[Path]:
    """Scripts directories in which an installed wheel puts the binary.

    The environment's own scripts directory first, then the user scheme's
    (``pip install --user``).
    """
    dirs: list[Path] = []
    for scheme in (None, f"{os.name}_user"):
        try:
            path = (
                sysconfig.get_path("scripts")
                if scheme is None
                else sysconfig.get_path("scripts", scheme)
            )
        except KeyError:
            continue
        if path and Path(path) not in dirs:
            dirs.append(Path(path))
    return dirs


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(
    override: Path | None = None,
    scripts_dirs: Iterable[Path] | None = None,
    search_path: bool = True,
) -> Path:
    """Return the absolute path of the binary.

    Order: ``override`` (the ``binary`` setting) if given, else the scripts
    directories, else ``PATH`` (if ``search_path``).
    """
    if override is not None:
        if not _is_executable_file(override):
            raise WorkflowError(
                f"The slurm-lustre binary {override} (setting binary) does not "
                "exist or is not executable."
            )
        return Path(os.path.abspath(override))
    dirs = list(default_scripts_dirs() if scripts_dirs is None else scripts_dirs)
    for directory in dirs:
        candidate = directory / BINARY_NAME
        if _is_executable_file(candidate):
            return Path(os.path.abspath(candidate))
    if search_path:
        found = shutil.which(BINARY_NAME)
        if found is not None:
            return Path(os.path.abspath(found))
    searched = ", ".join(str(d) for d in dirs) or "(none)"
    raise WorkflowError(
        f"Cannot find the {BINARY_NAME} binary of the slurm-lustre executor "
        f"plugin. Searched the scripts directories {searched}"
        + (" and PATH" if search_path else "")
        + ". Reinstall the plugin wheel (snakemake-executor-plugin-slurm-lustre)."
    )


def binary_version(binary: Path) -> str:
    """Run ``<binary> --version`` and return the version it reports."""
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise WorkflowError(f"Cannot run {binary} --version: {e}") from e
    words = result.stdout.split()
    if result.returncode != 0 or len(words) != 2 or words[0] != BINARY_NAME:
        raise WorkflowError(
            f"Unexpected output of {binary} --version (exit code "
            f"{result.returncode}): {result.stdout.strip()!r} "
            f"{result.stderr.strip()!r}"
        )
    return words[1]


def versions_match(binary_version: str, plugin_version: str) -> bool:
    """Compare a Cargo version (e.g. ``0.1.0-alpha.1``) with a Python one
    (``0.1.0a1``) after normalization."""
    try:
        return Version(binary_version) == Version(plugin_version)
    except InvalidVersion:
        return binary_version == plugin_version


def check_binary(binary: Path, plugin_version: str = __version__) -> None:
    """Check that the binary reports the plugin's version."""
    found = binary_version(binary)
    if not versions_match(found, plugin_version):
        raise WorkflowError(
            f"The {BINARY_NAME} binary {binary} has version {found}, but the "
            f"slurm-lustre plugin has version {plugin_version}. Both come from "
            "the same wheel; reinstall the plugin."
        )


def locate_binary(
    override: Path | None = None,
    scripts_dirs: Sequence[Path] | None = None,
    plugin_version: str = __version__,
) -> Path:
    """Find the binary and check its version; return its absolute path."""
    binary = find_binary(override, scripts_dirs)
    check_binary(binary, plugin_version)
    return binary
