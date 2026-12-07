"""Is the plugin's Python interpreter likely visible on the compute nodes?

Fallback jobs (``run:``, ``script:``, group jobs, ...) run an inner
Snakemake in their worker with this process's interpreter (``sys.executable``
in the command that ``format_job_exec`` renders). A virtual environment
built on a Python that exists only on the login node (pilot S4, #28: a venv
on ``/usr/bin/python3.11``, which the compute nodes of turso do not have)
makes every fallback job fail with exit code 127.

The check is a heuristic, run once at start-up: the interpreter (after
resolving symlinks) or the venv's base interpreter lies under a system
directory (``/usr``, ``/bin``, ``/sbin``, ``/lib*``, ``/opt``) on a file
system that is not a network or cluster file system. Such a path is usually
part of the login node's own image. It only warns (setting
``ignore_node_local_python`` silences it).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable

#: System directories that are usually node-local.
LOCAL_PREFIXES = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/opt",
)

#: File system types shared between nodes (a ``fuse.*`` type counts too:
#: CVMFS, sshfs, ...).
SHARED_FS_TYPES = frozenset(
    {
        "nfs",
        "nfs4",
        "lustre",
        "gpfs",
        "cifs",
        "smb3",
        "smbfs",
        "beegfs",
        "ceph",
        "cephfs",
        "glusterfs",
        "panfs",
        "afs",
        "wekafs",
        "cvmfs",
        "autofs",
    }
)


def _unescape(field: str) -> str:
    """mountinfo escapes space, tab, newline and backslash as octal."""
    out = []
    i = 0
    while i < len(field):
        code = field[i + 1 : i + 4]
        if field[i] == "\\" and len(code) == 3 and code.isdigit():
            out.append(chr(int(code, 8)))
            i += 4
        else:
            out.append(field[i])
            i += 1
    return "".join(out)


def parse_mountinfo(text: str) -> list[tuple[str, str]]:
    """(mount point, file system type) of every line of
    ``/proc/self/mountinfo``; unparseable lines are skipped."""
    mounts = []
    for line in text.splitlines():
        before, sep, after = line.partition(" - ")
        fields = before.split()
        rest = after.split()
        if not sep or len(fields) < 5 or not rest:
            continue
        mounts.append((_unescape(fields[4]), rest[0]))
    return mounts


def fs_type(path: str, mounts: Iterable[tuple[str, str]]) -> str | None:
    """The type of the file system that holds ``path`` (the longest mount
    point prefix; the last such mount wins), or None if unknown."""
    best: tuple[int, str] | None = None
    for point, kind in mounts:
        inside = point in ("/", path) or path.startswith(point.rstrip("/") + "/")
        if inside and (best is None or len(point) >= best[0]):
            best = (len(point), kind)
    return best[1] if best else None


def is_shared(kind: str | None) -> bool:
    if kind is None:
        return False
    return kind in SHARED_FS_TYPES or kind.startswith("fuse.") or kind == "fuse"


def under_local_prefix(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in LOCAL_PREFIXES)


def node_local_interpreters(
    executables: Iterable[str], mountinfo: str | None
) -> list[str]:
    """The resolved interpreter paths that look node-local (see the module
    docs). Without mountinfo, a system directory alone counts."""
    mounts = parse_mountinfo(mountinfo) if mountinfo is not None else []
    flagged: list[str] = []
    for exe in executables:
        if not exe:
            continue
        path = os.path.realpath(exe)
        if path in flagged or not under_local_prefix(path):
            continue
        if mountinfo is not None and is_shared(fs_type(path, mounts)):
            continue
        flagged.append(path)
    return flagged


def _read_mountinfo() -> str | None:
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def interpreter_warning(
    executable: str | None = None,
    base_executable: str | None = None,
    mountinfo: str | None = None,
    read_mountinfo: bool = True,
) -> str | None:
    """The start-up warning, or None if the interpreter looks shared."""
    exe = executable if executable is not None else sys.executable
    base = (
        base_executable
        if base_executable is not None
        else getattr(sys, "_base_executable", exe)
    )
    if mountinfo is None and read_mountinfo:
        mountinfo = _read_mountinfo()
    flagged = node_local_interpreters([exe, base], mountinfo)
    if not flagged:
        return None
    paths = ", ".join(flagged)
    return (
        f"slurm-lustre: this Snakemake runs on the Python interpreter {paths}, "
        "which looks node-local (a system directory on a local file system). "
        "Jobs that are not plain shell commands (run:, script:, notebook:, "
        "wrapper:, group jobs, ...) run an inner Snakemake on the compute "
        f"nodes with {exe}; if the compute nodes do not have that interpreter, "
        "they fail with exit code 127. Install the environment on a Python the "
        "compute nodes see (on turso, e.g. an EasyBuild Python under /appl, or "
        "a conda/micromamba environment on /home or /wrk), or set "
        "--slurm-lustre-ignore-node-local-python (profile: "
        "slurm-lustre-ignore-node-local-python: true) if it is the same on "
        "every node."
    )
