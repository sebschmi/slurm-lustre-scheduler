"""Process tracking without cgroups (Linux /proc).

A job's processes are found two ways, so that neither ``setsid`` nor a
double fork nor a cleared environment lets a process escape:

* **subreaper tree:** the runner is a ``PR_SET_CHILD_SUBREAPER``, so every
  descendant of the batch script, including daemonised ones, stays in the
  runner's process tree;
* **environment tag:** every process that kept the job environment carries
  ``FAKE_SLURM_JOB_KEY=<instance>:<job id>`` (next to ``SLURM_JOB_ID``),
  which finds processes even after the runner died.

Processes are keyed by (pid, start time) so a reused pid is never signalled.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
from dataclasses import dataclass

PR_SET_CHILD_SUBREAPER = 36


@dataclass(frozen=True)
class ProcInfo:
    pid: int
    ppid: int
    starttime: int
    state: str


def set_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def read_proc(pid: int) -> ProcInfo | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
    except OSError:
        return None
    # The command name may contain spaces and parentheses.
    rest = data[data.rfind(b")") + 2 :].split()
    try:
        return ProcInfo(pid, int(rest[1]), int(rest[19]), rest[0].decode())
    except (IndexError, ValueError):
        return None


def starttime(pid: int) -> int | None:
    info = read_proc(pid)
    return None if info is None else info.starttime


def alive(pid: int, start: int | None) -> bool:
    """Whether (pid, start) is a live, non-zombie process."""
    info = read_proc(pid)
    if info is None or info.state in ("Z", "X"):
        return False
    return start is None or info.starttime == start


def scan() -> dict[int, ProcInfo]:
    table: dict[int, ProcInfo] = {}
    for entry in os.scandir("/proc"):
        if entry.name.isdigit():
            info = read_proc(int(entry.name))
            if info is not None:
                table[info.pid] = info
    return table


def has_env(pid: int, name: str, value: str) -> bool:
    needle = f"{name}={value}".encode()
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return needle in f.read().split(b"\0")
    except OSError:
        return False


def own_pids(table: dict[int, ProcInfo]) -> list[int]:
    uid = os.getuid()
    result = []
    for pid in table:
        with contextlib.suppress(OSError):
            if os.stat(f"/proc/{pid}").st_uid == uid:
                result.append(pid)
    return result


def find(
    *,
    root: int | None = None,
    env_name: str | None = None,
    env_value: str | None = None,
    exclude: frozenset[int] = frozenset(),
) -> dict[int, ProcInfo]:
    """Live processes in the subtree of ``root`` (excluding ``root``) or
    carrying the environment entry ``env_name=env_value``."""
    table = scan()
    found: dict[int, ProcInfo] = {}
    if root is not None:
        children: dict[int, list[int]] = {}
        for info in table.values():
            children.setdefault(info.ppid, []).append(info.pid)
        stack = list(children.get(root, []))
        while stack:
            pid = stack.pop()
            if pid in found:
                continue
            found[pid] = table[pid]
            stack.extend(children.get(pid, []))
    if env_name is not None and env_value is not None:
        for pid in own_pids(table):
            if pid not in found and has_env(pid, env_name, env_value):
                found[pid] = table[pid]
    me = os.getpid()
    return {
        pid: info
        for pid, info in found.items()
        if pid != me and pid not in exclude and info.state not in ("Z", "X")
    }


def send(procs: dict[int, ProcInfo], sig: int) -> list[int]:
    """Signal each process if it still has the same start time."""
    sent = []
    for pid, info in procs.items():
        if starttime(pid) != info.starttime:
            continue
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, sig)
            sent.append(pid)
    return sent


def signal_name(sig: int) -> str:
    try:
        return signal.Signals(sig).name.removeprefix("SIG")
    except ValueError:
        return str(sig)
