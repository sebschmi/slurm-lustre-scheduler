"""Small helpers for tests that use the fake Slurm."""

from __future__ import annotations

import time
from pathlib import Path


def write_script(path: Path, body: str, directives: str = "") -> Path:
    """Write an executable bash batch script."""
    path.write_text(f"#!/bin/bash\n{directives}{body}")
    path.chmod(0o755)
    return path


def wait_file(path: Path, timeout: float = 10.0, lines: int = 1) -> list[str]:
    """Wait until ``path`` has at least ``lines`` complete lines."""
    deadline = time.monotonic() + timeout
    while True:
        if path.exists():
            text = path.read_text()
            got = text.splitlines()
            if not text.endswith("\n"):
                got = got[:-1]
            if len(got) >= lines:
                return got
        if time.monotonic() > deadline:
            raise TimeoutError(f"{path}: fewer than {lines} lines")
        time.sleep(0.02)


def pid_alive(pid: int) -> bool:
    """Whether pid is a live (non-zombie) process."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state not in ("Z", "X")


def proc_state(pid: int) -> str | None:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return None
