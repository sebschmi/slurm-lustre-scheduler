"""Helpers shared by the CLI commands."""

from __future__ import annotations

import argparse
import sys
import time
from typing import NoReturn

from .model import Fault, State

FAULT_MESSAGES = {
    "sbatch": "sbatch: error: Batch job submission failed: "
    "Socket timed out on send/recv operation",
    "squeue": "slurm_load_jobs error: Socket timed out on send/recv operation",
    "sacct": "sacct: error: Problem talking to the database: Connection refused",
    "scancel": "scancel: error: Kill job error: "
    "Socket timed out on send/recv operation",
    "sinfo": "slurm_load_partitions: Socket timed out on send/recv operation",
}


class ExitError(Exception):
    """Print ``message`` to stderr and exit with ``code``."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class SlurmArgParser(argparse.ArgumentParser):
    """argparse with Slurm-like errors (exit code 1, no usage dump)."""

    def __init__(self, prog: str) -> None:
        super().__init__(prog=prog, add_help=False, allow_abbrev=False)

    def error(self, message: str) -> NoReturn:
        raise ExitError(f"{self.prog}: error: {message}")


def split_list(values: list[str] | None) -> list[str]:
    """Comma-separated values from one or more option occurrences."""
    out: list[str] = []
    for value in values or []:
        out.extend(v for v in value.split(",") if v)
    return out


def interruptible_sleep(state: State, seconds: float) -> None:
    """Sleep in short slices; stop early once the instance shuts down or its
    owner is gone (so a hanging call never outlives a test)."""
    deadline = time.monotonic() + seconds
    while True:
        left = deadline - time.monotonic()
        if left <= 0 or state.should_stop():
            return
        time.sleep(min(0.1, left))


def apply_fault(state: State, fault: Fault | None, command: str) -> None:
    """Fail, hang, or succeed slowly as the fault says (sbatch handles its
    own faults)."""
    if fault is None:
        return
    if fault.result == "hang":
        interruptible_sleep(state, state.config().hang_seconds)
    elif fault.result_delay > 0:
        interruptible_sleep(state, fault.result_delay / state.config().time_factor)
    if fault.result != "ok":
        raise ExitError(FAULT_MESSAGES[command])


def write(text: str) -> None:
    sys.stdout.write(text)
