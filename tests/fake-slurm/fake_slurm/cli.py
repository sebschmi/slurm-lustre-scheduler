"""Entry point of the fake CLI commands (called by the shims in bin/)."""

from __future__ import annotations

import sys
from collections.abc import Callable

from .common import ExitError
from .model import FakeSlurmError

COMMANDS = ("sbatch", "squeue", "sacct", "scancel", "sinfo")


def _load(command: str) -> Callable[[list[str]], int]:
    if command == "sbatch":
        from .sbatch import main
    elif command == "squeue":
        from .squeue import main
    elif command == "sacct":
        from .sacct import main
    elif command == "scancel":
        from .scancel import main
    elif command == "sinfo":
        from .sinfo import main
    else:
        raise FakeSlurmError(f"unknown command {command}")
    return main


def main(command: str, argv: list[str]) -> int:
    try:
        return _load(command)(argv)
    except ExitError as e:
        sys.stdout.flush()
        sys.stderr.write(e.message + "\n")
        return e.code
    except FakeSlurmError as e:
        sys.stderr.write(f"{command} (fake): {e}\n")
        return 2
