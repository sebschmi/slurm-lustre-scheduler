"""A fake Slurm (sbatch, squeue, sacct, scancel) for tests; see README.md."""

from .clock import Clock
from .fixture import FakeSlurm, install_bin
from .model import (
    STATE_ENV,
    TERMINAL_STATES,
    Config,
    FakeSlurmError,
    Fault,
    Job,
    JobRule,
    State,
)

__all__ = [
    "STATE_ENV",
    "TERMINAL_STATES",
    "Clock",
    "Config",
    "FakeSlurm",
    "FakeSlurmError",
    "Fault",
    "Job",
    "JobRule",
    "State",
    "install_bin",
]
