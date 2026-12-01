"""Scaled time.

The fake runs in **real time** but makes every Slurm *duration* shorter by
``time_factor`` (F):

* All durations that Slurm or its configuration define are given in Slurm
  seconds and last ``d / F`` real seconds: the walltime (``--time``), the
  ``--signal`` offset and its up-to-60 s jitter, OverTimeLimit, KillWait,
  MinJobAge, pending times, the accounting lag and every duration of a job
  rule or fault.
* All *timestamps* are real Unix times: ``SLURM_JOB_START_TIME``,
  ``SLURM_JOB_END_TIME``, the times printed by squeue and sacct, and the
  times accepted by ``sacct -S``.

So a process inside a job that compares the real clock with
``SLURM_JOB_END_TIME`` sees signals at consistent real times: USR1 at
``END - (sig_time + jitter)/F``, SIGTERM to all processes at
``END + OverTimeLimit/F``, SIGKILL ``KillWait/F`` later. Durations that the
*job itself* chooses (for example the worker's grace and term-lead settings
in batch.json) are not scaled by the fake; a test picks them in real seconds.

Like Slurm, the environment holds whole seconds. The job is allocated at
``SLURM_JOB_START_TIME``: with ``align_start`` (default) the allocation waits
for the next whole second, so START is exactly the real allocation time
(cost: up to 1 s, on average 0.5 s, per job start); without it
``START = floor(allocation time)``. The job is CONFIGURING (prolog) for
``configuring_time / F`` and then the batch script is launched; this time
counts against the walltime as in Slurm. ``SLURM_JOB_END_TIME = START +
ceil(walltime / F)``, and every signal time is computed from these integers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Clock:
    factor: float

    def __post_init__(self) -> None:
        if not self.factor > 0:
            raise ValueError("time_factor must be positive")

    def real(self, slurm_seconds: float) -> float:
        """Real seconds for a Slurm duration."""
        return slurm_seconds / self.factor

    def slurm(self, real_seconds: float) -> float:
        """Slurm seconds for a real duration."""
        return real_seconds * self.factor

    def env_times(self, start: float, limit_min: int) -> tuple[int, int | None]:
        """(SLURM_JOB_START_TIME, SLURM_JOB_END_TIME) for a real start time."""
        start_env = math.floor(start)
        if limit_min <= 0:
            return start_env, None
        return start_env, start_env + math.ceil(self.real(limit_min * 60.0))
