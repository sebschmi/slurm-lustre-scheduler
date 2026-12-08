"""Collection: what the plugin does with each task of an ended worker
(plan §3.4), and limit escalation (plan §5.4, as ``sls_predict::Escalation``).

:func:`decide` is pure: it maps the task's last manifest line (last line
wins) and its bookkeeping to a :class:`Decision`. The caller carries it out
(reports to Snakemake, re-holds, writes history).

| outcome                         | decision                                  |
|---------------------------------|-------------------------------------------|
| ``ok``                          | success; history observation              |
| ``time_limit``/``mem_limit``    | censored observation; re-hold with only   |
|                                 | that limit x2 (error at a cap or after    |
|                                 | ``max_limit_retries``)                    |
| ``oom_killed``                  | re-hold unescalated (always a record: the |
|                                 | reader takes its memory as uninformative  |
|                                 | below the run's own limit, N2); after 2   |
|                                 | kernel kills, escalate memory anyway      |
| ``interrupted``, started only,  | re-hold unchanged; censored time          |
| missing                         | observation if interrupted; own worker    |
|                                 | after 2 interruptions; error after        |
|                                 | ``max_interruptions``                     |
| ``not_started``                 | re-hold unchanged                         |
| ``error``, ``error_sigkill``    | ``report_job_error`` with the task files  |
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from .formats import (
    MIB,
    Limits,
    ManifestFinished,
    ManifestInterrupted,
    ManifestNotStarted,
    ManifestStarted,
    ManifestTaskLine,
)

LIMIT_ESCALATION_FACTOR = 2.0
#: Kernel OOM kills after which memory is escalated anyway (plan §3.4).
OOM_KILLS_BEFORE_ESCALATION = 2
#: Interruptions after which a task gets its own worker (plan §3.4).
INTERRUPTIONS_BEFORE_OWN_WORKER = 2
#: Re-holds of a task that was never started before it is an error [plan
#: choice: bounds a task that never fits a worker].
MAX_NOT_STARTED = 10


def peak_bytes(line: ManifestFinished | ManifestInterrupted) -> int:
    """The task's memory peak: the sampled estimate, or ``maxrss_bytes``
    (the largest ``ru_maxrss``) when it is larger, e.g. for a task shorter
    than one watchdog tick (#17 A2)."""
    return max(line.peak_rss_bytes, line.maxrss_bytes or 0)


class EscalationError(Exception):
    """The run cannot be retried with a higher limit."""


@dataclass(frozen=True)
class Caps:
    """The task caps (plan §4.2): the task time cap, and the memory cap
    worker memory cap - ``max_worker_overhead`` (whole MiB). The worker
    memory cap is ``max_worker_mem_gib`` (500 GiB), or less if no node that
    satisfies the workers' constraint has that much (``mem_cap_source``)."""

    time_cap_s: float
    mem_cap_bytes: int
    max_limit_retries: int
    mem_cap_source: str = "max_worker_mem_gib"

    @property
    def mem_cap_whole_mib(self) -> int:
        return max(self.mem_cap_bytes // MIB, 1) * MIB


def limit_bytes(x: float, cap: int) -> int:
    """A memory limit in whole MiB: rounded up, within [1 MiB, cap]."""
    cap_mib = max(cap // MIB, 1)
    mib = max(math.ceil((x - 0.5) / MIB), 0)
    return min(max(mib, 1), cap_mib) * MIB


def escalate(old_limit: float, peak: float, cap: float) -> float:
    if old_limit >= cap:
        raise EscalationError("the limit was hit at its cap")
    return min(LIMIT_ESCALATION_FACTOR * max(old_limit, peak), cap)


@dataclass
class Escalation:
    """The escalation state of one (rule, outputs) for the run (plan §5.4)."""

    limits: Limits = dataclasses.field(default_factory=Limits)
    retries: int = 0

    def on_limit_hit(
        self, kind: Literal["time", "mem"], old_limit: float, peak: float, caps: Caps
    ) -> None:
        """Only the failed limit is raised: 2 x max(old, peak), clamped to
        the cap. Raises EscalationError at the cap or after too many hits."""
        if self.retries >= caps.max_limit_retries:
            raise EscalationError(
                f"too many limit retries ({caps.max_limit_retries}, setting "
                "max_limit_retries)"
            )
        if kind == "time":
            try:
                new = escalate(old_limit, peak, caps.time_cap_s)
            except EscalationError:
                raise EscalationError(
                    f"the time limit was hit at the task time cap "
                    f"({caps.time_cap_s:.0f} s = max_walltime - signal_grace - "
                    "60 s - term_lead); such a run cannot be run by this plugin"
                ) from None
            self.limits = dataclasses.replace(
                self.limits, time_limit_s=new, time_exceeded_s=max(old_limit, peak)
            )
        else:
            cap = caps.mem_cap_whole_mib
            try:
                new = escalate(old_limit, peak, float(cap))
            except EscalationError:
                raise EscalationError(
                    f"the memory limit was hit at the cap ({cap // MIB} MiB = "
                    f"the worker memory cap, {caps.mem_cap_source}, minus the "
                    "largest worker overhead); a run never moves to other nodes"
                ) from None
            self.limits = dataclasses.replace(
                self.limits,
                mem_limit_bytes=limit_bytes(new, cap),
                mem_exceeded_bytes=max(math.ceil(max(old_limit, peak)), 1),
            )
        self.retries += 1

    def keep_at_least(self, previous: TaskLimits) -> None:
        """A re-held task never gets lower limits than its last attempt had
        (pilot S4): a killed or interrupted run's measurements are lower
        bounds only, so a prediction fitted on them must not shrink the
        other limit. Sets floors only: the planned time is raised by a time
        escalation alone (``time_exceeded_s``)."""
        time = self.limits.time_limit_s
        mem = self.limits.mem_limit_bytes
        self.limits = dataclasses.replace(
            self.limits,
            time_limit_s=max(time or 0.0, previous.time_limit_s),
            mem_limit_bytes=max(mem or 0, previous.mem_limit_bytes),
        )

    @property
    def sent(self) -> Limits | None:
        """The limits for ``plan --serve`` (``escalated``), if any."""
        if self.limits == Limits():
            return None
        return self.limits


class Action(Enum):
    SUCCESS = "success"
    ERROR = "error"
    REHOLD = "rehold"


HistoryKind = Literal[
    "ok", "time_limit", "mem_limit", "oom_killed", "interrupted", "error"
]


@dataclass(frozen=True)
class Decision:
    action: Action
    #: Outcome for the history record (None: no record).
    history: HistoryKind | None = None
    #: The manifest line with the measurements of the record.
    measured: ManifestFinished | ManifestInterrupted | None = None
    message: str = ""
    #: Whether the task's per-task output files may exist (aux logs).
    failed_output: bool = False
    #: Re-hold details.
    escalated: Limits | None = None
    own_worker: bool = False
    limit_hit: Literal["time", "mem"] | None = None


@dataclass
class TaskCounters:
    """Per job, kept across re-holds."""

    interruptions: int = 0
    oom_kills: int = 0
    not_started: int = 0


@dataclass(frozen=True)
class TaskLimits:
    time_limit_s: float
    mem_limit_bytes: int


def decide(  # noqa: PLR0911, PLR0917
    line: ManifestTaskLine | None,
    limits: TaskLimits,
    counters: TaskCounters,
    escalation: Escalation,
    caps: Caps,
    max_interruptions: int,
) -> Decision:
    """The decision for one task; updates ``counters`` and ``escalation``."""
    if isinstance(line, ManifestFinished):
        outcome = line.outcome
        if outcome == "ok":
            return Decision(Action.SUCCESS, history="ok", measured=line)
        if outcome in ("time_limit", "mem_limit"):
            kind: Literal["time", "mem"] = "time" if outcome == "time_limit" else "mem"
            old, peak = (
                (limits.time_limit_s, line.wall_s)
                if kind == "time"
                else (float(limits.mem_limit_bytes), float(peak_bytes(line)))
            )
            try:
                escalation.on_limit_hit(kind, old, peak, caps)
            except EscalationError as e:
                return Decision(
                    Action.ERROR,
                    history=outcome,
                    measured=line,
                    message=f"The run hit its {_what(kind)} limit and {e}.",
                    failed_output=True,
                    limit_hit=kind,
                )
            return Decision(
                Action.REHOLD,
                history=outcome,
                measured=line,
                escalated=escalation.limits,
                limit_hit=kind,
                failed_output=True,
                message=f"hit its {_what(kind)} limit",
            )
        if outcome == "oom_killed":
            counters.oom_kills += 1
            if counters.oom_kills >= OOM_KILLS_BEFORE_ESCALATION:
                try:
                    escalation.on_limit_hit(
                        "mem",
                        float(limits.mem_limit_bytes),
                        float(peak_bytes(line)),
                        caps,
                    )
                except EscalationError as e:
                    return Decision(
                        Action.ERROR,
                        history="oom_killed",
                        measured=line,
                        message=f"The run was killed by the kernel's OOM killer "
                        f"{counters.oom_kills} times and {e}.",
                        failed_output=True,
                    )
                return Decision(
                    Action.REHOLD,
                    history="oom_killed",
                    measured=line,
                    escalated=escalation.limits,
                    limit_hit="mem",
                    failed_output=True,
                    message="was killed by the kernel's OOM killer again",
                )
            return Decision(
                Action.REHOLD,
                history="oom_killed",
                measured=line,
                escalated=escalation.limits if escalation.retries else None,
                failed_output=True,
                message="was killed by the kernel's OOM killer",
            )
        if outcome == "interrupted":
            return _interrupted(line, counters, escalation, max_interruptions)
        # error, error_sigkill
        detail = (
            f"exit code {line.exit_code}"
            if line.exit_code is not None
            else f"signal {line.signal}"
            if line.signal is not None
            else "it could not be started"
        )
        return Decision(
            Action.ERROR,
            history="error",
            measured=line,
            message=f"The command failed ({outcome}, {detail}).",
            failed_output=True,
        )
    if isinstance(line, ManifestInterrupted):
        return _interrupted(line, counters, escalation, max_interruptions)
    if isinstance(line, ManifestNotStarted):
        counters.not_started += 1
        if counters.not_started > MAX_NOT_STARTED:
            return Decision(
                Action.ERROR,
                message=f"The run was not started by {counters.not_started} "
                f"workers in a row (last reason: {line.reason}).",
            )
        return Decision(
            Action.REHOLD,
            escalated=escalation.limits if escalation.retries else None,
            own_worker=counters.interruptions >= INTERRUPTIONS_BEFORE_OWN_WORKER,
            message=f"was not started ({line.reason})",
        )
    # Started without an end line, or no line at all (no manifest, torn
    # manifest): counts as interrupted, without measurements.
    what = (
        "was started but has no end line"
        if isinstance(line, ManifestStarted)
        else ("has no line in the worker's manifest")
    )
    return _interrupted(None, counters, escalation, max_interruptions, what)


def _what(kind: Literal["time", "mem"]) -> str:
    return "time" if kind == "time" else "memory"


def _interrupted(
    line: ManifestFinished | ManifestInterrupted | None,
    counters: TaskCounters,
    escalation: Escalation,
    max_interruptions: int,
    what: str = "was interrupted",
) -> Decision:
    counters.interruptions += 1
    history: HistoryKind | None = "interrupted" if line is not None else None
    if counters.interruptions >= max_interruptions:
        return Decision(
            Action.ERROR,
            history=history,
            measured=line,
            message=f"The run {what} {counters.interruptions} times "
            "(walltime, preemption or node failure; setting max_interruptions).",
            failed_output=line is not None,
        )
    return Decision(
        Action.REHOLD,
        history=history,
        measured=line,
        escalated=escalation.limits if escalation.retries else None,
        own_worker=counters.interruptions >= INTERRUPTIONS_BEFORE_OWN_WORKER,
        message=what,
    )
