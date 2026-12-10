"""Python mirror of the Rust crate ``sls-schema``: every file and stream
format of slurm-lustre-scheduler (plan §2, §3).

The generated JSON Schemas in ``schemas/`` are the source of truth;
``docs/formats.md`` describes them. This module follows the same rules as
the Rust side, and the golden fixtures in ``schemas/fixtures/`` are checked
by both:

- Every JSON document, and the first line of every JSONL file, starts with
  ``format`` and ``version``. Unknown formats and versions are refused.
- Strict reading: unknown fields, duplicate fields, wrong types, out-of-range
  integers and unknown enum values are errors.
- Units: bytes (``*_bytes``, int), seconds (``*_s``, float), Unix time in
  seconds (``at``, ``*_at``, float).
- Optional fields are omitted when absent.
- :func:`to_canonical` produces the same bytes as Rust's ``serde_json``:
  compact, fields in declaration order, map keys sorted, Rust's float
  formatting.

Errors are :class:`FormatError` with a ``kind`` (``json``, ``format``,
``version``, ``schema``, ``semantic``, ``io``), as in Rust.
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import math
import os
import re
import secrets
import time
import types
import typing
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import (
    Annotated,
    Any,
    ClassVar,
    Literal,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

# ---------------------------------------------------------------------------
# Formats and errors.

#: Format name → the only version this build reads and writes.
FORMAT_VERSIONS: dict[str, int] = {
    "sls-batch": 1,
    "sls-manifest": 1,
    "sls-run-index": 1,
    "sls-active": 1,
    "sls-tasks": 1,
    "sls-history": 1,
    "sls-history-compacted": 1,
    "sls-model": 1,
    "sls-claim": 1,
    "sls-plan-request": 1,
    "sls-plan-reply": 1,
}

Layout = Literal["document", "jsonl_with_header", "jsonl_self_describing"]

FORMAT_LAYOUTS: dict[str, Layout] = {
    "sls-batch": "document",
    "sls-tasks": "document",
    "sls-history-compacted": "document",
    "sls-model": "document",
    "sls-claim": "document",
    "sls-manifest": "jsonl_with_header",
    "sls-run-index": "jsonl_with_header",
    "sls-plan-request": "jsonl_with_header",
    "sls-plan-reply": "jsonl_with_header",
    "sls-active": "jsonl_self_describing",
    "sls-history": "jsonl_self_describing",
}

ErrorKind = Literal["json", "format", "version", "schema", "semantic", "io"]


class FormatError(ValueError):
    """A reading or validation error, with the same kinds as in Rust."""

    def __init__(self, kind: ErrorKind, message: str, line: int | None = None):
        self.kind: ErrorKind = kind
        self.message = message
        self.line = line
        super().__init__(str(self))

    def at_line(self, line: int) -> FormatError:
        return FormatError(self.kind, self.message, line)

    def __str__(self) -> str:
        prefix = f"line {self.line}: " if self.line is not None else ""
        return f"{prefix}{self.kind}: {self.message}"


def is_supported_version(format_name: str, version: object) -> bool:
    return _is_int(version) and FORMAT_VERSIONS.get(format_name) == version


def detect_format(value: Any) -> str:
    """Checks the envelope of a parsed JSON value and returns its format."""
    if not isinstance(value, dict):
        raise FormatError("format", "not a JSON object")
    if "format" not in value:
        raise FormatError("format", "no `format` field")
    name = value["format"]
    if not isinstance(name, str):
        raise FormatError("format", "`format` is not a string")
    if name not in FORMAT_VERSIONS:
        raise FormatError("format", f"unknown format {name!r}")
    if "version" not in value:
        raise FormatError("version", "no `version` field")
    version = value["version"]
    if not _is_int(version) or version < 0:
        raise FormatError(
            "version", f"`version` is not a non-negative integer: {version!r}"
        )
    if not is_supported_version(name, version):
        raise FormatError(
            "version",
            f"{name} version {version} is not supported "
            f"(this build reads version {FORMAT_VERSIONS[name]})",
        )
    return name


def check_envelope(value: Any, expected: str) -> None:
    found = detect_format(value)
    if found != expected:
        raise FormatError("format", f"expected format {expected}, found {found}")


# ---------------------------------------------------------------------------
# Identifiers.

_RUN_ID = r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{16}"
_DECIMAL = r"(0|[1-9][0-9]*)"
U32_MAX = 2**32 - 1
U64_MAX = 2**64 - 1


class _CheckedStr(str):
    """A string whose syntax is checked on construction."""

    PATTERN: ClassVar[str]
    WHAT: ClassVar[str]

    def __new__(cls, value: str) -> typing.Self:
        if not isinstance(value, str) or not cls._check(value):
            raise ValueError(f"invalid {cls.WHAT}: {value!r}")
        return super().__new__(cls, value)

    @classmethod
    def _check(cls, value: str) -> bool:
        return re.fullmatch(cls.PATTERN[1:-1], value) is not None


class RunId(_CheckedStr):
    """``<UTC YYYYMMDDTHHMMSSZ>-<16 hex digits>``, globally unique (W4)."""

    PATTERN = f"^{_RUN_ID}$"
    WHAT = "run id (UTC timestamp YYYYMMDDTHHMMSSZ, '-', 16 lower-case hex digits)"

    @classmethod
    def from_parts(cls, unix_seconds: int, random: int) -> RunId:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(unix_seconds))
        return cls(f"{stamp}-{random:016x}")

    @classmethod
    def new(cls) -> RunId:
        """A fresh run id: now (UTC) and 64 random bits."""
        return cls.from_parts(int(time.time()), secrets.randbits(64))


class WorkerName(_CheckedStr):
    """``sls-<run-id>-<seq>``, also the Slurm job name."""

    PATTERN = f"^sls-{_RUN_ID}-{_DECIMAL}$"
    WHAT = "worker name (sls-<run-id>-<seq>)"

    @classmethod
    def _check(cls, value: str) -> bool:
        return super()._check(value) and int(value[38:]) <= U32_MAX

    @classmethod
    def make(cls, run_id: RunId, seq: int) -> WorkerName:
        return cls(f"sls-{run_id}-{seq}")

    @staticmethod
    def prefix(run_id: RunId) -> str:
        return f"sls-{run_id}-"

    @property
    def run_id(self) -> RunId:
        return RunId(self[4:37])

    @property
    def seq(self) -> int:
        return int(self[38:])


class TaskId(_CheckedStr):
    """``<snakemake jobid>-<try>``: the try starts at 1 and is incremented
    only when the job is added to ``plan`` again after a worker that may have
    run it (e.g. re-held at collection); a task released after an abandoned
    worker keeps its id. Unique within a run, not across runs."""

    PATTERN = f"^{_DECIMAL}-[1-9][0-9]*$"
    WHAT = "task id (<snakemake jobid>-<try>, try >= 1)"

    @classmethod
    def _check(cls, value: str) -> bool:
        if not super()._check(value):
            return False
        job, attempt = value.split("-")
        return int(job) <= U64_MAX and int(attempt) <= U32_MAX

    @classmethod
    def make(cls, jobid: int, attempt: int) -> TaskId:
        return cls(f"{jobid}-{attempt}")

    @property
    def jobid(self) -> int:
        return int(self.split("-")[0])

    @property
    def attempt(self) -> int:
        return int(self.split("-")[1])


class Sha256Hex(_CheckedStr):
    PATTERN = "^[0-9a-f]{64}$"
    WHAT = "SHA-256 digest (64 lower-case hex digits)"


class SlurmJobId(_CheckedStr):
    PATTERN = f"^{_DECIMAL}$"
    WHAT = "Slurm job id (decimal)"


# Integer types: the bounds of the Rust types.
U32 = Annotated[int, (0, U32_MAX)]
U64 = Annotated[int, (0, U64_MAX)]
I32 = Annotated[int, (-(2**31), 2**31 - 1)]

# ---------------------------------------------------------------------------
# Validation helpers (the same rules and messages as Rust).


def _seconds(name: str, value: float) -> None:
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be a finite number of seconds >= 0, got {value}")


def _positive_seconds(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a finite number of seconds > 0, got {value}")


def _opt_seconds(name: str, value: float | None) -> None:
    if value is not None:
        _seconds(name, value)


def _extents(name: str, extents: Sequence[tuple[int, int]]) -> None:
    previous_end: int | None = None
    for offset, length in extents:
        if length == 0:
            raise ValueError(f"{name}: extent at {offset} has length 0")
        end = offset + length
        if end > U64_MAX:
            raise ValueError(f"{name}: extent at {offset} overflows")
        if previous_end is not None and offset <= previous_end:
            raise ValueError(
                f"{name}: extents must ascend without overlap or adjacency, got "
                f"{offset} after an extent ending at {previous_end}"
            )
        previous_end = end


def _whole_minutes(name: str, value: float) -> None:
    _positive_seconds(name, value)
    if not (value == int(value) and int(value) % 60 == 0):
        raise ValueError(
            f"{name} must be a whole number of minutes (in seconds), got {value}"
        )


MIB = 1 << 20


def _whole_seconds(name: str, value: float) -> None:
    _seconds(name, value)
    if value != int(value):
        raise ValueError(f"{name} must be a whole number of seconds, got {value}")


def _whole_mib(name: str, value: int) -> None:
    if value % MIB:
        raise ValueError(f"{name} must be a whole number of MiB, got {value}")


def _nonempty(name: str, value: str) -> None:
    if not value:
        raise ValueError(f"{name} must not be empty")


def _no_nul(name: str, value: str) -> None:
    if "\0" in value:
        raise ValueError(f"{name} must not contain NUL bytes")


def _constraint(name: str, value: str) -> None:
    """A Slurm ``--constraint``: not empty, printable ASCII without spaces
    (one ``#SBATCH`` option, one command-line argument)."""
    _nonempty(name, value)
    for c in value:
        if not ("!" <= c <= "~"):
            raise ValueError(
                f"{name} {value!r} contains {c!r}; a constraint is printable "
                "ASCII without spaces"
            )


def _path(name: str, value: str) -> None:
    _nonempty(name, value)
    _no_nul(name, value)
    if any("\ud800" <= ch <= "\udfff" for ch in value):
        raise ValueError(f"{name} must not contain lone surrogates")


def _absolute_path(name: str, value: str) -> None:
    _path(name, value)
    if not value.startswith("/"):
        raise ValueError(f"{name} must be an absolute path, got {value!r}")


def _unique(name: str, items: Iterable[object]) -> None:
    seen: set[object] = set()
    for item in items:
        if item in seen:
            raise ValueError(f"duplicate {name} {item}")
        seen.add(item)


def _env_name(name: str) -> None:
    if not name or "=" in name or "\0" in name:
        raise ValueError(f"invalid environment variable name {name!r}")


def _pairs(name: str, pairs: Sequence[tuple[str, str]]) -> None:
    for key, _ in pairs:
        _nonempty(name, key)
    _unique(name, (k for k, _ in pairs))


def _quantile(name: str, q: float) -> None:
    if not 0 < q < 1:
        raise ValueError(f"{name} must be in (0, 1), got {q}")


class _Record:
    """Base of all format dataclasses.

    ``FORMAT`` (enveloped types) adds the ``format`` and ``version`` fields;
    ``TAG_FIELD``/``TAG`` (variants of a tagged union) add the tag field.
    On the wire: the tag first, then format and version, then the fields in
    declaration order.
    """

    FORMAT: ClassVar[str | None] = None
    TAG_FIELD: ClassVar[str | None] = None
    TAG: ClassVar[str | None] = None

    def validate(self) -> None:
        """Cross-field rules; raises ValueError."""


# ---------------------------------------------------------------------------
# batch.json

TaskKind = Literal["shell", "fallback"]
TaskOutputFiles = Literal["failed", "all"]


@dataclass(frozen=True, kw_only=True)
class WorkerRetry(_Record):
    """The caps of in-worker retries (Q9): the task time and memory caps."""

    time_cap_s: float
    mem_cap_bytes: U64

    def validate(self) -> None:
        _positive_seconds("retry.time_cap_s", self.time_cap_s)
        _whole_mib("retry.mem_cap_bytes", self.mem_cap_bytes)
        if self.mem_cap_bytes == 0:
            raise ValueError("retry.mem_cap_bytes must be >= 1 MiB")


@dataclass(frozen=True, kw_only=True)
class TaskRetry(_Record):
    """What a task's in-worker retry needs of the escalation state (plan
    §5.4): the declared values and the counted hits still allowed (None:
    unlimited)."""

    declared_time_s: float
    declared_mem_bytes: U64
    time_retries_left: U32 | None = None
    mem_retries_left: U32 | None = None

    def validate(self) -> None:
        _positive_seconds("retry.declared_time_s", self.declared_time_s)


@dataclass(frozen=True, kw_only=True)
class WorkerSpec(_Record):
    name: WorkerName
    seq: U32
    run_id: RunId
    cores: U32
    mem_bytes: U64
    admission_cores: U32
    admission_mem_bytes: U64
    walltime_s: float
    grace_s: float
    term_lead_s: float
    plugin_version: str
    watchdog_interval_s: float
    memory_events_path: str | None = None
    fsync_interval_s: float
    per_task_tmpdir: bool
    io_buffer_bytes: U64
    kill_delay_s: float | None = None
    term_lead_kill_delay_s: float | None = None
    sigterm_wait_s: float | None = None
    task_output_files: TaskOutputFiles | None = None
    retry: WorkerRetry | None = None

    DEFAULT_KILL_DELAY_S: ClassVar[float] = 10.0
    DEFAULT_TERM_LEAD_KILL_DELAY_S: ClassVar[float] = 15.0
    DEFAULT_SIGTERM_WAIT_S: ClassVar[float] = 20.0

    def validate(self) -> None:
        expected = WorkerName.make(self.run_id, self.seq)
        if self.name != expected:
            raise ValueError(
                f"worker name {self.name} does not match run_id and seq ({expected})"
            )
        if self.cores == 0:
            raise ValueError("cores must be >= 1")
        if self.admission_cores == 0 or self.admission_cores > self.cores:
            raise ValueError(
                f"admission_cores {self.admission_cores} must be in "
                f"1..=cores ({self.cores})"
            )
        if self.admission_mem_bytes > self.mem_bytes:
            raise ValueError(
                f"admission_mem_bytes {self.admission_mem_bytes} exceeds "
                f"mem_bytes {self.mem_bytes}"
            )
        _whole_mib("mem_bytes", self.mem_bytes)
        _whole_mib("admission_mem_bytes", self.admission_mem_bytes)
        _whole_minutes("walltime_s", self.walltime_s)
        _whole_seconds("grace_s", self.grace_s)
        _seconds("term_lead_s", self.term_lead_s)
        if self.walltime_s <= self.grace_s + self.term_lead_s:
            raise ValueError(
                f"walltime_s {self.walltime_s} must exceed grace_s + term_lead_s "
                f"({self.grace_s + self.term_lead_s})"
            )
        _nonempty("plugin_version", self.plugin_version)
        _positive_seconds("watchdog_interval_s", self.watchdog_interval_s)
        _positive_seconds("fsync_interval_s", self.fsync_interval_s)
        if self.memory_events_path is not None:
            _path("memory_events_path", self.memory_events_path)
        if self.io_buffer_bytes == 0:
            raise ValueError("io_buffer_bytes must be >= 1")
        _opt_seconds("kill_delay_s", self.kill_delay_s)
        _opt_seconds("term_lead_kill_delay_s", self.term_lead_kill_delay_s)
        _opt_seconds("sigterm_wait_s", self.sigterm_wait_s)
        if self.retry is not None:
            self.retry.validate()


@dataclass(frozen=True, kw_only=True)
class Output(_Record):
    path: str
    is_directory: bool


@dataclass(frozen=True, kw_only=True)
class Task(_Record):
    task_id: TaskId
    rule: str
    kind: TaskKind
    workdir: str
    executable: str
    argv0: str
    args: list[str] | None = None
    script_file: str | None = None
    env_set: dict[str, str]
    env_unset: list[str]
    env_prepend: dict[str, str] | None = None
    outputs: list[Output]
    logs: list[str]
    threads: U32
    mem_limit_bytes: U64
    admission_mem_bytes: U64
    time_limit_s: float
    planned_time_s: float
    order: U32
    retry: TaskRetry | None = None

    def _validate_env(self) -> None:
        for key, value in self.env_set.items():
            _env_name(key)
            _no_nul("env_set value", value)
        for key in self.env_unset:
            _env_name(key)
            if key in self.env_set:
                raise ValueError(f"{key} is both in env_set and env_unset")
        for key, value in (self.env_prepend or {}).items():
            _env_name(key)
            _no_nul("env_prepend value", value)
            if key in self.env_set or key in self.env_unset:
                raise ValueError(f"{key} is in env_prepend and in env_set or env_unset")

    def validate_in(self, worker: WorkerSpec) -> None:
        _nonempty("rule", self.rule)
        _absolute_path("workdir", self.workdir)
        _path("executable", self.executable)
        _no_nul("argv0", self.argv0)
        if self.args is not None and self.script_file is None:
            for arg in self.args:
                _no_nul("args", arg)
        elif self.args is None and self.script_file is not None:
            _path("script_file", self.script_file)
        else:
            raise ValueError("exactly one of args and script_file must be given")
        self._validate_env()
        for output in self.outputs:
            _path("outputs.path", output.path)
        for log in self.logs:
            _path("logs", log)
        if self.threads == 0 or self.threads > worker.admission_cores:
            raise ValueError(
                f"threads {self.threads} must be in 1..=admission_cores "
                f"({worker.admission_cores})"
            )
        _whole_mib("mem_limit_bytes", self.mem_limit_bytes)
        _whole_mib("admission_mem_bytes", self.admission_mem_bytes)
        if self.admission_mem_bytes > self.mem_limit_bytes:
            raise ValueError(
                f"admission_mem_bytes {self.admission_mem_bytes} exceeds "
                f"mem_limit_bytes {self.mem_limit_bytes}"
            )
        if self.admission_mem_bytes > worker.admission_mem_bytes:
            raise ValueError(
                f"admission_mem_bytes {self.admission_mem_bytes} exceeds the "
                f"worker's {worker.admission_mem_bytes}"
            )
        _positive_seconds("time_limit_s", self.time_limit_s)
        _seconds("planned_time_s", self.planned_time_s)
        if self.retry is not None:
            self.retry.validate()


@dataclass(frozen=True, kw_only=True)
class Batch(_Record):
    """``workers/<run-id>/<seq>/batch.json`` (plan §3.1)."""

    FORMAT = "sls-batch"
    worker: WorkerSpec
    tasks: list[Task]

    def validate(self) -> None:
        try:
            self.worker.validate()
        except ValueError as e:
            raise ValueError(f"worker: {e}") from None
        if not self.tasks:
            raise ValueError("a batch has at least one task")
        for task in self.tasks:
            try:
                task.validate_in(self.worker)
            except ValueError as e:
                raise ValueError(f"task {task.task_id}: {e}") from None
        _unique("task_id", (t.task_id for t in self.tasks))
        _unique("order", (t.order for t in self.tasks))

    def tasks_in_order(self) -> list[Task]:
        return sorted(self.tasks, key=lambda t: t.order)


# ---------------------------------------------------------------------------
# manifest.jsonl

Outcome = Literal[
    "ok",
    "time_limit",
    "mem_limit",
    "oom_killed",
    "interrupted",
    "error",
    "error_sigkill",
]
NotStartedReason = Literal["does_not_fit", "walltime", "stopping"]
WorkerDoneReason = Literal["completed", "term_lead", "sigterm"]

CENSORED_OUTCOMES = frozenset({"time_limit", "mem_limit", "oom_killed", "interrupted"})


@dataclass(frozen=True, kw_only=True)
class ManifestHeader(_Record):
    FORMAT = "sls-manifest"
    worker: WorkerName
    run_id: RunId
    seq: U32
    slurm_job_id: SlurmJobId | None = None
    host: str
    pid: U32
    started_at: float
    plugin_version: str

    def validate(self) -> None:
        expected = WorkerName.make(self.run_id, self.seq)
        if self.worker != expected:
            raise ValueError(
                f"worker {self.worker} does not match run_id and seq ({expected})"
            )
        _nonempty("host", self.host)
        _seconds("started_at", self.started_at)
        _nonempty("plugin_version", self.plugin_version)


def _started_at(started_at: float, at: float) -> None:
    """``started_at`` is ``at - wall_s`` with ``wall_s`` from a monotonic
    clock, so it is not compared with ``at`` (a clock step may reorder
    them)."""
    del at
    _seconds("started_at", started_at)


@dataclass(frozen=True, kw_only=True)
class ManifestStarted(_Record):
    TAG_FIELD = "event"
    TAG = "started"
    task_id: TaskId
    at: float
    pid: U32

    def validate(self) -> None:
        _seconds("at", self.at)


@dataclass(frozen=True, kw_only=True)
class ManifestFinished(_Record):
    TAG_FIELD = "event"
    TAG = "finished"
    task_id: TaskId
    at: float
    started_at: float
    outcome: Outcome
    exit_code: I32 | None = None
    signal: I32 | None = None
    wall_s: float
    cpu_s: float
    peak_rss_bytes: U64
    maxrss_bytes: U64 | None = None
    overhead_s: float
    stdout_extents: list[tuple[U64, U64]]
    stderr_extents: list[tuple[U64, U64]]
    output_complete: bool

    def validate(self) -> None:
        _seconds("at", self.at)
        _started_at(self.started_at, self.at)
        _seconds("wall_s", self.wall_s)
        _seconds("cpu_s", self.cpu_s)
        _seconds("overhead_s", self.overhead_s)
        _extents("stdout_extents", self.stdout_extents)
        _extents("stderr_extents", self.stderr_extents)
        if self.exit_code is not None and self.signal is not None:
            raise ValueError("at most one of exit_code and signal")
        if self.outcome == "ok" and self.exit_code != 0:
            raise ValueError("outcome ok requires exit_code 0")
        if self.outcome != "ok" and self.exit_code == 0:
            raise ValueError(f"exit_code 0 with outcome {self.outcome}")


@dataclass(frozen=True, kw_only=True)
class ManifestNotStarted(_Record):
    TAG_FIELD = "event"
    TAG = "not_started"
    task_id: TaskId
    at: float
    reason: NotStartedReason

    def validate(self) -> None:
        _seconds("at", self.at)


@dataclass(frozen=True, kw_only=True)
class ManifestInterrupted(_Record):
    TAG_FIELD = "event"
    TAG = "interrupted"
    task_id: TaskId
    at: float
    started_at: float
    wall_s: float
    cpu_s: float
    peak_rss_bytes: U64
    maxrss_bytes: U64 | None = None
    overhead_s: float
    stdout_extents: list[tuple[U64, U64]]
    stderr_extents: list[tuple[U64, U64]]
    output_complete: bool

    def validate(self) -> None:
        _seconds("at", self.at)
        _started_at(self.started_at, self.at)
        _seconds("wall_s", self.wall_s)
        _seconds("cpu_s", self.cpu_s)
        _seconds("overhead_s", self.overhead_s)
        _extents("stdout_extents", self.stdout_extents)
        _extents("stderr_extents", self.stderr_extents)


@dataclass(frozen=True, kw_only=True)
class ManifestRetried(_Record):
    """The worker runs the task again after the ``finished`` line before
    this one hit its time or memory limit (in-worker retry, Q9); the lines
    after it belong to attempt ``attempt``, with these limits."""

    TAG_FIELD = "event"
    TAG = "retried"
    task_id: TaskId
    at: float
    attempt: U32
    time_limit_s: float
    mem_limit_bytes: U64
    admission_mem_bytes: U64
    planned_time_s: float

    def validate(self) -> None:
        _seconds("at", self.at)
        if self.attempt < 2:
            raise ValueError(f"retried attempt {self.attempt} must be >= 2")
        _positive_seconds("time_limit_s", self.time_limit_s)
        _seconds("planned_time_s", self.planned_time_s)
        _whole_mib("mem_limit_bytes", self.mem_limit_bytes)
        _whole_mib("admission_mem_bytes", self.admission_mem_bytes)
        if self.admission_mem_bytes > self.mem_limit_bytes:
            raise ValueError("admission_mem_bytes exceeds mem_limit_bytes")


@dataclass(frozen=True, kw_only=True)
class ManifestWorkerDone(_Record):
    TAG_FIELD = "event"
    TAG = "worker_done"
    at: float
    reason: WorkerDoneReason

    def validate(self) -> None:
        _seconds("at", self.at)


ManifestTaskLine = Union[  # noqa: UP007 (a runtime alias; must be a Union)
    ManifestStarted, ManifestFinished, ManifestNotStarted, ManifestInterrupted
]
ManifestLine = Union[  # noqa: UP007
    ManifestStarted,
    ManifestFinished,
    ManifestNotStarted,
    ManifestInterrupted,
    ManifestRetried,
    ManifestWorkerDone,
]


@dataclass(frozen=True)
class RetriedAttempt:
    """An attempt the worker retried itself (Q9): its last ``finished``
    line (a limit hit) and the ``retried`` line with the next attempt's
    limits."""

    finished: ManifestFinished
    retried: ManifestRetried


@dataclass
class ManifestSummary:
    """The state of a worker as its manifest records it."""

    #: The last line per task of its last attempt (last line wins). A task
    #: whose last line is ``retried`` (the worker ended before the retry
    #: started) has none here.
    tasks: dict[TaskId, ManifestTaskLine] = field(default_factory=dict)
    #: Per task, the attempts the worker retried itself, in order.
    retried: dict[TaskId, list[RetriedAttempt]] = field(default_factory=dict)
    worker_done: ManifestWorkerDone | None = None

    @classmethod
    def from_lines(cls, lines: Iterable[ManifestLine]) -> ManifestSummary:
        summary = cls()
        for line in lines:
            if isinstance(line, ManifestWorkerDone):
                summary.worker_done = line
            elif isinstance(line, ManifestRetried):
                last = summary.tasks.pop(line.task_id, None)
                if isinstance(last, ManifestFinished):
                    summary.retried.setdefault(line.task_id, []).append(
                        RetriedAttempt(last, line)
                    )
            else:
                summary.tasks[line.task_id] = line
        return summary

    def last_retry(self, task_id: TaskId) -> ManifestRetried | None:
        """The ``retried`` line of the task's last attempt, if any."""
        attempts = self.retried.get(task_id)
        return attempts[-1].retried if attempts else None


# ---------------------------------------------------------------------------
# runs/: active.jsonl, the run index, .tasks.json

ActiveEvent = Literal["start", "end"]
Liveness = Literal["flock", "heartbeat"]


@dataclass(frozen=True, kw_only=True)
class ActiveLine(_Record):
    """A line of ``runs/active.jsonl``; every line has the envelope."""

    FORMAT = "sls-active"
    event: ActiveEvent
    run_id: RunId
    at: float
    by: RunId | None = None

    def validate(self) -> None:
        _seconds("at", self.at)
        if self.event == "start" and self.by is not None:
            raise ValueError("`by` is only allowed on end lines")


def open_runs(lines: Iterable[ActiveLine]) -> list[RunId]:
    """Runs with a ``start`` and no ``end``, in order of first start."""
    started: list[RunId] = []
    ended: set[RunId] = set()
    for line in lines:
        if line.event == "start":
            if line.run_id not in started:
                started.append(line.run_id)
        else:
            ended.add(line.run_id)
    return [r for r in started if r not in ended]


@dataclass(frozen=True, kw_only=True)
class RunIndexHeader(_Record):
    FORMAT = "sls-run-index"
    run_id: RunId
    host: str
    boot_id: str | None = None
    pid: U32
    pid_start_ticks: U64
    started_at: float
    plugin_version: str
    snakemake_version: str
    liveness: Liveness

    def validate(self) -> None:
        _nonempty("host", self.host)
        if self.boot_id is not None:
            _nonempty("boot_id", self.boot_id)
        _seconds("started_at", self.started_at)
        _nonempty("plugin_version", self.plugin_version)
        _nonempty("snakemake_version", self.snakemake_version)


@dataclass(frozen=True, kw_only=True)
class _RunIndexEvent(_Record):
    TAG_FIELD = "event"
    at: float

    def validate(self) -> None:
        _seconds("at", self.at)


@dataclass(frozen=True, kw_only=True)
class RunIndexSubmitting(_RunIndexEvent):
    TAG = "submitting"
    seq: U32


@dataclass(frozen=True, kw_only=True)
class RunIndexSubmitted(_RunIndexEvent):
    TAG = "submitted"
    seq: U32
    slurm_job_id: SlurmJobId
    run_id: RunId | None = None


@dataclass(frozen=True, kw_only=True)
class RunIndexAbandoned(_RunIndexEvent):
    TAG = "abandoned"
    seq: U32
    run_id: RunId | None = None


@dataclass(frozen=True, kw_only=True)
class RunIndexCollected(_RunIndexEvent):
    TAG = "collected"
    seq: U32
    run_id: RunId | None = None


@dataclass(frozen=True, kw_only=True)
class RunIndexCancelled(_RunIndexEvent):
    TAG = "cancelled"


@dataclass(frozen=True, kw_only=True)
class RunIndexWorkerCancelled(_RunIndexEvent):
    """One worker was cancelled for a fatal pending reason (plan §1.1 step
    2, A1); the run goes on."""

    TAG = "worker_cancelled"
    seq: U32
    worker: WorkerName
    slurm_job_id: SlurmJobId | None = None
    reason: str
    sacct: str | None = None
    submitted_at: float
    first_seen_at: float
    last_seen_at: float
    jobs: list[str]
    #: Given for a worker of another run that this run adopted (P7).
    run_id: RunId | None = None

    def validate(self) -> None:
        super().validate()
        _nonempty("reason", self.reason)
        _seconds("submitted_at", self.submitted_at)
        _seconds("first_seen_at", self.first_seen_at)
        _seconds("last_seen_at", self.last_seen_at)
        if self.last_seen_at < self.first_seen_at:
            raise ValueError(
                f"last_seen_at {self.last_seen_at} is before first_seen_at "
                f"{self.first_seen_at}"
            )
        if self.worker.seq != self.seq:
            raise ValueError(f"worker {self.worker} does not have seq {self.seq}")
        if self.run_id is not None and self.worker.run_id != self.run_id:
            raise ValueError(
                f"worker {self.worker} does not belong to run {self.run_id}"
            )


@dataclass(frozen=True, kw_only=True)
class RunIndexAdopted(_RunIndexEvent):
    TAG = "adopted"
    run_id: RunId
    seq: U32
    slurm_job_id: SlurmJobId | None = None


@dataclass(frozen=True, kw_only=True)
class RunIndexAlive(_RunIndexEvent):
    TAG = "alive"


@dataclass(frozen=True, kw_only=True)
class RunIndexEnded(_RunIndexEvent):
    TAG = "ended"
    recovered_by: RunId | None = None


RunIndexLine = Union[  # noqa: UP007
    RunIndexSubmitting,
    RunIndexSubmitted,
    RunIndexAbandoned,
    RunIndexCollected,
    RunIndexCancelled,
    RunIndexWorkerCancelled,
    RunIndexAdopted,
    RunIndexAlive,
    RunIndexEnded,
]


@dataclass(frozen=True, kw_only=True)
class TaskPaths(_Record):
    task_id: TaskId
    rule: str
    kind: TaskKind
    outputs: list[Output]
    logs: list[str]
    inputs: list[Output]
    #: Deprecated, ignored: written by plugin versions that reused orphan
    #: results (removed, R4); still accepted in older files.
    shellcmd_sha256: Sha256Hex | None = None
    version_hash: str
    version_first_seen: float
    factor_group: str | None = None
    wildcards: list[tuple[str, str]]
    params: list[tuple[str, str]]
    input_key: str | None = None
    attempt: U32
    threads: U32
    constraint: str | None = None


@dataclass(frozen=True, kw_only=True)
class WorkerTasks(_Record):
    """``runs/<run-id>/<seq>.tasks.json``."""

    FORMAT = "sls-tasks"
    run_id: RunId
    seq: U32
    worker: WorkerName
    tasks: list[TaskPaths]

    def validate(self) -> None:
        expected = WorkerName.make(self.run_id, self.seq)
        if self.worker != expected:
            raise ValueError(
                f"worker {self.worker} does not match run_id and seq ({expected})"
            )
        if not self.tasks:
            raise ValueError("a worker has at least one task")
        _unique("task_id", (t.task_id for t in self.tasks))
        for task in self.tasks:
            try:
                _nonempty("rule", task.rule)
                for output in task.outputs:
                    _absolute_path("outputs.path", output.path)
                for entry in task.inputs:
                    _absolute_path("inputs.path", entry.path)
                for path in task.logs:
                    _absolute_path("logs", path)
                _nonempty("version_hash", task.version_hash)
                _seconds("version_first_seen", task.version_first_seen)
                _pairs("wildcard", task.wildcards)
                _pairs("param", task.params)
                if task.attempt == 0:
                    raise ValueError("attempt must be >= 1")
                if task.threads == 0:
                    raise ValueError("threads must be >= 1")
                if task.constraint is not None:
                    _constraint("constraint", task.constraint)
            except ValueError as e:
                raise ValueError(f"task {task.task_id}: {e}") from None


# ---------------------------------------------------------------------------
# history/

HistoryOutcome = Literal[
    "ok", "time_limit", "mem_limit", "oom_killed", "interrupted", "error"
]


@dataclass(frozen=True, kw_only=True)
class HistoryRecord(_Record):
    """One observation; every line of a history file has the envelope."""

    FORMAT = "sls-history"
    at: float
    run_id: RunId
    worker: WorkerName
    task_id: TaskId
    rule: str
    version_hash: str
    version_first_seen: float
    factor_group: str | None = None
    wildcards: list[tuple[str, str]]
    params: list[tuple[str, str]]
    threads: U32
    input_key: str | None = None
    attempt: U32
    outcome: HistoryOutcome
    wall_s: float
    overhead_s: float
    peak_rss_bytes: U64
    time_limit_s: float
    mem_limit_bytes: U64
    slurm_job_id: SlurmJobId | None = None
    host: str
    constraint: str | None = None
    #: The attempt within the worker (in-worker retries, Q9); None: 1.
    worker_attempt: U32 | None = None

    def key(self) -> tuple[RunId, WorkerName, TaskId, int]:
        return (self.run_id, self.worker, self.task_id, self.worker_attempt or 1)

    def validate(self) -> None:
        _seconds("at", self.at)
        if self.worker.run_id != self.run_id:
            raise ValueError(
                f"worker {self.worker} does not belong to run {self.run_id}"
            )
        _nonempty("rule", self.rule)
        _nonempty("version_hash", self.version_hash)
        _seconds("version_first_seen", self.version_first_seen)
        _pairs("wildcard", self.wildcards)
        _pairs("param", self.params)
        if self.threads == 0:
            raise ValueError("threads must be >= 1")
        if self.attempt == 0:
            raise ValueError("attempt must be >= 1")
        _seconds("wall_s", self.wall_s)
        _seconds("overhead_s", self.overhead_s)
        _positive_seconds("time_limit_s", self.time_limit_s)
        _nonempty("host", self.host)
        if self.constraint is not None:
            _constraint("constraint", self.constraint)
        if self.worker_attempt is not None and self.worker_attempt < 1:
            raise ValueError("worker_attempt must be >= 1")


def dedup_history(records: Iterable[HistoryRecord]) -> list[HistoryRecord]:
    """Keeps the first record per (run_id, worker, task_id, worker_attempt)."""
    seen: set[tuple[RunId, WorkerName, TaskId, int]] = set()
    result = []
    for record in records:
        if record.key() not in seen:
            seen.add(record.key())
            result.append(record)
    return result


@dataclass(frozen=True, kw_only=True)
class HistoryCompacted(_Record):
    """``history/<rule>/compacted.json``."""

    FORMAT = "sls-history-compacted"
    rule: str
    files: list[str]
    obsolete: list[str]
    written_at: float
    written_by: RunId

    def validate(self) -> None:
        _nonempty("rule", self.rule)
        for name in [*self.files, *self.obsolete]:
            if not name or "/" in name or "\0" in name or name in (".", ".."):
                raise ValueError(f"invalid file name {name!r}")
        _unique("file", [*self.files, *self.obsolete])
        _seconds("written_at", self.written_at)


@dataclass(frozen=True, kw_only=True)
class ModelSnapshot(_Record):
    """``history/<rule>/model.json``; ``model`` belongs to sls-predict."""

    FORMAT = "sls-model"
    rule: str
    fitted_at: float
    n_records: U64
    model_token: str
    model: dict[str, Any]

    def validate(self) -> None:
        _nonempty("rule", self.rule)
        _seconds("fitted_at", self.fitted_at)


# ---------------------------------------------------------------------------
# Claim files (heartbeat mode).

ClaimPurpose = Literal["recovery", "compaction"]


@dataclass(frozen=True, kw_only=True)
class Claim(_Record):
    """``runs/<dead-id>.recovering.<n>`` or the heartbeat-mode compaction
    claim: the claimant and how to judge its liveness."""

    FORMAT = "sls-claim"
    purpose: ClaimPurpose
    target: str
    claimant: RunId
    host: str
    boot_id: str | None = None
    pid: U32
    pid_start_ticks: U64
    at: float

    def validate(self) -> None:
        if self.purpose == "recovery":
            try:
                target = RunId(self.target)
            except ValueError as e:
                raise ValueError(f"recovery target: {e}") from None
            if target == self.claimant:
                raise ValueError("a run cannot recover itself")
        else:
            _nonempty("target", self.target)
        _nonempty("host", self.host)
        if self.boot_id is not None:
            _nonempty("boot_id", self.boot_id)
        _seconds("at", self.at)


# ---------------------------------------------------------------------------
# The plan protocol.

HeldState = Literal["held", "submitting"]
PlanTimeStatistic = Literal["mean", "median"]
AdmissionMemory = Literal["limit", "median"]
CalibrationState = Literal["sampling", "done"]
PackReason = Literal["full", "hold_time", "nothing_more", "long_run", "calibration"]


@dataclass(frozen=True, kw_only=True)
class ColdStartResources(_Record):
    runtime_s: float | None = None
    mem_bytes: U64 | None = None


@dataclass(frozen=True, kw_only=True)
class Features(_Record):
    rule: str
    version_hash: str
    version_first_seen: float
    factor_group: str | None = None
    wildcards: list[tuple[str, str]]
    params: list[tuple[str, str]]
    threads: U32
    input_key: str | None = None
    resources: ColdStartResources
    #: The Slurm ``--constraint`` (the ``constraint`` resource); None: none.
    constraint: str | None = None

    def validate(self) -> None:
        _nonempty("rule", self.rule)
        _nonempty("version_hash", self.version_hash)
        _seconds("version_first_seen", self.version_first_seen)
        _pairs("wildcard", self.wildcards)
        _pairs("param", self.params)
        if self.threads == 0:
            raise ValueError("threads must be >= 1")
        if self.resources.runtime_s is not None:
            _positive_seconds("resources.runtime_s", self.resources.runtime_s)
        if self.constraint is not None:
            _constraint("constraint", self.constraint)


@dataclass(frozen=True, kw_only=True)
class Limits(_Record):
    time_limit_s: float | None = None
    mem_limit_bytes: U64 | None = None
    #: The bound the run is known to exceed after its last limit hit:
    #: max(the limit it hit, its wall time / peak).
    time_exceeded_s: float | None = None
    mem_exceeded_bytes: U64 | None = None

    def validate(self) -> None:
        if self.time_limit_s is not None:
            _positive_seconds("time_limit_s", self.time_limit_s)
        if self.mem_limit_bytes is not None:
            _whole_mib("mem_limit_bytes", self.mem_limit_bytes)
        if self.time_exceeded_s is not None:
            _positive_seconds("time_exceeded_s", self.time_exceeded_s)
        if self.mem_exceeded_bytes == 0:
            raise ValueError("mem_exceeded_bytes must be > 0")


@dataclass(frozen=True, kw_only=True)
class TaskFlags(_Record):
    blocked: bool
    fallback: bool
    own_worker: bool


@dataclass(frozen=True, kw_only=True)
class PlanTask(_Record):
    task_id: TaskId
    state: HeldState
    features: Features
    flags: TaskFlags
    not_before: float | None = None
    packable_since: float | None = None
    escalated: Limits | None = None

    def validate(self) -> None:
        self.features.validate()
        _opt_seconds("not_before", self.not_before)
        _opt_seconds("packable_since", self.packable_since)
        if self.escalated is not None:
            self.escalated.validate()


@dataclass(frozen=True, kw_only=True)
class WorkerShape(_Record):
    cores: U32
    mem_bytes: U64


@dataclass(frozen=True, kw_only=True)
class Pool(_Record):
    """The worker memory caps of the tasks of one Slurm constraint."""

    constraint: str
    max_worker_mem_bytes: U64
    max_worker_overhead_bytes: U64
    shapes: list[WorkerShape]

    def validate(self) -> None:
        _constraint("constraint", self.constraint)
        if not self.shapes:
            raise ValueError("at least one worker shape")
        for shape in self.shapes:
            if shape.cores == 0:
                raise ValueError("shape cores must be >= 1")
            if shape.mem_bytes > self.max_worker_mem_bytes:
                raise ValueError(
                    f"shape memory {shape.mem_bytes} exceeds max_worker_mem_bytes"
                )
            _whole_mib("shapes.mem_bytes", shape.mem_bytes)
        _whole_mib("max_worker_mem_bytes", self.max_worker_mem_bytes)


@dataclass(frozen=True, kw_only=True)
class PlanSettings(_Record):
    hold_time_s: float
    target_worker_time_s: float
    slack: float
    walltime_extra_s: float
    shapes: list[WorkerShape]
    max_worker_cores: U32
    max_worker_mem_bytes: U64
    max_walltime_s: float
    max_tasks_per_worker: U32
    fallback_tasks_per_worker: U32
    grace_s: float
    term_lead_s: float
    worker_overhead_base_bytes: U64
    max_worker_overhead_bytes: U64
    io_buffer_bytes: U64
    time_quantile: float
    mem_quantile: float
    time_floor_s: float
    mem_floor_bytes: U64
    calibration_runs: U32
    calibration_max_wait_s: float
    plan_time_statistic: PlanTimeStatistic
    admission_memory: AdmissionMemory
    cold_start_runtime_s: float
    default_mem_bytes: U64
    max_limit_retries: U32

    def validate(self) -> None:
        _seconds("hold_time_s", self.hold_time_s)
        _positive_seconds("target_worker_time_s", self.target_worker_time_s)
        if not (math.isfinite(self.slack) and self.slack >= 1):
            raise ValueError(f"slack must be >= 1, got {self.slack}")
        _seconds("walltime_extra_s", self.walltime_extra_s)
        if not self.shapes:
            raise ValueError("at least one worker shape")
        for shape in self.shapes:
            if shape.cores == 0 or shape.cores > self.max_worker_cores:
                raise ValueError(
                    f"shape cores {shape.cores} must be in 1..=max_worker_cores"
                )
            if shape.mem_bytes > self.max_worker_mem_bytes:
                raise ValueError(
                    f"shape memory {shape.mem_bytes} exceeds max_worker_mem_bytes"
                )
        _whole_minutes("max_walltime_s", self.max_walltime_s)
        if self.max_tasks_per_worker == 0:
            raise ValueError("max_tasks_per_worker must be >= 1")
        if self.fallback_tasks_per_worker == 0:
            raise ValueError("fallback_tasks_per_worker must be >= 1")
        _whole_seconds("grace_s", self.grace_s)
        _seconds("term_lead_s", self.term_lead_s)
        _quantile("time_quantile", self.time_quantile)
        _quantile("mem_quantile", self.mem_quantile)
        for shape in self.shapes:
            _whole_mib("shapes.mem_bytes", shape.mem_bytes)
        _whole_mib("max_worker_mem_bytes", self.max_worker_mem_bytes)
        _whole_mib("mem_floor_bytes", self.mem_floor_bytes)
        _whole_mib("default_mem_bytes", self.default_mem_bytes)
        _seconds("time_floor_s", self.time_floor_s)
        _seconds("calibration_max_wait_s", self.calibration_max_wait_s)
        _positive_seconds("cold_start_runtime_s", self.cold_start_runtime_s)


@dataclass(frozen=True, kw_only=True)
class CalibrationGroup(_Record):
    rule: str
    version_hash: str
    factor_group: str | None = None
    state: CalibrationState
    sample: list[TaskId]
    #: The sampled tasks not collected yet (see the ``collected`` request).
    outstanding: list[TaskId]
    started_at: float

    def validate(self) -> None:
        _nonempty("rule", self.rule)
        _nonempty("version_hash", self.version_hash)
        _unique("sample task_id", self.sample)
        _unique("outstanding task_id", self.outstanding)
        for task in self.outstanding:
            if task not in self.sample:
                raise ValueError(f"outstanding task {task} is not in the sample")
        _seconds("started_at", self.started_at)


@dataclass(frozen=True, kw_only=True)
class RunningSummary(_Record):
    pending: U32
    running: U32


@dataclass(frozen=True, kw_only=True)
class Distribution(_Record):
    mean: float
    median: float
    sd_log: float

    def validate(self) -> None:
        for name, v in (
            ("mean", self.mean),
            ("median", self.median),
            ("sd_log", self.sd_log),
        ):
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {v}")


@dataclass(frozen=True, kw_only=True)
class Prediction(_Record):
    time_limit_s: float
    mem_limit_bytes: U64
    planned_time_s: float
    admission_mem_bytes: U64
    time: Distribution
    mem: Distribution
    cold_start: bool

    def validate(self) -> None:
        _positive_seconds("time_limit_s", self.time_limit_s)
        _seconds("planned_time_s", self.planned_time_s)
        _whole_mib("mem_limit_bytes", self.mem_limit_bytes)
        if self.admission_mem_bytes > self.mem_limit_bytes:
            raise ValueError("admission_mem_bytes exceeds mem_limit_bytes")
        self.time.validate()
        self.mem.validate()


@dataclass(frozen=True, kw_only=True)
class TaskPrediction(_Record):
    task_id: TaskId
    prediction: Prediction


@dataclass(frozen=True, kw_only=True)
class PackedTask(_Record):
    task_id: TaskId
    time_limit_s: float
    mem_limit_bytes: U64
    admission_mem_bytes: U64
    planned_time_s: float
    order: U32


@dataclass(frozen=True, kw_only=True)
class PackedWorker(_Record):
    cores: U32
    mem_bytes: U64
    admission_cores: U32
    admission_mem_bytes: U64
    walltime_s: float
    reason: PackReason
    tasks: list[PackedTask]
    #: The Slurm ``--constraint`` of all its tasks; None: none.
    constraint: str | None = None

    def validate(self) -> None:
        if (
            self.cores == 0
            or self.admission_cores == 0
            or self.admission_cores > self.cores
        ):
            raise ValueError(
                f"admission_cores {self.admission_cores} must be in "
                f"1..=cores ({self.cores})"
            )
        if self.admission_mem_bytes > self.mem_bytes:
            raise ValueError("admission_mem_bytes exceeds mem_bytes")
        _whole_mib("mem_bytes", self.mem_bytes)
        _whole_mib("admission_mem_bytes", self.admission_mem_bytes)
        _whole_minutes("walltime_s", self.walltime_s)
        if not self.tasks:
            raise ValueError("a worker has at least one task")
        for task in self.tasks:
            _positive_seconds("time_limit_s", task.time_limit_s)
            _seconds("planned_time_s", task.planned_time_s)
            _whole_mib("mem_limit_bytes", task.mem_limit_bytes)
            _whole_mib("admission_mem_bytes", task.admission_mem_bytes)
            if (
                task.admission_mem_bytes > task.mem_limit_bytes
                or task.admission_mem_bytes > self.admission_mem_bytes
            ):
                raise ValueError(
                    f"task {task.task_id}: admission_mem_bytes exceeds its "
                    "limit or the worker's"
                )
        _unique("task_id", (t.task_id for t in self.tasks))
        _unique("order", (t.order for t in self.tasks))
        if self.constraint is not None:
            _constraint("constraint", self.constraint)


def _validate_predictions(predictions: Iterable[TaskPrediction]) -> None:
    for p in predictions:
        try:
            p.prediction.validate()
        except ValueError as e:
            raise ValueError(f"task {p.task_id}: {e}") from None


# State changes reported by pack.


@dataclass(frozen=True, kw_only=True)
class CalibrationSampled(_Record):
    TAG_FIELD = "change"
    TAG = "calibration_sampled"
    rule: str
    version_hash: str
    factor_group: str | None = None
    sample: list[TaskId]
    started_at: float

    def validate(self) -> None:
        _nonempty("rule", self.rule)
        _nonempty("version_hash", self.version_hash)
        _unique("sample task_id", self.sample)
        _seconds("started_at", self.started_at)


@dataclass(frozen=True, kw_only=True)
class CalibrationDone(_Record):
    TAG_FIELD = "change"
    TAG = "calibration_done"
    rule: str
    version_hash: str
    factor_group: str | None = None
    at: float

    def validate(self) -> None:
        _nonempty("rule", self.rule)
        _nonempty("version_hash", self.version_hash)
        _seconds("at", self.at)


@dataclass(frozen=True, kw_only=True)
class PackableSince(_Record):
    TAG_FIELD = "change"
    TAG = "packable_since"
    task_id: TaskId
    packable_since: float | None = None

    def validate(self) -> None:
        _opt_seconds("packable_since", self.packable_since)


StateChange = Union[CalibrationSampled, CalibrationDone, PackableSince]  # noqa: UP007

CalibrationKey = tuple[str, str, str | None]


@dataclass
class ReplayMirror:
    """The plugin's mirror of the co-process state that ``pack`` reports
    (R14): calibration groups and packable-since times. After a co-process
    restart, :meth:`calibration_request` rebuilds the ``calibration`` replay
    request and :attr:`packable_since` gives the ``packable_since`` of each
    re-added task."""

    groups: dict[CalibrationKey, CalibrationGroup] = field(default_factory=dict)
    packable_since: dict[TaskId, float] = field(default_factory=dict)

    def apply(self, changes: Iterable[StateChange]) -> None:
        for change in changes:
            if isinstance(change, CalibrationSampled):
                key = (change.rule, change.version_hash, change.factor_group)
                self.groups[key] = CalibrationGroup(
                    rule=change.rule,
                    version_hash=change.version_hash,
                    factor_group=change.factor_group,
                    state="sampling",
                    sample=list(change.sample),
                    outstanding=list(change.sample),
                    started_at=change.started_at,
                )
            elif isinstance(change, CalibrationDone):
                key = (change.rule, change.version_hash, change.factor_group)
                group = self.groups.get(key)
                self.groups[key] = (
                    dataclasses.replace(group, state="done")
                    if group is not None
                    else CalibrationGroup(
                        rule=change.rule,
                        version_hash=change.version_hash,
                        factor_group=change.factor_group,
                        state="done",
                        sample=[],
                        outstanding=[],
                        started_at=change.at,
                    )
                )
            elif change.packable_since is None:
                self.packable_since.pop(change.task_id, None)
            else:
                self.packable_since[change.task_id] = change.packable_since

    def collected(
        self,
        task_ids: Iterable[TaskId],
        rehold: Iterable[tuple[TaskId, TaskId]] = (),
    ) -> CollectedRequest | None:
        """Records collected tasks (whatever their outcome) and returns the
        ``collected`` request to send (with id 0; set the real one), or
        None if there is nothing to send.

        ``rehold``: (old id, new id) of runs whose worker ended abnormally
        before they ran to an end (Sebastian, 2026-12-08). An outstanding
        sample task among them is not collected: its re-held task takes its
        place in the sample (as ``plan --serve`` does with ``resampled``)."""
        ids = list(task_ids)
        if not ids:
            return None
        outstanding = {t for g in self.groups.values() for t in g.outstanding}
        resampled = [
            Resampled(old_task_id=old, task_id=new)
            for old, new in rehold
            if old in outstanding
        ]
        swap = {r.old_task_id: r.task_id for r in resampled}
        done = set(ids)
        for key, group in self.groups.items():
            if any(t in done for t in group.outstanding):
                self.groups[key] = dataclasses.replace(
                    group,
                    sample=[swap.get(t, t) for t in group.sample],
                    outstanding=[
                        swap.get(t, t)
                        for t in group.outstanding
                        if t not in done or t in swap
                    ],
                )
        self.forget(ids)
        return CollectedRequest(id=0, task_ids=ids, resampled=resampled or None)

    def forget(self, task_ids: Iterable[TaskId]) -> None:
        """Tasks that left the held set (submitted or removed)."""
        for task_id in task_ids:
            self.packable_since.pop(task_id, None)

    def removed(self, task_ids: Iterable[TaskId]) -> None:
        """Tasks sent with ``remove``: forgotten, and, like ``plan --serve``
        does, no longer outstanding in a calibration sample (a removed
        sample task will never be collected)."""
        ids = set(task_ids)
        for key, group in self.groups.items():
            if any(t in ids for t in group.outstanding):
                self.groups[key] = dataclasses.replace(
                    group, outstanding=[t for t in group.outstanding if t not in ids]
                )
        self.forget(ids)

    def calibration_request(self, request_id: int) -> CalibrationRequest:
        return CalibrationRequest(id=request_id, groups=list(self.groups.values()))


# Requests (plugin → plan --serve).


@dataclass(frozen=True, kw_only=True)
class _Request(_Record):
    TAG_FIELD = "op"
    id: U64


@dataclass(frozen=True, kw_only=True)
class HelloRequest(_Request):
    TAG = "hello"
    FORMAT = "sls-plan-request"
    plugin_version: str
    state_dir: str
    run_id: RunId
    settings: PlanSettings

    def validate(self) -> None:
        _nonempty("plugin_version", self.plugin_version)
        _absolute_path("state_dir", self.state_dir)
        self.settings.validate()


@dataclass(frozen=True, kw_only=True)
class AddRequest(_Request):
    TAG = "add"
    tasks: list[PlanTask]

    def validate(self) -> None:
        for task in self.tasks:
            try:
                task.validate()
            except ValueError as e:
                raise ValueError(f"task {task.task_id}: {e}") from None
        _unique("task_id", (t.task_id for t in self.tasks))


@dataclass(frozen=True, kw_only=True)
class UpdateRequest(_Request):
    TAG = "update"
    task_id: TaskId
    flags: TaskFlags
    not_before: float | None = None
    escalated: Limits | None = None

    def validate(self) -> None:
        _opt_seconds("not_before", self.not_before)
        if self.escalated is not None:
            self.escalated.validate()


@dataclass(frozen=True, kw_only=True)
class RemoveRequest(_Request):
    TAG = "remove"
    task_ids: list[TaskId]

    def validate(self) -> None:
        _unique("task_id", self.task_ids)


@dataclass(frozen=True, kw_only=True)
class UnblockRequest(_Request):
    """Clears the ``blocked`` flag of many held tasks (P7R4-2)."""

    TAG = "unblock"
    task_ids: list[TaskId]

    def validate(self) -> None:
        _unique("task_id", self.task_ids)


@dataclass(frozen=True, kw_only=True)
class ObserveRequest(_Request):
    TAG = "observe"
    records: list[HistoryRecord]

    def validate(self) -> None:
        for record in self.records:
            record.validate()


@dataclass(frozen=True, kw_only=True)
class PoolsRequest(_Request):
    """The worker memory caps per constraint; a pool replaces an earlier
    one of the same constraint."""

    TAG = "pools"
    pools: list[Pool]

    def validate(self) -> None:
        for pool in self.pools:
            pool.validate()
        _unique("constraint", (p.constraint for p in self.pools))


@dataclass(frozen=True, kw_only=True)
class CalibrationRequest(_Request):
    TAG = "calibration"
    groups: list[CalibrationGroup]

    def validate(self) -> None:
        for group in self.groups:
            group.validate()


@dataclass(frozen=True, kw_only=True)
class PackRequest(_Request):
    TAG = "pack"
    now: float
    running: RunningSummary
    inbox_quiet: bool
    #: At most this many workers (the worker cap, P10); None: no limit.
    max_new_workers: U32 | None = None

    def validate(self) -> None:
        _seconds("now", self.now)
        if self.max_new_workers is not None and not (
            0 <= self.max_new_workers <= U32_MAX
        ):
            raise ValueError(f"max_new_workers {self.max_new_workers} out of range")


@dataclass(frozen=True, kw_only=True)
class SubmittedRequest(_Request):
    TAG = "submitted"
    task_ids: list[TaskId]

    def validate(self) -> None:
        _unique("task_id", self.task_ids)


@dataclass(frozen=True, kw_only=True)
class Resampled(_Record):
    """A sample task of an abnormally ended worker that did not run to an
    end, and the id of its re-held task (Sebastian, 2026-12-08)."""

    old_task_id: TaskId
    task_id: TaskId


@dataclass(frozen=True, kw_only=True)
class CollectedRequest(_Request):
    """Tasks that were collected, whatever their outcome (rule 5), except
    the ``resampled`` ones: their re-held task takes their place in the
    calibration sample."""

    TAG = "collected"
    task_ids: list[TaskId]
    resampled: list[Resampled] | None = None

    def validate(self) -> None:
        _unique("task_id", self.task_ids)
        if self.resampled is not None:
            ids = set(self.task_ids)
            for r in self.resampled:
                if r.old_task_id not in ids:
                    raise ValueError(
                        f"resampled task {r.old_task_id} is not among task_ids"
                    )
            _unique("resampled old_task_id", (r.old_task_id for r in self.resampled))
            _unique("resampled task_id", (r.task_id for r in self.resampled))


@dataclass(frozen=True, kw_only=True)
class ReleaseRequest(_Request):
    TAG = "release"
    task_ids: list[TaskId]
    not_before: float | None = None

    def validate(self) -> None:
        _unique("task_id", self.task_ids)
        _opt_seconds("not_before", self.not_before)


@dataclass(frozen=True, kw_only=True)
class PredictRequest(_Request):
    TAG = "predict"
    features: Features
    escalated: Limits | None = None

    def validate(self) -> None:
        self.features.validate()
        if self.escalated is not None:
            self.escalated.validate()


@dataclass(frozen=True, kw_only=True)
class ShutdownRequest(_Request):
    TAG = "shutdown"


PlanRequest = Union[  # noqa: UP007
    AddRequest,
    UpdateRequest,
    RemoveRequest,
    UnblockRequest,
    ObserveRequest,
    PoolsRequest,
    CalibrationRequest,
    PackRequest,
    SubmittedRequest,
    CollectedRequest,
    ReleaseRequest,
    PredictRequest,
    ShutdownRequest,
]

# Replies (plan --serve → plugin).


@dataclass(frozen=True, kw_only=True)
class _Reply(_Record):
    TAG_FIELD = "op"
    id: U64


@dataclass(frozen=True, kw_only=True)
class HelloReply(_Reply):
    TAG = "hello"
    FORMAT = "sls-plan-reply"
    binary_version: str

    def validate(self) -> None:
        _nonempty("binary_version", self.binary_version)


@dataclass(frozen=True, kw_only=True)
class AddReply(_Reply):
    TAG = "add"
    predictions: list[TaskPrediction]

    def validate(self) -> None:
        _validate_predictions(self.predictions)
        _unique("task_id", (p.task_id for p in self.predictions))


@dataclass(frozen=True, kw_only=True)
class PackReply(_Reply):
    TAG = "pack"
    workers: list[PackedWorker]
    changed_predictions: list[TaskPrediction]
    model_token: str
    state_changes: list[StateChange]

    def validate(self) -> None:
        for change in self.state_changes:
            change.validate()
        for worker in self.workers:
            worker.validate()
        _unique("task_id", (t.task_id for w in self.workers for t in w.tasks))
        _validate_predictions(self.changed_predictions)


@dataclass(frozen=True, kw_only=True)
class ReleaseReply(_Reply):
    TAG = "release"
    unknown: list[TaskId]

    def validate(self) -> None:
        _unique("task_id", self.unknown)


@dataclass(frozen=True, kw_only=True)
class PredictReply(_Reply):
    TAG = "predict"
    prediction: Prediction

    def validate(self) -> None:
        self.prediction.validate()


@dataclass(frozen=True, kw_only=True)
class AckReply(_Reply):
    TAG = "ack"


@dataclass(frozen=True, kw_only=True)
class ErrorReply(_Record):
    TAG_FIELD = "op"
    TAG = "error"
    id: U64 | None = None
    message: str

    def validate(self) -> None:
        _nonempty("message", self.message)


PlanReply = Union[  # noqa: UP007
    AddReply,
    PackReply,
    ReleaseReply,
    PredictReply,
    AckReply,
    ErrorReply,
]

# ---------------------------------------------------------------------------
# The codec: JSON values ↔ dataclasses, driven by the type hints.


class _DupDict(dict[str, Any]):
    """A JSON object that remembers keys that occurred more than once."""

    duplicates: list[str]


def _object_pairs(pairs: list[tuple[str, Any]]) -> _DupDict:
    result = _DupDict()
    result.duplicates = []
    for key, value in pairs:
        if key in result:
            result.duplicates.append(key)
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise ValueError(f"not JSON: {name}")


def _parse_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        # serde_json refuses numbers out of the f64 range.
        raise ValueError(f"number out of range: {text}")
    return value


_I64_MIN = -(2**63)

#: serde_json refuses JSON nested this deep (arrays and objects).
MAX_DEPTH = 128


def _parse_int(text: str) -> int | float:
    """Integers as serde_json's ``Value`` reads them: ``-0`` is the float
    -0.0, and integers outside i64/u64 become floats (an error if they
    exceed the f64 range)."""
    if text == "-0":
        return -0.0
    value = int(text)
    if _I64_MIN <= value <= U64_MAX:
        return value
    result = float(value)  # OverflowError: not JSON
    return result


def _has_surrogate(text: str) -> bool:
    return any("\ud800" <= ch <= "\udfff" for ch in text)


def _check_parsed(value: Any) -> None:
    """Rejects what serde_json does not parse: lone surrogates (json.loads
    keeps them) and nesting of MAX_DEPTH or more."""
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, str):
            if _has_surrogate(item):
                raise ValueError("lone surrogate in a string")
        elif isinstance(item, dict | list):
            if depth >= MAX_DEPTH:
                raise ValueError(f"recursion limit exceeded (depth {MAX_DEPTH})")
            if isinstance(item, dict):
                for key, child in item.items():
                    if _has_surrogate(key):
                        raise ValueError("lone surrogate in a key")
                    stack.append((child, depth + 1))
            else:
                stack.extend((child, depth + 1) for child in item)


def _loads(text: str) -> Any:
    """json.loads with serde_json's rules: no NaN/Infinity, no numbers out
    of the f64 range, ``-0`` and big integers as floats, no lone
    surrogates, nesting below 128; duplicate keys are remembered (an error
    for records and string maps)."""
    value = json.loads(
        text,
        object_pairs_hook=_object_pairs,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
        parse_int=_parse_int,
    )
    _check_parsed(value)
    return value


class _NotJson(Exception):
    pass


def _loads_or_not_json(text: str) -> Any:
    try:
        return _loads(text)
    except (ValueError, RecursionError, OverflowError) as e:
        raise _NotJson(str(e)) from None


def is_json(text: str) -> bool:
    """Whether ``text`` is JSON by serde_json's rules (else a JSONL reader
    treats the line as torn)."""
    try:
        _loads_or_not_json(text)
    except _NotJson:
        return False
    return True


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


_HINTS: dict[type, dict[str, Any]] = {}


_FIELDS: dict[type, tuple[dataclasses.Field[Any], ...]] = {}


def _fields(cls: type) -> tuple[dataclasses.Field[Any], ...]:
    fields = _FIELDS.get(cls)
    if fields is None:
        fields = _FIELDS[cls] = dataclasses.fields(typing.cast(Any, cls))
    return fields


def _hints(cls: type) -> dict[str, Any]:
    hints = _HINTS.get(cls)
    if hints is None:
        all_hints = typing.get_type_hints(cls, include_extras=True)
        hints = {f.name: all_hints[f.name] for f in _fields(cls)}
        _HINTS[cls] = hints
    return hints


def _is_union(hint: Any) -> bool:
    return get_origin(hint) in (Union, types.UnionType)


def _decode(hint: Any, value: Any, where: str) -> Any:  # noqa: PLR0911, PLR0912, PLR0915
    origin = get_origin(hint)
    if hint is Any:
        return value
    if origin is Annotated:
        base, bounds = get_args(hint)
        assert base is int
        low, high = bounds
        if not _is_int(value) or not low <= value <= high:
            raise FormatError(
                "schema",
                f"{where}: expected an integer in {low}..={high}, got {value!r}",
            )
        return value
    if hint is bool:
        if not isinstance(value, bool):
            raise FormatError("schema", f"{where}: expected a boolean, got {value!r}")
        return value
    if hint is float:
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise FormatError("schema", f"{where}: expected a number, got {value!r}")
        try:
            return float(value)
        except OverflowError:
            raise FormatError("schema", f"{where}: number out of range") from None
    if hint is str:
        if not isinstance(value, str):
            raise FormatError("schema", f"{where}: expected a string, got {value!r}")
        return value
    if isinstance(hint, type) and issubclass(hint, _CheckedStr):
        if not isinstance(value, str):
            raise FormatError("schema", f"{where}: expected a string, got {value!r}")
        try:
            return hint(value)
        except ValueError as e:
            raise FormatError("schema", f"{where}: {e}") from None
    if origin is Literal:
        if not isinstance(value, str) or value not in get_args(hint):
            raise FormatError(
                "schema",
                f"{where}: unknown variant {value!r}, expected one of "
                f"{', '.join(get_args(hint))}",
            )
        return value
    if origin is list:
        if not isinstance(value, list):
            raise FormatError("schema", f"{where}: expected an array, got {value!r}")
        (item,) = get_args(hint)
        return [_decode(item, v, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is tuple:
        items = get_args(hint)
        if not isinstance(value, list) or len(value) != len(items):
            raise FormatError(
                "schema", f"{where}: expected an array of {len(items)}, got {value!r}"
            )
        return tuple(
            _decode(h, v, f"{where}[{i}]")
            for i, (h, v) in enumerate(zip(items, value, strict=True))
        )
    if origin is dict:
        if not isinstance(value, dict):
            raise FormatError("schema", f"{where}: expected an object, got {value!r}")
        _, item = get_args(hint)
        duplicates = getattr(value, "duplicates", [])
        if duplicates and item is not Any:
            # String maps refuse duplicate keys, as Rust's env_set does; the
            # opaque model keeps the last one, as serde_json's Map does.
            raise FormatError("schema", f"{where}: duplicate key `{duplicates[0]}`")
        return {k: _decode(item, v, f"{where}.{k}") for k, v in value.items()}
    if _is_union(hint):
        args = get_args(hint)
        if value is None and type(None) in args:
            return None
        variants = [a for a in args if a is not type(None)]
        if len(variants) == 1:
            return _decode(variants[0], value, where)
        return _decode_variant(variants, value, where)
    if isinstance(hint, type) and issubclass(hint, _Record):
        return _decode_record(hint, value, where)
    raise TypeError(f"unsupported type hint {hint!r}")


def _decode_variant(variants: Sequence[type[_Record]], value: Any, where: str) -> Any:
    tag_field = variants[0].TAG_FIELD
    assert tag_field is not None
    if not isinstance(value, dict):
        raise FormatError("schema", f"{where}: expected an object, got {value!r}")
    if tag_field not in value:
        raise FormatError("schema", f"{where}: missing field `{tag_field}`")
    tag = value[tag_field]
    for variant in variants:
        if tag == variant.TAG:
            return _decode_record(variant, value, where)
    raise FormatError(
        "schema",
        f"{where}: unknown variant {tag!r}, expected one of "
        f"{', '.join(str(v.TAG) for v in variants)}",
    )


def _decode_record(cls: type[_Record], value: Any, where: str) -> Any:  # noqa: PLR0912
    if not isinstance(value, dict):
        raise FormatError("schema", f"{where}: expected an object, got {value!r}")
    duplicates = getattr(value, "duplicates", [])
    if duplicates:
        raise FormatError("schema", f"{where}: duplicate field `{duplicates[0]}`")
    hints = _hints(cls)
    known = set(hints)
    if cls.TAG_FIELD is not None:
        known.add(cls.TAG_FIELD)
        if value.get(cls.TAG_FIELD) != cls.TAG:
            raise FormatError("schema", f"{where}: expected {cls.TAG_FIELD} {cls.TAG}")
    if cls.FORMAT is not None:
        known |= {"format", "version"}
        if "format" not in value or "version" not in value:
            missing = "format" if "format" not in value else "version"
            raise FormatError("schema", f"{where}: missing field `{missing}`")
        if value["format"] != cls.FORMAT:
            raise FormatError(
                "schema",
                f"{where}: expected format {cls.FORMAT!r}, found {value['format']!r}",
            )
        version = value["version"]
        if not _is_int(version) or version != FORMAT_VERSIONS[cls.FORMAT]:
            raise FormatError(
                "schema", f"{where}: version {version!r} is not supported"
            )
    for key in value:
        if key not in known:
            raise FormatError("schema", f"{where}: unknown field `{key}`")
    kwargs: dict[str, Any] = {}
    for f in _fields(cls):
        if f.name in value:
            kwargs[f.name] = _decode(hints[f.name], value[f.name], f"{where}.{f.name}")
        elif f.default is dataclasses.MISSING:
            raise FormatError("schema", f"{where}: missing field `{f.name}`")
    return cls(**kwargs)


#: Per record class: the envelope/tag items and, per field, its name and
#: whether its hint is f64 (written as a float).
_ENCODE_PLANS: dict[
    type, tuple[tuple[tuple[str, Any], ...], tuple[tuple[str, bool], ...]]
] = {}


def _encode_plan(
    cls: type[_Record],
) -> tuple[tuple[tuple[str, Any], ...], tuple[tuple[str, bool], ...]]:
    plan = _ENCODE_PLANS.get(cls)
    if plan is None:
        head: list[tuple[str, Any]] = []
        if cls.TAG_FIELD is not None:
            head.append((cls.TAG_FIELD, cls.TAG))
        if cls.FORMAT is not None:
            head.append(("format", cls.FORMAT))
            head.append(("version", FORMAT_VERSIONS[cls.FORMAT]))
        hints = _hints(cls)
        fields = tuple(
            (
                f.name,
                hints[f.name] is float
                or (_is_union(hints[f.name]) and float in get_args(hints[f.name])),
            )
            for f in _fields(cls)
        )
        plan = _ENCODE_PLANS[cls] = (tuple(head), fields)
    return plan


def _encode(value: Any) -> Any:
    if isinstance(value, _Record):
        head, fields = _encode_plan(type(value))
        out: dict[str, Any] = dict(head)
        for name, is_float in fields:
            v = getattr(value, name)
            if v is None:
                continue
            if is_float:
                # f64 fields are always written as floats (3.0, not 3).
                if isinstance(v, bool) or not isinstance(v, int | float):
                    raise FormatError("schema", f"expected a number, got {v!r}")
                out[name] = float(v)
            elif isinstance(v, _CheckedStr):
                out[name] = str(v)
            else:
                out[name] = _encode(v)
        return out
    if isinstance(value, list | tuple):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        # Maps are written with sorted keys (Rust BTreeMap / serde_json Map).
        return {k: _encode(value[k]) for k in sorted(value)}
    return value


def format_float(value: float) -> str:
    """Formats a float like Rust's serde_json (shortest round trip; plain
    notation for 1e-5 <= |x| < 1e16, else `<mantissa>e<exp>`)."""
    if not math.isfinite(value):
        raise ValueError(f"not a JSON number: {value}")
    text = repr(value)
    if "e" not in text:
        return text
    mantissa, exp_text = text.split("e")
    exponent = int(exp_text)
    if exponent == -5:
        sign = "-" if mantissa.startswith("-") else ""
        digits = mantissa.lstrip("-").replace(".", "")
        return f"{sign}0.0000{digits}"
    return f"{mantissa}e{'+' if exponent > 0 else '-'}{abs(exponent)}"


def _dump(value: Any, out: list[str]) -> None:  # noqa: PLR0912
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, int):
        out.append(str(value))
    elif isinstance(value, float):
        out.append(format_float(value))
    elif isinstance(value, str):
        out.append(json.dumps(value, ensure_ascii=False))
    elif isinstance(value, list | tuple):
        out.append("[")
        for i, item in enumerate(value):
            if i:
                out.append(",")
            _dump(item, out)
        out.append("]")
    elif isinstance(value, dict):
        out.append("{")
        for i, (key, item) in enumerate(value.items()):
            if i:
                out.append(",")
            out.append(json.dumps(key, ensure_ascii=False))
            out.append(":")
            _dump(item, out)
        out.append("}")
    else:
        raise TypeError(f"cannot encode {value!r}")


def _dumps(value: _Record) -> str:
    out: list[str] = []
    try:
        _dump(_encode(value), out)
    except (TypeError, ValueError) as e:
        if isinstance(e, FormatError):
            raise
        raise FormatError("schema", str(e)) from None
    return "".join(out)


#: Whether :func:`to_canonical` checks what it writes by reading it back
#: (``SLS_VALIDATE_WRITES=1``; the tests set it). Off by default: the read
#: back (with the slow serializer) makes a write about 10x slower and only
#: catches bugs of the writers themselves (P9).
VALIDATE_WRITES = os.environ.get("SLS_VALIDATE_WRITES", "") not in ("", "0")

#: A float in Python's exponent notation (``1e-05``, ``1.5e+16``), which
#: Rust writes differently (``0.00001``, ``1.5e16``). Also matches such text
#: inside strings: then the slow path writes it, with the same result.
_PY_EXPONENT = re.compile(r"\de[+-]\d")


def _dumps_fast(value: _Record) -> str:
    """``_dumps`` through the C JSON encoder; falls back to ``_dump`` when
    the text may contain a float that Rust formats differently."""
    try:
        encoded = _encode(value)
        text = json.dumps(
            encoded, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        if _PY_EXPONENT.search(text):
            out: list[str] = []
            _dump(encoded, out)
            text = "".join(out)
    except (TypeError, ValueError) as e:
        if isinstance(e, FormatError):
            raise
        raise FormatError("schema", str(e)) from None
    return text


def _to_canonical_fast(value: _Record) -> str:
    try:
        value.validate()
    except ValueError as e:
        raise FormatError("semantic", str(e)) from None
    except (TypeError, AttributeError, LookupError) as e:
        # E.g. a plain str where a checked identifier type is expected.
        raise FormatError("schema", f"{type(e).__name__}: {e}") from None
    text = _dumps_fast(value)
    try:
        text.encode()
    except UnicodeEncodeError:
        raise FormatError("schema", "lone surrogate in a string") from None
    return text


def to_canonical(value: _Record, *, validate: bool | None = None) -> str:
    """The canonical JSON text (no trailing newline), byte-identical to
    Rust's ``to_canonical``.

    Always checked: the semantic rules (``semantic``), no NaN or infinity,
    no lone surrogates (``schema``). With ``validate`` (default:
    :data:`VALIDATE_WRITES`) the text must also parse back (types, integer
    ranges, enum values, identifier syntax: ``schema``) and re-serialize to
    the same text (e.g. integers beyond u64 in the model would not), so
    writers never write what readers refuse; and the fast path must write
    the same bytes (an AssertionError otherwise: a bug of the writers)."""
    if not isinstance(value, _Record):
        raise FormatError("schema", f"not a format record: {value!r}")
    if not (VALIDATE_WRITES if validate is None else validate):
        return _to_canonical_fast(value)
    text = _dumps(value)
    try:
        parsed = _loads_or_not_json(text)
    except _NotJson as e:
        raise FormatError("schema", f"not writable as JSON: {e}") from None
    record = _validated(_decode(type(value), parsed, "$"))
    if _dumps(record) != text:
        raise FormatError("schema", "the value does not read back identically")
    try:
        fast = _to_canonical_fast(value)
    except FormatError as e:
        raise AssertionError(
            f"the fast writer refuses what the validating writer writes: {e}"
        ) from None
    if fast != text:
        raise AssertionError(
            f"the fast writer differs from the validating writer: {fast!r} != {text!r}"
        )
    return text


def to_line(value: _Record) -> bytes:
    """One JSONL line: the canonical JSON and a newline."""
    return (to_canonical(value) + "\n").encode()


# ---------------------------------------------------------------------------
# Parsing.

R = TypeVar("R", bound=_Record)


def _validated(record: R) -> R:
    try:
        record.validate()
    except ValueError as e:
        raise FormatError("semantic", str(e)) from None
    return record


def _parse_enveloped_value(hint: Any, value: Any, fmt: str) -> Any:
    check_envelope(value, fmt)
    if (
        isinstance(hint, type)
        and issubclass(hint, _Record)
        and hint.TAG is not None
        and value.get(hint.TAG_FIELD) != hint.TAG
    ):
        # The header of a plan stream (as Rust's check_header).
        raise FormatError("format", "the first line of a plan stream must be hello")
    return _validated(_decode(hint, value, "$"))


def _envelope_format(hint: Any) -> str:
    variants = get_args(hint) if _is_union(hint) else (hint,)
    formats = {v.FORMAT for v in variants if v.FORMAT is not None}
    if len(formats) != 1:
        raise TypeError(
            f"{hint!r} is not an enveloped type (for plan streams, the header "
            "type is HelloRequest or HelloReply)"
        )
    return str(formats.pop())


def parse_document(cls: type[R], text: str) -> R:
    """Parses an enveloped JSON text (a document or a self-describing line)."""
    try:
        value = _loads_or_not_json(text)
    except _NotJson as e:
        raise FormatError("json", str(e)) from None
    result: R = _parse_enveloped_value(cls, value, _envelope_format(cls))
    return result


def parse_line(hint: Any, text: str) -> Any:
    """Parses an event line (no envelope) of type ``hint`` (a record class
    or a union of variants)."""
    try:
        value = _loads_or_not_json(text)
    except _NotJson as e:
        raise FormatError("json", str(e)) from None
    return _validated(_decode(hint, value, "$"))


# ---------------------------------------------------------------------------
# JSONL: tolerant reading and appending.


def _is_blank(line: bytes) -> bool:
    return not line.strip(b" \t\r")


def _raw_lines(data: bytes) -> Iterator[tuple[int, str | None]]:
    """(1-based number, text or None if torn); blank lines are skipped."""
    parts = data.split(b"\n")
    tail = parts.pop()
    for number, part in enumerate(parts, start=1):
        try:
            text = part.decode("utf-8")
        except UnicodeDecodeError:
            yield number, None
            continue
        if not _is_blank(part):
            yield number, text
    if tail:
        yield len(parts) + 1, None


@dataclass
class JsonlRead:
    """The result of reading a JSONL file (tolerant; see the Rust module
    ``jsonl``: torn lines are skipped, invalid lines are recorded in
    ``errors`` and skipped, a torn header leaves ``header`` None)."""

    header: Any = None
    lines: list[Any] = field(default_factory=list)
    #: The 1-based numbers of the torn lines that were skipped.
    torn: list[int] = field(default_factory=list)
    #: Lines that are JSON but invalid (each with its line), and a torn
    #: header followed by more lines.
    errors: list[FormatError] = field(default_factory=list)

    def strict(self) -> JsonlRead:
        """Raises the first error, if any (strict reading)."""
        if self.errors:
            raise self.errors[0]
        return self


def read_with_header(header_hint: Any, line_hint: Any, data: bytes) -> JsonlRead:
    """Reads a JSONL file whose first line is a header (with the envelope)
    and whose other lines are event lines. Raises only if the header is
    JSON but invalid; invalid event lines go to ``errors``."""
    fmt = _envelope_format(header_hint)
    result = JsonlRead()
    header_line: int | None = None
    header_torn = False
    for number, raw in _raw_lines(data):
        value: Any = None
        text = raw
        if text is not None:
            try:
                value = _loads_or_not_json(text)
            except _NotJson:
                text = None
        if text is None:
            result.torn.append(number)
            if header_line is None:
                header_line, header_torn = number, True
            continue
        if header_line is None:
            header_line = number
            try:
                result.header = _parse_enveloped_value(header_hint, value, fmt)
            except FormatError as e:
                raise e.at_line(number) from None
            continue
        if header_torn and not result.errors:
            result.errors.append(
                FormatError(
                    "format",
                    "the header line is torn: the file has no valid header",
                    header_line,
                )
            )
        try:
            result.lines.append(_validated(_decode(line_hint, value, "$")))
        except FormatError as e:
            result.errors.append(e.at_line(number))
    return result


def read_self_describing(cls: type[R], data: bytes) -> JsonlRead:
    """Reads a JSONL file whose every line carries the envelope (tolerant;
    lines with an unknown version are errors of kind ``version``)."""
    fmt = _envelope_format(cls)
    result = JsonlRead()
    for number, text in _raw_lines(data):
        if text is None:
            result.torn.append(number)
            continue
        try:
            value = _loads_or_not_json(text)
        except _NotJson:
            result.torn.append(number)
            continue
        try:
            result.lines.append(_parse_enveloped_value(cls, value, fmt))
        except FormatError as e:
            result.errors.append(e.at_line(number))
    return result


def append_line(fd: int, value: _Record) -> None:
    """Appends one validated line to the file ``fd`` with a single
    ``write()``: a newline first if the file does not end with one (a torn
    last line), then the canonical JSON and a newline. A short write raises
    OSError; an invalid value raises FormatError and writes nothing.

    Preconditions (checked with ``F_GETFL``): ``fd`` is open ``O_RDWR`` and
    ``O_APPEND``. Does **not** fsync; the caller decides when."""
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    if not flags & os.O_APPEND or flags & os.O_ACCMODE != os.O_RDWR:
        raise ValueError("append_line needs a file opened with O_RDWR | O_APPEND")
    data = to_line(value)
    size = os.fstat(fd).st_size
    if size > 0 and os.pread(fd, 1, size - 1) != b"\n":
        data = b"\n" + data
    written = os.write(fd, data)
    if written != len(data):
        raise OSError(f"short write: {written} of {len(data)} bytes")


# ---------------------------------------------------------------------------
# Checking any file (the Python equivalent of `slurm-lustre-scheduler check`).

#: Format name → (header type, line type) for JSONL files with a header,
#: or the record type for the other formats.
_HEADED: dict[str, tuple[Any, Any]] = {
    "sls-manifest": (ManifestHeader, ManifestLine),
    "sls-run-index": (RunIndexHeader, RunIndexLine),
    "sls-plan-request": (HelloRequest, PlanRequest),
    "sls-plan-reply": (HelloReply, PlanReply),
}
_SINGLE: dict[str, type[_Record]] = {
    "sls-batch": Batch,
    "sls-tasks": WorkerTasks,
    "sls-history-compacted": HistoryCompacted,
    "sls-model": ModelSnapshot,
    "sls-claim": Claim,
    "sls-active": ActiveLine,
    "sls-history": HistoryRecord,
}


@dataclass
class CheckResult:
    format: str
    read: JsonlRead
    #: The canonical text of every parsed document or line, in file order.
    canonical: list[str]


def _detect(data: bytes) -> str:
    try:
        whole: Any = _loads_or_not_json(data.decode("utf-8"))
    except (_NotJson, UnicodeDecodeError) as e:
        whole_error = str(e)
    else:
        return detect_format(whole)
    first = next((line for line in data.split(b"\n") if not _is_blank(line)), None)
    if first is None:
        raise FormatError("json", "the file is empty")
    try:
        value = _loads_or_not_json(first.decode("utf-8"))
    except (_NotJson, UnicodeDecodeError):
        raise FormatError(
            "json",
            "cannot detect the format (the first line is not JSON; a torn "
            f"header?): {whole_error}",
        ) from None
    try:
        fmt = detect_format(value)
    except FormatError as e:
        raise e.at_line(1) from None
    if FORMAT_LAYOUTS[fmt] == "document":
        raise FormatError("json", whole_error)
    return fmt


def check_bytes(data: bytes) -> CheckResult:
    """Detects the format of a file's contents and validates them."""
    fmt = _detect(data)
    layout = FORMAT_LAYOUTS[fmt]
    if layout == "document":
        record = parse_document(_SINGLE[fmt], data.decode("utf-8"))
        return CheckResult(fmt, JsonlRead(header=record), [to_canonical(record)])
    if layout == "jsonl_self_describing":
        read = read_self_describing(_SINGLE[fmt], data).strict()
        return CheckResult(fmt, read, [to_canonical(r) for r in read.lines])
    header_hint, line_hint = _HEADED[fmt]
    read = read_with_header(header_hint, line_hint, data).strict()
    records = ([read.header] if read.header is not None else []) + read.lines
    return CheckResult(fmt, read, [to_canonical(r) for r in records])


#: Every record class, by name (the names equal the Rust type names).
RECORD_TYPES: dict[str, type[_Record]] = {
    cls.__name__: cls
    for cls in list(globals().values())
    if isinstance(cls, type)
    and issubclass(cls, _Record)
    and cls is not _Record
    and not cls.__name__.startswith("_")
}

__all__ = [
    "FORMAT_LAYOUTS",
    "FORMAT_VERSIONS",
    "RECORD_TYPES",
    "Batch",
    "CheckResult",
    "FormatError",
    "HistoryRecord",
    "ManifestHeader",
    "ManifestLine",
    "ManifestSummary",
    "PlanReply",
    "PlanRequest",
    "RunId",
    "RunIndexHeader",
    "RunIndexLine",
    "TaskId",
    "WorkerName",
    "WorkerTasks",
    "append_line",
    "check_bytes",
    "dedup_history",
    "detect_format",
    "format_float",
    "open_runs",
    "parse_document",
    "parse_line",
    "read_self_describing",
    "read_with_header",
    "to_canonical",
    "to_line",
]
