"""State directory, configuration and job records of the fake Slurm.

Everything lives in one state directory (``$FAKE_SLURM_STATE``)::

    config.json            configuration and fault injection (see Config)
    lock                   flock for job id allocation and config updates
    next_id                the next job id
    shutdown               exists once FakeSlurm.shutdown() ran: runners stop
    jobs/<id>/job.json     the job record (see Job), replaced atomically
    jobs/<id>/lock         flock taken for every read-modify-write of job.json
    jobs/<id>/script       the batch script as submitted
    jobs/<id>/env.json     the environment of the submitting process
    jobs/<id>/runner.log   log of the detached runner
    incoming/<token>/      a submission whose job is created later (late job)

Durations in the configuration and in job rules are **Slurm seconds**; the
clock divides them by ``time_factor`` to get real seconds (see clock.py).
Timestamps in job records are real Unix times.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import fnmatch
import getpass
import json
import os
import secrets
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STATE_ENV = "FAKE_SLURM_STATE"
INSTANCE_ENV = "FAKE_SLURM_INSTANCE"
JOB_KEY_ENV = "FAKE_SLURM_JOB_KEY"
TIME_FACTOR_ENV = "FAKE_SLURM_TIME_FACTOR"

# Job states (extended names) and their compact codes, as squeue prints them.
STATE_CODES: dict[str, str] = {
    "PENDING": "PD",
    "RUNNING": "R",
    "SUSPENDED": "S",
    "COMPLETING": "CG",
    "COMPLETED": "CD",
    "FAILED": "F",
    "CANCELLED": "CA",
    "TIMEOUT": "TO",
    "NODE_FAIL": "NF",
    "PREEMPTED": "PR",
    "OUT_OF_MEMORY": "OOM",
    "BOOT_FAIL": "BF",
    "DEADLINE": "DL",
    # States the fake shows only on request (JobRule.show_state), except
    # CONFIGURING (between PENDING and RUNNING) and REQUEUED (requeue).
    "CONFIGURING": "CF",
    "REQUEUED": "RQ",
    "REQUEUE_HOLD": "RH",
    "REQUEUE_FED": "RF",
    "RESIZING": "RS",
    "REVOKED": "RV",
    "SIGNALING": "SI",
    "SPECIAL_EXIT": "SE",
    "STAGE_OUT": "SO",
    "STOPPED": "ST",
    "RESV_DEL_HOLD": "RD",
}
TERMINAL_STATES = frozenset(
    {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "NODE_FAIL",
        "PREEMPTED",
        "OUT_OF_MEMORY",
        "BOOT_FAIL",
        "DEADLINE",
    }
)
# What squeue lists without -t: every job that has not finished (pending,
# configuring, running, suspended, completing, ...).
ACTIVE_STATES = frozenset(set(STATE_CODES) - TERMINAL_STATES - {"REVOKED"})


class FakeSlurmError(Exception):
    """A usage or state error of the fake itself (not a Slurm error)."""


@dataclass
class JobRule:
    """Per-job behaviour, selected by job name (fnmatch glob).

    All matching rules apply in order; a later rule's non-None fields
    override earlier ones. Durations are Slurm seconds.
    """

    name: str = "*"
    # Time in PENDING before the job starts; None = Config.pending_time.
    pending_time: float | None = None
    # Stay PENDING until cancelled (a reason that never resolves).
    pending_forever: bool | None = None
    pending_reason: str | None = None
    # Terminal state when the batch script ends by itself
    # (e.g. OUT_OF_MEMORY, which this fake cannot detect without cgroups).
    final_state: str | None = None
    final_exit_code: str | None = None
    # Seconds after the start: the node fails, state NODE_FAIL (requeued
    # if the job is requeueable). Its processes are killed with SIGKILL
    # node_fail_kill_after seconds later (default 0: at once), or never with
    # node_fail_never_kill (then the job is not requeued).
    node_fail_after: float | None = None
    node_fail_kill_after: float | None = None
    node_fail_never_kill: bool | None = None
    # Seconds after the start: preempt (SIGTERM all, KillWait, PREEMPTED).
    preempt_after: float | None = None
    # Fixed jitter in [0, signal_jitter_max] instead of a random one.
    usr1_jitter: float | None = None
    # Show this (non-terminal) state in squeue from show_state_after to
    # show_state_after + show_state_for seconds after the start, while the
    # job keeps running (e.g. SIGNALING, STAGE_OUT, STOPPED, REQUEUED).
    show_state: str | None = None
    show_state_after: float | None = None
    show_state_for: float | None = None

    def __post_init__(self) -> None:
        if self.show_state is not None and (
            self.show_state not in STATE_CODES or self.show_state in TERMINAL_STATES
        ):
            raise FakeSlurmError("show_state must be a non-terminal state name")
        if self.final_state is not None and self.final_state not in TERMINAL_STATES:
            raise FakeSlurmError("final_state must be a terminal state")

    def matches(self, job_name: str) -> bool:
        return fnmatch.fnmatchcase(job_name, self.name)


@dataclass
class Fault:
    """An injected failure of one CLI command.

    ``command`` is sbatch, squeue, sacct or scancel. ``count`` is the number
    of calls it still applies to (None: unlimited); the first fault with a
    matching command (and, for sbatch, a matching job name) and a non-zero
    count is used and its count decremented.

    ``result``: ``ok`` (succeed, possibly slowly), ``fail`` (exit 1 with a
    Slurm-like error) or ``hang`` (sleep for Config.hang_seconds real seconds,
    then fail; tests normally kill the call through their timeout first).
    ``result_delay`` (Slurm s) delays the result; with ``result_after_job_end``
    sbatch waits until the created job has ended before reporting.

    sbatch only, ``create``: ``now`` (the job exists even though sbatch
    fails or hangs), ``later`` (the job appears ``create_delay`` Slurm seconds
    after the call, typically after the client gave up), ``never``.

    scancel only, ``effect``: the cancel still happens although scancel fails.
    """

    command: str
    result: str = "fail"
    count: int | None = 1
    name: str = "*"
    create: str = "never"
    create_delay: float = 0.0
    result_delay: float = 0.0
    result_after_job_end: bool = False
    effect: bool = False

    def __post_init__(self) -> None:
        if self.command not in ("sbatch", "squeue", "sacct", "scancel", "sinfo"):
            raise FakeSlurmError(f"unknown fault command {self.command!r}")
        if self.result not in ("ok", "fail", "hang"):
            raise FakeSlurmError(f"unknown fault result {self.result!r}")
        if self.create not in ("now", "later", "never"):
            raise FakeSlurmError(f"unknown fault create {self.create!r}")
        if self.command == "sbatch" and self.result == "ok" and self.create != "now":
            # Real sbatch can only print an id it got from slurmctld.
            raise FakeSlurmError("an sbatch that succeeds must create the job now")


@dataclass
class Config:
    """Configuration of one fake Slurm instance (config.json)."""

    instance: str = ""
    # Slurm seconds per real second: a 1 min walltime lasts 60/time_factor s.
    time_factor: float = 1.0
    seed: int = 0
    first_job_id: int = 1000
    user: str = ""
    uid: int = 0
    cluster: str = "fake"
    partition: str = "turso"
    node_name: str = "fakenode01"
    node_cpus: int = 128
    # What sinfo shows of that node: RealMemory (MiB) and features (as an
    # ukko node of turso).
    node_mem_mib: int = 514000
    node_features: str = "c,amd,zen2,u8,ukko"
    # More nodes for sinfo only (jobs always run on node_name): dicts with
    # name, partition, mem_mib, features.
    extra_nodes: list[dict[str, Any]] = field(default_factory=list)
    # Slurm configuration (Slurm seconds); defaults are turso's.
    min_job_age: float = 300.0
    kill_wait: float = 30.0
    over_time_limit: float = 60.0
    # The same two in real (unscaled) seconds; they win when set, so a test
    # can keep KillWait above the worker's fixed real-time timeouts.
    kill_wait_real: float | None = None
    over_time_limit_real: float | None = None
    # The time limit is enforced up to this much later (slurmctld checks
    # time limits periodically); seeded per job.
    timeout_jitter_max: float = 0.0
    # JobRequeue=1: jobs are requeueable unless --no-requeue.
    job_requeue: bool = True
    # A requeued job is eligible again after this delay (reason BeginTime).
    requeue_delay: float = 60.0
    # Output of a requeued job is appended (not truncated).
    requeue_output_append: bool = True
    # DefMemPerCPU (MiB) when --mem is not given.
    def_mem_per_cpu: int = 512
    # Prolog (PrologFlags=Alloc): CONFIGURING before the script starts; the
    # start is then rounded up to a whole second.
    configuring_time: float = 3.0
    # Allocate on a whole second, so SLURM_JOB_START_TIME equals the real
    # allocation time; costs up to 1 s real (0.5 s on average) per job start.
    align_start: bool = True
    # USR1 may be sent up to this many seconds before its nominal time.
    signal_jitter_max: float = 60.0
    default_time_limit_min: int = 10
    # The accounting database lags behind slurmctld by this much.
    sacct_lag: float = 0.0
    # Extra time in COMPLETING after all processes of a job are gone;
    # None: seeded random per job in [completing_min, completing_max].
    completing_time: float | None = None
    completing_min: float = 1.0
    completing_max: float = 5.0
    pending_time: float = 0.0
    pending_reason: str = "Priority"
    # Real seconds.
    tick: float = 0.02
    hang_seconds: float = 600.0
    # The process that owns this instance (the test); runners stop and kill
    # their jobs when it is gone. None: no owner check.
    owner_pid: int | None = None
    owner_start: int | None = None
    job_rules: list[JobRule] = field(default_factory=list)
    faults: list[Fault] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Config:
        data = dict(data)
        rules = [JobRule(**r) for r in data.pop("job_rules", [])]
        faults = [Fault(**f) for f in data.pop("faults", [])]
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise FakeSlurmError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data, job_rules=rules, faults=faults)

    def rule_for(self, job_name: str) -> JobRule:
        """The merged rule for a job name."""
        merged = JobRule(name=job_name)
        for rule in self.job_rules:
            if rule.matches(job_name):
                for f in dataclasses.fields(JobRule):
                    value = getattr(rule, f.name)
                    if f.name != "name" and value is not None:
                        setattr(merged, f.name, value)
        return merged


@dataclass
class Job:
    """A job record (jobs/<id>/job.json). Times are real Unix times."""

    id: int
    key: str
    name: str
    user: str
    uid: int
    partition: str
    workdir: str
    script: str
    args: list[str]
    output: str
    error: str | None
    open_mode: str
    cpus_per_task: int | None
    mem_mib: int | None
    mem_per_cpu_mib: int | None
    time_limit_min: int  # 0 = unlimited
    constraint: str | None
    requeue: bool
    # --signal: [signal number, signal name, seconds before the end, B: flag]
    signal: tuple[int, str, int, bool] | None
    comment: str | None
    rule: JobRule
    time_factor: float
    submit_time: float
    state: str = "PENDING"
    reason: str = "None"
    history: list[tuple[float, str]] = field(default_factory=list)
    start_time: float | None = None
    start_env: int | None = None
    end_env: int | None = None
    end_time: float | None = None
    # End as the accounting database sees it: when the job entered
    # COMPLETING with its final state (sacct shows the final state from then).
    acct_end: float | None = None
    exit_code: str = "0:0"
    # Shown by squeue instead of state (JobRule.show_state, REQUEUED).
    display_state: str | None = None
    restart_count: int = 0
    # Earlier runs of a requeued job: the accounting records (see sacct).
    runs: list[dict[str, Any]] = field(default_factory=list)
    configuring_until: float | None = None
    eligible_time: float | None = None
    # Termination in progress (TIMEOUT, CANCELLED, PREEMPTED, NODE_FAIL).
    terminating: str | None = None
    term_sent: bool = False
    kill_at: float | None = None
    # State to enter once COMPLETING is over.
    final_state: str | None = None
    completing_until: float | None = None
    cancel_uid: int | None = None
    # Requests for the runner: suspend, resume, node_fail, preempt,
    # signal:<num>:<batch|full>.
    requests: list[str] = field(default_factory=list)
    runner_pid: int | None = None
    runner_start: int | None = None
    batch_pid: int | None = None
    usr1_at: float | None = None
    usr1_jitter: float | None = None
    usr1_sent: bool = False
    # The SIGKILL of the current run has been recorded in `signals`.
    kill_recorded: bool = False
    term_at: float | None = None
    suspended_at: float | None = None
    # Signals delivered: {"t": real time, "sig": name, "pids": [...]}.
    signals: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Job:
        data = dict(data)
        data["rule"] = JobRule(**data["rule"])
        data["history"] = [(float(t), str(s)) for t, s in data["history"]]
        if data["signal"] is not None:
            num, name, offset, batch = data["signal"]
            data["signal"] = (int(num), str(name), int(offset), bool(batch))
        return cls(**data)

    def enter_completing(self, final: str, t: float, reason: str | None = None) -> None:
        """The job ends: COMPLETING now, ``final`` once its processes are
        gone. The accounting record gets ``final`` and End now."""
        self.final_state = final
        self.acct_end = t
        self.set_state("COMPLETING", t, reason)

    @property
    def shown_state(self) -> str:
        return self.display_state or self.state

    def set_state(self, state: str, now: float, reason: str | None = None) -> None:
        if state != self.state:
            self.state = state
            self.history.append((now, state))
        if reason is not None:
            self.reason = reason

    @property
    def ended(self) -> bool:
        return self.state in TERMINAL_STATES

    def acct_record(self) -> dict[str, Any]:
        """The accounting record of the current run (see sacct.py)."""
        return {
            "submit": self.submit_time,
            "start": self.start_time,
            "acct_end": self.acct_end,
            "end": self.end_time,
            "final": self.final_state,
            "exit_code": self.exit_code,
            "cancel_uid": self.cancel_uid,
            "history": [[t, st] for t, st in self.history if t >= self.submit_time],
        }


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)


@contextlib.contextmanager
def flocked(path: Path) -> Iterator[None]:
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


class State:
    """Access to a state directory."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.jobs_dir = self.root / "jobs"
        self.incoming_dir = self.root / "incoming"
        self.config_path = self.root / "config.json"
        self.lock_path = self.root / "lock"
        self.next_id_path = self.root / "next_id"
        self.shutdown_path = self.root / "shutdown"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> State:
        environ = os.environ if env is None else env
        root = environ.get(STATE_ENV)
        if not root:
            raise FakeSlurmError(f"{STATE_ENV} is not set")
        state = cls(root)
        if not state.config_path.exists():
            raise FakeSlurmError(f"{root} is not an initialised fake Slurm state")
        return state

    @classmethod
    def init(cls, root: Path | str, config: Config | None = None) -> State:
        state = cls(root)
        state.root.mkdir(parents=True, exist_ok=True)
        state.jobs_dir.mkdir(exist_ok=True)
        state.incoming_dir.mkdir(exist_ok=True)
        cfg = config if config is not None else Config()
        if not cfg.instance:
            cfg.instance = secrets.token_hex(8)
        if not cfg.user:
            cfg.user = getpass.getuser()
            cfg.uid = os.getuid()
        write_json_atomic(state.config_path, cfg.to_json())
        if not state.next_id_path.exists():
            state.next_id_path.write_text(f"{cfg.first_job_id}\n")
        return state

    def owner_gone(self) -> bool:
        """The owner process of the instance has died (see Config.owner_pid)."""
        from .procs import alive

        cfg = self.config()
        return cfg.owner_pid is not None and not alive(cfg.owner_pid, cfg.owner_start)

    def should_stop(self) -> bool:
        """FakeSlurm.shutdown() ran, the state dir is gone, or the owner died."""
        return (
            self.shutdown_path.exists() or not self.root.exists() or self.owner_gone()
        )

    # Configuration -------------------------------------------------------

    def config(self) -> Config:
        return Config.from_json(json.loads(self.config_path.read_text()))

    def update_config(self, fn: Callable[[Config], None]) -> Config:
        with flocked(self.lock_path):
            cfg = self.config()
            fn(cfg)
            write_json_atomic(self.config_path, cfg.to_json())
            return cfg

    def take_fault(self, command: str, job_name: str | None = None) -> Fault | None:
        """Consume one use of the first matching fault (or return None)."""
        cfg = self.config()
        if not any(f.command == command for f in cfg.faults):
            return None  # fast path without the lock
        taken: list[Fault] = []

        def take(c: Config) -> None:
            for fault in c.faults:
                if fault.command != command or fault.count == 0:
                    continue
                if job_name is not None and not fnmatch.fnmatchcase(
                    job_name, fault.name
                ):
                    continue
                if fault.count is not None:
                    fault.count -= 1
                taken.append(dataclasses.replace(fault))
                return

        self.update_config(take)
        return taken[0] if taken else None

    # Jobs ----------------------------------------------------------------

    def job_dir(self, job_id: int) -> Path:
        return self.jobs_dir / str(job_id)

    def allocate_id(self) -> int:
        with flocked(self.lock_path):
            job_id = int(self.next_id_path.read_text())
            self.next_id_path.write_text(f"{job_id + 1}\n")
        return job_id

    def job_ids(self) -> list[int]:
        ids = []
        for entry in os.scandir(self.jobs_dir):
            if entry.name.isdigit() and os.path.exists(
                os.path.join(entry.path, "job.json")
            ):
                ids.append(int(entry.name))
        return sorted(ids)

    def read_job(self, job_id: int) -> Job | None:
        try:
            text = (self.job_dir(job_id) / "job.json").read_text()
        except FileNotFoundError:
            return None
        return Job.from_json(json.loads(text))

    def jobs(self) -> list[Job]:
        result = []
        for job_id in self.job_ids():
            job = self.read_job(job_id)
            if job is not None:
                result.append(job)
        return result

    def write_job(self, job: Job) -> None:
        write_json_atomic(self.job_dir(job.id) / "job.json", job.to_json())

    @contextlib.contextmanager
    def locked_job(self, job_id: int) -> Iterator[Job]:
        """Read-modify-write a job record under its lock."""
        with flocked(self.job_dir(job_id) / "lock"):
            job = self.read_job(job_id)
            if job is None:
                raise FakeSlurmError(f"job {job_id} does not exist")
            before = job.to_json()
            yield job
            if job.to_json() != before:
                self.write_job(job)


def now() -> float:
    return time.time()
