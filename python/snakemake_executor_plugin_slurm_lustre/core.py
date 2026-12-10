"""The plugin's engine: the state owned by Snakemake's status thread
(plan §1.1).

``run_jobs`` (scheduler thread) only evaluates jobs and puts
:class:`~.taskbuild.JobRecord` s into :attr:`Engine.inbox`. Everything else
happens in :meth:`Engine.cycle`, called from ``check_active_jobs`` on the
status thread, which is the only owner of the plugin state:

1. drain the inbox (refusals, conflict map, ``add`` to ``plan``);
2. poll Slurm (one ``squeue --me`` per ``slurm_poll_interval``);
3. collect every ended worker once (§3.4);
4. ask ``plan`` what to pack and submit it (§1.1 step 5), with the
   existence check after a failed ``sbatch``.

A cycle never raises: errors are logged and retried with a backoff, and
after ``max_cycle_error_time`` of continuous failure the held jobs are
reported as errors (D11). ``cancel_jobs`` only sets :attr:`Engine.stop`;
the next cycle does the cancel work and acknowledges (R2, U4).

The host (the Snakemake executor, or a fake in tests) reports to
Snakemake; see :class:`Host`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import queue
import shutil
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from . import outcomes
from ._version import __version__
from .conflicts import FORBIDDEN_LAYOUT_HINT, ConflictMap, JobDirs, local_conflicts
from .coprocess import CrashCounter, PlanCrash, PlanError, PlanProcess
from .formats import (
    MIB,
    U32_MAX,
    AddReply,
    AddRequest,
    Batch,
    CalibrationDone,
    CalibrationSampled,
    CollectedRequest,
    Features,
    FormatError,
    HistoryRecord,
    ManifestFinished,
    ManifestHeader,
    ManifestLine,
    ManifestNotStarted,
    ManifestSummary,
    PackedWorker,
    PackReply,
    PackRequest,
    PlanSettings,
    PlanTask,
    Pool,
    PoolsRequest,
    Prediction,
    ReleaseReply,
    ReleaseRequest,
    RemoveRequest,
    ReplayMirror,
    RetriedAttempt,
    RunId,
    RunIndexAbandoned,
    RunIndexCancelled,
    RunIndexCollected,
    RunIndexEnded,
    RunIndexSubmitted,
    RunIndexSubmitting,
    RunIndexWorkerCancelled,
    RunningSummary,
    ShutdownRequest,
    SlurmJobId,
    SubmittedRequest,
    Task,
    TaskId,
    TaskPaths,
    TaskRetry,
    UnblockRequest,
    WorkerName,
    WorkerRetry,
    WorkerShape,
    WorkerSpec,
    WorkerTasks,
    read_with_header,
    to_canonical,
)
from .settings import ParsedSettings
from .slurm import (
    ConstraintSyntax,
    Existence,
    ExistenceQuery,
    NodeMemCap,
    NodeRow,
    SlurmCli,
    is_terminal,
    node_mem_cap,
)
from .statefiles import (
    ABANDONED,
    BATCH,
    MANIFEST,
    FirstSeen,
    Heartbeat,
    HistoryWriter,
    IndexWriteError,
    RunIndex,
    StateDir,
    remove_known,
    tombstone,
    untombstone,
    write_document,
)
from .taskbuild import JobRecord, build_args

if TYPE_CHECKING:
    from .recovery import Recovery

#: Backoff of sbatch retries and cycle errors (plan §1.1, §8).
BACKOFF_MIN_S = 30.0
BACKOFF_MAX_S = 300.0
#: A fatal-pending worker still listed is cancelled again this often (B4).
FATAL_RESCANCEL_S = 60.0
#: Collections retried when the manifest cannot be read (B8).
MANIFEST_RETRIES = 3
#: A pending reason that persists this long is logged once (plan §1.1).
LONG_PENDING_S = 3600.0
#: Worker overhead cap: 4 GiB + 3 % of the largest worker (plan §4.2).
#: Slurm end states of a worker that point to a problem outside its runs
#: (node, batch step, preemption): warned about, and the dir is kept.
ABNORMAL_END_STATES = frozenset(
    {"FAILED", "CANCELLED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}
)
OVERHEAD_FIXED = 4 << 30
OVERHEAD_FRACTION = 0.03
TIME_FLOOR_S = 60.0
MEM_FLOOR_BYTES = 1 << 28
#: Snakemake's default mem_mb (R11).
DEFAULT_MEM_BYTES = 1000 << 20
#: The largest ``add`` line sent to plan --serve (its limit: 64 MiB); the
#: test hook SLS_TEST_PLAN_CHUNK_BYTES lowers it.
PLAN_CHUNK_BYTES = 8 << 20
#: Task ids per ``unblock`` line (about 20 bytes each).
UNBLOCK_CHUNK = 100_000
#: While the worker cap holds jobs back, its info line is repeated this
#: often (P10).
CAP_LOG_INTERVAL_S = 600.0
#: At the cap with no worker ending for this long, a warning lists what the
#: workers wait for (P10: a worker that never leaves the queue).
CAP_STUCK_S = 3600.0
#: Held jobs failed at a stop that are reported one by one with Snakemake's
#: error block; the rest are reported quietly, with one summary line (P10:
#: with a high `jobs:` up to 10^6 jobs may be held).
NOT_RUN_REPORTED = 20


def plan_chunk_bytes() -> int:
    value = os.environ.get("SLS_TEST_PLAN_CHUNK_BYTES")
    return int(value) if value else PLAN_CHUNK_BYTES


#: The largest single task sent to plan --serve (test hook
#: SLS_TEST_PLAN_TASK_BYTES): a larger one could never be added (P7R6-2).
PLAN_TASK_BYTES = 32 << 20


def plan_task_bytes() -> int:
    value = os.environ.get("SLS_TEST_PLAN_TASK_BYTES")
    return int(value) if value else PLAN_TASK_BYTES


#: Group jobs have no numeric Snakemake jobid; they get one from here.
GROUP_JOBID_BASE = 1 << 40


class Host(Protocol):
    """What the engine needs from Snakemake (the executor)."""

    def report_submission(self, job: Any, external_jobid: str) -> Any: ...

    def report_success(self, info: Any) -> None: ...

    def report_error(
        self,
        job: Any,
        info: Any | None,
        message: str,
        aux_logs: list[str],
        quiet: bool = False,
    ) -> None: ...

    def stopping_reason(self) -> str | None: ...

    def error_stops(self, job: Any) -> bool: ...

    def info(self, message: str) -> None: ...

    def warning(self, message: str) -> None: ...

    def error(self, message: str) -> None: ...

    def debug(self, message: str) -> None: ...


#: "submitted" covers every worker the plugin created, also one whose sbatch
#: failed and whose existence check is pending: plan --serve knows such
#: tasks as ``submitting``; after a co-process restart it does not know
#: them, and a later ``release`` returns them as ``unknown`` so they are
#: added again (``_release``; R2-9).
EntryState = Literal["held", "submitted"]
WorkerState = Literal["submitting", "submitted", "ended"]


@dataclass
class Entry:
    """One job the plugin accepted; lives until it is reported."""

    rec: JobRecord
    jobid: int
    task_id: TaskId
    features: Features
    state: EntryState = "held"
    worker: int | None = None
    info: Any | None = None
    blocked: bool = False
    not_before: float | None = None
    own_worker: bool = False
    counters: outcomes.TaskCounters = field(default_factory=outcomes.TaskCounters)
    prediction: Prediction | None = None
    limits: outcomes.TaskLimits | None = None
    #: Released from the conflict map; plan --serve not told yet.
    unblock_pending: bool = False
    #: Re-held after a limit hit: the limits of the failed attempt, logged
    #: with the retry's own limits when it is packed (pilot S4).
    retry_from: outcomes.TaskLimits | None = None


@dataclass
class Worker:
    seq: int
    name: WorkerName
    dir: Path
    task_ids: list[TaskId]
    reason: str
    state: WorkerState = "submitting"
    job_id: str | None = None
    tombstoned: bool = False
    ever_tombstoned: bool = False
    needs_check: bool = False
    fatal_reason: str | None = None
    #: A fatal reason seen on consecutive polls, not yet confirmed (A1).
    fatal_candidate: str | None = None
    fatal_first_seen: float = 0.0
    fatal_last_seen: float = 0.0
    fatal_polls: int = 0
    submitted_at: float = 0.0
    slurm_state: str | None = None
    reason_since: float | None = None
    pending_reason: str | None = None
    long_pending_logged: bool = False
    script_files: list[Path] = field(default_factory=list)
    tmp_dirs: list[Path] = field(default_factory=list)
    host: str = "unknown"
    #: Collection attempts that could not read the manifest (#17 B8).
    manifest_retries: int = 0
    manifest_unreadable: bool = False
    #: Last scancel of a fatal-pending worker (re-issued while listed, B4).
    last_scancel: float = 0.0
    inconclusive_warned: bool = False
    decisions: dict[TaskId, outcomes.Decision] = field(default_factory=dict)
    #: Tasks whose history record was written (once, R3-5).
    recorded: set[TaskId] = field(default_factory=set)


def max_worker_overhead(max_worker_mem_bytes: int) -> int:
    raw = OVERHEAD_FIXED + int(OVERHEAD_FRACTION * max_worker_mem_bytes)
    return raw // MIB * MIB


@dataclass(frozen=True)
class WorkerMemCap:
    """The largest worker ``--mem`` (bytes, whole MiB) and where it comes
    from: ``max_worker_mem_gib``, or less if no node that satisfies the
    workers' constraint has that much memory (sinfo RealMemory)."""

    bytes: int
    source: str

    @staticmethod
    def of_setting(s: ParsedSettings) -> WorkerMemCap:
        gib = s.raw.max_worker_mem_gib
        return WorkerMemCap(gib << 30, f"max_worker_mem_gib = {gib} GiB")


def worker_mem_cap(
    s: ParsedSettings, node: NodeMemCap | None, constraint: str
) -> WorkerMemCap:
    """min(``max_worker_mem_gib``, the largest matching node's RealMemory)."""
    setting = WorkerMemCap.of_setting(s)
    if node is None or node.mem_mib * MIB >= setting.bytes:
        return setting
    where = f"constraint {constraint!r}" if constraint else "no constraint"
    return WorkerMemCap(
        node.mem_mib * MIB,
        f"RealMemory {node.mem_mib} MiB of the largest node with {where} in "
        f"partition {node.partition} (sinfo; below max_worker_mem_gib = "
        f"{s.raw.max_worker_mem_gib} GiB)",
    )


def plan_settings(s: ParsedSettings, cap: WorkerMemCap | None = None) -> PlanSettings:
    raw = s.raw
    max_mem = (cap or WorkerMemCap.of_setting(s)).bytes
    # The normal shape never exceeds what the largest task may use.
    shape_mem = min(
        raw.worker_mem_gib << 30,
        max(MIB, (max_mem - max_worker_overhead(max_mem)) // MIB * MIB),
    )
    return PlanSettings(
        hold_time_s=float(raw.hold_time),
        target_worker_time_s=float(raw.target_worker_time),
        slack=float(raw.slack),
        walltime_extra_s=float(raw.walltime_extra),
        shapes=[WorkerShape(cores=raw.worker_cores, mem_bytes=shape_mem)],
        max_worker_cores=raw.max_worker_cores,
        max_worker_mem_bytes=max_mem,
        max_walltime_s=float(raw.max_walltime),
        max_tasks_per_worker=raw.max_tasks_per_worker,
        fallback_tasks_per_worker=raw.fallback_tasks_per_worker,
        grace_s=float(raw.signal_grace),
        term_lead_s=float(raw.term_lead),
        worker_overhead_base_bytes=raw.worker_overhead_base_mib << 20,
        max_worker_overhead_bytes=max_worker_overhead(max_mem),
        io_buffer_bytes=raw.io_buffer_bytes,
        time_quantile=float(raw.time_quantile),
        mem_quantile=float(raw.mem_quantile),
        time_floor_s=TIME_FLOOR_S,
        mem_floor_bytes=MEM_FLOOR_BYTES,
        calibration_runs=raw.calibration_runs,
        calibration_max_wait_s=float(raw.calibration_max_wait),
        plan_time_statistic=raw.plan_time_statistic,  # type: ignore[arg-type]
        admission_memory=raw.admission_memory,  # type: ignore[arg-type]
        cold_start_runtime_s=float(raw.cold_start_runtime),
        default_mem_bytes=DEFAULT_MEM_BYTES,
        max_limit_retries=raw.max_limit_retries,
    )


def caps_of(s: ParsedSettings, cap: WorkerMemCap | None = None) -> outcomes.Caps:
    cap = cap or WorkerMemCap.of_setting(s)
    max_mem = cap.bytes
    return outcomes.Caps(
        time_cap_s=float(s.task_time_cap),
        mem_cap_bytes=max_mem - max_worker_overhead(max_mem),
        max_limit_retries=s.raw.max_limit_retries,
        mem_cap_source=cap.source,
    )


@dataclass(frozen=True)
class ConstraintPool:
    """The worker memory cap of the jobs with one Slurm constraint (None:
    no constraint, all nodes of the default partition), and what follows
    from it: the task caps and, for a constraint, the ``pools`` entry of
    plan --serve."""

    constraint: str | None
    mem_cap: WorkerMemCap
    caps: outcomes.Caps
    plan: Pool | None

    @staticmethod
    def of(
        s: ParsedSettings, constraint: str | None, cap: WorkerMemCap
    ) -> ConstraintPool:
        plan = None
        if constraint is not None:
            settings = plan_settings(s, cap)
            plan = Pool(
                constraint=constraint,
                max_worker_mem_bytes=settings.max_worker_mem_bytes,
                max_worker_overhead_bytes=settings.max_worker_overhead_bytes,
                shapes=list(settings.shapes),
            )
        return ConstraintPool(constraint, cap, caps_of(s, cap), plan)


def slurm_output(worker_dir: Path, name: str) -> Path:
    """The worker's Slurm output file: named after the worker, not the job
    id, so retention knows it even when the id never became known (B11)."""
    return worker_dir / f"{name}.out"


def job_options(
    *,
    cores: int,
    mem_bytes: int,
    walltime_s: float,
    constraint: str | None,
    grace_s: int,
    worker_dir: Path,
    name: str,
) -> list[str]:
    """The worker's sbatch options (plan §1.3), given in the script and again
    on the command line, where they win over SBATCH_* variables (B3)."""
    minutes = max(1, -(-int(walltime_s) // 60))
    mib = max(1, -(-mem_bytes // MIB))
    options = [
        f"--cpus-per-task={cores}",
        f"--mem={mib}M",
        f"--time={minutes}",
    ]
    if constraint:
        options.append(f"--constraint={constraint}")
    options += [
        "--no-requeue",
        f"--signal=B:USR1@{grace_s}",
        f"--output={slurm_output(worker_dir, name)}",
        f"--job-name={name}",
    ]
    return options


def job_script(options: list[str], *, worker_dir: Path, binary: Path) -> str:
    """The sbatch script of a worker (plan §1.3). The worker ``exec``s, so
    it is the batch shell and receives ``B:USR1``. No srun."""
    lines = ["#!/bin/bash", *(f"#SBATCH {o}" for o in options)]
    lines += [f"exec {_sh_quote(str(binary))} run {_sh_quote(str(worker_dir))}", ""]
    return "\n".join(lines)


def _sh_quote(text: str) -> str:
    if text and all(c.isalnum() or c in "/._-+=:@%," for c in text):
        return text
    return "'" + text.replace("'", "'\\''") + "'"


def rebuild_task_file(
    path: Path, stream: Path, extents: Iterable[tuple[int, int]]
) -> bool:
    """Writes a task's per-task file from its extents in the worker's
    stream unless it already has exactly that size. Returns whether it was
    rebuilt."""
    spans = list(extents)
    expected = sum(length for _, length in spans)
    try:
        if path.stat().st_size == expected:
            return False
    except FileNotFoundError:
        pass
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(path.name + ".rebuilt")
    with open(stream, "rb") as src, open(tmp, "wb") as dst:
        for offset, length in spans:
            src.seek(offset)
            left = length
            while left > 0:
                chunk = src.read(min(left, 1 << 20))
                if not chunk:
                    break
                dst.write(chunk)
                left -= len(chunk)
    os.replace(tmp, path)
    return True


def _unblock_request(ids: list[TaskId]) -> Callable[[int], Any]:
    return lambda i: UnblockRequest(id=i, task_ids=ids)


def _with_id(request: Any) -> Callable[[int], Any]:
    """A request factory that sets the request id."""
    return lambda i: dataclasses.replace(request, id=i)


def _counts(counter: Counter[str]) -> str:
    return ", ".join(f"{k} x{n}" for k, n in counter.items())


def _env_float(name: str) -> float | None:
    """Test hook: scaled-down kill delays of the worker (``SLS_TEST_*``)."""
    value = os.environ.get(name)
    return float(value) if value else None


def _stamp(unix: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(unix))


def _hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


class CycleError(Exception):
    pass


class Engine:
    """All plugin state; every method except :meth:`snapshot_ids` and the
    attributes ``inbox``/``stop``/``ack`` runs on the status thread."""

    def __init__(  # noqa: PLR0915
        self,
        *,
        settings: ParsedSettings,
        host: Host,
        state: StateDir,
        binary: Path,
        snakemake_version: str,
        slurm: SlurmCli | None = None,
        now: Callable[[], float] = time.time,
        plan_env: dict[str, str] | None = None,
        bash: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.raw = settings.raw
        self.host = host
        self.state = state
        self.binary = binary
        self.snakemake_version = snakemake_version
        self.now = now
        self.sleep = sleep
        #: Collecting cancelled workers at shutdown: nothing is reported to
        #: Snakemake any more (pilot S4).
        self.draining = False
        self.slurm = slurm or SlurmCli(float(self.raw.slurm_cmd_timeout))
        self.plan_env = plan_env
        self.bash = bash or shutil.which("bash") or "/bin/bash"
        self.mem_cap = WorkerMemCap.of_setting(settings)
        self.caps = caps_of(settings)
        self.plan_settings = plan_settings(settings)
        #: Whether sinfo was asked for the node memory (once per run).
        self.node_mem_checked = False
        #: The nodes from that sinfo (None: it failed; then
        #: ``node_rows_error`` says why).
        self.node_rows: list[NodeRow] | None = None
        self.node_rows_error = ""
        #: The worker memory cap per job constraint (None: no constraint),
        #: computed once each from the cached sinfo.
        self.pools: dict[str | None, ConstraintPool] = {}
        #: The constraints whose pool the running plan --serve knows.
        self.pools_sent: set[str] = set()

        self.inbox: queue.SimpleQueue[JobRecord] = queue.SimpleQueue()
        self.stop = threading.Event()
        self.ack = threading.Event()
        self.idle = threading.Event()
        self.idle.set()
        self._snapshot: tuple[str, ...] = ()
        self._snapshot_names: tuple[str, ...] = ()

        self.run_id = RunId.new()
        # A squeue line of this run's workers that does not parse fails the
        # poll (R3-1).
        self.slurm.worker_prefix = WorkerName.prefix(self.run_id)
        self.index: RunIndex | None = None
        self.heartbeat: Heartbeat | None = None
        self.history: HistoryWriter | None = None
        self.first_seen = FirstSeen(state, now)
        self.started = False
        self.cancelled = False

        self.entries: dict[Any, Entry] = {}
        self.by_task: dict[TaskId, Entry] = {}
        self.tries: dict[int, int] = {}
        self.group_ids: dict[str, int] = {}
        self.workers: dict[int, Worker] = {}
        self.next_seq = 1
        self.conflicts = ConflictMap()
        self.conflict_warned: set[tuple[str, str]] = set()
        self.seen_dirs: list[tuple[Any, JobDirs]] = []
        self.escalations: dict[tuple[str, tuple[str, ...]], outcomes.Escalation] = {}
        self.mirror = ReplayMirror()
        self.abandoned: dict[str, Worker] = {}
        self.adopted_names: set[str] = set()
        #: Recovery of dead runs (P7), created at start-up.
        self.recovery: Recovery | None = None
        #: A dead run's recovery or `end` is still pending at shutdown.
        self.recovery_pending = False
        #: The workflow's rule names (history compaction at start-up).
        self.rule_names: list[str] = []

        self.plan: PlanProcess | None = None
        self.crashes = CrashCounter()
        self.plan_restarts = 0

        self.last_poll: float | None = None
        self.poll_due = True
        self.sbatch_fail_since: float | None = None
        self.sbatch_backoff = 0.0
        self.cycle_error_since: float | None = None
        self.cycle_backoff_until = 0.0
        self.cycle_backoff = 0.0
        self.stopping: str | None = None
        self.predicted_stop: str | None = None
        self.index_failed = False
        self.hold_episode = False
        #: The worker cap (P10): since when it holds jobs back, when that
        #: was last logged, and progress (workers collected or adopted
        #: workers gone) for the stuck warning.
        self.capped_since: float | None = None
        self.cap_logged_at = -CAP_LOG_INTERVAL_S
        self.cap_progress: tuple[int, int] = (0, 0)
        self.cap_progress_at = 0.0
        self.cap_stuck_warned_at = 0.0
        self.collected_workers = 0
        self.kept_dirs = 0
        self.history_errors = 0
        self.calibrations_done: set[tuple[str, str, str | None]] = set()

    # ------------------------------------------------------------------
    # Start-up (first status cycle, R23).

    def start(self) -> None:
        """Creates the run index, recovers dead runs (§2), then starts
        ``plan --serve`` and the history compaction."""
        self.state.root.mkdir(parents=True, exist_ok=True)
        self.index = RunIndex.create(
            self.state,
            self.run_id,
            plugin_version=__version__,
            snakemake_version=self.snakemake_version,
            now=self.now,
        )
        self.history = HistoryWriter(self.state, self.run_id)
        if self.index.liveness == "heartbeat":
            index = self.index
            from .formats import RunIndexAlive

            self.heartbeat = Heartbeat(
                lambda: index.append(RunIndexAlive(at=time.time()))
            )
            self.heartbeat.start()
        self.host.debug(
            f"slurm-lustre: run {self.run_id} (state {self.state.root}, "
            f"liveness {self.index.liveness})."
        )
        self.apply_node_mem_cap()
        self.recover()
        self._ensure_plan()
        self.started = True
        if self.recovery is not None:
            self.recovery.plan_started()

    def apply_node_mem_cap(self) -> None:
        """Reads the nodes with one ``sinfo`` per run and caps the memory of
        workers without a constraint at the largest node of the default
        partition. Workers of a constraint are capped by :meth:`pool`, from
        the same cached nodes: workers are split rather than sized beyond
        any node they can get. If sinfo fails or a constraint cannot be
        evaluated, ``max_worker_mem_gib`` alone caps it (with a warning)."""
        if self.node_mem_checked:
            return
        self.node_mem_checked = True
        rows, result = self.slurm.sinfo_nodes()
        if rows is None:
            self.node_rows_error = result.describe()
            self.host.warning(
                "slurm-lustre: cannot read the node memory "
                f"({self.node_rows_error}); using max_worker_mem_gib "
                f"({self.raw.max_worker_mem_gib} GiB) as the worker memory cap."
            )
        else:
            self.node_rows = list(rows)
        default = self.pool(None)
        self.mem_cap = default.mem_cap
        self.caps = default.caps
        self.plan_settings = plan_settings(self.settings, default.mem_cap)

    def pool(self, constraint: str | None) -> ConstraintPool:
        """The worker memory cap of the jobs with this constraint (None:
        none), computed once from the cached sinfo nodes."""
        known = self.pools.get(constraint)
        if known is not None:
            return known
        self.apply_node_mem_cap()
        known = self.pools.get(constraint)
        if known is not None:
            return known
        cap = self._node_cap(constraint)
        pool = self.pools[constraint] = ConstraintPool.of(
            self.settings, constraint, cap
        )
        return pool

    def _node_cap(self, constraint: str | None) -> WorkerMemCap:
        setting = WorkerMemCap.of_setting(self.settings)
        if self.node_rows is None:
            # Warned once, at the sinfo.
            return setting
        what = f"constraint {constraint!r}" if constraint else "no constraint"
        fallback = (
            f"; workers with {what} use max_worker_mem_gib "
            f"({self.raw.max_worker_mem_gib} GiB) as the memory cap."
        )
        try:
            node = node_mem_cap(self.node_rows, constraint or "")
        except ConstraintSyntax as e:
            self.host.warning(f"slurm-lustre: {e}" + fallback)
            return setting
        except ValueError as e:
            self.host.warning(f"slurm-lustre: sinfo: {e}" + fallback)
            return setting
        cap = worker_mem_cap(self.settings, node, constraint or "")
        if cap == setting:
            self.host.debug(
                f"slurm-lustre: the largest node with {what} has "
                f"{node.mem_mib} MiB; the worker memory cap is {setting.source}."
            )
        else:
            self.host.info(
                f"slurm-lustre: workers with {what} request at most "
                f"{cap.bytes // MIB} MiB: {cap.source}."
            )
        return cap

    def recover(self) -> None:
        """Start-up recovery of dead runs (plan §2, :mod:`.recovery`)."""
        from .recovery import Recovery

        self.recovery = Recovery(self)
        self.recovery.run()

    # ------------------------------------------------------------------
    # The cycle.

    def snapshot_ids(self) -> tuple[str, ...]:
        """Slurm ids of uncollected workers (read by ``cancel_jobs`` on
        another thread; replaced atomically)."""
        return self._snapshot

    def cycle(self) -> None:
        """One status cycle; never raises."""
        self.idle.clear()
        try:
            if self.stop.is_set():
                if not self.cancelled:
                    self._cancel_work()
                self.ack.set()
                return
            now = self.now()
            if now < self.cycle_backoff_until:
                return
            try:
                self._run_cycle()
            except Exception as e:
                self._cycle_failed(e)
            else:
                self.cycle_error_since = None
                self.cycle_backoff = 0.0
        except Exception as e:  # pragma: no cover - last resort
            with contextlib.suppress(Exception):
                self.host.error(
                    f"slurm-lustre: internal error in a status cycle: {e!r}"
                )
        finally:
            self._snapshot = tuple(
                w.job_id for w in self.workers.values() if w.job_id is not None
            )
            self._snapshot_names = tuple(
                [w.name for w in self.workers.values() if w.job_id is None]
                + sorted(self.adopted_names)
            )
            self.idle.set()

    def _cycle_failed(self, e: Exception) -> None:
        now = self.now()
        if self.cycle_error_since is None:
            self.cycle_error_since = now
        self.cycle_backoff = min(
            max(self.cycle_backoff * 2, float(self.raw.status_interval)), BACKOFF_MAX_S
        )
        self.cycle_backoff_until = now + self.cycle_backoff
        self.host.warning(
            f"slurm-lustre: status cycle failed ({type(e).__name__}: {e}); "
            f"retrying in {self.cycle_backoff:.0f} s."
        )
        if now - self.cycle_error_since >= self.raw.max_cycle_error_time:
            self._fail_held(
                "the plugin's status cycles failed for "
                f"{now - self.cycle_error_since:.0f} s (max_cycle_error_time); "
                f"last error: {e}"
            )

    def _run_cycle(self) -> None:
        self._check_stopping()
        stop = self._stop_reason()
        if stop is not None:
            # Idempotent; also catches jobs a crashed earlier attempt left
            # held (#17 R2-5).
            self._fail_held(stop)
        try:
            self._ensure_plan()
            plan_error: Exception | None = None
        except Exception as e:
            # R3-2: without the co-process, still drain, poll and collect
            # (its requests there are best-effort); only packing needs it.
            # The cycle counts as failed, so after max_cycle_error_time the
            # held jobs (also those drained now) are reported.
            plan_error = e
        drained = self._drain_inbox()
        ended: list[Worker] = []
        if self.poll_due or self._poll_interval_passed():
            # At most one squeue per slurm_poll_interval (A4); inconclusive
            # existence checks are repeated at the same rate.
            ended = self._poll()
            ended += self._recheck_tombstones()
        if ended:
            self._collect(ended)
        if self.recovery is not None:
            self.recovery.tick()
        self._check_stopping()
        held = self._held_count()
        if (
            plan_error is None
            and self.stopping is None
            and not self.index_failed
            and not self.cancelled
            and held
        ):
            self._pack_and_submit(inbox_quiet=drained == 0, held=held)
            held = self._held_count()
        self._update_hold_episode(held)
        if self.plan is not None:
            self.plan.drain_stderr()
        if plan_error is not None:
            raise CycleError(f"plan --serve cannot be started: {plan_error}")

    def _poll_interval_passed(self) -> bool:
        return (
            self.last_poll is None
            or self.now() - self.last_poll >= self.raw.slurm_poll_interval
        )

    # ------------------------------------------------------------------
    # The co-process.

    def _plan_log(self, line: str) -> None:
        """plan --serve's stderr: ``warning:``/``error:`` lines at that
        level, everything else at debug level (#17 A6)."""
        _, sep, rest = line.partition(": ")
        body = rest if sep else line
        if body.startswith("error: "):
            self.host.error(f"slurm-lustre: {line}")
        elif body.startswith("warning: "):
            self.host.warning(f"slurm-lustre: {line}")
        else:
            self.host.debug(f"slurm-lustre: {line}")

    def _ensure_plan(self) -> None:
        if self.plan is not None and self.plan.alive():
            return
        replay = self.plan is not None or self.plan_restarts > 0
        recorded = False
        if self.plan is not None:
            self.plan.kill()
            self.plan = None
            self.crashes.record()
            recorded = True
        no_history = self.crashes.history_off()
        if replay:
            self.host.warning(
                "slurm-lustre: restarting plan --serve"
                + (
                    " without history (it crashed 3 times in 10 min)"
                    if no_history
                    else ""
                )
                + "; replaying its state."
            )
        plan: PlanProcess | None = None
        try:
            plan = PlanProcess(
                self.binary,
                no_history=no_history,
                log=self._plan_log,
                env=self.plan_env,
            )
            plan.hello(
                __version__, self.state.root.resolve(), self.run_id, self.plan_settings
            )
        except Exception:
            if plan is not None:
                plan.kill()
            if not recorded:
                # One event per failed start attempt (R4-3).
                self.crashes.record()
            self.plan_restarts += 1
            raise
        assert plan is not None
        self.plan = plan
        self.pools_sent = set()
        if replay:
            self._replay()
        self.plan_restarts += 1

    def _replay(self) -> None:
        self._add_entries([e for e in self.entries.values() if e.state == "held"])
        groups = self.mirror.calibration_request(0).groups
        if groups:
            from .formats import CalibrationRequest

            self._ack(lambda i: CalibrationRequest(id=i, groups=groups))

    def _call(self, make: Callable[[int], Any], expect: type[Any]) -> Any:
        """One request. A crash, and also an ``error`` reply, kills the
        co-process: the next cycle restarts it and replays the mirror, so
        its state never diverges from the plugin's (#17 A1)."""
        if self.plan is None or not self.plan.alive():
            raise PlanCrash("plan --serve is not running")
        try:
            return self.plan.request(make, expect)
        except PlanCrash:
            self.plan.kill()
            raise
        except PlanError as e:
            self.plan.kill()
            raise PlanCrash(f"plan --serve refused a request: {e}") from e

    def _soft(self, what: str, action: Callable[[], None]) -> None:
        """A request whose loss the replay repairs: a crash is logged, the
        co-process is restarted next cycle (R3-2)."""
        try:
            action()
        except PlanCrash as e:
            self.host.debug(f"slurm-lustre: {what} not sent ({e}).")

    def _ack(self, make: Callable[[int], Any]) -> None:
        from .formats import AckReply

        self._call(make, AckReply)

    def _plan_task(
        self, e: Entry, state: Literal["held", "submitting"] = "held"
    ) -> PlanTask:
        escalation = self.escalations.get(e.rec.outputs_key())
        return PlanTask(
            task_id=e.task_id,
            state=state,
            features=e.features,
            flags=e.rec.flags(e.blocked, e.own_worker),
            not_before=e.not_before,
            packable_since=self.mirror.packable_since.get(e.task_id),
            escalated=escalation.sent if escalation else None,
        )

    def _store_predictions(self, reply: AddReply, sent: list[PlanTask]) -> None:
        """Stores the predictions of an ``add``. A task missing from them
        was refused by ``plan --serve``, which names it on stderr (P5); a
        held one is reported as an error."""
        predicted = set()
        for p in reply.predictions:
            predicted.add(p.task_id)
            entry = self.by_task.get(p.task_id)
            if entry is not None:
                entry.prediction = p.prediction
        refused = [t.task_id for t in sent if t.task_id not in predicted]
        if not refused:
            return
        assert self.plan is not None
        self.plan.drain_stderr()
        released = []
        for task_id in refused:
            entry = self.by_task.get(task_id)
            if entry is None:
                continue
            reason = self.plan.refusal(task_id) or "no reason given"
            if entry.state != "held":
                self.host.warning(
                    f"slurm-lustre: plan --serve refused task {task_id} on replay "
                    f"({reason}); its worker is still checked."
                )
                continue
            released += self._finish_error(
                entry, f"plan --serve refused the job: {reason}.", []
            )
        self._unblock(released)

    # ------------------------------------------------------------------
    # Stopping (D22) and failing held jobs.

    def _stop_reason(self) -> str | None:
        if self.stopping is not None:
            return self.stopping
        if self.index_failed:
            return "the run index cannot be written"
        return None

    def _check_stopping(self) -> None:
        if self.stopping is not None:
            return
        reason = self.host.stopping_reason() or self.predicted_stop
        if reason is None:
            return
        self.stopping = reason
        self.host.warning(
            f"slurm-lustre: {reason}: no more workers are submitted; held jobs "
            "are reported as errors, submitted workers run to completion."
        )
        self._fail_held(reason)

    def _fail_held(self, reason: str) -> None:
        """Reports every held job as an error. All reports come first; the
        ``remove`` to plan --serve is best-effort and no ``update`` is sent
        for jobs failed anyway (#17 R2-5). Idempotent: called every cycle
        while the plugin stops submitting."""
        held = [e for e in self.entries.values() if e.state == "held"]
        if not held:
            return
        ids = [e.task_id for e in held]
        for k, e in enumerate(held):
            self._finish_error(
                e, f"Not run: {reason}.", [], quiet=k >= NOT_RUN_REPORTED
            )
        if len(held) > NOT_RUN_REPORTED:
            self.host.warning(
                f"slurm-lustre: {len(held) - NOT_RUN_REPORTED} more held jobs "
                f"were not run ({reason}); reported without their error "
                "messages."
            )
        with contextlib.suppress(Exception):
            if self.plan is not None and self.plan.alive():
                self._ack(lambda i: RemoveRequest(id=i, task_ids=ids))

    # ------------------------------------------------------------------
    # 1. Drain the inbox.

    def _numeric_jobid(self, rec: JobRecord) -> int:
        raw = getattr(rec.job, "jobid", None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        key = str(raw)
        if key not in self.group_ids:
            self.group_ids[key] = GROUP_JOBID_BASE + len(self.group_ids)
        return self.group_ids[key]

    def _next_task_id(self, jobid: int) -> TaskId:
        n = self.tries.get(jobid, 0) + 1
        self.tries[jobid] = n
        return TaskId.make(jobid, n)

    def _drain_inbox(self) -> int:
        drained = 0
        new: list[Entry] = []
        while True:
            try:
                rec = self.inbox.get_nowait()
            except queue.Empty:
                break
            drained += 1
            if rec.error is not None:
                self._report_job_error(
                    rec.job,
                    f"slurm-lustre could not prepare the job: "
                    f"{type(rec.error).__name__}: {rec.error}",
                )
                continue
            if rec.refused is not None:
                self._report_job_error(
                    rec.job, f"slurm-lustre refuses the job: {rec.refused}."
                )
                continue
            if self.stopping is not None or self.index_failed or self.cancelled:
                self._report_job_error(
                    rec.job,
                    f"Not run: {self.stopping or 'the plugin stopped submitting'}.",
                )
                continue
            if rec.job in self.entries:
                self.host.warning(
                    f"slurm-lustre: job {rec.jobid} arrived twice; ignored."
                )
                continue
            try:
                new.append(self._accept(rec))
            except Exception as e:
                # One bad record never strands the others (#17 A1).
                self.conflicts.remove(rec.job)
                entry = self.entries.pop(rec.job, None)
                if entry is not None:
                    self.by_task.pop(entry.task_id, None)
                self._report_job_error(
                    rec.job,
                    f"slurm-lustre could not accept the job: {type(e).__name__}: {e}",
                )
        if new:
            self._add_soft(new)
        return drained

    def _add_soft(self, entries: list[Entry]) -> None:
        """``add`` of held jobs; if plan --serve is down, the replay of the
        restarted co-process adds them."""
        self._soft("add", lambda: self._add_entries(entries))

    def _add_entries(self, entries: list[Entry]) -> None:
        """``add`` of held jobs in chunks of at most :func:`plan_chunk_bytes`,
        far below plan --serve's 64 MiB line limit (P7 reviews P7R4-2,
        P7R6-2: a replay or a drain may hold 10^5-10^6 jobs, some with large
        params). Each task is serialized once, when its chunk is built (so
        a refusal in one chunk that releases a job of a later chunk is seen
        there, P7R5-1); the chunk is measured exactly in UTF-8 bytes and its
        line is joined from those bytes (P7R7-1). A task that alone exceeds
        :func:`plan_task_bytes` is reported as a job error after the chunks
        are sent (P7R7-3: the jobs it releases are then known to plan)."""
        self._send_pools(entries)
        limit = plan_chunk_bytes()
        tasks: list[PlanTask] = []
        parts: list[bytes] = []
        size = 0
        oversized: list[tuple[Entry, int]] = []

        def build(e: Entry) -> tuple[PlanTask, bytes] | None:
            if self.entries.get(e.rec.job) is not e or e.state != "held":
                return None
            task = self._plan_task(e)
            data = to_canonical(task).encode()
            if len(data) > plan_task_bytes():
                oversized.append((e, len(data)))
                return None
            return task, data

        for e in entries:
            built = build(e)
            if built is None:
                continue
            if tasks and size + len(built[1]) + 1 > limit:
                self._add_chunk(tasks, parts)
                tasks, parts, size = [], [], 0
                # The chunk's replies may have changed this job (a refusal
                # released it, or it was reported): built again (P7R5-1).
                built = build(e)
                if built is None:
                    continue
            tasks.append(built[0])
            parts.append(built[1])
            size += len(built[1]) + 1
        if tasks:
            self._add_chunk(tasks, parts)
        for e, n in oversized:
            if self.entries.get(e.rec.job) is e:
                self._report_error(
                    e,
                    f"slurm-lustre cannot plan the job: its description is "
                    f"{n >> 20} MiB (huge params or wildcards?), more than "
                    "plan --serve accepts.",
                    [],
                )

    def _send_pools(self, entries: list[Entry]) -> None:
        """``pools`` for the constraints of these jobs that the running plan
        --serve does not know yet (before their ``add``)."""
        new = sorted(
            {
                e.features.constraint
                for e in entries
                if e.features.constraint is not None
                and e.features.constraint not in self.pools_sent
            }
        )
        if not new:
            return
        pools = []
        for c in new:
            plan = self.pool(c).plan
            assert plan is not None
            pools.append(plan)
        self._ack(lambda i: PoolsRequest(id=i, pools=pools))
        self.pools_sent.update(new)

    def _add_chunk(self, tasks: list[PlanTask], parts: list[bytes]) -> None:
        def line(request_id: int) -> bytes:
            empty = to_canonical(AddRequest(id=request_id, tasks=[])).encode()
            assert empty.endswith(b"[]}")
            return empty[:-3] + b"[" + b",".join(parts) + b"]}\n"

        if self.plan is None or not self.plan.alive():
            raise PlanCrash("plan --serve is not running")
        try:
            reply = self.plan.request_line(line, AddReply)
        except PlanCrash:
            self.plan.kill()
            raise
        except PlanError as e:
            self.plan.kill()
            raise PlanCrash(f"plan --serve refused a request: {e}") from e
        self._store_predictions(reply, tasks)

    def _accept(self, rec: JobRecord) -> Entry:
        """Enters one job into the registry and the conflict map."""
        assert rec.features is not None
        features = dataclasses.replace(
            rec.features,
            version_first_seen=self.first_seen.get(rec.rule, rec.features.version_hash),
        )
        jobid = self._numeric_jobid(rec)
        entry = Entry(rec, jobid, self._next_task_id(jobid), features)
        conflicts = self.conflicts.add(rec.job, rec.dirs)
        self.seen_dirs.append((rec.job, rec.dirs))
        entry.blocked = bool(conflicts)
        for c in conflicts:
            key = (c.dir, c.kind)
            if not c.quiet and key not in self.conflict_warned:
                self.conflict_warned.add(key)
                self.host.warning(
                    f"slurm-lustre: {c.kind} conflict in {c.dir} (rule "
                    f"{rec.rule}): such jobs run one after another. "
                    + FORBIDDEN_LAYOUT_HINT
                )
        self.entries[rec.job] = entry
        self.by_task[entry.task_id] = entry
        return entry

    # ------------------------------------------------------------------
    # 2. Poll Slurm.

    def _poll(self) -> list[Worker]:  # noqa: PLR0912
        rows, result = self.slurm.squeue_me()
        if rows is None:
            # Retried in the next cycle.
            raise CycleError(f"squeue failed: {result.describe()}")
        self.poll_due = False
        self.last_poll = self.now()
        prefix = WorkerName.prefix(self.run_id)
        listed: dict[str, list[Any]] = {}
        for row in rows:
            if (
                row.name.startswith(prefix)
                or row.name in self.adopted_names
                or row.name in self.abandoned
            ):
                listed.setdefault(row.name, []).append(row)
        # Abandoned names that show up are cancelled at once (T1).
        late = [r.job_id for name in self.abandoned for r in listed.get(name, [])]
        if late:
            self.host.warning(
                f"slurm-lustre: cancelling late-created jobs of abandoned workers: "
                f"{', '.join(late)}."
            )
            self.slurm.scancel_ids(late)
        ended = []
        now = self.now()
        confirmed: list[Worker] = []
        recancel: list[Worker] = []
        for w in list(self.workers.values()):
            if w.state == "ended":
                # Collection is being retried (B8).
                ended.append(w)
                continue
            if w.state != "submitted":
                continue
            live = [r for r in listed.get(w.name, []) if not is_terminal(r.state)]
            if not live:
                ended.append(w)
                continue
            row = live[0]
            if w.job_id is None:
                w.job_id = row.job_id
            w.slurm_state = row.state
            if w.fatal_reason is not None:
                # Still listed after its cancel: cancel again, at most once
                # a minute (#17 B4).
                if now - w.last_scancel >= FATAL_RESCANCEL_S:
                    recancel.append(w)
            elif row.state == "PENDING":
                if self._pending(w, row.reason, now):
                    confirmed.append(w)
            else:
                w.pending_reason = None
                w.fatal_candidate = None
        if confirmed:
            self._cancel_fatal(confirmed, now)
        if recancel:
            self._scancel_workers(recancel, now)
        if self.recovery is not None:
            self.recovery.on_poll(rows)
        return ended

    def _scancel_workers(self, workers: list[Worker], now: float) -> None:
        """One scancel for all workers with an id; by name for the rest."""
        ids = [w.job_id for w in workers if w.job_id is not None]
        if ids:
            self.slurm.scancel_ids(ids)
        for w in workers:
            if w.job_id is None:
                self.slurm.scancel_name(w.name)
            w.last_scancel = now

    def _pending(self, w: Worker, reason: str, now: float) -> bool:
        """Tracks a pending worker's reason; True once a fatal reason is
        confirmed (A1: 2 consecutive polls spanning fatal_pending_min_s)."""
        if reason and self.settings.is_fatal_pending_reason(reason):
            if w.fatal_candidate != reason:
                w.fatal_candidate = reason
                w.fatal_first_seen = now
                w.fatal_polls = 0
            w.fatal_polls += 1
            w.fatal_last_seen = now
            # A1: only after 2 consecutive polls spanning fatal_pending_min_s.
            if (
                w.fatal_polls >= 2
                and now - w.fatal_first_seen >= self.raw.fatal_pending_min_s
            ):
                return True
        else:
            w.fatal_candidate = None
        if reason != w.pending_reason:
            w.pending_reason = reason
            w.reason_since = now
        elif (
            w.reason_since is not None
            and now - w.reason_since > LONG_PENDING_S
            and not w.long_pending_logged
        ):
            w.long_pending_logged = True
            self.host.warning(
                f"slurm-lustre: worker {w.name} (Slurm job {w.job_id}) has been "
                f"pending for {reason} for more than an hour."
            )
        return False

    def _cancel_fatal(self, workers: list[Worker], now: float) -> None:
        """Cancels workers whose pending reason can never resolve (A1),
        logging everything needed to trace a wrong cancel: one batched
        sacct (with its Reason) and one scancel for all of them (#17 B7)."""
        ids = [w.job_id for w in workers if w.job_id is not None]
        acct: dict[str, str] = {}
        if ids:
            rows, _ = self.slurm.sacct_ids(ids)
            for row in rows or []:
                acct[row.job_id] = f"{row.state} (reason {row.reason or 'none'})"
        for w in workers:
            reason = w.fatal_candidate or ""
            w.fatal_reason = reason
            sacct = acct.get(w.job_id or "")
            jobs = [
                e.rec.describe()
                for t in w.task_ids
                if (e := self.by_task.get(t)) is not None and e.worker == w.seq
            ]
            self.host.error(
                f"slurm-lustre: cancelling worker {w.name} (Slurm job "
                f"{w.job_id or 'unknown'}): squeue reports the pending reason "
                f"{reason!r} (setting fatal_pending_reasons), which is taken to "
                f"never resolve. sacct: {sacct or 'not available'}. Submitted at "
                f"{_stamp(w.submitted_at)}; the reason was seen from "
                f"{_stamp(w.fatal_first_seen)} to {_stamp(w.fatal_last_seen)} "
                f"({w.fatal_polls} polls, pending for {now - w.submitted_at:.0f} "
                f"s). Affected jobs ({len(jobs)}): " + "; ".join(jobs) + ". They "
                "are reported as errors once the worker has left the queue."
            )
            self._index(
                RunIndexWorkerCancelled(
                    at=now,
                    seq=w.seq,
                    worker=w.name,
                    slurm_job_id=SlurmJobId(w.job_id) if w.job_id else None,
                    reason=reason,
                    sacct=sacct,
                    submitted_at=w.submitted_at,
                    first_seen_at=w.fatal_first_seen,
                    last_seen_at=w.fatal_last_seen,
                    jobs=jobs,
                )
            )
            with contextlib.suppress(OSError):
                tombstone(w.dir)
                w.tombstoned = True
        self._scancel_workers(workers, now)

    # ------------------------------------------------------------------
    # 3. Collect (§3.4).

    def _collect(self, ended: list[Worker]) -> None:
        ids = [w.job_id for w in ended if w.job_id is not None]
        acct: dict[str, str] = {}
        if ids:
            rows, _ = self.slurm.sacct_ids(ids)
            for row in rows or []:
                acct[row.job_id] = f"{row.state} (exit code {row.exit_code})"
        for w in ended:
            if w.seq in self.workers:
                self._collect_worker(w, acct.get(w.job_id or ""))

    def _read_manifest(self, w: Worker) -> tuple[ManifestSummary | None, str, bool]:
        """Reads the manifest of an ended worker (go-dark: only after it
        left squeue). Last line per task wins; torn lines are skipped.
        Returns (summary, problem, retry): an I/O error other than ENOENT or
        an invalid header may be passing (Lustre), so collection is retried
        (#17 B8)."""
        path = w.dir / MANIFEST
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None, "the worker wrote no manifest", False
        except OSError as e:
            return None, f"cannot read the manifest: {e}", True
        try:
            read = read_with_header(ManifestHeader, ManifestLine, data)
        except FormatError as e:
            return None, f"invalid manifest: {e}", True
        if read.header is None:
            return None, "the manifest has no valid header", True
        w.host = read.header.host
        return ManifestSummary.from_lines(read.lines), "", False

    def _collect_worker(  # noqa: PLR0912, PLR0915
        self, w: Worker, acct: str | None
    ) -> None:
        summary, problem, retry = self._read_manifest(w)
        where = f"worker {w.name}" + (f", Slurm job {w.job_id}" if w.job_id else "")
        if acct:
            where += f", {acct}"
        if retry:
            w.manifest_unreadable = True
            if w.manifest_retries < MANIFEST_RETRIES:
                w.manifest_retries += 1
                w.state = "ended"
                self.host.warning(
                    f"slurm-lustre: {where}: {problem}; collecting it again next cycle."
                )
                return
            self.host.warning(
                f"slurm-lustre: {where}: {problem}; its tasks count as not "
                "finished (the worker dir is kept)."
            )
        elif problem:
            self.host.debug(f"slurm-lustre: {where}: {problem}")
        assert self.history is not None
        any_failed = False
        rehold: list[Entry] = []
        #: Re-held runs that did not run to an end (no result, not started,
        #: interrupted).
        unended: set[TaskId] = set()
        collected_ids: list[TaskId] = []
        released: list[Any] = []
        records: list[HistoryRecord] = []
        for task_id in w.task_ids:
            entry = self.by_task.get(task_id)
            if entry is None or entry.worker != w.seq:
                continue
            collected_ids.append(task_id)
            line = summary.tasks.get(task_id) if summary is not None else None
            if line is None and w.ever_tombstoned:
                # The worker may have started while its batch was tombstoned
                # (it then runs nothing): not an interruption.
                line = ManifestNotStarted(
                    task_id=task_id, at=self.now(), reason="stopping"
                )
            if w.fatal_reason is not None and line is None:
                any_failed = True
                released += self._finish_error(
                    entry,
                    f"Slurm could never start its worker ({where}): it was "
                    f"cancelled for the pending reason {w.fatal_reason!r} "
                    f"(setting fatal_pending_reasons), seen from "
                    f"{_stamp(w.fatal_first_seen)} to {_stamp(w.fatal_last_seen)}.",
                    [],
                )
                continue
            assert entry.limits is not None
            escalation = self.escalations.setdefault(
                entry.rec.outputs_key(), outcomes.Escalation()
            )
            retried = summary.retried.get(task_id, []) if summary is not None else []
            if line is None and retried:
                # The worker ended before the retry it had decided started.
                line = ManifestNotStarted(
                    task_id=task_id, at=self.now(), reason="stopping"
                )
            decision = w.decisions.get(task_id)
            if decision is None:
                # The attempts the worker retried itself (Q9), each a limit
                # hit with its own limits: escalation, history, a log line.
                records += self._worker_retries(entry, w, escalation, retried, where)
                # Once per (worker, task): a repeated collection never
                # counts an interruption or a limit hit twice (R2-2).
                decision = outcomes.decide(
                    line,
                    entry.limits,
                    entry.counters,
                    escalation,
                    self.pool(entry.features.constraint).caps,
                    self.raw.max_interruptions,
                    self._declared(entry),
                )
                w.decisions[task_id] = decision
            if task_id not in w.recorded:
                w.recorded.add(task_id)
                record = self._history(
                    entry, w, decision, worker_attempt=len(retried) + 1
                )
                if record is not None:
                    records.append(record)
            aux = (
                self._aux_logs(w, task_id, line)
                if decision.action is outcomes.Action.ERROR
                or (decision.limit_hit is not None and entry.rec.renders_resources)
                else []
            )
            if decision.action is outcomes.Action.SUCCESS:
                released += self._finish_success(entry)
            elif decision.action is outcomes.Action.ERROR or (
                decision.limit_hit is not None and entry.rec.renders_resources
            ):
                any_failed = True
                message = decision.message or "The run failed."
                if decision.action is outcomes.Action.REHOLD:
                    message = (
                        f"The run {decision.message}; its rule renders "
                        "{resources} or {attempt} into the command, so Snakemake "
                        "decides about the retry (the larger limit is kept)."
                    )
                released += self._finish_error(entry, f"{message} ({where})", aux)
            else:
                # Pilot S4: never below the limits of this attempt.
                escalation.keep_at_least(entry.limits)
                self._log_rehold(entry, decision, where)
                entry.own_worker = entry.own_worker or decision.own_worker
                rehold.append(entry)
                if not isinstance(line, ManifestFinished):
                    unended.add(task_id)
        with contextlib.suppress(OSError):
            self.history.flush()
        # B12: every state change of this collection happens before any
        # request to plan --serve, so that a crash in one of them cannot
        # make the worker be collected (and reported) twice; a restarted
        # co-process gets the new state by replay.
        del self.workers[w.seq]
        self.collected_workers += 1
        collected_written = self._index(RunIndexCollected(at=self.now(), seq=w.seq))
        new_tasks = []
        abnormal = self._abnormal_end(w, acct, problem)
        #: (old, new) task ids of unended runs of an abnormally ended
        #: worker: not collected for calibration (Sebastian, 2026-12-08).
        resample: list[tuple[TaskId, TaskId]] = []
        stop = self.stopping or (
            "submission stopped" if self.index_failed or self.cancelled else None
        )
        for entry in rehold:
            self.by_task.pop(entry.task_id, None)
            old_id = entry.task_id
            entry.task_id = self._next_task_id(entry.jobid)
            self.by_task[entry.task_id] = entry
            if abnormal is not None and stop is None and old_id in unended:
                resample.append((old_id, entry.task_id))
            entry.state = "held"
            entry.worker = None
            entry.info = None
            entry.limits = None
            entry.not_before = None
            if stop is not None:
                released += self._finish_error(entry, f"Not retried: {stop}.", [])
            else:
                new_tasks.append(self._plan_task(entry))
        request = self.mirror.collected(collected_ids, resample)
        if abnormal is not None and rehold:
            jobs = ", ".join(str(e.rec.jobid) for e in rehold)
            self.host.warning(
                f"slurm-lustre: {where}: the worker {abnormal}; its "
                f"{len(rehold)} unfinished run(s) are held again (jobs {jobs}). "
                f"Its directory is kept for diagnosis: {w.dir}"
            )
        # Retention last of the state changes (it never raises, R2-3), then
        # the requests to plan --serve.
        if collected_written:
            self._retention(
                w, any_failed or w.manifest_unreadable or abnormal is not None
            )
        if records:
            from .formats import ObserveRequest

            self._soft(
                "observe",
                lambda: self._ack(lambda i: ObserveRequest(id=i, records=records)),
            )
        if request is not None:
            ids = request.task_ids
            resampled = request.resampled
            self._soft(
                "collected",
                lambda: self._ack(
                    lambda i: CollectedRequest(id=i, task_ids=ids, resampled=resampled)
                ),
            )
        if new_tasks:
            self._add_soft([e for e in rehold if self.entries.get(e.rec.job) is e])
        self._unblock(released)

    def _abnormal_end(self, w: Worker, acct: str | None, problem: str) -> str | None:
        """Why a worker ended abnormally (pilot S6b: FAILED 0:7, SIGBUS),
        or None. Normal ends: COMPLETED, OUT_OF_MEMORY (a task's kernel OOM
        marks the whole job, K2), TIMEOUT (walltime: runs are interrupted
        and held again by design), and every end the plugin caused itself
        (scancel at a cancel, shutdown or fatal pending reason)."""
        if (
            self.cancelled
            or self.draining
            or w.last_scancel > 0
            or w.fatal_reason is not None
            or w.ever_tombstoned
        ):
            return None
        state = acct.split()[0].rstrip("+") if acct else ""
        if state in ABNORMAL_END_STATES:
            return f"ended {state} in Slurm"
        if problem == "the worker wrote no manifest":
            return "wrote no manifest"
        return None

    def _log_rehold(self, entry: Entry, d: outcomes.Decision, where: str) -> None:
        if d.limit_hit is not None and d.escalated is not None:
            # The retry's limits are known only when it is packed (each is
            # the max of the escalated value and the prediction then):
            # :meth:`_submit` logs them (pilot S4).
            entry.retry_from = entry.limits
            self.host.info(
                f"slurm-lustre: job {entry.rec.jobid} (rule {entry.rec.rule}) "
                f"{d.message} ({where}); retrying with a larger "
                f"{'time' if d.limit_hit == 'time' else 'memory'} limit."
            )
        else:
            self.host.debug(
                f"slurm-lustre: job {entry.rec.jobid} (rule {entry.rec.rule}) "
                f"{d.message} ({where}); held again."
            )

    def _aux_logs(self, w: Worker, task_id: TaskId, line: Any) -> list[str]:
        """The failed task's own output files (Q8): ``tasks/<id>.out|.err``.

        The worker writes them for failed tasks; after a SIGKILL of the
        worker they may be missing or partial. Then they are rebuilt here
        from the task's extents in ``output.out``/``output.err`` (the source
        of truth). Called only after the worker has left squeue."""
        files = self._task_files(w, task_id)
        extents = (
            (
                getattr(line, "stdout_extents", None),
                getattr(line, "stderr_extents", None),
            )
            if line is not None
            else (None, None)
        )
        result = []
        for path, stream, spans in zip(
            files, (w.dir / "output.out", w.dir / "output.err"), extents, strict=True
        ):
            if spans is not None:
                with contextlib.suppress(OSError):
                    rebuild_task_file(path, stream, spans)
            if os.path.exists(path):  # never raises (R3-5)
                result.append(str(path))
        return result

    @staticmethod
    def _task_files(w: Worker, task_id: TaskId) -> list[Path]:
        return [w.dir / "tasks" / f"{task_id}.out", w.dir / "tasks" / f"{task_id}.err"]

    def _worker_retries(
        self,
        entry: Entry,
        w: Worker,
        escalation: outcomes.Escalation,
        retried: list[RetriedAttempt],
        where: str,
    ) -> list[HistoryRecord]:
        """The attempts a worker retried itself (Q9): each is a limit hit
        with its own limits, decided as if the plugin had re-held it (the
        escalation state and the counters follow), and recorded in the
        history. Afterwards ``entry.limits`` are the last attempt's."""
        records: list[HistoryRecord] = []
        for n, a in enumerate(retried, start=1):
            assert entry.limits is not None
            d = outcomes.decide(
                a.finished,
                entry.limits,
                entry.counters,
                escalation,
                self.pool(entry.features.constraint).caps,
                self.raw.max_interruptions,
                self._declared(entry),
            )
            record = self._history(entry, w, d, worker_attempt=n)
            if record is not None:
                records.append(record)
            if d.action is not outcomes.Action.REHOLD or d.limit_hit is None:
                self.host.warning(
                    f"slurm-lustre: job {entry.rec.jobid} (rule {entry.rec.rule}): "
                    f"the worker retried attempt {n} itself, which the plugin "
                    f"would not have done ({d.message or d.action.value}; "
                    f"{where})."
                )
            r = a.retried
            self.host.info(
                f"slurm-lustre: job {entry.rec.jobid} (rule {entry.rec.rule}) hit "
                f"its {'time' if d.limit_hit == 'time' else 'memory'} limit "
                f"({where}) and was retried in that worker with memory limit "
                f"{r.mem_limit_bytes // MIB} MiB, time limit {r.time_limit_s:.0f} s "
                f"(the failed attempt had {entry.limits.mem_limit_bytes // MIB} "
                f"MiB, {entry.limits.time_limit_s:.0f} s)."
            )
            entry.limits = outcomes.TaskLimits(r.time_limit_s, r.mem_limit_bytes)
        return records

    def _history(
        self,
        entry: Entry,
        w: Worker,
        d: outcomes.Decision,
        worker_attempt: int = 1,
    ) -> HistoryRecord | None:
        """Appends the history record of a collected task (N2 contract:
        ``mem_limit_bytes`` is the limit the run had, ``at`` its end);
        ``worker_attempt``: its attempt within the worker (Q9)."""
        if d.history is None or d.measured is None or entry.limits is None:
            return None
        m = d.measured
        assert self.history is not None
        f = entry.features
        record = HistoryRecord(
            at=m.at,
            run_id=self.run_id,
            worker=w.name,
            task_id=entry.task_id,
            rule=f.rule,
            version_hash=f.version_hash,
            version_first_seen=f.version_first_seen,
            factor_group=f.factor_group,
            wildcards=list(f.wildcards),
            params=list(f.params),
            threads=f.threads,
            input_key=f.input_key,
            attempt=max(1, entry.rec.attempt),
            outcome=d.history,
            wall_s=m.wall_s,
            overhead_s=m.overhead_s,
            peak_rss_bytes=outcomes.peak_bytes(m),
            time_limit_s=entry.limits.time_limit_s,
            mem_limit_bytes=entry.limits.mem_limit_bytes,
            slurm_job_id=SlurmJobId(w.job_id) if w.job_id else None,
            host=w.host,
            constraint=f.constraint,
            worker_attempt=worker_attempt if worker_attempt > 1 else None,
        )
        try:
            self.history.append(record)
        except OSError as e:
            # History is advisory: never block a collection (#17 R2-2).
            self.history_errors += 1
            if self.history_errors == 1:
                self.host.warning(
                    f"slurm-lustre: cannot write the history ({e}); predictions "
                    "will not learn from this run's results."
                )
        return record

    def _finish_success(self, entry: Entry) -> list[Any]:
        if self.entries.get(entry.rec.job) is not entry:
            return []  # already reported
        if self.draining:
            self._forget(entry)
            return self._leave_conflicts(entry)
        info = entry.info or self.host.report_submission(entry.rec.job, "")
        self._forget(entry)
        self.host.report_success(info)
        return self._leave_conflicts(entry)

    def _leave_conflicts(self, entry: Entry) -> list[Any]:
        """Removes a reported job from the conflict map and clears the
        ``blocked`` flag of every job it released, at once (#17 R2-1). The
        ``update`` requests to plan --serve come later and are best-effort
        (:meth:`_unblock`): a restarted co-process gets the flags by replay."""
        released = self.conflicts.remove(entry.rec.job)
        for key in released:
            other = self.entries.get(key)
            if other is not None and other.blocked:
                other.blocked = False
                other.unblock_pending = True
        return released

    def _finish_error(
        self, entry: Entry, message: str, aux: list[str], quiet: bool = False
    ) -> list[Any]:
        """Reports a job as an error; ``quiet``: without Snakemake's error
        block (held jobs at a stop beyond the first few, P10)."""
        if self.entries.get(entry.rec.job) is not entry:
            return []  # already reported
        self._forget(entry)
        if self.draining:
            return self._leave_conflicts(entry)
        # R3-3: before the report; Snakemake's scheduler thread may raise
        # job.attempt for a restart as soon as the error is queued.
        stops = self.host.error_stops(entry.rec.job)
        if quiet:
            self.host.report_error(entry.rec.job, entry.info, message, aux, quiet=True)
        else:
            self.host.report_error(entry.rec.job, entry.info, message, aux)
        self._note_error(stops)
        return self._leave_conflicts(entry)

    def _note_error(self, stops: bool) -> None:
        """D22: Snakemake enters its error state when its scheduler thread
        handles this error; stop submitting now, not a cycle later."""
        if self.predicted_stop is None and stops:
            self.predicted_stop = "a job failed and --keep-going is not set"

    def _report_job_error(self, job: Any, message: str) -> None:
        """A job that never entered the registry (drain refusals, R2-8)."""
        stops = self.host.error_stops(job)
        self.host.report_error(job, None, message, [])
        self._note_error(stops)

    def _report_error(self, entry: Entry, message: str, aux: list[str]) -> None:
        """Reports a job as an error and unblocks the jobs waiting for it."""
        self._unblock(self._finish_error(entry, message, aux))

    def _forget(self, entry: Entry) -> None:
        self.entries.pop(entry.rec.job, None)
        self.by_task.pop(entry.task_id, None)
        # A removed or failed calibration sample task is no longer
        # outstanding (as in plan --serve).
        self.mirror.removed([entry.task_id])

    def _unblock(self, keys: Iterable[Any]) -> None:
        """Tells plan --serve about jobs released from the conflict map (the
        plugin's flags were cleared by :meth:`_leave_conflicts` already).
        Best-effort: if the co-process dies, the next cycle restarts it and
        the replay carries the right flags (#17 R2-1)."""
        ids: list[TaskId] = []
        for key in keys:
            entry = self.entries.get(key)
            if entry is None or not entry.unblock_pending:
                continue
            entry.unblock_pending = False
            if entry.state != "held" or entry.blocked:
                continue
            ids.append(entry.task_id)
        if not ids or self.plan is None or not self.plan.alive():
            return  # replayed with the right flags
        # One `unblock` line per chunk instead of one `update` per job (P7
        # review P7R4-2: a released `/` block can free 10^5 jobs at once).
        for start in range(0, len(ids), UNBLOCK_CHUNK):
            try:
                self._ack(_unblock_request(ids[start : start + UNBLOCK_CHUNK]))
            except PlanCrash as e:
                self.host.warning(f"slurm-lustre: {e}; plan --serve is restarted.")
                return

    def _retention(self, w: Worker, failed: bool) -> None:
        policy = self.raw.keep_worker_dirs
        if policy == "always" or (policy == "failed" and failed):
            return
        files = [
            w.dir / BATCH,
            w.dir / ABANDONED,
            w.dir / MANIFEST,
            w.dir / "output.out",
            w.dir / "output.err",
            *w.script_files,
            self.state.tasks_json(self.run_id, w.seq),
        ]
        files.append(slurm_output(w.dir, w.name))
        for task_id in w.task_ids:
            files += self._task_files(w, task_id)
            files.append(w.dir / "tasks" / f"{task_id}.out.rebuilt")
            files.append(w.dir / "tasks" / f"{task_id}.err.rebuilt")
        dirs = [w.dir / "tasks", w.dir / "tmp", *w.tmp_dirs, w.dir]
        result = remove_known(files, dirs)
        self.kept_dirs += len(result.kept_dirs)

    # ------------------------------------------------------------------
    # The existence check (V1) for workers whose sbatch failed.

    def _recheck_tombstones(self) -> list[Worker]:
        pending = [w for w in self.workers.values() if w.needs_check]
        if not pending:
            return []
        return self._existence_check(pending)

    def _existence_check(self, workers: list[Worker]) -> list[Worker]:  # noqa: PLR0912
        for w in workers:
            if not w.tombstoned:
                tombstone(w.dir)
                w.tombstoned = True
                w.ever_tombstoned = True
        assert self.index is not None
        dirs: dict[str, Path] = {str(w.name): w.dir for w in workers}
        query = ExistenceQuery(
            names=[w.name for w in workers],
            start=self.index.header.started_at,
            # Asked only once squeue answered without the job (B5).
            manifest_exists=lambda name: os.path.exists(dirs[name] / MANIFEST),
        )
        verdicts = query.run(self.slurm)
        ended = []
        now = self.now()
        for w in workers:
            v = verdicts[w.name]
            if v.kind is Existence.INCONCLUSIVE:
                if not w.inconclusive_warned:
                    w.inconclusive_warned = True
                    self.host.warning(
                        f"slurm-lustre: cannot tell whether worker {w.name} "
                        "exists (squeue or sacct failed); checking again at "
                        "every poll."
                    )
                continue
            w.needs_check = False
            if v.kind in (Existence.RUNNING, Existence.ENDED):
                w.job_id = v.job_id or w.job_id
                # The plugin's state, the files and the index first, the
                # request to plan --serve last (B2, R3-4).
                w.state = "submitted"
                if v.kind is Existence.RUNNING:
                    with contextlib.suppress(OSError):
                        untombstone(w.dir)
                        w.tombstoned = False
                        if v.detail == "PENDING":
                            # Renamed back before it could start: it runs
                            # normally, a missing line is an interruption
                            # again (R4-6).
                            w.ever_tombstoned = False
                if w.job_id is not None:
                    self._index(
                        RunIndexSubmitted(
                            at=now, seq=w.seq, slurm_job_id=SlurmJobId(w.job_id)
                        )
                    )
                self._mark_submitted(w)
                if v.kind is Existence.RUNNING:
                    self.host.info(
                        f"slurm-lustre: worker {w.name} exists although sbatch "
                        f"failed (Slurm job {w.job_id or '?'}, {v.detail})."
                    )
                else:
                    ended.append(w)
                continue
            # Not found: no task can have run.
            self.abandoned[w.name] = w
            del self.workers[w.seq]
            self.slurm.scancel_name(w.name)
            self._index(RunIndexAbandoned(at=now, seq=w.seq))
            budget_over = (
                self.sbatch_fail_since is not None
                and now - self.sbatch_fail_since >= self.raw.sbatch_failure_budget
            )
            entries = [
                e
                for t in w.task_ids
                if (e := self.by_task.get(t)) is not None and e.worker == w.seq
            ]
            if budget_over:
                for e in entries:
                    self._report_error(
                        e,
                        "sbatch failed for "
                        f"{now - (self.sbatch_fail_since or now):.0f} s "
                        "(sbatch_failure_budget).",
                        [],
                    )
            else:
                self._release(entries)
        return ended

    def _release(self, entries: list[Entry]) -> None:
        """Puts tasks of a worker that was not submitted back to held, with
        the sbatch backoff; while the plugin stops submitting they are
        reported as errors instead (#17 B6)."""
        if not entries:
            return
        stop = self.stopping or (
            "the plugin stopped submitting"
            if self.index_failed or self.cancelled
            else None
        )
        if stop is not None:
            ids = [e.task_id for e in entries]
            released: list[Any] = []
            for e in entries:
                released += self._finish_error(e, f"Not run: {stop}.", [])
            with contextlib.suppress(PlanCrash):
                self._ack(lambda i: RemoveRequest(id=i, task_ids=ids))
            self._unblock(released)
            return
        not_before = self.now() + self.sbatch_backoff
        for e in entries:
            e.state = "held"
            e.worker = None
            e.info = None
            e.limits = None
            e.not_before = not_before
        ids = [e.task_id for e in entries]

        def release() -> None:
            reply = self._call(
                lambda i: ReleaseRequest(id=i, task_ids=ids, not_before=not_before),
                ReleaseReply,
            )
            unknown = set(reply.unknown)
            if unknown:
                self._add_soft([e for e in entries if e.task_id in unknown])

        self._soft("release", release)

    def _mark_submitted(self, w: Worker) -> None:
        """The worker exists in Slurm: polled from now on. The plugin's
        state first, then plan --serve."""
        w.state = "submitted"
        ids = list(w.task_ids)
        self.mirror.forget(ids)
        self._soft(
            "submitted",
            lambda: self._ack(lambda i: SubmittedRequest(id=i, task_ids=ids)),
        )

    def _index(self, line: Any) -> bool:
        """Appends to the run index. A failure stops submission (T12) and
        reports the held jobs, but never stops polling or collection, so it
        does not raise (#17 B2). Returns whether the line was written."""
        assert self.index is not None
        try:
            self.index.append(line)
        except IndexWriteError as e:
            self._index_failure(e)
            return False
        return True

    def _index_failure(self, e: OSError) -> None:
        if self.index_failed:
            return
        self.index_failed = True
        self.host.error(
            f"slurm-lustre: {e}. No more workers are submitted (T12); held jobs "
            "are reported as errors."
        )
        self._fail_held("the run index cannot be written")

    # ------------------------------------------------------------------
    # 4./5. Pack and submit.

    def _running_summary(self) -> RunningSummary:
        pending = running = 0
        for w in self.workers.values():
            if w.state == "submitting" or w.slurm_state in (None, "PENDING"):
                pending += 1
            else:
                running += 1
        return RunningSummary(pending=pending, running=running)

    def _held_count(self) -> int:
        return sum(1 for e in self.entries.values() if e.state == "held")

    def active_workers(self) -> int:
        """This run's Slurm jobs that may be queued or running (P10, the
        worker cap): its own workers until they have left the queue (also
        while sbatch failed and their existence is checked, and while a
        fatal-pending worker is still listed after its cancel), and the
        adopted workers of dead runs. A worker whose collection is retried
        has left the queue and does not count."""
        own = sum(1 for w in self.workers.values() if w.state != "ended")
        adopted = self.recovery.active_workers() if self.recovery is not None else 0
        return own + adopted

    def _pack_and_submit(self, inbox_quiet: bool, held: int = 0) -> None:  # noqa: PLR0912
        now = self.now()
        running = self._running_summary()
        active = self.active_workers()
        # The setting is bounded (100000); clamped anyway, as the protocol
        # field is a u32 (P10R1-3).
        slots = min(max(0, self.raw.max_workers - active), U32_MAX)
        self._note_cap(active, slots, now, held)
        reply = self._call(
            lambda i: PackRequest(
                id=i,
                now=now,
                running=running,
                inbox_quiet=inbox_quiet,
                max_new_workers=slots,
            ),
            PackReply,
        )
        self.mirror.apply(reply.state_changes)
        for change in reply.state_changes:
            if isinstance(change, CalibrationDone):
                key = (change.rule, change.version_hash, change.factor_group)
                if key not in self.calibrations_done:
                    self.calibrations_done.add(key)
                    self.host.info(
                        f"slurm-lustre: rule {change.rule}: the new code version "
                        f"{change.version_hash} is calibrated; its jobs are packed "
                        "normally now."
                    )
            elif isinstance(change, CalibrationSampled):
                self.host.debug(
                    f"slurm-lustre: rule {change.rule}: new code version "
                    f"{change.version_hash}; running a calibration sample of "
                    f"{len(change.sample)} jobs first."
                )
        for p in reply.changed_predictions:
            entry = self.by_task.get(p.task_id)
            if entry is not None:
                entry.prediction = p.prediction
        failed: list[Worker] = []
        unsubmitted: list[Entry] = []
        for k, packed in enumerate(reply.workers):
            entries = [
                self.by_task[t.task_id]
                for t in packed.tasks
                if t.task_id in self.by_task
            ]
            if (
                # The cap is the plugin's: never more than the free slots,
                # whatever plan --serve returned.
                k >= slots
                or failed
                or self.stop.is_set()
                or self.predicted_stop is not None
                or self.stopping is not None
                or self.index_failed
            ):
                # R2-8, R4-4: also after an error that stops Snakemake or a
                # failed index write.
                unsubmitted += entries
                continue
            try:
                worker = self._submit(packed)
            except Exception:
                # R4-5: plan --serve may hold the remaining packed tasks as
                # "submitting"; restart it so that the replay restores them.
                if self.plan is not None:
                    self.plan.kill()
                raise
            if worker is not None and worker.needs_check:
                failed.append(worker)
        if failed:
            self.sbatch_backoff = min(
                max(
                    self.sbatch_backoff * 2,
                    _env_float("SLS_TEST_BACKOFF_MIN_S") or BACKOFF_MIN_S,
                ),
                BACKOFF_MAX_S,
            )
        if unsubmitted:
            self._release(unsubmitted)
        if failed:
            ended = self._existence_check(failed)
            if ended:
                self._collect(ended)

    def _submit(self, packed: PackedWorker) -> Worker | None:  # noqa: PLR0912, PLR0915
        """Submits one packed worker (plan §1.1 step 5).

        Failure-atomic up to sbatch (#17 A1/B1): a job whose own output or
        log directory cannot be created is reported as an error; any other
        failure before sbatch (a full or failing file system, a bug) removes
        the half-made worker dir and releases its tasks with the sbatch
        backoff (counted against sbatch_failure_budget). No task is ever
        left behind in plan's ``submitting`` state."""
        pairs = [(t, self.by_task.get(t.task_id)) for t in packed.tasks]
        unknown = [t.task_id for t, e in pairs if e is None]
        if unknown:
            self.host.warning(
                f"slurm-lustre: plan --serve packed unknown tasks {unknown}."
            )
            with contextlib.suppress(PlanCrash):
                self._ack(lambda i: RemoveRequest(id=i, task_ids=unknown))
        good: list[tuple[Any, Entry]] = []
        bad: list[Entry] = []
        released: list[Any] = []
        # 1. The output/log parents (Q1), per job.
        for t, e in pairs:
            if e is None:
                continue
            try:
                for parent in sorted(
                    {os.path.dirname(o.path) for o in e.rec.outputs}
                    | {os.path.dirname(log) for log in e.rec.logs}
                ):
                    os.makedirs(parent, exist_ok=True)
            except OSError as err:
                bad.append(e)
                released += self._finish_error(
                    e, f"cannot create its output or log directory: {err}", []
                )
                continue
            good.append((t, e))
        if bad:
            ids = [e.task_id for e in bad]
            with contextlib.suppress(PlanCrash):
                self._ack(lambda i: RemoveRequest(id=i, task_ids=ids))
            self._unblock(released)
        if not good:
            return None
        entries = [e for _, e in good]
        seq = self.next_seq
        self.next_seq += 1
        name = WorkerName.make(self.run_id, seq)
        wdir = self.state.worker_dir(self.run_id, seq)
        worker = Worker(seq, name, wdir, [t.task_id for t, _ in good], packed.reason)
        written: list[Path] = []
        try:
            # The worker dir only; the worker creates tmp/ (I3).
            wdir.mkdir(parents=True, exist_ok=False)
            self.state.run_tasks_dir(self.run_id).mkdir(parents=True, exist_ok=True)
            # 2. batch.json, 3. .tasks.json.
            tasks = []
            for t, e in good:
                e.limits = outcomes.TaskLimits(t.time_limit_s, t.mem_limit_bytes)
                tasks.append(self._task(e, t, worker))
            retries = [(e, e.retry_from) for e in entries if e.retry_from is not None]
            spec = WorkerSpec(
                name=name,
                seq=seq,
                run_id=self.run_id,
                cores=packed.cores,
                mem_bytes=packed.mem_bytes,
                admission_cores=packed.admission_cores,
                admission_mem_bytes=packed.admission_mem_bytes,
                walltime_s=packed.walltime_s,
                grace_s=float(self.raw.signal_grace),
                term_lead_s=float(self.raw.term_lead),
                plugin_version=__version__,
                watchdog_interval_s=float(self.raw.mem_watchdog_interval),
                fsync_interval_s=float(self.raw.fsync_interval),
                per_task_tmpdir=bool(self.raw.per_task_tmpdir),
                io_buffer_bytes=self.raw.io_buffer_bytes,
                task_output_files=self.raw.task_output_files,  # type: ignore[arg-type]
                kill_delay_s=_env_float("SLS_TEST_KILL_DELAY_S"),
                term_lead_kill_delay_s=_env_float("SLS_TEST_TERM_LEAD_KILL_DELAY_S"),
                sigterm_wait_s=_env_float("SLS_TEST_SIGTERM_WAIT_S"),
                retry=self._worker_retry(entries),
            )
            written.append(wdir / BATCH)
            write_document(wdir / BATCH, Batch(worker=spec, tasks=tasks))
            written.append(self.state.tasks_json(self.run_id, seq))
            write_document(
                self.state.tasks_json(self.run_id, seq),
                WorkerTasks(
                    run_id=self.run_id,
                    seq=seq,
                    worker=name,
                    tasks=[self._task_paths(e) for e in entries],
                ),
            )
        except Exception as err:
            remove_known([*written, *worker.script_files], [wdir])
            for e in entries:
                e.limits = None
            self.host.warning(
                f"slurm-lustre: cannot prepare worker {name} "
                f"({type(err).__name__}: {err}); its jobs are held again."
            )
            self._prepare_failed(entries)
            return None
        # 4. submitting, fsynced; without it no sbatch (T12).
        if not self._index(RunIndexSubmitting(at=self.now(), seq=seq)):
            remove_known([*written, *worker.script_files], [wdir])
            self._release(entries)
            return None
        worker.submitted_at = self.now()
        self.workers[seq] = worker
        # The limits the worker enforces (batch.json, later the history).
        for e, before in retries:
            e.retry_from = None
            assert e.limits is not None
            self.host.info(
                f"slurm-lustre: job {e.rec.jobid} (rule {e.rec.rule}) is retried "
                f"in worker {name} with memory limit "
                f"{e.limits.mem_limit_bytes // MIB} MiB, time limit "
                f"{e.limits.time_limit_s:.0f} s (the failed attempt had "
                f"{before.mem_limit_bytes // MIB} MiB, "
                f"{before.time_limit_s:.0f} s)."
            )
        # 5. report the submission per task (D2).
        for e in entries:
            e.state = "submitted"
            e.worker = seq
            e.not_before = None
            e.info = self.host.report_submission(e.rec.job, name)
        if self.stop.is_set():
            # Cancelled before sbatch: the cancel work tombstones it.
            return worker
        # 6. sbatch; the critical options also on the command line (B3).
        options = job_options(
            cores=packed.cores,
            mem_bytes=packed.mem_bytes,
            walltime_s=packed.walltime_s,
            constraint=packed.constraint,
            grace_s=self.raw.signal_grace,
            worker_dir=wdir,
            name=name,
        )
        script = job_script(options, worker_dir=wdir, binary=self.binary)
        job_id, result = self.slurm.sbatch(script, options)
        if job_id is None:
            now = self.now()
            if self.sbatch_fail_since is None:
                self.sbatch_fail_since = now
            self.host.warning(
                f"slurm-lustre: sbatch of worker {name} failed "
                f"({result.describe()}); checking whether the job exists."
            )
            worker.needs_check = True
            return worker
        self.sbatch_fail_since = None
        self.sbatch_backoff = 0.0
        worker.job_id = job_id
        if self.stop.is_set():
            # T8: an id that arrives after the stop flag was set.
            self.slurm.scancel_ids([job_id])
        # 7./8. Polled from now on, then the index (B2).
        self._mark_submitted(worker)
        self._index(
            RunIndexSubmitted(at=self.now(), seq=seq, slurm_job_id=SlurmJobId(job_id))
        )
        rules = Counter(e.rec.rule for e in entries)
        self.host.info(
            f"slurm-lustre: submitted worker {name} (Slurm job {job_id}): "
            f"{len(entries)} runs ({_counts(rules)}), "
            f"{packed.cores} cores, {packed.mem_bytes // MIB} MiB, time limit "
            f"{_hms(packed.walltime_s)}"
            + (f", constraint {packed.constraint}" if packed.constraint else "")
            + f", triggered by {packed.reason}."
        )
        return worker

    def _prepare_failed(self, entries: list[Entry]) -> None:
        """A worker could not be prepared: release its tasks with the sbatch
        backoff; after sbatch_failure_budget of consecutive failures they
        are reported as errors."""
        now = self.now()
        if self.sbatch_fail_since is None:
            self.sbatch_fail_since = now
        self.sbatch_backoff = min(
            max(
                self.sbatch_backoff * 2,
                _env_float("SLS_TEST_BACKOFF_MIN_S") or BACKOFF_MIN_S,
            ),
            BACKOFF_MAX_S,
        )
        if now - self.sbatch_fail_since >= self.raw.sbatch_failure_budget:
            ids = [e.task_id for e in entries]
            released: list[Any] = []
            for e in entries:
                released += self._finish_error(
                    e,
                    "its worker could not be prepared for "
                    f"{now - self.sbatch_fail_since:.0f} s "
                    "(sbatch_failure_budget).",
                    [],
                )
            with contextlib.suppress(PlanCrash):
                self._ack(lambda i: RemoveRequest(id=i, task_ids=ids))
            self._unblock(released)
            return
        self._release(entries)

    def _tmpdir(self, worker: Worker, task_id: TaskId) -> Path:
        tmp = worker.dir / "tmp"
        if self.raw.per_task_tmpdir:
            sub = tmp / str(task_id)
            worker.tmp_dirs.append(sub)
            return sub
        return tmp

    def _task(self, e: Entry, t: Any, worker: Worker) -> Task:
        rec = e.rec
        tmpdir = self._tmpdir(worker, e.task_id)
        env_set: dict[str, str] = {}
        env_unset: list[str] = []
        env_prepend: dict[str, str] = {}
        if rec.kind == "shell":
            assert rec.shell is not None
            command = rec.shell.command
            if rec.tmpdir_sentinel:
                command = command.replace(rec.tmpdir_sentinel, str(tmpdir))
            executable = rec.shell.executable
            argv0 = "/bin/sh"
            env_set = dict(rec.shell.env_set)
            env_unset = list(rec.shell.env_unset)
            env_prepend = dict(rec.shell.env_prepend)
        else:
            assert rec.fallback_exec is not None
            command = rec.fallback_exec
            executable = self.bash
            argv0 = "bash"
        args, needs_script = build_args(command)
        script_file = None
        if needs_script:
            path = worker.dir / f"script-{e.task_id}.sh"
            path.write_text(command + "\n")
            worker.script_files.append(path)
            script_file = str(path)
        return Task(
            task_id=e.task_id,
            rule=rec.rule,
            kind=rec.kind,
            workdir=rec.workdir,
            executable=executable,
            argv0=argv0,
            args=args,
            script_file=script_file,
            env_set=env_set,
            env_unset=env_unset,
            env_prepend=env_prepend or None,
            outputs=list(rec.outputs),
            logs=list(rec.logs),
            threads=rec.threads,
            mem_limit_bytes=t.mem_limit_bytes,
            admission_mem_bytes=t.admission_mem_bytes,
            time_limit_s=t.time_limit_s,
            planned_time_s=t.planned_time_s,
            order=t.order,
            retry=self._task_retry(e),
        )

    def _worker_retry(self, entries: list[Entry]) -> WorkerRetry | None:
        """The caps of in-worker retries (Q9): the task caps of the workers'
        constraint (all its jobs share it)."""
        if self.raw.disable_worker_retries:
            return None
        caps = self.pool(entries[0].features.constraint).caps
        return WorkerRetry(
            time_cap_s=caps.time_cap_s, mem_cap_bytes=caps.mem_cap_whole_mib
        )

    def _task_retry(self, e: Entry) -> TaskRetry | None:
        """The in-worker retry state of a job (Q9): None if the setting is
        off, or the rule renders {resources}/{attempt} (its hits go to
        Snakemake)."""
        if self.raw.disable_worker_retries or e.rec.renders_resources:
            return None
        declared = self._declared(e)
        budget = self.raw.max_limit_retries
        escalation = self.escalations.get(e.rec.outputs_key())
        time_above = escalation.time_retries_above if escalation else 0
        mem_above = escalation.mem_retries_above if escalation else 0
        return TaskRetry(
            declared_time_s=declared.time_limit_s,
            declared_mem_bytes=declared.mem_limit_bytes,
            time_retries_left=max(budget - time_above, 0) if budget > 0 else None,
            mem_retries_left=max(budget - mem_above, 0) if budget > 0 else None,
        )

    def _declared(self, e: Entry) -> outcomes.TaskLimits:
        return outcomes.declared_limits(
            e.features.resources, float(self.raw.cold_start_runtime), DEFAULT_MEM_BYTES
        )

    def _task_paths(self, e: Entry) -> TaskPaths:
        rec, f = e.rec, e.features
        return TaskPaths(
            task_id=e.task_id,
            rule=rec.rule,
            kind=rec.kind,
            outputs=list(rec.outputs),
            logs=list(rec.logs),
            inputs=list(rec.inputs),
            version_hash=f.version_hash,
            version_first_seen=f.version_first_seen,
            factor_group=f.factor_group,
            wildcards=list(f.wildcards),
            params=list(f.params),
            input_key=f.input_key,
            attempt=max(1, rec.attempt),
            threads=rec.threads,
            constraint=f.constraint,
        )

    def _note_cap(self, active: int, slots: int, now: float, held: int) -> None:
        """Logs when the worker cap holds jobs back (P10): at the start of
        such a period and every CAP_LOG_INTERVAL_S while it lasts; and a
        warning when no worker has ended for CAP_STUCK_S at the cap."""
        # Workers that ended (own collected, adopted ones gone); a new
        # adoption is no progress (P10R2-7).
        progress = (
            self.collected_workers,
            self.recovery.gone if self.recovery is not None else 0,
        )
        if progress != self.cap_progress:
            self.cap_progress = progress
            self.cap_progress_at = now
        if slots > 0:
            if self.capped_since is not None:
                self.host.debug(
                    f"slurm-lustre: below the worker cap again after "
                    f"{now - self.capped_since:.0f} s."
                )
            self.capped_since = None
            return
        if self.capped_since is None:
            # The info line is rate-limited across periods: on a busy
            # cluster the cap is reached again after every worker end.
            self.capped_since = now
            self.cap_progress_at = now
        if now - self.cap_logged_at >= CAP_LOG_INTERVAL_S:
            self.cap_logged_at = now
            self.host.info(
                f"slurm-lustre: {active} workers are queued or running "
                f"(max_workers {self.raw.max_workers}): holding "
                f"{held} jobs until a worker ends."
            )
        if (
            now - self.cap_progress_at >= CAP_STUCK_S
            and now - self.cap_stuck_warned_at >= CAP_STUCK_S
        ):
            self.cap_stuck_warned_at = now
            states: Counter[str] = Counter()
            for w in self.workers.values():
                if w.state == "ended":
                    continue
                state = w.slurm_state or w.state
                if w.pending_reason:
                    state += f" ({w.pending_reason})"
                states[state] += 1
            adopted = self.recovery.active_workers() if self.recovery else 0
            if adopted:
                states["adopted from a dead run"] += adopted
            self.host.warning(
                f"slurm-lustre: at the worker cap (max_workers "
                f"{self.raw.max_workers}) and no worker has ended for "
                f"{(now - self.cap_progress_at) / 3600:.1f} h; held jobs wait "
                f"for these workers: {_counts(states)}. Cancelling a stuck "
                "worker (scancel) frees its slot; its unfinished jobs count as "
                "interrupted and are held again."
            )

    def _update_hold_episode(self, held: int) -> None:
        if held and not self.hold_episode:
            self.hold_episode = True
            self.host.info(
                f"slurm-lustre: holding {held} jobs to pack them into workers "
                f"(up to {self.raw.hold_time} s)."
            )
        elif not held:
            self.hold_episode = False

    # ------------------------------------------------------------------
    # Cancel (R2, U4) and shutdown.

    def _cancel_work(self) -> None:
        self.cancelled = True
        for w in self.workers.values():
            if w.job_id is None and not w.tombstoned:
                with contextlib.suppress(OSError):
                    tombstone(w.dir)
                    w.tombstoned = True
            if w.job_id is None and w.state == "submitting":
                # Stopped before its sbatch (``_submit``): in no queue, so no
                # poll ever ends it. The wait after the cancel checks that it
                # does not exist and abandons it, instead of waiting the whole
                # cancel_wait for it (the stop benches' SIGKILL).
                w.needs_check = True
        ids = [w.job_id for w in self.workers.values() if w.job_id is not None]
        names: list[str] = [w.name for w in self.workers.values() if w.job_id is None]
        names += sorted(self.adopted_names)
        # R2-10: the id-less workers' ids from one squeue, then one scancel
        # for everything; by name only for what squeue could not answer.
        unresolved = list(names)
        if names:
            with contextlib.suppress(Exception):
                rows, _ = self.slurm.squeue_all_names(names)
                if rows is not None:
                    ids += [r.job_id for r in rows if not is_terminal(r.state)]
                    unresolved = []
        with contextlib.suppress(Exception):
            if ids:
                self.slurm.scancel_ids(ids)
        for name in unresolved:
            with contextlib.suppress(Exception):
                self.slurm.scancel_name(name)
        if self.index is not None:
            with contextlib.suppress(OSError):
                self.index.append(RunIndexCancelled(at=self.now()))
        if self.workers:
            self.host.info(
                f"slurm-lustre: cancelled {len(self.workers)} workers "
                f"({', '.join(sorted(ids, key=int)) or 'not yet submitted'})."
            )

    def best_effort_cancel(self) -> None:
        """``cancel_jobs`` without an acknowledgement (another thread): the
        snapshot's ids, then its id-less workers by name (R2-10)."""
        with contextlib.suppress(Exception):
            ids = list(self.snapshot_ids())
            if ids:
                self.slurm.scancel_ids(ids)
        for name in self._snapshot_names:
            with contextlib.suppress(Exception):
                self.slurm.scancel_name(name)

    def shutdown(
        self, local_jobs: Iterable[tuple[str, JobDirs, frozenset[Any]]] = ()
    ) -> None:
        """After the status thread was joined (plan §1.1 ``shutdown()``)."""
        self._conflict_summary(local_jobs)
        self._drain_cancelled()
        if self.plan is not None:
            with contextlib.suppress(Exception):
                if self.plan.alive():
                    self.plan.ack(lambda i: ShutdownRequest(id=i))
            self.plan.close()
            self.plan = None
        if self.recovery is not None:
            self.recovery_pending = self.recovery.pending()
            with contextlib.suppress(Exception):
                self.recovery.shutdown()
        if self.heartbeat is not None:
            self.heartbeat.stop()
        if self.history is not None:
            self.history.close()
        if self.index is None:
            return
        with contextlib.suppress(OSError):
            self.index.append(RunIndexEnded(at=self.now()))
        clean = (
            not self.workers
            and not self.adopted_names
            # P7R5-4: a dead run whose `end` is pending is recovered later
            # together with this run's index (its adopted/collected lines).
            and not self.recovery_pending
        )
        if clean:
            self._end_run()
        self.index.close()
        if self.kept_dirs:
            self.host.warning(
                f"slurm-lustre: {self.kept_dirs} worker directories could not be "
                "removed (not empty)."
            )

    def _drain_cancelled(self) -> None:
        """After a cancel (Ctrl-C): waits up to ``cancel_wait`` for the
        cancelled workers to leave the queue and collects them, so that the
        run can write its ``end`` (pilot S4, #28). Nothing is reported to
        Snakemake any more; the history gets the interrupted tasks (and the
        ``ok`` ones not reported yet: Snakemake reruns their jobs, it decides
        what to rerun). A worker still listed at the end of the wait is left
        to the next run's recovery, and so is a run that adopted workers of
        dead runs. A second Ctrl-C skips the wait."""
        wait = self.raw.cancel_wait
        if (
            not self.cancelled
            or not self.workers
            or wait <= 0
            or self.adopted_names
            or self.index is None
        ):
            return
        interval = float(max(1, min(self.raw.slurm_poll_interval, 5)))
        polls = -(-wait // int(interval)) + 1
        self.host.info(
            f"slurm-lustre: waiting up to {wait} s for the {len(self.workers)} "
            "cancelled workers to end (Ctrl-C again to skip; the next run then "
            "collects them)."
        )
        self.draining = True
        try:
            for i in range(polls):
                if i:
                    self.sleep(interval)
                try:
                    ended = self._poll()
                    ended += self._recheck_tombstones()
                except Exception as e:
                    self.host.debug(f"slurm-lustre: poll while waiting failed: {e}")
                    continue
                if ended:
                    with contextlib.suppress(Exception):
                        self._collect(ended)
                if not self.workers:
                    break
        except KeyboardInterrupt:
            self.host.info("slurm-lustre: stopped waiting for the cancelled workers.")
        finally:
            self.draining = False
        if self.workers:
            self.host.info(
                f"slurm-lustre: {len(self.workers)} cancelled workers are left "
                "to the next run, which collects them."
            )

    def _end_run(self) -> None:
        from .formats import ActiveLine
        from .statefiles import append_and_sync

        for w in self.abandoned.values():
            result = remove_known(
                [
                    w.dir / BATCH,
                    w.dir / ABANDONED,
                    w.dir / MANIFEST,
                    w.dir / "output.out",
                    w.dir / "output.err",
                    slurm_output(w.dir, w.name),
                    *w.script_files,
                    self.state.tasks_json(self.run_id, w.seq),
                ],
                [w.dir / "tmp", w.dir],
            )
            self.kept_dirs += len(result.kept_dirs)
        remove_known(
            [],
            [
                self.state.run_tasks_dir(self.run_id),
                self.state.run_workers_dir(self.run_id),
            ],
        )
        with contextlib.suppress(OSError):
            append_and_sync(
                self.state.active,
                ActiveLine(event="end", run_id=self.run_id, at=self.now()),
            )

    def _conflict_summary(
        self, local_jobs: Iterable[tuple[str, JobDirs, frozenset[Any]]]
    ) -> None:
        by_dir: Counter[str] = Counter()
        for c, n in self.conflicts.pairs.items():
            by_dir[c.dir] += n
        if by_dir:
            lines = [f"  {d}: {n} pairs" for d, n in by_dir.most_common(20)]
            self.host.warning(
                "slurm-lustre: jobs that were serialized because of directory "
                "conflicts:\n" + "\n".join(lines) + "\n" + FORBIDDEN_LAYOUT_HINT
            )
        local = local_conflicts(local_jobs, self.seen_dirs)
        if local:
            lines = [
                f"  {d} (local rule {r}): {n}" for (d, r), n in local.most_common(20)
            ]
            self.host.warning(
                "slurm-lustre: possible conflicts with local jobs (not "
                "preventable):\n" + "\n".join(lines)
            )
