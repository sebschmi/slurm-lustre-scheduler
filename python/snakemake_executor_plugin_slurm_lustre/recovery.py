"""Start-up recovery of dead runs and history compaction (plan §2, §5.3; P7).

When the Snakemake main process of a run dies (SIGKILL, a lost session, a
crash) or is cancelled, its Slurm workers keep running or have finished.
The next run in the same state dir finds them, without listing a directory:

1. **Candidates** are the runs of ``runs/active.jsonl`` with a ``start`` and
   no ``end`` line, except this run (S10: a cancelled run is one).
2. **Liveness and claims** (:meth:`Recovery._claim`), judged by the mode in
   the candidate's own index header (T2). The index is opened without
   ``O_CREAT`` (ENOENT: skip).

   - flock-mode candidate, flock-mode recoverer: dead when
     ``flock(LOCK_EX|LOCK_NB)`` is acquired (busy: skip, even with an
     ``ended`` line); the flock is the claim;
   - flock-mode candidate, heartbeat-mode recoverer: dead only when the
     flock is acquired **and** it ran on this host and its pid is gone or
     reused; claim = flock + claim file;
   - heartbeat-mode candidate: same host: pid gone or reused; other host:
     silent > 15 min; claim = flock + claim file (U3).

   ``recover_foreign_runs``: ``never`` skips runs of other hosts;
   ``always`` takes a run of another host as dead without the silence (or
   pid) test (the flock and claim files still apply). A live claim file
   ``runs/<dead>.recovering.<n>`` of another recoverer always means skip.
   After claiming, ``active.jsonl`` is read again: a run that got its
   ``end`` meanwhile is left alone.
3. **Workers to recover:** all workers of the claimed runs, including the
   ones they adopted (``adopted`` lines point to the original run), merged
   by (run, seq); the most advanced state wins (collected > abandoned >
   submitted > submitting).
4. **Per worker**, in this order (V2) — :func:`classify`:

   | state in the indexes | Slurm | action |
   |---|---|---|
   | collected (or ``.tasks.json`` gone, T6) | — | skip |
   | abandoned | — | skip after ``scancel --me --name`` (U5) |
   | no id | existence check (tombstone first): found, not ended | rename back, adopt |
   | | found ended | collect |
   | | not found | ``scancel --me --name``, never submitted (S14) |
   | | inconclusive | adopt (tombstoned), check again every poll (T13) |
   | has an id | listed in a non-terminal state (W1) | adopt |
   | | terminal or not listed | collect |
   | | squeue failed | adopt, decided by the next poll |

   Adopting appends ``adopted`` to this run's index; the worker's tasks
   (from ``.tasks.json``) enter the conflict map before any new job, so
   overlapping new jobs wait for them.
5. **Orphan match map** (R4): every ``ok`` shell task of a collected orphan
   (now, or later from an adopted worker) under the key (sorted output
   paths, ``sha256(job.shellcmd)`` as rendered in ``run_jobs`` before the
   tmpdir substitution). A new job with the same key is reported
   successful without running if the orphan task started after the mtime
   of every input and all its outputs exist. A held job blocked by an
   adopted orphan is checked against the map when the orphan is collected,
   before it is unblocked. Fallback orphans are never reused.
6. **Write order** (T6): ``adopted``/``collected`` lines in this run's
   index (each fsynced), then ``ended recovered_by=<us>`` in the dead
   run's index, then ``end <dead>`` (``by`` us) in ``active.jsonl``.
7. **History** (T10): records of collected orphans are appended to this
   run's history files (with the orphan's run id) and queued for ``plan``
   until it has started. Escalation state is not recovered.

**Compaction** (plan §5.3) runs after recovery, in the background: for
each rule of the workflow with a history directory, this run takes
``flock(LOCK_EX|LOCK_NB)`` on ``history/<rule>/.compacting`` (heartbeat
mode: also an O_EXCL claim file ``.compacting.<n>`` with the same
staleness test as run claims, T9) and runs ``slurm-lustre-scheduler
compact`` (Rust ``sls_predict::store::compact``, the one implementation,
also used by ``import-history``) for the locked rules. The child inherits
the lock fds, so the locks last while either process lives.

**Claim files** ``<base>.<n>`` (``n`` = 1, 2, ...): each is created
complete (written to a temporary file, then ``link()``ed, which fails if
the name exists). A claimant takes the first free ``n`` after checking
that every lower claim is stale (its claimant failed the liveness test).
A live claimant releases (unlinks) its own claim; stale claims stay (one
per crashed claimant).

Test hooks (environment, documented in docs/recovery.md):
``SLS_TEST_FOREIGN_SILENCE_S`` (the 15 min), ``SLS_TEST_RECOVERY_HOLD``
(a directory: after the adopted lines, recovery creates
``held-<run-id>`` there and waits until ``release`` exists).
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import fcntl
import os
import re
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PosixPath
from typing import TYPE_CHECKING, Any, Literal

from . import outcomes
from .conflicts import JobDirs
from .core import FATAL_RESCANCEL_S, MANIFEST_RETRIES, Worker, slurm_output
from .formats import (
    ActiveLine,
    Batch,
    Claim,
    FormatError,
    HistoryCompacted,
    HistoryRecord,
    ManifestFinished,
    ManifestHeader,
    ManifestLine,
    ManifestSummary,
    ObserveRequest,
    RemoveRequest,
    RunId,
    RunIndexAbandoned,
    RunIndexAdopted,
    RunIndexCollected,
    RunIndexEnded,
    RunIndexHeader,
    RunIndexLine,
    RunIndexSubmitted,
    RunIndexSubmitting,
    RunIndexWorkerCancelled,
    SlurmJobId,
    TaskPaths,
    UpdateRequest,
    WorkerName,
    WorkerTasks,
    append_line,
    open_runs,
    parse_document,
    read_self_describing,
    read_with_header,
    to_canonical,
)
from .slurm import Existence, ExistenceQuery, ExistenceVerdict, QueueRow, is_terminal
from .statefiles import (
    ABANDONED,
    BATCH,
    MANIFEST,
    IndexWriteError,
    StateDir,
    append_and_sync,
    boot_id,
    fsync_dir,
    hostname,
    pid_start_ticks,
    remove_known,
    tombstone,
    untombstone,
)

if TYPE_CHECKING:
    from .core import Engine
    from .taskbuild import JobRecord

#: A run of another host is dead after this long without an index line.
FOREIGN_SILENCE_S = 900.0
#: A claim file that cannot be parsed counts as live while it is this young
#: (its writer may be on another node with a slow file system).
UNREADABLE_CLAIM_GRACE_S = 60.0
#: How long the claim of a run that could not be checked or recovered (an
#: I/O error, any exception) is tried again at every poll before the run
#: stops (review P7R2-3, P7R3-5): longer than a Lustre failover.
UNCLAIMED_STOP_S = 900.0

#: The highest claim number tried.
MAX_CLAIMS = 1000
#: How long ``shutdown`` waits for a compaction child.
COMPACTION_WAIT_S = 300.0
#: The compaction lock file (Rust ``store::COMPACTION_LOCK``).
COMPACTION_LOCK = ".compacting"


def foreign_silence() -> float:
    value = os.environ.get("SLS_TEST_FOREIGN_SILENCE_S")
    return float(value) if value else FOREIGN_SILENCE_S


# ---------------------------------------------------------------------------
# Process identity and liveness.


@dataclass(frozen=True)
class Identity:
    """Who wrote a run index header or a claim."""

    host: str
    boot_id: str | None
    pid: int
    pid_start_ticks: int

    @classmethod
    def me(cls) -> Identity:
        pid = os.getpid()
        return cls(hostname(), boot_id(), pid, pid_start_ticks(pid))

    @classmethod
    def of(cls, record: RunIndexHeader | Claim) -> Identity:
        return cls(record.host, record.boot_id, record.pid, record.pid_start_ticks)


class ProcessState(Enum):
    ALIVE = "alive"
    DEAD = "dead"
    #: Another host: the pid cannot be checked.
    UNKNOWN = "unknown"


def process_state(
    who: Identity,
    me: Identity,
    ticks: Callable[[int], int] = pid_start_ticks,
) -> ProcessState:
    """Same host: dead when the pid is gone or has a different start time
    (or the host rebooted since); another host: unknown."""
    if who.host != me.host:
        return ProcessState.UNKNOWN
    if who.boot_id and me.boot_id and who.boot_id != me.boot_id:
        return ProcessState.DEAD
    try:
        started = ticks(who.pid)
    except (OSError, ValueError, IndexError):
        return ProcessState.DEAD
    return ProcessState.ALIVE if started == who.pid_start_ticks else ProcessState.DEAD


def try_flock(fd: int, unsupported: Iterable[int] = ()) -> bool:
    """``flock(LOCK_EX|LOCK_NB)``: False if another holder has it. An errno
    in ``unsupported`` (the state dir's "no flock", seen by the run's own
    index flock in heartbeat mode, where the claim files exclude) counts as
    acquired (reviews P7R2-1, P7R4-3); any other error raises."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
            return False
        if e.errno is not None and e.errno in set(unsupported):
            return True
        raise
    return True


def unlock(fd: int) -> None:
    with contextlib.suppress(OSError):
        fcntl.flock(fd, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Reading other runs' indexes.


@dataclass
class RunView:
    """A run index read by another run."""

    run_id: RunId
    header: RunIndexHeader | None
    lines: list[RunIndexLine]
    #: The newest time in the index (header start, every event's ``at``).
    last_at: float
    #: The open file (O_RDWR | O_APPEND, never O_CREAT), or -1.
    fd: int = -1

    def close(self) -> None:
        if self.fd >= 0:
            with contextlib.suppress(OSError):
                os.close(self.fd)
            self.fd = -1


def parse_index(run_id: RunId, data: bytes) -> RunView:
    """Parses a run index tolerantly (torn lines skipped, invalid lines
    ignored); a header that is JSON but invalid counts as no header."""
    try:
        read = read_with_header(RunIndexHeader, RunIndexLine, data)
    except FormatError:
        return RunView(run_id, None, [], 0.0)
    header: RunIndexHeader | None = read.header
    lines: list[RunIndexLine] = list(read.lines)
    times = [header.started_at] if header is not None else []
    times += [line.at for line in lines]
    return RunView(run_id, header, lines, max(times, default=0.0))


def open_index(state: StateDir, run_id: RunId, write: bool) -> RunView | None:
    """Opens and reads another run's index without ``O_CREAT``; None if it
    does not exist. With ``write`` the fd stays open (O_RDWR | O_APPEND) for
    the flock and the ``ended`` line; else it is closed."""
    path = state.run_index(run_id)
    try:
        fd = os.open(path, os.O_RDWR | os.O_APPEND if write else os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        data = b""
        while chunk := os.pread(fd, 1 << 20, len(data)):
            data += chunk
    except BaseException:
        os.close(fd)
        raise
    view = parse_index(run_id, data)
    if write:
        view.fd = fd
    else:
        os.close(fd)
    return view


def read_active(state: StateDir) -> list[ActiveLine]:
    try:
        data = state.active.read_bytes()
    except FileNotFoundError:
        return []
    return list(read_self_describing(ActiveLine, data).lines)


def read_manifest(path: Path) -> tuple[ManifestSummary | None, str, str | None]:
    """An orphan's manifest: (summary, host, problem). The problem is set
    when a retry may help (an I/O error other than ENOENT, an invalid or
    torn header), as ``Engine._read_manifest`` (#17 B8); a missing manifest
    is no problem (the worker ran nothing)."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None, "unknown", None
    except OSError as e:
        return None, "unknown", f"cannot read the manifest: {e}"
    try:
        read = read_with_header(ManifestHeader, ManifestLine, data)
    except FormatError as e:
        return None, "unknown", f"invalid manifest: {e}"
    if read.header is None:
        return None, "unknown", "the manifest has no valid header"
    return ManifestSummary.from_lines(read.lines), read.header.host, None


#: Runs that ended this long before a rule's last compaction are not looked
#: at again (they were merged, or had no records); the margin covers the
#: clocks of different hosts (review P7R5-5; also in `compact`).
ENDED_MARGIN_S = 86_400.0


def needs_compaction(directory: Path, ended: Iterable[tuple[RunId, float]]) -> bool:
    """Whether a rule's history has something to compact: a history file or
    a ``model.json`` temporary file of a run that ended after its last
    compaction (2 stats per such run, review P7R5-5), or obsolete files in
    ``compacted.json`` (an interrupted compaction)."""
    cutoff = float("-inf")
    try:
        text = (directory / "compacted.json").read_text()
        pointer = parse_document(HistoryCompacted, text.strip())
        if pointer.obsolete:
            return True
        cutoff = pointer.written_at - ENDED_MARGIN_S
    except FileNotFoundError:
        pass
    except (OSError, FormatError):
        return True  # let the compactor report it
    for run, at in ended:
        if at <= cutoff:
            continue
        if (directory / f"{run}.jsonl").exists():
            return True
        if (directory / f".model.json.{run}.tmp").exists():
            return True
    return False


# ---------------------------------------------------------------------------
# Claim files.


def _write_tmp(tmp: Path, text: str) -> None:
    """Writes a claim's content to its temporary file (fsynced), once per
    acquire; it is then ``link()``ed to each number tried (review P7R7-2)."""
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        data = text.encode()
        if os.write(fd, data) != len(data):
            raise OSError(errno.EIO, f"short write to {tmp}")
        os.fsync(fd)
    finally:
        os.close(fd)


def _link(tmp: Path, path: Path) -> bool:
    """Creates ``path`` with its full content at once (``link()`` fails if
    it exists). Returns whether ``path`` was created."""
    try:
        os.link(tmp, path)
    except FileExistsError:
        return False
    try:
        fsync_dir(path.parent)
    except OSError:
        # Review P7R3-1: never leave a claim behind that we do not hold.
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise
    return True


def read_claim(path: Path) -> Claim | Literal["missing"] | None:
    """The claim at ``path``; None if unreadable, "missing" if gone."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return "missing"
    except OSError:
        return None
    try:
        return parse_document(Claim, text.strip())
    except FormatError:
        return None


class ClaimFile(PosixPath):
    """The path of a claim we hold, with the inode we created (or replaced
    it with): `release_claim` unlinks only that inode, never a claim another
    claimant linked at the same number later (review P7R9-1). Defence in
    depth: a file system may give a new file a freed inode number. Paths
    derived from it have no inode."""

    ino: int | None = None


def _held(path: Path, ino: int) -> ClaimFile:
    held = ClaimFile(path)
    held.ino = ino
    return held


def acquire_claim(
    base: Path,
    claim: Claim,
    alive: Callable[[Claim], bool],
    now: Callable[[], float] = time.time,
    listed: bool = False,
    *,
    released: Callable[[Claim], bool] | None = None,
) -> ClaimFile | None:
    """Takes the claim ``<base>.<n>`` at the first free ``n`` after checking
    that every existing lower claim is stale. Returns its path, or None if
    a live claim exists (busy).

    Without ``listed`` (run recovery: ``runs/`` is large) stale claims are
    skipped, never deleted, so claims stay contiguous (review P7R6-1);
    those of a recovered run go with its `end`. With ``listed``
    (compaction: ``history/<rule>/`` is small) the check after taking a
    number lists ``<base>.*`` and checks every other number, lower or
    higher (review P7R8-1). A verified holder then deletes the stale claims
    for which ``released`` is true: their run can no longer release them by
    name (review P7R7-2, P7R9-1); without ``released`` none is deleted. If
    the check fails with an error, our claim is released (review P7R9-4)."""
    tmp = base.with_name(f".{base.name}.tmp.{claim.claimant}")
    _write_tmp(tmp, to_canonical(claim) + "\n")
    try:
        return _acquire(
            base, tmp, claim, alive, now=now, listed=listed, released=released
        )
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def _acquire(
    base: Path,
    tmp: Path,
    claim: Claim,
    alive: Callable[[Claim], bool],
    *,
    now: Callable[[], float],
    listed: bool,
    released: Callable[[Claim], bool] | None,
) -> ClaimFile | None:
    linked = os.stat(tmp).st_ino

    def verified(n: int, path: Path, ino: int = linked) -> ClaimFile | None:
        held = _held(path, ino)
        try:
            return _verified(
                base, n, held, claim, alive, now=now, listed=listed, released=released
            )
        except BaseException:
            # Review P7R9-4: never leave a claim behind that we do not hold.
            release_claim(held)
            raise

    # Listed claims may be deleted by a holder, so their numbers need no
    # bound beyond the ones that exist (P7R7-2).
    top = max(_claim_numbers(base), default=0) + 1 if listed else 0
    for n in range(1, max(MAX_CLAIMS, top) + 1):
        path = base.with_name(f"{base.name}.{n}")
        if _link(tmp, path):
            return verified(n, path)
        existing = read_claim(path)
        if existing == "missing":
            # Released between our link and our read: try the same n again.
            if _link(tmp, path):
                return verified(n, path)
            existing = read_claim(path)
        if existing is None:
            try:
                age = now() - path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age < UNREADABLE_CLAIM_GRACE_S:
                return None
            continue
        if existing == "missing":
            continue
        if existing.claimant == claim.claimant and existing.purpose == claim.purpose:
            # Our own claim (left by an earlier attempt of this run):
            # it is ours to use (review P7R3-1). Its inode is taken
            # before a second read, so a name replaced meanwhile is never
            # taken for ours (review P7R10-2).
            try:
                ino = path.stat().st_ino
            except FileNotFoundError:
                continue
            again = read_claim(path)
            if (
                again is None
                or again == "missing"
                or again.claimant != claim.claimant
                or again.purpose != claim.purpose
            ):
                continue
            return verified(n, path, ino)
        if alive(existing):
            return None
    # Every claim number is taken by a stale claim: never "busy" (that
    # would skip the run): an error, which fails safe (review P7R4-7).
    raise OSError(errno.EMLINK, f"{MAX_CLAIMS} stale claims at {base}.<n>")


def _claim_numbers(base: Path) -> list[int]:
    """The numbers of the claims ``<base>.<n>`` (one directory listing of
    a small ``history/<rule>/``)."""
    pattern = re.compile(re.escape(base.name) + r"\.([1-9][0-9]*)$")
    return sorted(
        int(m.group(1))
        for name in os.listdir(base.parent)
        if (m := pattern.match(name))
    )


def _verified(
    base: Path,
    n: int,
    path: ClaimFile,
    claim: Claim,
    alive: Callable[[Claim], bool],
    *,
    now: Callable[[], float] = time.time,
    listed: bool = False,
    released: Callable[[Claim], bool] | None = None,
) -> ClaimFile | None:
    """After taking ``<base>.<n>``: a live (or unreadable) claim at a higher
    number wins; ours is given up (review P7R5-2). Without ``listed``,
    claims are contiguous (none is ever deleted) and the check stops at the
    first gap.

    With ``listed`` it checks every other number, lower or higher, and
    gives ours up on ANY other live (or unreadable and young) claim
    (review P7R8-1): stale deletion leaves gaps, so a lower number is no
    longer older. Of two claimants that both hold a link, the later lister
    sees the earlier one's link, so they can never both keep it (both may
    yield: busy, tried again at the next start). This relies on no live
    claim ever being removed by anyone but its owner (review P7R9-1), so
    a stale claim is deleted (review P7R7-2) only when ``released`` says its
    run can no longer release it by name (the claim names a process that
    may be gone while its run still lives: the compaction child). An
    unreadable claim older than ``UNREADABLE_CLAIM_GRACE_S`` is skipped,
    never deleted (reviews P7R8-2, P7R9-3: its age is judged with our clock
    against the writer's mtime)."""
    numbers = (
        [m for m in _claim_numbers(base) if m != n]
        if listed
        else range(n + 1, MAX_CLAIMS + 1)
    )
    deleting = listed and released is not None
    stale: list[ClaimFile] = []
    for m in numbers:
        other_path = base.with_name(f"{base.name}.{m}")
        ino = None
        if deleting:
            # The inode before the read: the claim is deleted only if the
            # name still has it (the number may have been freed and taken
            # again since: never unlink a claim we did not judge).
            try:
                ino = other_path.stat().st_ino
            except FileNotFoundError:
                continue
        other = read_claim(other_path)
        if other == "missing":
            if listed:
                continue
            break
        if other is None and listed:
            try:
                age = now() - other_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age >= UNREADABLE_CLAIM_GRACE_S:
                continue
        if other is None or (other.claimant != claim.claimant and alive(other)):
            if m > n or listed:
                release_claim(path)
                return None
            continue
        if (
            ino is not None
            and other.claimant != claim.claimant
            and released is not None
            and released(other)
        ):
            stale.append(_held(other_path, ino))
    for held in stale:
        release_claim(held)
    return path


def release_claim(path: Path | None) -> None:
    """Unlinks our claim (or a stale one we judged); for a `ClaimFile`, only
    if the file still has that inode (review P7R9-1: the number may have
    been taken by another claimant since)."""
    if path is None:
        return
    with contextlib.suppress(OSError):
        ino = getattr(path, "ino", None)
        if ino is not None and os.stat(path).st_ino != ino:
            return
        os.unlink(path)


# ---------------------------------------------------------------------------
# Workers of dead runs.

RefState = Literal["submitting", "submitted", "abandoned", "collected"]
_RANK: dict[RefState, int] = {
    "submitting": 0,
    "submitted": 1,
    "abandoned": 2,
    "collected": 3,
}


@dataclass
class WorkerRef:
    """A worker of a dead run (or one it had adopted)."""

    run_id: RunId
    seq: int
    state: RefState = "submitting"
    job_id: str | None = None

    @property
    def key(self) -> tuple[str, int]:
        return (str(self.run_id), self.seq)

    @property
    def name(self) -> WorkerName:
        return WorkerName.make(self.run_id, self.seq)


def worker_refs(views: Iterable[RunView]) -> dict[tuple[str, int], WorkerRef]:
    """The workers named by the indexes of the dead runs, merged by
    (run, seq); the most advanced state and any known id win."""
    refs: dict[tuple[str, int], WorkerRef] = {}

    def note(run: RunId, seq: int, state: RefState, job_id: str | None) -> None:
        ref = refs.setdefault((str(run), seq), WorkerRef(run, seq))
        if _RANK[state] > _RANK[ref.state]:
            ref.state = state
        if job_id is not None and ref.job_id is None:
            ref.job_id = job_id

    for view in views:
        own = view.run_id
        for line in view.lines:
            if isinstance(line, RunIndexSubmitting):
                note(own, line.seq, "submitting", None)
            elif isinstance(line, RunIndexSubmitted):
                note(line.run_id or own, line.seq, "submitted", str(line.slurm_job_id))
            elif isinstance(line, RunIndexAbandoned):
                note(line.run_id or own, line.seq, "abandoned", None)
            elif isinstance(line, RunIndexCollected):
                note(line.run_id or own, line.seq, "collected", None)
            elif isinstance(line, RunIndexAdopted):
                job = str(line.slurm_job_id) if line.slurm_job_id else None
                note(line.run_id, line.seq, "submitted" if job else "submitting", job)
    return refs


class Act(Enum):
    SKIP = "skip"
    SKIP_SCANCEL = "skip after scancel"
    CHECK = "existence check"
    ADOPT = "adopt"
    COLLECT = "collect"
    INCONCLUSIVE = "inconclusive"


def classify(ref: WorkerRef, rows: Sequence[QueueRow] | None) -> Act:
    """The case order of plan §2 step 4 (V2) for one worker. ``rows``: the
    squeue rows with the worker's name, None if squeue failed."""
    if ref.state == "collected":
        return Act.SKIP
    if ref.state == "abandoned":
        return Act.SKIP_SCANCEL
    if ref.job_id is None:
        return Act.CHECK
    if rows is None:
        return Act.INCONCLUSIVE
    if any(not is_terminal(r.state) for r in rows):
        return Act.ADOPT
    return Act.COLLECT


# ---------------------------------------------------------------------------
# Orphans: adopted workers and the match map.

OrphanStatus = Literal["adopted", "unknown"]


MatchKey = tuple[tuple[str, ...], str]


@dataclass
class Orphan:
    """A worker of a dead run that this run adopted."""

    run_id: RunId
    seq: int
    name: WorkerName
    dir: Path
    tasks: list[TaskPaths]
    #: For ``sacct -S``: the start of the worker's own run (W2).
    run_started_at: float
    job_id: str | None = None
    #: ``unknown``: no id and the existence check was inconclusive (the
    #: batch stays tombstoned); checked again every poll.
    status: OrphanStatus = "adopted"
    tombstoned: bool = False
    keys: list[Hashable] = field(default_factory=list)
    #: Tasks whose history line is written (a retried collection writes
    #: none twice, as ``Worker.recorded``).
    recorded: set[str] = field(default_factory=set)
    #: ``.tasks.json`` could not be read (review P7-2): the orphan blocks
    #: every new job and is cancelled.
    unreadable: bool = False
    #: Collections retried because the manifest was unreadable (P7-4).
    manifest_retries: int = 0
    retry_collect: bool = False
    #: The fatal-pending state (A1, review P7-1), as for an own worker.
    pending: Worker | None = None
    #: The match keys its collection added (review P7-7).
    match_keys: list[MatchKey] = field(default_factory=list)


@dataclass(frozen=True)
class OrphanSuccess:
    """An ``ok`` shell task of an orphan, for the match map (R4)."""

    run_id: RunId
    worker: WorkerName
    task_id: str
    started_at: float


def match_key(outputs: Iterable[str], shellcmd_sha256: str) -> MatchKey:
    return (tuple(sorted(outputs)), shellcmd_sha256)


def reusable(
    hit: OrphanSuccess,
    inputs: Iterable[str],
    outputs: Iterable[str],
    stat: Callable[[str], os.stat_result] = os.stat,
) -> str | None:
    """Why an orphan's result cannot be reused (None: it can): it must have
    started after the mtime of every input, and every output must exist."""
    for path in inputs:
        try:
            mtime = stat(path).st_mtime
        except OSError:
            return f"input {path} is missing"
        if not hit.started_at > mtime:
            return f"input {path} is newer than the orphan run"
    for path in outputs:
        try:
            stat(path)
        except OSError:
            return f"output {path} is missing"
    return None


@dataclass
class Claimed:
    """A dead run this run holds the claim of."""

    view: RunView
    claim_file: Path | None
    reason: str


@dataclass
class Compaction:
    proc: subprocess.Popen[str]
    fds: list[int]
    claims: list[ClaimFile]
    rules: list[str]
    log: Path


# ---------------------------------------------------------------------------
# The recovery itself.


class Recovery:
    """Recovery state of a run; runs on the status thread (start-up, then
    the hooks :meth:`match`, :meth:`on_poll`, :meth:`tick`)."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.state: StateDir = engine.state
        assert engine.index is not None
        self.mode = engine.index.liveness
        #: The state dir's "no flock" (P7R4-3): decided once, by the errno
        #: of this run's own index flock; only in heartbeat mode.
        self.no_flock: frozenset[int] = (
            frozenset({engine.index.flock_errno})
            if self.mode == "heartbeat" and engine.index.flock_errno is not None
            else frozenset()
        )
        self.me = Identity.me()
        self.orphans: dict[tuple[str, int], Orphan] = {}
        #: Adopted workers forgotten (collected or never submitted): the
        #: worker cap's progress (P10).
        self.gone = 0
        self.matches: dict[MatchKey, OrphanSuccess] = {}
        #: Names of orphans found never submitted: a late job is cancelled.
        self.abandoned: set[str] = set()
        #: History records of orphans not yet sent to ``plan`` (T10).
        self.observations: list[HistoryRecord] = []
        self.compaction: Compaction | None = None
        self.compaction_thread: threading.Thread | None = None
        #: Set at shutdown: the compaction thread takes no more claims and
        #: starts no child (review P7R5-6).
        self.compaction_stop = threading.Event()
        self.counts: dict[str, int] = {}
        #: Drained jobs by match key while orphans are adopted (P7-7): the
        #: jobs a collected orphan may have run, without scanning all.
        self.by_match: dict[MatchKey, list[Any]] = {}
        #: Task ids to remove from plan --serve in one request (P7-7).
        self.removals: list[Any] = []
        #: Runs that could not be checked (I/O error): attempts so far and
        #: the `/` conflict key that blocks every job meanwhile (P7R2-3).
        self.unclaimed: dict[RunId, float] = {}
        #: Claims held on dead runs, from the claim until their `end` line
        #: is written (review P7R4-1); ``unended``: recovered, end pending.
        self.claims: dict[RunId, Claimed] = {}
        self.unended: set[RunId] = set()
        #: Workers already collected or found never submitted by an
        #: earlier (failed) attempt of a retried recovery.
        self.handled: set[tuple[str, int]] = set()
        self.history_warned = False

    @property
    def run_id(self) -> RunId:
        return self.engine.run_id

    @property
    def setting(self) -> str:
        return str(self.engine.raw.recover_foreign_runs)

    def now(self) -> float:
        return self.engine.now()

    def _log(self, message: str) -> None:
        self.engine.host.info(f"slurm-lustre: {message}")

    # ------------------------------------------------------------------
    # Start-up.

    def run(self) -> None:
        """Plan §2 steps 1-6 for every dead run. A claim, once taken, is
        held until the run's `end` line is written (review P7R4-1): for the
        rest of this run if that never succeeds."""
        claimed: list[Claimed] = []
        for run_id in open_runs(read_active(self.state)):
            if run_id == self.run_id:
                continue
            try:
                got = self._claim(run_id)
            except OSError as e:
                # Review P7-9, P7R2-3: an I/O error never stops the start,
                # but the run may have live workers: fail safe.
                self._unclaimed(run_id, e)
                continue
            if got is not None:
                claimed.append(got)
        if not claimed:
            return
        # Claimed runs that got their `end` meanwhile are left alone.
        still_open = set(open_runs(read_active(self.state)))
        for c in [c for c in claimed if c.view.run_id not in still_open]:
            self._release(c)
            claimed.remove(c)
        for c in claimed:
            self.claims[c.view.run_id] = c
        if claimed:
            self._recover_and_end(claimed)

    def _recover_and_end(self, claimed: list[Claimed]) -> bool:
        """Recovers claimed runs together, then ends them (T6). On any
        exception (review P7R3-2) every new job waits and they are tried
        again; their claims stay held. Returns whether they were
        recovered."""
        try:
            self._recover(claimed)
            if self.engine.index_failed:
                # T6: our `adopted`/`collected` lines may be missing.
                raise IndexWriteError(errno.EIO, "the run index cannot be written")
        except Exception as e:
            for c in claimed:
                if c.view.run_id in self.unclaimed:
                    self._unclaimed_failed(c.view.run_id, e)
                else:
                    self._unclaimed(c.view.run_id, e)
            return False
        _test_hold(self.run_id)
        for c in claimed:
            self._finish_claim(c)
        return True

    def _finish_claim(self, c: Claimed) -> None:
        """Ends a recovered run and releases its claim; if the `end` cannot
        be written, the claim stays held and the end is tried again at
        every poll (review P7R4-1)."""
        if self._end(c):
            self._release(c)
            self.claims.pop(c.view.run_id, None)
            self.unended.discard(c.view.run_id)
        else:
            self.unended.add(c.view.run_id)

    def _claim(self, run_id: RunId) -> Claimed | None:  # noqa: PLR0911, PLR0912
        view = open_index(self.state, run_id, write=True)
        if view is None:
            return None
        try:
            header = view.header
            if header is None:
                # Died before its header was complete; only the flock can
                # tell whether it still lives.
                if self.mode == "flock" and try_flock(view.fd):
                    return Claimed(view, None, "its index has no header")
                view.close()
                return None
            foreign = header.host != self.me.host
            flock_proof = header.liveness == "flock" and self.mode == "flock"
            if foreign and self.setting == "never" and not flock_proof:
                # Review P7-8: `never` covers only what the coherent flock
                # cannot prove (heartbeat mode on either side).
                view.close()
                return None
            state = process_state(Identity.of(header), self.me)
            if state is ProcessState.ALIVE:
                view.close()
                return None
            reason = "its process is gone"
            if header.liveness == "flock":
                if not self._patient_flock(view, state is ProcessState.DEAD):
                    view.close()
                    return None
                if (
                    self.mode != "flock"
                    and state is not ProcessState.DEAD
                    and not (foreign and self.setting == "always")
                ):
                    # Our flock may not be coherent: no proof.
                    unlock(view.fd)
                    view.close()
                    return None
                if state is not ProcessState.DEAD:
                    reason = "its run index is not locked"
            else:
                if state is ProcessState.UNKNOWN:
                    silent = self.now() - view.last_at
                    if self.setting != "always" and silent <= foreign_silence():
                        self.engine.host.warning(
                            f"slurm-lustre: run {run_id} on host {header.host} "
                            f"(heartbeat mode) wrote its last line {silent:.0f} s "
                            "ago, so it may still be alive: its workers are not "
                            "recovered by this run. If it is dead, its workers are "
                            "recovered by a run started after "
                            f"{foreign_silence() / 60:.0f} min of silence (or set "
                            "recover_foreign_runs to always)."
                        )
                        view.close()
                        return None
                    reason = f"it has been silent for {silent:.0f} s"
                # Here the heartbeat (or the pid) has proven it dead.
                if not self._patient_flock(view, True):
                    view.close()
                    return None
            # The claim file in every mode (review P7R3-3): it is what a
            # recoverer on a host with other mount options (no coherent
            # flock) sees.
            claim_file = acquire_claim(
                self.state.runs / f"{run_id}.recovering",
                self._claim_record("recovery", str(run_id)),
                self._claimant_alive,
            )
            if claim_file is None:
                unlock(view.fd)
                view.close()
                return None
            return Claimed(view, claim_file, reason)
        except BaseException:
            view.close()
            raise

    def _unclaimed(self, run_id: RunId, error: Exception) -> None:
        """A run that could not be checked or recovered (an I/O error, any
        exception; reviews P7R2-3, P7R3-2): its workers may be running any
        job, so every new job waits (a quiet conflict entry writing ``/``)
        while it is tried again at every poll."""
        if run_id not in self.unclaimed:
            self.unclaimed[run_id] = self.now()
        key = ("orphan-unclaimed", str(run_id))
        if key not in self.engine.conflicts:
            self._block(key)
        # A locked index of a dead run is usually a brief race with another
        # run's liveness probe or claim (P7R5-3): a warning (P7R6-6).
        transient = isinstance(error, OSError) and error.errno == errno.EAGAIN
        log = self.engine.host.warning if transient else self.engine.host.error
        log(
            f"slurm-lustre: cannot check or recover run {run_id} "
            f"({type(error).__name__}: {error}). Its workers may still run, so "
            "no job starts until it is recovered (tried again at every poll "
            f"for up to {UNCLAIMED_STOP_S / 60:.0f} min)."
        )

    def _block(self, key: Hashable) -> None:
        self.engine.conflicts.add(
            key, JobDirs(write_trees=frozenset({"/"})), quiet=True
        )

    def _unclaimed_failed(self, run_id: RunId, error: Exception) -> None:
        since = self.unclaimed[run_id]
        if self.now() - since < UNCLAIMED_STOP_S:
            self.engine.host.debug(
                f"slurm-lustre: run {run_id} still cannot be recovered: {error}"
            )
            return
        del self.unclaimed[run_id]
        reason = (
            f"run {run_id} of this state dir could not be checked or recovered "
            f"for {UNCLAIMED_STOP_S / 60:.0f} min ({type(error).__name__}: {error})"
        )
        workers = self._worker_names(run_id)
        end = to_canonical(
            ActiveLine(event="end", run_id=run_id, at=self.now(), by=self.run_id)
        )
        self.engine.host.error(
            f"slurm-lustre: {reason}; no more jobs are started, since its workers "
            "may run the same jobs. Remedy (docs/recovery.md): 1. check the file "
            f"system; 2. if run {run_id} is dead, cancel its workers ("
            + (
                ", ".join(workers)
                if workers
                else f"squeue --me lists them as sls-{run_id}-<n>, and those of "
                "runs it had adopted"
            )
            + f"); 3. mark it as ended by appending the line '{end}' to "
            f"{self.state.active}; 4. restart."
        )
        self.engine.predicted_stop = reason

    def _worker_names(self, run_id: RunId) -> list[str]:
        """The uncollected workers named by a run's index (its own and the
        ones it adopted), if the index can be read."""
        try:
            view = open_index(self.state, run_id, write=False)
        except OSError:
            return []
        if view is None:
            return []
        return sorted(
            str(r.name)
            for r in worker_refs([view]).values()
            if r.state not in ("collected", "abandoned")
        )

    def _retry_unclaimed(self) -> None:
        """Every poll: runs whose recovery failed or that could not be
        checked are claimed (or their held claim is reused) and recovered
        again, all together (their workers are merged, review P7R4-6)."""
        for run_id in list(self.unended):
            c = self.claims.get(run_id)
            if c is not None:
                self._finish_claim(c)
        retry: list[Claimed] = []
        for run_id in list(self.unclaimed):
            key = ("orphan-unclaimed", str(run_id))
            got = self.claims.get(run_id)
            if got is None:
                try:
                    got = self._claim(run_id)
                except OSError as e:
                    self._unclaimed_failed(run_id, e)
                    continue
                if got is not None and got.view.run_id not in set(
                    open_runs(read_active(self.state))
                ):
                    self._release(got)
                    got = None
                if got is None:
                    # Proven alive, claimed by another live run, or ended.
                    del self.unclaimed[run_id]
                    self._release_keys([key])
                    continue
                self.claims[run_id] = got
            retry.append(got)
        if not retry or not self._recover_and_end(retry):
            return
        blocks = []
        for c in retry:
            self.unclaimed.pop(c.view.run_id, None)
            blocks.append(("orphan-unclaimed", str(c.view.run_id)))
        self._reenter_held(blocks)

    def _reenter_held(self, blocks: Sequence[Hashable]) -> None:
        """After a retried recovery adopted orphans (they are younger than
        the held jobs), the held jobs are entered into the conflict map
        again, in their order, so that each now waits only for what it
        really conflicts with; then the `/` entry goes (review P7R3-6)."""
        engine = self.engine
        held = [e for e in engine.entries.values() if e.state == "held"]
        pairs = Counter(engine.conflicts.pairs)
        for e in held:
            engine.conflicts.remove(e.rec.job)
        for block in blocks:
            engine.conflicts.remove(block)
        released: list[Any] = []
        for e in held:
            blocked = bool(engine.conflicts.add(e.rec.job, e.rec.dirs))
            if e.blocked and not blocked:
                e.blocked = False
                e.unblock_pending = True
                released.append(e.rec.job)
            elif blocked and not e.blocked:
                e.blocked = True
                self._send_blocked(e)
        # Statistics: these are no new conflicts of the user's layout.
        engine.conflicts.pairs = pairs
        self._release_blocked(released)

    def _send_blocked(self, e: Any) -> None:
        """Tells plan --serve that a held job is blocked (best-effort; a
        restarted co-process gets the flag by replay)."""
        escalation = self.engine.escalations.get(e.rec.outputs_key())
        request = UpdateRequest(
            id=0,
            task_id=e.task_id,
            flags=e.rec.flags(True, e.own_worker),
            not_before=e.not_before,
            escalated=escalation.limits
            if escalation is not None and escalation.retries
            else None,
        )

        def send() -> None:
            self.engine._ack(lambda i: dataclasses.replace(request, id=i))

        self.engine._soft("update", send)

    def _release_keys(self, keys: Iterable[Hashable]) -> None:
        """Removes conflict keys of orphans (as Engine._leave_conflicts) and
        releases the jobs they blocked (R4 first)."""
        self._release_blocked(self._remove_keys(keys))

    def _remove_keys(self, keys: Iterable[Hashable]) -> list[Any]:
        """Removes conflict keys; the jobs no longer blocked get their flag
        cleared at once (as Engine._leave_conflicts). Returns them."""
        released: list[Any] = []
        for key in keys:
            for other_key in self.engine.conflicts.remove(key):
                other = self.engine.entries.get(other_key)
                if other is not None and other.blocked:
                    other.blocked = False
                    other.unblock_pending = True
                released.append(other_key)
        return released

    def _patient_flock(self, view: RunView, dead: bool) -> bool:
        """The flock on a candidate's index. A busy flock may be a liveness
        probe of another run (a few syscalls): it is tried again over about
        100 ms. If it stays busy for a run whose process is proven dead and
        no live claim file explains it, that is no proof of life: it raises
        (review P7R5-3), so the run is blocked and retried, never skipped."""
        for _ in range(5):
            if try_flock(view.fd, self.no_flock):
                return True
            time.sleep(0.02)
        if dead and not self._live_claim(self.state.runs / f"{view.run_id}.recovering"):
            raise OSError(errno.EAGAIN, "the index of a dead run is locked")
        return False

    def _live_claim(self, base: Path) -> bool:
        """Whether a live claim ``<base>.<n>`` of another run exists."""
        for n in range(1, MAX_CLAIMS + 1):
            existing = read_claim(base.with_name(f"{base.name}.{n}"))
            if existing == "missing":
                return False
            if existing is None or (
                existing.claimant != self.run_id and self._claimant_alive(existing)
            ):
                return True
        # Every number holds a stale claim (review P7R6-4): no live claim;
        # the flock then fails safe.
        return False

    def _claim_record(
        self, purpose: Literal["recovery", "compaction"], target: str
    ) -> Claim:
        return Claim(
            purpose=purpose,
            target=target,
            claimant=self.run_id,
            host=self.me.host,
            boot_id=self.me.boot_id,
            pid=self.me.pid,
            pid_start_ticks=self.me.pid_start_ticks,
            at=self.now(),
        )

    def _claimant_alive(self, claim: Claim) -> bool:
        """The liveness test of a claim's claimant (as for a run index
        header): same host by pid, else by the claimant's own index."""
        if claim.claimant == self.run_id:
            return True
        state = process_state(Identity.of(claim), self.me)
        if state is not ProcessState.UNKNOWN:
            return state is ProcessState.ALIVE
        # Review P7-3: `always` applies to candidates only, never to the
        # claims of other recoverers.
        view = open_index(self.state, claim.claimant, write=True)
        if view is None or view.header is None:
            if view is not None:
                view.close()
            return False
        try:
            if view.header.liveness == "flock" and self.mode == "flock":
                return not try_flock(view.fd)
            return self.now() - view.last_at <= foreign_silence()
        finally:
            view.close()

    def _run_released(self, claim: Claim, ended: set[RunId]) -> bool:  # noqa: PLR0911
        """Whether the run of a stale compaction claim can no longer release
        it by name (review P7R9-1): it has an `end` line, its index is gone,
        or its index shows the run dead. Its claim names its compaction
        child, which may be gone while the run still lives. An error keeps
        the claim (it blocks nobody: it is stale)."""
        if claim.claimant in ended:
            return True
        if claim.claimant == self.run_id:
            return False
        try:
            view = open_index(self.state, claim.claimant, write=True)
        except OSError:
            return False
        if view is None:
            return True
        try:
            header = view.header
            if header is None:
                return False
            state = process_state(Identity.of(header), self.me)
            if state is not ProcessState.UNKNOWN:
                return state is ProcessState.DEAD
            if header.liveness == "flock" and self.mode == "flock":
                return try_flock(view.fd)
            return self.now() - view.last_at > foreign_silence()
        except OSError:
            return False
        finally:
            view.close()

    def _release(self, c: Claimed) -> None:
        release_claim(c.claim_file)
        c.claim_file = None
        c.view.close()

    def _end(self, c: Claimed) -> bool:
        """T6 steps 2 and 3 (step 1, the adopted lines, is done). Returns
        whether both lines were written."""
        view = c.view
        dead = view.run_id
        try:
            append_line(view.fd, RunIndexEnded(at=self.now(), recovered_by=self.run_id))
            os.fsync(view.fd)
            append_and_sync(
                self.state.active,
                ActiveLine(event="end", run_id=dead, at=self.now(), by=self.run_id),
            )
        except OSError as e:
            log = (
                self.engine.host.debug
                if dead in self.unended
                else self.engine.host.warning
            )
            log(
                f"slurm-lustre: cannot mark run {dead} as recovered ({e}); this run "
                "keeps its claim and tries again at every poll."
            )
            return False
        with contextlib.suppress(OSError):
            # A compaction log the dead run left (review P7R2-8, P7R5-5).
            (self.state.runs / f"{dead}.compact.log").unlink()
        remove_known(
            [], [self.state.run_tasks_dir(dead), self.state.run_workers_dir(dead)]
        )
        # Review P7R4-7: the run is ended, so its stale claims of crashed
        # recoverers can go (anyone checking later sees the `end`).
        if c.claim_file is not None:
            mine = int(c.claim_file.name.rsplit(".", 1)[1])
            base = self.state.runs / f"{dead}.recovering"
            remove_known(
                [base.with_name(f"{base.name}.{n}") for n in range(1, mine)], []
            )
        return True

    def _recover(self, claimed: list[Claimed]) -> None:  # noqa: PLR0912
        self.counts = {}
        refs = worker_refs(c.view for c in claimed)
        # Garbled squeue lines of the dead runs' workers fail closed.
        self.engine.slurm.adopted_prefixes |= {
            WorkerName.prefix(r.run_id) for r in refs.values()
        }
        started = {
            str(c.view.run_id): c.view.header.started_at
            for c in claimed
            if c.view.header is not None
        }
        fallback_start = min(started.values(), default=self.now() - 86400.0)
        listing: dict[str, list[QueueRow]] | None = None
        if any(r.job_id is not None and _RANK[r.state] < 2 for r in refs.values()):
            rows, result = self.engine.slurm.squeue_me()
            if rows is None:
                self.engine.host.warning(
                    f"slurm-lustre: squeue failed during recovery "
                    f"({result.describe()}); the workers with an id are adopted "
                    "and checked again at the next poll."
                )
            else:
                listing = {}
                for row in rows:
                    listing.setdefault(row.name, []).append(row)
        check: list[Orphan] = []
        for ref in sorted(refs.values(), key=lambda r: r.key):
            if ref.key in self.orphans or ref.key in self.handled:
                # Handled by an earlier attempt (a retried recovery).
                continue
            act = classify(
                ref, None if listing is None else listing.get(str(ref.name), [])
            )
            if act is Act.SKIP:
                self._count("already collected")
                continue
            if act is Act.SKIP_SCANCEL:
                self.engine.slurm.scancel_name(ref.name)
                self._discard_files(ref.run_id, ref.seq)
                self._count("abandoned")
                continue
            tasks, readable = self._load_tasks(ref)
            if tasks is None:
                self._count("already collected")
                continue
            orphan = Orphan(
                ref.run_id,
                ref.seq,
                ref.name,
                self.state.worker_dir(ref.run_id, ref.seq),
                tasks,
                started.get(str(ref.run_id))
                or self._started_at(ref.run_id)
                or fallback_start,
                job_id=ref.job_id,
                unreadable=not readable,
            )
            if act is Act.CHECK:
                check.append(orphan)
            elif act is Act.COLLECT:
                self._collect(orphan, adopted=False)
            else:
                self._adopt(orphan)
        if check:
            self._existence_check(check)
        self._update_prefixes()
        if self.counts:
            summary = ", ".join(f"{n} {what}" for what, n in self.counts.items())
            runs = ", ".join(f"{c.view.run_id} ({c.reason})" for c in claimed)
            self._log(f"recovered runs {runs}: workers: {summary}.")

    def _update_prefixes(self) -> None:
        """Only runs with an orphan still in Slurm keep their prefix."""
        self.engine.slurm.adopted_prefixes = {
            WorkerName.prefix(o.run_id) for o in self.orphans.values()
        }

    def _count(self, what: str) -> None:
        self.counts[what] = self.counts.get(what, 0) + 1

    def _started_at(self, run_id: RunId) -> float | None:
        view = open_index(self.state, run_id, write=False)
        if view is None or view.header is None:
            return None
        return view.header.started_at

    def _load_tasks(self, ref: WorkerRef) -> tuple[list[TaskPaths] | None, bool]:
        """The worker's ``.tasks.json`` and whether it was readable; None if
        it is gone (the worker was collected and cleaned up, T6). An
        unreadable file (EIO, another format version) gives no tasks and
        False: such a worker, if alive, blocks everything (review P7-2)."""
        path = self.state.tasks_json(ref.run_id, ref.seq)
        try:
            text = path.read_text()
        except FileNotFoundError:
            return None, True
        except OSError as e:
            self.engine.host.warning(f"slurm-lustre: cannot read {path}: {e}")
            return [], False
        try:
            return list(parse_document(WorkerTasks, text.strip()).tasks), True
        except FormatError as e:
            self.engine.host.warning(f"slurm-lustre: {path}: {e}")
            return [], False

    # ------------------------------------------------------------------
    # Adopting, checking, collecting.

    def _adopt(
        self, o: Orphan, status: OrphanStatus = "adopted", live: bool = True
    ) -> None:
        """Appends ``adopted`` to this run's index; the tasks enter the
        conflict map (they block overlapping new jobs)."""
        o.status = status
        written = self.engine._index(
            RunIndexAdopted(
                at=self.now(),
                run_id=o.run_id,
                seq=o.seq,
                slurm_job_id=SlurmJobId(o.job_id) if o.job_id else None,
            )
        )
        if not written:
            # T6: without our `adopted` line the dead run must stay open.
            raise IndexWriteError(errno.EIO, "cannot write the `adopted` line")
        for t in o.tasks:
            key = ("orphan", str(o.run_id), o.seq, str(t.task_id))
            dirs = JobDirs.of(
                ((x.path, x.is_directory) for x in t.outputs),
                t.logs,
                ((x.path, x.is_directory) for x in t.inputs),
            )
            self.engine.conflicts.add(key, dirs, quiet=True)
            o.keys.append(key)
        if o.unreadable:
            self._block_everything(o, live)
        self.orphans[(str(o.run_id), o.seq)] = o
        self.engine.adopted_names.add(str(o.name))
        if live:
            self._count("adopted" if status == "adopted" else "adopted (unknown)")

    def _block_everything(self, o: Orphan, live: bool) -> None:
        """Review P7-2 (fail safe): a live orphan whose tasks are unknown
        could be running any job. It enters the conflict map as a writer of
        the whole tree ``/``, so every new job waits until it has left the
        queue, and it is cancelled (its results could never be matched).
        Then it is collected without tasks and the jobs run here."""
        key = ("orphan-unknown", str(o.run_id), o.seq)
        self._block(key)
        o.keys.append(key)
        if not live:
            # An ended orphan collected again (manifest retry): it only
            # blocks until then (review P7R2-5).
            return
        self.engine.host.error(
            f"slurm-lustre: worker {o.name} of a dead run is still in Slurm, but "
            f"its task list {self.state.tasks_json(o.run_id, o.seq)} cannot be "
            "read, so its jobs are unknown: it is cancelled (and cancelled again "
            "every minute while it is listed), and no job is started until it "
            "has left the queue."
        )
        # Review P7R2-2: the fatal re-cancel path repeats the scancel.
        w = self._pending_state(o)
        w.fatal_reason = "unreadable task list"
        self.engine._scancel_workers([w], self.now())

    def _existence_check(self, orphans: list[Orphan]) -> None:  # noqa: PLR0912
        for o in orphans:
            if not o.tombstoned:
                try:
                    tombstone(o.dir)
                except FileNotFoundError:
                    pass
                except OSError as e:
                    # Reviews P7R3-2, P7R4-9: without the tombstone only "not
                    # found" is unsafe; that verdict counts as inconclusive.
                    self.engine.host.warning(
                        f"slurm-lustre: cannot tombstone worker {o.name} of a "
                        f"dead run ({e}); checking it again at the next poll."
                    )
                    continue
                o.tombstoned = True
        dirs = {str(o.name): o.dir for o in orphans}
        query = ExistenceQuery(
            names=[str(o.name) for o in orphans],
            start=min(o.run_started_at for o in orphans),
            manifest_exists=lambda name: (dirs[name] / MANIFEST).exists(),
        )
        verdicts = query.run(self.engine.slurm)
        for o in orphans:
            v = verdicts[str(o.name)]
            known = (str(o.run_id), o.seq) in self.orphans
            if v.kind is Existence.NOT_FOUND and not o.tombstoned:
                v = ExistenceVerdict(Existence.INCONCLUSIVE)
            if v.kind is Existence.INCONCLUSIVE:
                if not known:
                    self._adopt(o, "unknown")
                continue
            if v.job_id is not None:
                o.job_id = v.job_id
                if known:
                    self.engine._index(
                        RunIndexSubmitted(
                            at=self.now(),
                            seq=o.seq,
                            slurm_job_id=SlurmJobId(v.job_id),
                            run_id=o.run_id,
                        )
                    )
            if v.kind is Existence.RUNNING:
                try:
                    untombstone(o.dir)
                    o.tombstoned = False
                except FileNotFoundError:
                    o.tombstoned = False
                except OSError as e:
                    # Safe: the worker then runs nothing; its tasks run here.
                    self.engine.host.warning(
                        f"slurm-lustre: cannot rename the batch of worker {o.name} "
                        f"back ({e}); it runs nothing."
                    )
                if known:
                    o.status = "adopted"
                else:
                    self._adopt(o)
            elif v.kind is Existence.ENDED:
                self._collect(o, adopted=known)
            else:
                self._never_submitted(o, known)

    def _never_submitted(self, o: Orphan, known: bool) -> None:
        """Not found: no task can have run (S14). A late job is cancelled
        when a poll lists it; the tasks are left to Snakemake."""
        self.engine.slurm.scancel_name(o.name)
        self.abandoned.add(str(o.name))
        if known:
            self.engine._index(
                RunIndexAbandoned(at=self.now(), seq=o.seq, run_id=o.run_id)
            )
            self._forget(o)
        self._discard_files(o.run_id, o.seq)
        self.handled.add((str(o.run_id), o.seq))
        self._count("never submitted")

    def _forget(self, o: Orphan) -> None:
        """The orphan leaves the conflict map; blocked jobs are checked
        against the match map before they are unblocked (R4)."""
        if self.orphans.pop((str(o.run_id), o.seq), None) is not None:
            # A worker gone from the cap's count (P10R2-7).
            self.gone += 1
        self.engine.adopted_names.discard(str(o.name))
        released: list[Any] = []
        # Jobs whose result the orphan produced are done, whatever else
        # still blocks them; only the jobs with its match keys are looked at
        # (review P7-7).
        for mkey in o.match_keys:
            for job in self.by_match.pop(mkey, []):
                entry = self.engine.entries.get(job)
                if (
                    entry is not None
                    and entry.state == "held"
                    and self._matches(entry.rec)
                ):
                    released += self._succeed(entry)
        o.match_keys = []
        if not self.orphans:
            self.by_match.clear()
        keys = list(o.keys)
        o.keys = []
        self._update_prefixes()
        # The conflict map first (it cannot fail), then plan --serve
        # (review P7R4-5).
        released += self._remove_keys(keys)
        self._release_blocked(released)

    def _release_blocked(self, keys: Iterable[Any]) -> None:
        """Released jobs: those an orphan already ran are done (R4), the
        others are unblocked."""
        engine = self.engine
        pending = list(keys)
        unblock: list[Any] = []
        while pending:
            key = pending.pop()
            entry = engine.entries.get(key)
            if entry is None:
                continue
            if entry.state == "held" and self._matches(entry.rec):
                pending += self._succeed(entry)
            else:
                unblock.append(key)
        self._flush_removals()
        # One `unblock` request for all of them (Engine._unblock, P7R4-2).
        engine._unblock(unblock)

    def _succeed(self, entry: Any) -> list[Any]:
        """A held job whose result an orphan produced: reported successful
        and queued for one ``remove`` (:meth:`_flush_removals`). Returns
        the released keys."""
        self.removals.append(entry.task_id)
        return self.engine._finish_success(entry)

    def _flush_removals(self) -> None:
        """One ``remove`` for all jobs an orphan ran (review P7-7);
        best-effort: a restarted co-process never sees them again."""
        if not self.removals:
            return
        ids, self.removals = list(self.removals), []
        self.engine._soft(
            "remove",
            lambda: self.engine._ack(lambda i: RemoveRequest(id=i, task_ids=ids)),
        )

    def _batch(self, o: Orphan) -> Batch | None:
        for name in (BATCH, ABANDONED):
            try:
                return parse_document(Batch, (o.dir / name).read_text().strip())
            except FileNotFoundError:
                continue
            except (OSError, FormatError):
                return None
        return None

    def _collect(self, o: Orphan, adopted: bool) -> None:  # noqa: PLR0912
        """Collects an ended orphan (it has left squeue: go-dark-safe)."""
        engine = self.engine
        batch = self._batch(o)
        limits = {t.task_id: t for t in batch.tasks} if batch is not None else {}
        summary, host, problem = read_manifest(o.dir / MANIFEST)
        if problem is not None and o.manifest_retries < MANIFEST_RETRIES:
            # Review P7-4, as #17 B8: on Lustre an unreadable manifest may
            # be passing. The orphan is adopted (it blocks) and collected
            # again at the next poll.
            o.manifest_retries += 1
            o.retry_collect = True
            engine.host.warning(
                f"slurm-lustre: worker {o.name} of a dead run: {problem}; "
                f"collecting it again at the next poll ({o.manifest_retries}/"
                f"{MANIFEST_RETRIES})."
            )
            if not adopted:
                self._adopt(o, live=False)
            return
        # Review P7R2-4: an unreadable task list keeps the dir for debugging.
        any_failed = o.unreadable
        records: list[HistoryRecord] = []
        for t in o.tasks:
            line = summary.tasks.get(t.task_id) if summary is not None else None
            task = limits.get(t.task_id)
            ok = isinstance(line, ManifestFinished) and line.outcome == "ok"
            if not ok:
                any_failed = True
            if task is None:
                continue
            d = outcomes.decide(
                line,
                outcomes.TaskLimits(task.time_limit_s, task.mem_limit_bytes),
                outcomes.TaskCounters(),
                outcomes.Escalation(),
                engine.caps,
                1 << 30,
            )
            if (
                d.history is not None
                and d.measured is not None
                and str(t.task_id) not in o.recorded
            ):
                o.recorded.add(str(t.task_id))
                m = d.measured
                records.append(
                    HistoryRecord(
                        at=m.at,
                        run_id=o.run_id,
                        worker=o.name,
                        task_id=t.task_id,
                        rule=t.rule,
                        version_hash=t.version_hash,
                        version_first_seen=t.version_first_seen,
                        factor_group=t.factor_group,
                        wildcards=list(t.wildcards),
                        params=list(t.params),
                        threads=t.threads,
                        input_key=t.input_key,
                        attempt=t.attempt,
                        outcome=d.history,
                        wall_s=m.wall_s,
                        overhead_s=m.overhead_s,
                        peak_rss_bytes=m.peak_rss_bytes,
                        time_limit_s=task.time_limit_s,
                        mem_limit_bytes=task.mem_limit_bytes,
                        slurm_job_id=SlurmJobId(o.job_id) if o.job_id else None,
                        host=host,
                    )
                )
            if (
                ok
                and isinstance(line, ManifestFinished)
                and t.kind == "shell"
                and t.shellcmd_sha256 is not None
                and t.outputs
            ):
                key = match_key((x.path for x in t.outputs), str(t.shellcmd_sha256))
                self.matches[key] = OrphanSuccess(
                    o.run_id, o.name, str(t.task_id), line.started_at
                )
                o.match_keys.append(key)
        if records and engine.history is not None:
            try:
                for r in records:
                    engine.history.append(r)
                engine.history.flush()
            except OSError as e:
                # Advisory, as in the engine (#17 R2-2, review P7R3-2).
                if not self.history_warned:
                    self.history_warned = True
                    engine.host.warning(
                        f"slurm-lustre: cannot write history records ({e}); "
                        "predictions get less data."
                    )
            self._observe(records)
        try:
            assert engine.index is not None
            engine.index.append(
                RunIndexCollected(at=self.now(), seq=o.seq, run_id=o.run_id)
            )
        except IndexWriteError as e:
            engine._index_failure(e)
        else:
            self._retention(o, batch, any_failed)
        self.handled.add((str(o.run_id), o.seq))
        if adopted:
            self._forget(o)
        self._count("collected")

    def _observe(self, records: list[HistoryRecord]) -> None:
        engine = self.engine
        if engine.started:
            # A lost observe is repaired: a restarted plan --serve reads
            # these records from this run's history files.
            engine._soft(
                "observe",
                lambda: engine._ack(lambda i: ObserveRequest(id=i, records=records)),
            )
        else:
            self.observations += records

    def _worker_files(
        self, run_id: RunId, seq: int, batch: Batch | None, job_id: str | None
    ) -> tuple[list[Path], list[Path]]:
        wdir = self.state.worker_dir(run_id, seq)
        files = [
            wdir / BATCH,
            wdir / ABANDONED,
            wdir / MANIFEST,
            wdir / "output.out",
            wdir / "output.err",
            self.state.tasks_json(run_id, seq),
        ]
        dirs = [wdir / "tasks", wdir / "tmp"]
        files.append(slurm_output(wdir, WorkerName.make(run_id, seq)))
        if job_id is not None:
            # The name before P6 #17 B11 (runs of an older plugin version).
            files.append(wdir / f"slurm-{job_id}.out")
        if batch is not None:
            for t in batch.tasks:
                files += [
                    wdir / "tasks" / f"{t.task_id}.out",
                    wdir / "tasks" / f"{t.task_id}.err",
                ]
                if t.script_file:
                    files.append(Path(t.script_file))
                if batch.worker.per_task_tmpdir:
                    dirs.append(wdir / "tmp" / str(t.task_id))
        dirs.append(wdir)
        return files, dirs

    def _retention(self, o: Orphan, batch: Batch | None, failed: bool) -> None:
        policy = self.engine.raw.keep_worker_dirs
        if policy == "always" or (policy == "failed" and failed):
            return
        files, dirs = self._worker_files(o.run_id, o.seq, batch, o.job_id)
        result = remove_known(files, dirs)
        self.engine.kept_dirs += len(result.kept_dirs)
        remove_known(
            [],
            [self.state.run_tasks_dir(o.run_id), self.state.run_workers_dir(o.run_id)],
        )

    def _discard_files(self, run_id: RunId, seq: int) -> None:
        """Deletes the files of a worker that never ran (U5)."""
        wdir = self.state.worker_dir(run_id, seq)
        batch = None
        for name in (ABANDONED, BATCH):
            with contextlib.suppress(OSError, FormatError):
                batch = parse_document(Batch, (wdir / name).read_text().strip())
                break
        files, dirs = self._worker_files(run_id, seq, batch, None)
        remove_known(files, dirs)

    # ------------------------------------------------------------------
    # Hooks of the engine.

    def plan_started(self) -> None:
        """After ``plan --serve`` started: the queued observations (T10),
        then the background compaction."""
        if self.observations:
            records, self.observations = self.observations, []
            self.engine._soft(
                "observe",
                lambda: self.engine._ack(
                    lambda i: ObserveRequest(id=i, records=records)
                ),
            )
        # Review P7R4-4: the claims and the spawn run off the start path.
        rules = list(self.engine.rule_names)
        if not rules:
            return
        self.compaction_thread = threading.Thread(
            target=self._start_compaction_safely,
            args=(rules,),
            name="slurm-lustre-compaction",
            daemon=True,
        )
        self.compaction_thread.start()

    def _start_compaction_safely(self, rules: list[str]) -> None:
        try:
            self.start_compaction(rules)
        except Exception as e:
            self.engine.host.warning(f"slurm-lustre: history not compacted: {e}")

    def compaction_started(self, timeout: float | None = None) -> None:
        """Waits until the background start of the compaction is done."""
        if self.compaction_thread is not None:
            self.compaction_thread.join(timeout)

    def match(self, rec: JobRecord) -> OrphanSuccess | None:
        """A drained job whose result an orphan already produced (R4): the
        entry is removed from the map. While orphans are adopted, other
        shell jobs are indexed by their match key (review P7-7)."""
        hit = self._matches(rec) if self.matches else None
        if (
            hit is None
            and self.orphans
            and rec.kind == "shell"
            and rec.shellcmd_sha256 is not None
            and rec.outputs
        ):
            key = match_key((o.path for o in rec.outputs), rec.shellcmd_sha256)
            self.by_match.setdefault(key, []).append(rec.job)
        return hit

    def _matches(self, rec: JobRecord) -> OrphanSuccess | None:
        if rec.kind != "shell" or rec.shellcmd_sha256 is None or not rec.outputs:
            return None
        key = match_key((o.path for o in rec.outputs), rec.shellcmd_sha256)
        hit = self.matches.get(key)
        if hit is None:
            return None
        why = reusable(hit, (i.path for i in rec.inputs), (o.path for o in rec.outputs))
        del self.matches[key]
        if why is not None:
            self.engine.host.info(
                f"slurm-lustre: job {rec.jobid} (rule {rec.rule}) was run by worker "
                f"{hit.worker} of a dead run, but {why}: it runs again."
            )
            return None
        self.engine.host.info(
            f"slurm-lustre: job {rec.jobid} (rule {rec.rule}) was completed by "
            f"worker {hit.worker} of the dead run {hit.run_id}; it is not run again."
        )
        return hit

    def active_workers(self) -> int:
        """Adopted workers that may still be queued or running (P10: they
        count against ``max_workers``): all orphans except those that left
        the queue and whose collection is retried."""
        return sum(1 for o in self.orphans.values() if not o.retry_collect)

    def on_poll(self, rows: Sequence[QueueRow]) -> None:  # noqa: PLR0912
        """After every successful ``squeue --me`` of the engine: adopted
        orphans that left the queue are collected (W1); late jobs of
        never-submitted orphans are cancelled; unknown ones are checked."""
        by_name: dict[str, list[QueueRow]] = {}
        for row in rows:
            by_name.setdefault(row.name, []).append(row)
        late = [r.job_id for name in self.abandoned for r in by_name.get(name, [])]
        if late:
            self.engine.host.warning(
                "slurm-lustre: cancelling late-created jobs of never submitted "
                f"workers of dead runs: {', '.join(late)}."
            )
            self.engine.slurm.scancel_ids(late)
        unknown = []
        now = self.now()
        confirmed: list[tuple[Orphan, Worker]] = []
        recancel: list[Worker] = []
        for o in list(self.orphans.values()):
            if o.status == "unknown":
                unknown.append(o)
                continue
            live = [r for r in by_name.get(str(o.name), []) if not is_terminal(r.state)]
            if live and not o.retry_collect:
                row = live[0]
                if o.job_id is None:
                    o.job_id = row.job_id
                w = self._pending_state(o)
                if w.fatal_reason is not None:
                    if now - w.last_scancel >= FATAL_RESCANCEL_S:
                        recancel.append(w)
                elif row.state == "PENDING":
                    if self.engine._pending(w, row.reason, now):
                        confirmed.append((o, w))
                else:
                    w.pending_reason = None
                    w.fatal_candidate = None
                continue
            o.retry_collect = False
            self._collect(o, adopted=True)
        if confirmed:
            self._cancel_fatal(confirmed, now)
        if recancel:
            self.engine._scancel_workers(recancel, now)
        if unknown:
            self._existence_check(unknown)
        if self.unclaimed or self.unended:
            self._retry_unclaimed()

    def _pending_state(self, o: Orphan) -> Worker:
        """The fatal-pending bookkeeping of an adopted orphan (review P7-1):
        an engine :class:`~.core.Worker` used only for ``_pending`` and
        ``_cancel_fatal``."""
        if o.pending is None:
            o.pending = Worker(
                o.seq,
                o.name,
                o.dir,
                [],
                "adopted",
                state="submitted",
                submitted_at=o.run_started_at,
            )
        o.pending.job_id = o.job_id
        return o.pending

    def _cancel_fatal(self, cancel: list[tuple[Orphan, Worker]], now: float) -> None:
        """A1 for adopted orphans: logged (with everything to trace a wrong
        cancel, as Engine._cancel_fatal) and cancelled; once it has left
        the queue it is collected (its tasks did not run) and the jobs it
        blocked run here. Its ``worker_cancelled`` line names its run."""
        engine = self.engine
        ids = [w.job_id for _, w in cancel if w.job_id is not None]
        acct: dict[str, str] = {}
        if ids:
            rows, _ = engine.slurm.sacct_ids(ids)
            for row in rows or []:
                acct[row.job_id] = f"{row.state} (reason {row.reason or 'none'})"
        for o, w in cancel:
            reason = w.fatal_candidate or ""
            w.fatal_reason = reason
            sacct = acct.get(w.job_id or "")
            jobs = [
                f"rule {t.rule}, outputs {', '.join(x.path for x in t.outputs)}"
                for t in o.tasks
            ]
            engine.host.error(
                f"slurm-lustre: cancelling worker {o.name} of the dead run "
                f"{o.run_id} (Slurm job {w.job_id or 'unknown'}): squeue reports "
                f"the pending reason {reason!r} (setting fatal_pending_reasons), "
                f"which is taken to never resolve. sacct: {sacct or 'not available'}. "
                f"The reason was seen from {time.ctime(w.fatal_first_seen)} to "
                f"{time.ctime(w.fatal_last_seen)} ({w.fatal_polls} polls). Its "
                f"tasks ({len(jobs)}): {'; '.join(jobs) or '-'}. They did not run; "
                "the jobs it blocked run here once it has left the queue."
            )
            engine._index(
                RunIndexWorkerCancelled(
                    at=now,
                    seq=o.seq,
                    worker=o.name,
                    slurm_job_id=SlurmJobId(w.job_id) if w.job_id else None,
                    reason=reason,
                    sacct=sacct,
                    submitted_at=w.submitted_at,
                    first_seen_at=w.fatal_first_seen,
                    last_seen_at=w.fatal_last_seen,
                    jobs=jobs,
                    run_id=o.run_id,
                )
            )
            with contextlib.suppress(OSError):
                tombstone(o.dir)
                o.tombstoned = True
        engine._scancel_workers([w for _, w in cancel], now)

    def tick(self) -> None:
        """Every cycle: finishes the background compaction once it ended."""
        if self.compaction_thread is not None and self.compaction_thread.is_alive():
            return
        c = self.compaction
        if c is None or c.proc.poll() is None:
            return
        self._finish_compaction(c)

    # ------------------------------------------------------------------
    # Compaction (plan §5.3).

    def start_compaction(self, rules: Iterable[str]) -> None:  # noqa: PLR0912
        engine = self.engine
        fds: list[int] = []
        claims: list[ClaimFile] = []
        locked: list[str] = []
        ended = [
            (line.run_id, line.at)
            for line in read_active(self.state)
            if line.event == "end"
        ]
        ended_runs = {run for run, _ in ended}

        def released(claim: Claim) -> bool:
            return self._run_released(claim, ended_runs)

        for rule in sorted(set(rules)):
            if self.compaction_stop.is_set():
                break
            directory = self.state.history_dir(rule)
            if "/" in rule or rule in ("", ".", "..") or not directory.is_dir():
                continue
            if not needs_compaction(directory, ended):
                # Review P7R4-4: no claims (and their metadata cost) for a
                # rule with nothing to do.
                continue
            fd = -1
            try:
                fd = os.open(directory / COMPACTION_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
                if not try_flock(fd, self.no_flock):
                    os.close(fd)
                    continue
                # The claim file in every mode (review P7R3-3): a compactor
                # on a host without coherent flock sees only claim files.
                claim = acquire_claim(
                    directory / COMPACTION_LOCK,
                    self._claim_record("compaction", rule),
                    self._claimant_alive,
                    listed=True,
                    released=released,
                )
                if claim is None:
                    os.close(fd)
                    continue
                claims.append(claim)
            except OSError as e:
                # Review P7-9: compaction is optional; skip the rule.
                engine.host.warning(
                    f"slurm-lustre: history of rule {rule} not compacted: {e}"
                )
                if fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(fd)
                continue
            fds.append(fd)
            locked.append(rule)
        if not locked or self.compaction_stop.is_set():
            for fd in fds:
                os.close(fd)
            for claim in claims:
                release_claim(claim)
            return
        argv = [
            str(engine.binary),
            "compact",
            "--state-dir",
            str(self.state.root),
            "--writer",
            str(self.run_id),
            *locked,
        ]
        log = self.state.runs / f"{self.run_id}.compact.log"
        try:
            # Review P7-5: the output goes to a file, never a pipe that
            # could fill up while nobody reads it.
            with open(log, "w") as out:
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                    pass_fds=fds,
                )
        except OSError as e:
            engine.host.warning(f"slurm-lustre: cannot start the compaction: {e}")
            for fd in fds:
                os.close(fd)
            for claim in claims:
                release_claim(claim)
            return
        # Review P7-6: the claims name the child, so they stay valid while
        # it runs even if this process dies.
        for claim in claims:
            with contextlib.suppress(OSError):
                self._reassign_claim(claim, proc.pid)
        self.compaction = Compaction(proc, fds, claims, locked, log)

    def _reassign_claim(self, path: ClaimFile, pid: int) -> None:
        """Rewrites our claim with the identity of the process doing the
        work (write a temporary file, then rename over our own claim; the
        claim's inode becomes the temporary file's). Skipped if the name no
        longer has our inode (review P7R10-3)."""
        if os.stat(path).st_ino != path.ino:
            return
        claim = parse_document(Claim, path.read_text().strip())
        new = Claim(
            purpose=claim.purpose,
            target=claim.target,
            claimant=claim.claimant,
            host=claim.host,
            boot_id=claim.boot_id,
            pid=pid,
            pid_start_ticks=pid_start_ticks(pid),
            at=claim.at,
        )
        tmp = path.with_name(f".{path.name}.tmp.{self.run_id}")
        tmp.write_text(to_canonical(new) + "\n")
        try:
            ino = os.stat(tmp).st_ino
            if os.stat(path).st_ino != path.ino:
                return
            os.replace(tmp, path)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        path.ino = ino

    def _finish_compaction(self, c: Compaction, timeout: float | None = None) -> None:
        try:
            c.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                os.killpg(c.proc.pid, 9)
            c.proc.wait()
        try:
            lines = c.log.read_text(errors="replace").splitlines()
        except OSError:
            lines = []
        errors = [ln for ln in lines if ln.startswith("compact")]
        for line in lines:
            if not line.startswith("compact"):
                self.engine.host.debug(f"slurm-lustre: history {line}")
        for line in errors[:20]:
            self.engine.host.warning(f"slurm-lustre: history compaction: {line}")
        if len(errors) > 20:
            self.engine.host.warning(
                f"slurm-lustre: history compaction: {len(errors) - 20} more errors "
                f"(see {c.log})."
            )
        else:
            with contextlib.suppress(OSError):
                c.log.unlink()
        for fd in c.fds:
            with contextlib.suppress(OSError):
                os.close(fd)
        for claim in c.claims:
            release_claim(claim)
        self.compaction = None

    def pending(self) -> bool:
        """Whether a dead run's recovery or `end` line is still pending: then
        this run does not end cleanly, so a later run recovers it together
        with the dead run (review P7R5-4)."""
        return bool(self.unclaimed or self.unended or self.claims)

    def shutdown(self) -> None:
        """Waits for the compaction child (it holds the rule locks); gives
        up the claims still held (dead runs whose `end` failed)."""
        for c in list(self.claims.values()):
            self._release(c)
        self.claims.clear()
        self.compaction_started(COMPACTION_WAIT_S)
        if self.compaction_thread is not None and self.compaction_thread.is_alive():
            # Still claiming after the wait (a slow MDS): it takes no more
            # claims, releases what it took and starts no child (P7R5-6).
            self.compaction_stop.set()
            self.compaction_started(60)
        if self.compaction is not None:
            self._finish_compaction(self.compaction, timeout=COMPACTION_WAIT_S)


def _test_hold(run_id: RunId) -> None:
    """Test hook ``SLS_TEST_RECOVERY_HOLD=<dir>``: after the adopted lines,
    before the dead runs are marked as recovered, creates
    ``<dir>/held-<run-id>`` and waits until ``<dir>/release`` exists (at
    most 300 s)."""
    directory = os.environ.get("SLS_TEST_RECOVERY_HOLD")
    if not directory:
        return
    Path(directory, f"held-{run_id}").touch()
    deadline = time.monotonic() + 300
    while not Path(directory, "release").exists() and time.monotonic() < deadline:
        time.sleep(0.05)


__all__ = [
    "Act",
    "ClaimFile",
    "Identity",
    "Orphan",
    "OrphanSuccess",
    "ProcessState",
    "Recovery",
    "RunView",
    "WorkerRef",
    "acquire_claim",
    "classify",
    "match_key",
    "parse_index",
    "process_state",
    "reusable",
    "worker_refs",
]
