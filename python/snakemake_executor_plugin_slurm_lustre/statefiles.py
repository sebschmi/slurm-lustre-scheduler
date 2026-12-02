"""The plugin's files: the write side of plan §2 and §5.3 (S19).

Layout under the state dir (``<workdir>/.snakemake/slurm-lustre/``)::

    runs/active.jsonl                  start/end lines, never compacted
    runs/<run-id>.jsonl                the run index, flock-held by its run
    runs/<run-id>/<seq>.tasks.json     per-task paths, command hash, identity
    workers/<run-id>/<seq>/            batch.json, manifest.jsonl, <worker name>.out,
                                       output.out|err, tasks/, tmp/
    history/<rule>/<run-id>.jsonl      history records of this run
    history/<rule>/.first-seen.<hash>  first-seen time of a code version

No directory is ever listed: every name comes from the run's own state.
Recovery (reading other runs) is in :mod:`.recovery` (P7).
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import os
import socket
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .formats import (
    ActiveLine,
    HistoryRecord,
    RunId,
    RunIndexHeader,
    RunIndexLine,
    WorkerName,
    _Record,
    append_line,
    to_canonical,
)

Liveness = Literal["flock", "heartbeat"]

#: The heartbeat interval in heartbeat mode (plan §1.1).
HEARTBEAT_INTERVAL_S = 300.0

# Test hooks (e2e tests of recovery, P7; documented in docs/recovery.md):
# SLS_TEST_HOSTNAME pretends another host name (a "foreign" run on the same
# machine), SLS_TEST_LIVENESS forces the liveness mode, and
# SLS_TEST_HEARTBEAT_S shortens the heartbeat interval.


def hostname() -> str:
    """The host name recorded in run index headers and claims."""
    return os.environ.get("SLS_TEST_HOSTNAME") or socket.gethostname() or "unknown"


def heartbeat_interval() -> float:
    value = os.environ.get("SLS_TEST_HEARTBEAT_S")
    return float(value) if value else HEARTBEAT_INTERVAL_S


class IndexWriteError(OSError):
    """A failed write to the run index: fatal for submission (T12)."""


@dataclass(frozen=True)
class StateDir:
    root: Path

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def active(self) -> Path:
        return self.runs / "active.jsonl"

    def run_index(self, run_id: str) -> Path:
        return self.runs / f"{run_id}.jsonl"

    def run_tasks_dir(self, run_id: str) -> Path:
        return self.runs / run_id

    def tasks_json(self, run_id: str, seq: int) -> Path:
        return self.run_tasks_dir(run_id) / f"{seq}.tasks.json"

    def run_workers_dir(self, run_id: str) -> Path:
        return self.root / "workers" / run_id

    def worker_dir(self, run_id: str, seq: int) -> Path:
        return self.run_workers_dir(run_id) / str(seq)

    def history_dir(self, rule: str) -> Path:
        return self.root / "history" / rule


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_document(path: Path, record: _Record, *, exclusive: bool = True) -> None:
    """Writes one JSON document (canonical text and a newline) and fsyncs it.
    With ``exclusive`` the file must not exist yet."""
    data = (to_canonical(record) + "\n").encode()
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if exclusive else os.O_TRUNC)
    fd = os.open(path, flags, 0o644)
    try:
        written = os.write(fd, data)
        if written != len(data):
            raise OSError(errno.EIO, f"short write to {path}")
        os.fsync(fd)
    finally:
        os.close(fd)


def append_and_sync(path: Path, record: _Record) -> None:
    """Appends one line to a shared JSONL file (one write), then fsyncs."""
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        append_line(fd, record)
        os.fsync(fd)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Process identity and the liveness mode.


def boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
    except OSError:
        return None


def pid_start_ticks(pid: int) -> int:
    """Field 22 of /proc/<pid>/stat (start time in clock ticks)."""
    data = Path(f"/proc/{pid}/stat").read_text()
    rest = data[data.rindex(")") + 2 :].split()
    return int(rest[19])


def _unescape_mount(path: str) -> str:
    return (
        path.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def mount_options(path: Path, mounts_text: str | None = None) -> tuple[str, set[str]]:
    """The file system type and mount options of the mount holding ``path``
    (longest matching mount point in /proc/mounts)."""
    if mounts_text is None:
        try:
            mounts_text = Path("/proc/mounts").read_text()
        except OSError:
            return "", set()
    # The real path: a symlinked state dir lives on its target's mount.
    target = os.path.realpath(path)
    best: tuple[int, str, set[str]] = (-1, "", set())
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        point = _unescape_mount(parts[1])
        inside = target == point or target.startswith(point.rstrip("/") + "/")
        if inside and len(point) > best[0]:
            best = (len(point), parts[2], set(parts[3].split(",")))
    return best[1], best[2]


#: Local file systems: flock is coherent because only this node uses them.
LOCAL_FILESYSTEMS = frozenset(
    {
        "ext2",
        "ext3",
        "ext4",
        "xfs",
        "btrfs",
        "zfs",
        "f2fs",
        "jfs",
        "reiserfs",
        "bcachefs",
        "tmpfs",
        "ramfs",
        "overlay",
    }
)


def flock_is_coherent(fstype: str, options: set[str]) -> bool:
    """Whether ``flock`` locks are seen by every node: Lustre mounted with
    ``flock`` (not ``localflock``) and local file systems. Everything else
    (NFS, GPFS, unknown types) counts as not coherent, so the run uses the
    heartbeat (plan §1.1; #17 B10)."""
    if fstype == "lustre":
        return "flock" in options and "localflock" not in options
    return fstype in LOCAL_FILESYSTEMS


def liveness_mode(
    path: Path, flock_works: bool, mounts_text: str | None = None
) -> Liveness:
    forced = os.environ.get("SLS_TEST_LIVENESS")
    if forced in ("flock", "heartbeat"):
        return forced  # type: ignore[return-value]
    fstype, options = mount_options(path, mounts_text)
    if flock_works and flock_is_coherent(fstype, options):
        return "flock"
    return "heartbeat"


# ---------------------------------------------------------------------------
# The run index (plan §1.1 start-up order T5, index writes T12).


class RunIndex:
    """``runs/<run-id>.jsonl`` of this run, flock-held for the run's life.

    Every event is one ``write()`` and an fsync. Writes are serialized with
    a lock, because the heartbeat thread (heartbeat mode only) also appends.
    """

    def __init__(
        self, path: Path, fd: int, liveness: Liveness, flock_errno: int | None = None
    ) -> None:
        self.path = path
        self.fd = fd
        self.liveness = liveness
        #: The errno of this run's own flock attempt, if it failed: the
        #: state dir's "no flock" (P7 review P7R4-3).
        self.flock_errno = flock_errno
        self._lock = threading.Lock()
        self.failed: OSError | None = None

    @classmethod
    def create(
        cls,
        state: StateDir,
        run_id: RunId,
        *,
        plugin_version: str,
        snakemake_version: str,
        now: Callable[[], float] = time.time,
        mounts_text: str | None = None,
    ) -> RunIndex:
        state.runs.mkdir(parents=True, exist_ok=True)
        path = state.run_index(run_id)
        # 1. create with O_EXCL; 2. flock for the run's life.
        fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                flock_works = True
                flock_errno = None
            except OSError as e:
                flock_works = False
                flock_errno = e.errno
            liveness = liveness_mode(state.root, flock_works, mounts_text)
            pid = os.getpid()
            header = RunIndexHeader(
                run_id=run_id,
                host=hostname(),
                boot_id=boot_id(),
                pid=pid,
                pid_start_ticks=pid_start_ticks(pid),
                started_at=now(),
                plugin_version=plugin_version,
                snakemake_version=snakemake_version,
                liveness=liveness,
            )
            # 3. the header, fsynced.
            append_line(fd, header)
            os.fsync(fd)
            fsync_dir(state.runs)
        except BaseException:
            os.close(fd)
            raise
        index = cls(path, fd, liveness, flock_errno)
        index.header = header
        # 4. only then: start in active.jsonl.
        append_and_sync(
            state.active, ActiveLine(event="start", run_id=run_id, at=header.started_at)
        )
        return index

    header: RunIndexHeader

    def append(self, line: RunIndexLine) -> None:
        """Appends and fsyncs one event; raises IndexWriteError on failure
        (and every later call fails too)."""
        with self._lock:
            if self.failed is not None:
                raise IndexWriteError(
                    self.failed.errno or errno.EIO,
                    f"the run index failed earlier: {self.failed}",
                )
            try:
                append_line(self.fd, line)
                os.fsync(self.fd)
            except OSError as e:
                self.failed = e
                raise IndexWriteError(
                    e.errno or errno.EIO, f"cannot write the run index: {e}"
                ) from e

    def close(self) -> None:
        """Releases the flock (closing the fd)."""
        with self._lock, contextlib.suppress(OSError):
            os.close(self.fd)
        self.fd = -1


class Heartbeat:
    """Heartbeat mode only: an ``alive`` line every 5 min from its own
    timer thread, never from the status cycle (plan §1.1)."""

    def __init__(
        self,
        write: Callable[[], None],
        interval: float | None = None,
    ) -> None:
        self._write = write
        self._interval = heartbeat_interval() if interval is None else interval
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="slurm-lustre-heartbeat", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            with contextlib.suppress(OSError):
                self._write()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Worker directories: tombstones and retention (plan §1.1 V1, §2).

BATCH = "batch.json"
ABANDONED = "batch.abandoned"
MANIFEST = "manifest.jsonl"


def tombstone(worker_dir: Path) -> None:
    """Renames ``batch.json`` to ``batch.abandoned`` and fsyncs the dir.
    Idempotent: ENOENT with ``batch.abandoned`` present counts as done."""
    try:
        os.rename(worker_dir / BATCH, worker_dir / ABANDONED)
    except FileNotFoundError:
        if not (worker_dir / ABANDONED).exists():
            raise
    fsync_dir(worker_dir)


def untombstone(worker_dir: Path) -> None:
    """Renames ``batch.abandoned`` back (the job exists after all)."""
    try:
        os.rename(worker_dir / ABANDONED, worker_dir / BATCH)
    except FileNotFoundError:
        if not (worker_dir / BATCH).exists():
            raise
    fsync_dir(worker_dir)


@dataclass
class RemovalResult:
    kept_dirs: list[Path]
    kept_files: list[Path]


def remove_known(files: Iterable[Path], dirs: Iterable[Path]) -> RemovalResult:
    """Unlinks the known files (ENOENT is fine), then rmdirs the known dirs
    (deepest first). Never raises (#17 R2-3): a file or dir that cannot be
    removed (EIO, ESTALE, EACCES, not empty) stays and is reported. Never
    lists a directory."""
    kept_files = []
    for path in files:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            kept_files.append(path)
    kept = []
    for path in sorted(set(dirs), key=lambda p: len(p.parts), reverse=True):
        try:
            os.rmdir(path)
        except FileNotFoundError:
            pass
        except OSError:
            kept.append(path)
    return RemovalResult(kept, kept_files)


# ---------------------------------------------------------------------------
# History appends (plan §5.3 write side) and version identity (§5.2).


class HistoryWriter:
    """Appends records to ``history/<rule>/<run-id>.jsonl``, one write per
    line; ``flush`` fsyncs the files written since the last flush."""

    def __init__(self, state: StateDir, run_id: RunId) -> None:
        self.state = state
        self.run_id = run_id
        self._fds: dict[str, int] = {}
        self._dirty: set[str] = set()

    def append(self, record: HistoryRecord) -> None:
        fd = self._fds.get(record.rule)
        if fd is None:
            directory = self.state.history_dir(record.rule)
            directory.mkdir(parents=True, exist_ok=True)
            fd = os.open(
                directory / f"{self.run_id}.jsonl",
                os.O_RDWR | os.O_APPEND | os.O_CREAT,
                0o644,
            )
            self._fds[record.rule] = fd
        append_line(fd, record)
        self._dirty.add(record.rule)

    def flush(self) -> None:
        for rule in self._dirty:
            os.fsync(self._fds[rule])
        self._dirty.clear()

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.flush()
        for fd in self._fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)
        self._fds.clear()


class FirstSeen:
    """The first-seen time of a (rule, version hash), shared by all runs in
    the state dir: ``history/<rule>/.first-seen.<hash>`` holds the Unix time,
    created with O_EXCL by the first run that sees the version [plan
    choice: §5.1 orders versions by first-seen time]."""

    def __init__(self, state: StateDir, now: Callable[[], float] = time.time) -> None:
        self.state = state
        self.now = now
        self._cache: dict[tuple[str, str], float] = {}

    def get(self, rule: str, version_hash: str) -> float:
        key = (rule, version_hash)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        directory = self.state.history_dir(rule)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f".first-seen.{version_hash}"
        value = self.now()
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            value = self._read(path, value)
        else:
            try:
                os.write(fd, f"{value!r}\n".encode())
                os.fsync(fd)
            finally:
                os.close(fd)
        self._cache[key] = value
        return value

    @staticmethod
    def _read(path: Path, default: float) -> float:
        # A concurrent creator may not have written yet: retry briefly.
        for _ in range(20):
            try:
                text = path.read_text().strip()
                if text:
                    return float(text)
            except (OSError, ValueError):
                pass
            time.sleep(0.01)
        return default


class FileHashCache:
    """SHA-256 of file contents, cached by (path, size, mtime) (plan §5.2)."""

    def __init__(self) -> None:
        self._cache: dict[str, tuple[int, int, str]] = {}

    def digest(self, path: str) -> str:
        st = os.stat(path)
        cached = self._cache.get(path)
        if (
            cached is not None
            and cached[0] == st.st_size
            and cached[1] == st.st_mtime_ns
        ):
            return cached[2]
        h = hashlib.sha256()
        if os.path.isdir(path):
            h.update(b"directory:" + path.encode())
        else:
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        digest = h.hexdigest()
        self._cache[path] = (st.st_size, st.st_mtime_ns, digest)
        return digest


def worker_name(run_id: RunId, seq: int) -> WorkerName:
    return WorkerName.make(run_id, seq)
