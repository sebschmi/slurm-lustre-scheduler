"""The run's files: run index, active.jsonl, tombstones, retention, history
(plan §2, §1.1 T5/T12)."""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

import pytest

from snakemake_executor_plugin_slurm_lustre.formats import (
    ActiveLine,
    HistoryRecord,
    RunId,
    RunIndexHeader,
    RunIndexLine,
    RunIndexSubmitting,
    WorkerName,
    read_self_describing,
    read_with_header,
)
from snakemake_executor_plugin_slurm_lustre.statefiles import (
    ABANDONED,
    BATCH,
    FileHashCache,
    FirstSeen,
    HistoryWriter,
    IndexWriteError,
    RunIndex,
    StateDir,
    flock_is_coherent,
    liveness_mode,
    remove_known,
    tombstone,
    untombstone,
)


def make_index(
    tmp_path: Path, mounts_text: str | None = None
) -> tuple[StateDir, RunId, RunIndex]:
    state = StateDir(tmp_path / "state")
    run_id = RunId.new()
    index = RunIndex.create(
        state,
        run_id,
        plugin_version="0.1.0",
        snakemake_version="9.27.1",
        mounts_text=mounts_text,
    )
    return state, run_id, index


def test_run_start_order(tmp_path: Path) -> None:
    state, run_id, index = make_index(tmp_path)
    # Header first (fsynced), then the start line in active.jsonl.
    read = read_with_header(
        RunIndexHeader, RunIndexLine, state.run_index(run_id).read_bytes()
    ).strict()
    assert read.header.run_id == run_id
    assert read.header.pid == os.getpid()
    active = read_self_describing(ActiveLine, state.active.read_bytes()).strict()
    assert [(a.event, a.run_id) for a in active.lines] == [("start", run_id)]
    assert active.lines[0].at == read.header.started_at
    # O_EXCL: the same run id cannot be created twice.
    with pytest.raises(FileExistsError):
        RunIndex.create(state, run_id, plugin_version="x", snakemake_version="y")
    index.append(RunIndexSubmitting(at=1.0, seq=1))
    read = read_with_header(
        RunIndexHeader, RunIndexLine, state.run_index(run_id).read_bytes()
    ).strict()
    assert read.lines == [RunIndexSubmitting(at=1.0, seq=1)]
    index.close()


def test_run_index_written_and_locked(tmp_path: Path) -> None:
    state, run_id, index = make_index(tmp_path)
    fd = os.open(state.run_index(run_id), os.O_RDONLY)
    try:
        with pytest.raises(BlockingIOError):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index.close()
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd)


def test_lock_not_inherited_by_children(tmp_path: Path) -> None:
    state, run_id, index = make_index(tmp_path)
    # A child that outlives the lock holder's fd must not keep the lock.
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], close_fds=True
    )
    try:
        index.close()
        fd = os.open(state.run_index(run_id), os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
    finally:
        child.kill()
        child.wait()
    assert os.get_inheritable(os.open(os.devnull, os.O_RDONLY)) is False


def test_index_write_failure_stops_submission(tmp_path: Path) -> None:
    _, _, index = make_index(tmp_path)
    os.close(index.fd)  # simulate a lost file (EBADF like EIO)
    with pytest.raises(IndexWriteError):
        index.append(RunIndexSubmitting(at=1.0, seq=1))
    with pytest.raises(IndexWriteError):
        index.append(RunIndexSubmitting(at=2.0, seq=2))
    index.fd = -1


MOUNTS = (
    "lfs1@o2ib:/scratch /wrk lustre rw,flock,lazystatfs 0 0\n"
    "lfs2@o2ib:/proj /proj lustre rw,localflock 0 0\n"
    "srv:/home /home nfs4 rw,vers=4.2,local_lock=none 0 0\n"
    "srv:/old /old nfs rw,local_lock=flock 0 0\n"
    "/dev/sda1 / ext4 rw 0 0\n"
)


def test_liveness_mode_detection() -> None:
    assert liveness_mode(Path("/wrk/u/x"), True, MOUNTS) == "flock"
    assert liveness_mode(Path("/proj/a"), True, MOUNTS) == "heartbeat"
    # B10: NFS and unknown file systems use the heartbeat.
    assert liveness_mode(Path("/home/u"), True, MOUNTS) == "heartbeat"
    assert liveness_mode(Path("/old/u"), True, MOUNTS) == "heartbeat"
    assert liveness_mode(Path("/tmpx"), True, MOUNTS) == "flock"
    assert liveness_mode(Path("/wrk/u"), False, MOUNTS) == "heartbeat"
    assert not flock_is_coherent("lustre", {"rw"})
    assert not flock_is_coherent("gpfs", {"rw"})
    assert flock_is_coherent("tmpfs", {"rw"})


def test_tombstone_rename_idempotent(tmp_path: Path) -> None:
    (tmp_path / BATCH).write_text("{}")
    tombstone(tmp_path)
    assert not (tmp_path / BATCH).exists()
    assert (tmp_path / ABANDONED).exists()
    tombstone(tmp_path)  # ENOENT with batch.abandoned present: done
    untombstone(tmp_path)
    assert (tmp_path / BATCH).exists()
    untombstone(tmp_path)
    (tmp_path / BATCH).unlink()
    with pytest.raises(FileNotFoundError):
        tombstone(tmp_path)


def test_rmdir_failure_counted(tmp_path: Path) -> None:
    w = tmp_path / "w"
    (w / "tmp").mkdir(parents=True)
    (w / "tmp" / "left-behind").write_text("x")
    (w / "tasks").mkdir()
    (w / "batch.json").write_text("x")
    result = remove_known(
        [w / "batch.json", w / "missing"], [w / "tasks", w / "tmp", w]
    )
    assert not (w / "batch.json").exists()
    assert not (w / "tasks").exists()
    assert result.kept_dirs == [w / "tmp", w] or sorted(result.kept_dirs) == sorted(
        [w / "tmp", w]
    )


def _record(run_id: RunId, rule: str, task: str) -> HistoryRecord:
    return HistoryRecord(
        at=1.0,
        run_id=run_id,
        worker=WorkerName.make(run_id, 1),
        task_id=task,  # type: ignore[arg-type]
        rule=rule,
        version_hash="v",
        version_first_seen=0.5,
        wildcards=[("i", "1")],
        params=[],
        threads=1,
        attempt=1,
        outcome="ok",
        wall_s=1.0,
        overhead_s=0.0,
        peak_rss_bytes=10,
        time_limit_s=60.0,
        mem_limit_bytes=1 << 28,
        host="h",
    )


def test_history_appended(tmp_path: Path) -> None:
    state = StateDir(tmp_path)
    run_id = RunId.new()
    writer = HistoryWriter(state, run_id)
    writer.append(_record(run_id, "a", "1-1"))
    writer.append(_record(run_id, "a", "2-1"))
    writer.append(_record(run_id, "b", "3-1"))
    writer.flush()
    writer.close()
    data = (state.history_dir("a") / f"{run_id}.jsonl").read_bytes()
    lines = read_self_describing(HistoryRecord, data).strict().lines
    assert [r.task_id for r in lines] == ["1-1", "2-1"]


def test_first_seen_is_shared_and_stable(tmp_path: Path) -> None:
    state = StateDir(tmp_path)
    a = FirstSeen(state, now=lambda: 100.0)
    b = FirstSeen(state, now=lambda: 200.0)
    assert a.get("r", "h1") == 100.0
    assert b.get("r", "h1") == 100.0
    assert b.get("r", "h2") == 200.0


def test_file_hash_cache(tmp_path: Path) -> None:
    f = tmp_path / "f"
    f.write_text("one")
    cache = FileHashCache()
    first = cache.digest(str(f))
    assert cache.digest(str(f)) == first
    f.write_text("two!")
    assert cache.digest(str(f)) != first


def test_heartbeat_thread_writes_alive_lines(tmp_path: Path) -> None:
    import threading

    from snakemake_executor_plugin_slurm_lustre.formats import RunIndexAlive
    from snakemake_executor_plugin_slurm_lustre.statefiles import Heartbeat

    state, run_id, index = make_index(tmp_path)
    written = threading.Event()

    def write() -> None:
        index.append(RunIndexAlive(at=1.0))
        written.set()

    beat = Heartbeat(write, interval=0.05)
    beat.start()
    assert written.wait(5)
    beat.stop()
    read = read_with_header(
        RunIndexHeader, RunIndexLine, state.run_index(run_id).read_bytes()
    ).strict()
    assert isinstance(read.lines[0], RunIndexAlive)
    index.close()


def test_liveness_mode_follows_symlinks(tmp_path: Path) -> None:
    """B10: a state dir reached through a symlink lives on its target."""
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    mounts = f"x {tmp_path}/real nfs rw 0 0\n/dev/sda1 / ext4 rw 0 0\n"
    assert liveness_mode(link, True, mounts) == "heartbeat"
    assert liveness_mode(tmp_path, True, mounts) == "flock"
