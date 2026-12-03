"""Recovery of dead runs (plan §2, P7): liveness and claims, the worker
case order, orphan adoption and collection, the orphan match map, the
write order and history compaction. Engines are driven cycle by cycle
with a fake host, a scripted Slurm and the real plan --serve (as in
test_core.py); a "dead" run is an engine whose index was closed without
``ended``/``end`` and whose header names a process that no longer exists.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from snakemake_executor_plugin_slurm_lustre import recovery, statefiles
from snakemake_executor_plugin_slurm_lustre.formats import (
    ActiveLine,
    Claim,
    HistoryCompacted,
    HistoryRecord,
    RunId,
    RunIndexAdopted,
    RunIndexCollected,
    RunIndexEnded,
    RunIndexHeader,
    RunIndexLine,
    RunIndexSubmitted,
    RunIndexSubmitting,
    SlurmJobId,
    WorkerName,
    parse_document,
    read_self_describing,
    read_with_header,
    to_canonical,
    to_line,
)
from snakemake_executor_plugin_slurm_lustre.recovery import (
    Act,
    Identity,
    OrphanSuccess,
    ProcessState,
    RunView,
    WorkerRef,
    acquire_claim,
    classify,
    match_key,
    process_state,
    release_claim,
    reusable,
    worker_refs,
)
from snakemake_executor_plugin_slurm_lustre.slurm import CmdResult, QueueRow, SlurmCli
from test_core import Cluster, Rig, jobs
from test_taskbuild import IOFile, Job

# ---------------------------------------------------------------------------
# A Slurm that also answers the existence check.


class Slurm(Cluster):
    """squeue (default listing and ``-t all``) and sacct ``--name``; a job
    in state DONE has ended (COMPLETED in ``-t all`` and sacct)."""

    def __init__(self) -> None:
        super().__init__()
        self.acct = True
        #: Names whose squeue line comes out garbled.
        self.garble: set[str] = set()

    def __call__(
        self, argv: Sequence[str], stdin: str | None, timeout: float
    ) -> CmdResult:
        argv = tuple(argv)
        if argv[0] in self.fail:
            self.calls.append(argv)
            return CmdResult(argv, 1, "", f"{argv[0]}: error")
        if argv[0] == "squeue" and "-t" in argv:
            self.calls.append(argv)
            names = next(a for a in argv if a.startswith("--name=")).split("=")[1]
            rows = [
                f"{i}|{'COMPLETED' if j['state'] == 'DONE' else j['state']}|{j['name']}"
                for i, j in self.jobs.items()
                if j["name"] in names.split(",")
            ]
            return CmdResult(argv, 0, "\n".join(rows) + "\n", "")
        if argv[0] == "sacct" and any(a.startswith("--name=") for a in argv):
            self.calls.append(argv)
            names = next(a for a in argv if a.startswith("--name=")).split("=")[1]
            rows = [
                f"{i}|{j['name']}|{'COMPLETED' if j['state'] == 'DONE' else 'RUNNING'}"
                "|0:0"
                for i, j in self.jobs.items()
                if j["name"] in names.split(",") and self.acct
            ]
            return CmdResult(argv, 0, "\n".join(rows) + "\n", "")
        result = super().__call__(argv, stdin, timeout)
        if argv[0] == "squeue" and self.garble:
            lines = [
                ln
                for ln in result.stdout.splitlines()
                if not any(ln.endswith(f"|{n}") for n in self.garble)
            ]
            lines += [f"garbled|{n}" for n in sorted(self.garble)]
            result = CmdResult(argv, 0, "\n".join(lines) + "\n", "")
        return result

    def add(self, name: str, state: str = "RUNNING") -> str:
        job_id = str(self.next_id)
        self.next_id += 1
        self.jobs[job_id] = {"name": name, "state": state, "reason": "None"}
        return job_id

    def scancels(self) -> list[tuple[str, ...]]:
        return [c for c in self.calls if c[0] == "scancel"]


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def rig(tmp_path: Path, slurm: Slurm | None = None, **settings: Any) -> Rig:
    r = Rig(tmp_path, **settings)
    r.cluster = slurm or Slurm()
    r.engine.slurm = SlurmCli(5, r.cluster)
    return r


def die(r: Rig, *, pid: int | None = None, host: str | None = None) -> None:
    """The main process of ``r`` dies: no ``ended``, no ``end``; its index
    lock goes away; its header names a process that is gone."""
    e = r.engine
    if e.plan is not None:
        e.plan.kill()
        e.plan = None
    if e.history is not None:
        e.history.close()
    if e.heartbeat is not None:
        e.heartbeat.stop()
    assert e.index is not None
    e.index.close()
    path = e.state.run_index(e.run_id)
    data = path.read_bytes()
    first, rest = data.split(b"\n", 1)
    header = parse_document(RunIndexHeader, first.decode())
    changes: dict[str, Any] = {"pid": pid if pid is not None else dead_pid()}
    if host is not None:
        changes["host"] = host
    import dataclasses

    header = dataclasses.replace(header, **changes)
    path.write_bytes(to_line(header) + rest)


def index_events(state: statefiles.StateDir, run_id: str) -> list[RunIndexLine]:
    read = read_with_header(
        RunIndexHeader, RunIndexLine, state.run_index(run_id).read_bytes()
    )
    return list(read.lines)


def active(state: statefiles.StateDir) -> list[ActiveLine]:
    return list(read_self_describing(ActiveLine, state.active.read_bytes()).lines)


def ended_runs(state: statefiles.StateDir) -> list[str]:
    return [str(line.run_id) for line in active(state) if line.event == "end"]


@pytest.fixture
def rigs(tmp_path: Path) -> Iterator[list[Rig]]:
    made: list[Rig] = []
    yield made
    for r in made:
        if r.engine.plan is not None:
            r.engine.plan.kill()
        if r.engine.index is not None and r.engine.index.fd >= 0:
            r.engine.index.close()


def first_run_with_worker(
    tmp_path: Path, rigs: list[Rig], n: int = 2, state: str = "RUNNING"
) -> tuple[Rig, Path]:
    """Run A submits one worker with ``n`` jobs and dies."""
    a = rig(tmp_path)
    rigs.append(a)
    a.engine.start()
    a.submit(*jobs(n))
    a.cycle()
    a.cycle()
    (worker,) = a.worker_dirs()
    for job in a.cluster.jobs.values():
        job["state"] = state
    return a, worker


def second_run(tmp_path: Path, rigs: list[Rig], a: Rig, **settings: Any) -> Rig:
    assert isinstance(a.cluster, Slurm)
    b = rig(tmp_path, a.cluster, **settings)
    b.now = a.now + 100
    rigs.append(b)
    return b


def slurm_of(r: Rig) -> Slurm:
    assert isinstance(r.cluster, Slurm)
    return r.cluster


def sbatch_count(r: Rig) -> int:
    return len([c for c in r.cluster.calls if c[0] == "sbatch"])


def make_outputs(r: Rig, n: int) -> None:
    for i in range(n):
        path = r.tmp / f"wf/res/{i}/out.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{i}\n")


# ---------------------------------------------------------------------------
# Pure decisions.


def test_process_state() -> None:
    me = Identity.me()
    assert process_state(me, me) is ProcessState.ALIVE
    gone = Identity(me.host, me.boot_id, dead_pid(), 1)
    assert process_state(gone, me) is ProcessState.DEAD
    reused = Identity(me.host, me.boot_id, me.pid, me.pid_start_ticks + 1)
    assert process_state(reused, me) is ProcessState.DEAD
    rebooted = Identity(me.host, "other-boot", me.pid, me.pid_start_ticks)
    if me.boot_id is not None:
        assert process_state(rebooted, me) is ProcessState.DEAD
    foreign = Identity("elsewhere", None, me.pid, me.pid_start_ticks)
    assert process_state(foreign, me) is ProcessState.UNKNOWN


def test_recovery_case_order() -> None:
    """V2: collected → abandoned → no id → has id (W1)."""
    run = RunId.from_parts(1_800_000_000, 1)
    live = [QueueRow("5", "x", "RUNNING")]
    cg = [QueueRow("5", "x", "COMPLETING")]
    suspended = [QueueRow("5", "x", "SUSPENDED")]
    done = [QueueRow("5", "x", "COMPLETED")]
    table = [
        (WorkerRef(run, 1, "collected", "5"), live, Act.SKIP),
        (WorkerRef(run, 1, "abandoned", None), live, Act.SKIP_SCANCEL),
        (WorkerRef(run, 1, "abandoned", "5"), None, Act.SKIP_SCANCEL),
        (WorkerRef(run, 1, "submitting", None), live, Act.CHECK),
        (WorkerRef(run, 1, "submitting", None), None, Act.CHECK),
        (WorkerRef(run, 1, "submitted", "5"), live, Act.ADOPT),
        (WorkerRef(run, 1, "submitted", "5"), cg, Act.ADOPT),
        (WorkerRef(run, 1, "submitted", "5"), suspended, Act.ADOPT),
        (WorkerRef(run, 1, "submitted", "5"), done, Act.COLLECT),
        (WorkerRef(run, 1, "submitted", "5"), [], Act.COLLECT),
        (WorkerRef(run, 1, "submitted", "5"), None, Act.INCONCLUSIVE),
    ]
    for ref, rows, expected in table:
        assert classify(ref, rows) is expected, (ref, rows)


def test_workers_deduplicated_by_run_and_seq() -> None:
    """Step 3: all workers of the dead runs, including the ones they
    adopted, merged by (run, seq); the most advanced state wins."""
    a = RunId.from_parts(1_800_000_000, 1)
    b = RunId.from_parts(1_800_000_100, 2)
    view_a = RunView(
        a,
        None,
        [
            RunIndexSubmitting(at=1, seq=1),
            RunIndexSubmitted(at=1, seq=1, slurm_job_id=SlurmJobId("11")),
            RunIndexSubmitting(at=1, seq=2),
            RunIndexSubmitting(at=1, seq=3),
            RunIndexCollected(at=2, seq=3),
        ],
        2,
    )
    view_b = RunView(
        b,
        None,
        [
            RunIndexAdopted(at=3, run_id=a, seq=1, slurm_job_id=SlurmJobId("11")),
            RunIndexAdopted(at=3, run_id=a, seq=2),
            RunIndexCollected(at=4, seq=1, run_id=a),
            RunIndexSubmitting(at=4, seq=1),
            RunIndexSubmitted(at=4, seq=2, slurm_job_id=SlurmJobId("22"), run_id=a),
        ],
        4,
    )
    refs = worker_refs([view_a, view_b])
    assert {k: (r.state, r.job_id) for k, r in refs.items()} == {
        (str(a), 1): ("collected", "11"),
        (str(a), 2): ("submitted", "22"),
        (str(a), 3): ("collected", None),
        (str(b), 1): ("submitting", None),
    }


def test_orphan_reuse_conditions(tmp_path: Path) -> None:
    """R4: the orphan started after every input's mtime; every output
    exists."""
    inp = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    inp.write_text("x")
    out.write_text("y")
    mtime = inp.stat().st_mtime
    run = RunId.from_parts(1_800_000_000, 1)
    hit = OrphanSuccess(run, WorkerName.make(run, 1), "1-1", mtime + 1)
    assert reusable(hit, [str(inp)], [str(out)]) is None
    old = OrphanSuccess(run, WorkerName.make(run, 1), "1-1", mtime - 1)
    assert "newer" in (reusable(old, [str(inp)], [str(out)]) or "")
    assert "missing" in (reusable(hit, [str(tmp_path / "nope")], [str(out)]) or "")
    assert "missing" in (reusable(hit, [str(inp)], [str(tmp_path / "x")]) or "")
    assert match_key(["b", "a"], "h") == match_key(["a", "b"], "h")


def claim_of(claimant: str, pid: int, host: str | None = None) -> Claim:
    me = Identity.me()
    return Claim(
        purpose="recovery",
        target=str(RunId.from_parts(1_800_000_000, 9)),
        claimant=RunId(claimant),
        host=host or me.host,
        boot_id=me.boot_id,
        pid=pid,
        pid_start_ticks=statefiles.pid_start_ticks(pid) if pid == me.pid else 1,
        at=time.time(),
    )


def test_claim_files(tmp_path: Path) -> None:
    """Claim files: created complete (link), the first free n after every
    lower claim was found stale; a live claimant means busy."""
    base = tmp_path / "x.recovering"
    r1 = str(RunId.from_parts(1_800_000_000, 1))
    r2 = str(RunId.from_parts(1_800_000_000, 2))
    me = os.getpid()

    def alive(c: Claim) -> bool:
        return process_state(Identity.of(c), Identity.me()) is ProcessState.ALIVE

    dead = claim_of(r1, dead_pid())
    first = acquire_claim(base, dead, alive)
    assert first == tmp_path / "x.recovering.1"
    # Its claimant is dead: the next claimant takes n = 2.
    second = acquire_claim(base, claim_of(r2, me), alive)
    assert second == tmp_path / "x.recovering.2"
    assert parse_document(Claim, second.read_text().strip()).claimant == r2
    # A live claim: busy.
    r3 = str(RunId.from_parts(1_800_000_000, 3))
    assert acquire_claim(base, claim_of(r3, dead_pid()), alive) is None
    # Our own claim (same run, an earlier attempt) is ours (review P7R3-1).
    assert acquire_claim(base, claim_of(r2, me), alive) == second
    recovery.release_claim(second)
    assert acquire_claim(base, claim_of(r3, me), alive) == second
    # An unreadable claim is live while young, stale when old.
    other = tmp_path / "y.recovering"
    Path(f"{other}.1").write_text("{")
    assert acquire_claim(other, claim_of(r2, me), alive) is None
    old = time.time() - 2 * recovery.UNREADABLE_CLAIM_GRACE_S
    os.utime(f"{other}.1", (old, old))
    assert acquire_claim(other, claim_of(r2, me), alive) == Path(f"{other}.2")
    # No temporary files are left.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "x.recovering.1",
        "x.recovering.2",
        "y.recovering.1",
        "y.recovering.2",
    ]


# ---------------------------------------------------------------------------
# Liveness of candidates (S1, T2, R3).


def test_live_run_is_skipped_even_with_ended_line(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """A flock-mode run whose index lock is held is alive (or being
    recovered): skipped, even if its index has an `ended` line."""
    a, _ = first_run_with_worker(tmp_path, rigs)
    assert a.engine.index is not None
    a.engine.index.append(RunIndexEnded(at=a.now))
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.adopted_names == set()
    assert str(a.engine.run_id) not in ended_runs(b.engine.state)


def test_own_run_and_missing_index_skipped(tmp_path: Path, rigs: list[Rig]) -> None:
    b = rig(tmp_path)
    rigs.append(b)
    ghost = RunId.from_parts(1_700_000_000, 5)
    state = b.engine.state
    state.runs.mkdir(parents=True)
    statefiles.append_and_sync(
        state.active, ActiveLine(event="start", run_id=ghost, at=1.0)
    )
    b.engine.start()
    # The index was opened without O_CREAT.
    assert not state.run_index(ghost).exists()
    assert ended_runs(state) == []


def test_dead_flock_run_adopted(tmp_path: Path, rigs: list[Rig]) -> None:
    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    name = str(WorkerName.make(a.engine.run_id, 1))
    assert b.engine.adopted_names == {name}
    events = index_events(b.engine.state, b.engine.run_id)
    assert isinstance(events[0], RunIndexAdopted)
    assert events[0].slurm_job_id == "100"
    dead = index_events(a.engine.state, a.engine.run_id)
    assert isinstance(dead[-1], RunIndexEnded)
    assert dead[-1].recovered_by == b.engine.run_id
    (end,) = [x for x in active(b.engine.state) if x.event == "end"]
    assert end.run_id == a.engine.run_id
    assert end.by == b.engine.run_id
    assert (worker / "batch.json").exists()
    assert "recovered runs" in b.host.messages("info")


def test_foreign_flock_run(tmp_path: Path, rigs: list[Rig]) -> None:
    """Another host's flock-mode run is judged by the flock alone; the
    coherent flock proves it dead, so even recover_foreign_runs=never
    recovers it (review P7-8: `never` covers only heartbeat mode)."""
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a, pid=os.getpid(), host="elsewhere")
    never = second_run(tmp_path, rigs, a, recover_foreign_runs="never")
    never.engine.start()
    assert len(never.engine.adopted_names) == 1


def test_never_skips_foreign_heartbeat_runs(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLS_TEST_LIVENESS", "heartbeat")
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a, host="elsewhere")
    monkeypatch.delenv("SLS_TEST_LIVENESS")
    never = second_run(tmp_path, rigs, a, recover_foreign_runs="never")
    never.now = a.now + 10_000
    never.engine.start()
    assert never.engine.adopted_names == set()
    b = second_run(tmp_path, rigs, a)
    b.now = a.now + 10_000
    b.engine.start()
    assert len(b.engine.adopted_names) == 1


def test_heartbeat_recoverer_needs_pid_proof_for_flock_runs(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A heartbeat-mode recoverer (no coherent flock) does not recover a
    flock-mode run of another host, unless recover_foreign_runs=always; a
    same-host run with its pid gone is recovered (with a claim file)."""
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a, host="elsewhere")
    monkeypatch.setenv("SLS_TEST_LIVENESS", "heartbeat")
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.adopted_names == set()
    c = second_run(tmp_path, rigs, a, recover_foreign_runs="always")
    c.engine.start()
    assert len(c.engine.adopted_names) == 1
    # The claim file was released.
    assert not (c.engine.state.runs / f"{a.engine.run_id}.recovering.1").exists()


def test_heartbeat_fallback(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3: a heartbeat-mode run of another host is dead once silent for
    more than 15 min (SLS_TEST_FOREIGN_SILENCE_S); before that, a warning."""
    monkeypatch.setenv("SLS_TEST_LIVENESS", "heartbeat")
    a, _ = first_run_with_worker(tmp_path, rigs)
    assert a.engine.index is not None
    assert a.engine.index.liveness == "heartbeat"
    die(a, host="elsewhere")
    monkeypatch.delenv("SLS_TEST_LIVENESS")
    b = second_run(tmp_path, rigs, a)
    b.now = a.now + 600
    b.engine.start()
    assert b.engine.adopted_names == set()
    assert "may still be alive" in b.host.messages("warning")
    c = second_run(tmp_path, rigs, a)
    c.now = a.now + 901
    c.engine.start()
    assert len(c.engine.adopted_names) == 1


def test_heartbeat_same_host_dead_pid(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLS_TEST_LIVENESS", "heartbeat")
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert len(b.engine.adopted_names) == 1


def test_live_claim_of_another_recoverer_means_skip(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """A live `.recovering.<n>` claim (another recoverer, possibly with an
    incoherent flock) makes every recoverer skip the run."""
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    claimant = str(RunId.from_parts(1_800_000_050, 7))
    claim = claim_of(claimant, os.getpid())
    claim = Claim(**{**claim.__dict__, "target": str(a.engine.run_id)})
    base = a.engine.state.runs / f"{a.engine.run_id}.recovering"
    Path(f"{base}.1").write_text(to_canonical(claim) + "\n")
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.adopted_names == set()
    # Its claimant died: stale.
    Path(f"{base}.1").write_text(
        to_canonical(Claim(**{**claim.__dict__, "pid": dead_pid()})) + "\n"
    )
    c = second_run(tmp_path, rigs, a)
    c.engine.start()
    assert len(c.engine.adopted_names) == 1


def test_cancelled_run_recovered(tmp_path: Path, rigs: list[Rig]) -> None:
    """S10: a cancelled run (`cancelled`, `ended`, no `end`) is recovered:
    its cancelled workers are collected, the run gets its `end`."""
    a, _ = first_run_with_worker(tmp_path, rigs)
    a.engine.stop.set()
    a.cycle()
    a.close()
    die(a)  # the cancelled main process has exited
    for job in a.cluster.jobs.values():
        job["state"] = "DONE"
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert str(a.engine.run_id) in ended_runs(b.engine.state)
    events = index_events(b.engine.state, b.engine.run_id)
    assert [type(e).__name__ for e in events] == ["RunIndexCollected"]


# ---------------------------------------------------------------------------
# Workers: adopt, collect, existence check.


def test_finished_orphan_collected_and_matched(tmp_path: Path, rigs: list[Rig]) -> None:
    """A8: a worker that finished after its run died is collected at
    start-up; its jobs, scheduled again by Snakemake, are reported
    successful without running (R4); history records are written and
    queued for plan until it started (T10)."""
    a, worker = first_run_with_worker(tmp_path, rigs)
    a.finish(worker, {"2-1": "error"})
    die(a)
    make_outputs(a, 2)
    b = second_run(tmp_path, rigs, a)
    sent: list[Any] = []
    b.engine.start()
    assert b.engine.recovery is not None
    assert b.engine.recovery.observations == []  # sent after plan started
    del sent
    assert b.engine.adopted_names == set()
    events = index_events(b.engine.state, b.engine.run_id)
    assert [type(e).__name__ for e in events] == ["RunIndexCollected"]
    # The ok task is in the match map; the failed one is not.
    sbatches = sbatch_count(b)
    b.submit(*jobs(2))
    b.cycle()
    # Job 1 is done; job 2 (its orphan task failed) runs again.
    assert b.host.kinds("success") == [1]
    assert sorted(b.host.kinds("submission")) == [1, 2]
    assert sbatch_count(b) == sbatches + 1
    # History: both tasks, with the dead run's id, in this run's file.
    path = b.engine.state.history_dir("r") / f"{b.engine.run_id}.jsonl"
    records = read_self_describing(HistoryRecord, path.read_bytes()).lines
    assert sorted((str(r.run_id), r.outcome) for r in records) == [
        (str(a.engine.run_id), "error"),
        (str(a.engine.run_id), "ok"),
    ]
    # Failed: the worker dir is kept (keep_worker_dirs = failed).
    assert worker.exists()


def test_finished_orphan_cleaned_up(tmp_path: Path, rigs: list[Rig]) -> None:
    a, worker = first_run_with_worker(tmp_path, rigs)
    a.finish(worker, {})
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert not worker.exists()
    assert not b.engine.state.tasks_json(a.engine.run_id, 1).exists()
    assert not b.engine.state.run_workers_dir(a.engine.run_id).exists()


def test_orphan_match_requires_newer_than_inputs(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    a = rig(tmp_path)
    rigs.append(a)
    a.engine.start()
    inp = tmp_path / "wf/in.txt"
    inp.parent.mkdir(parents=True, exist_ok=True)
    inp.write_text("x")
    job = Job(
        jobid=1,
        output=[IOFile("res/0/out.txt")],
        input={"x": IOFile("in.txt")},
        wildcards={"i": "0"},
    )
    a.submit(job)
    a.cycle()
    a.cycle()
    (worker,) = a.worker_dirs()
    a.finish(worker, {})
    die(a)
    make_outputs(a, 1)
    # The input changed after the orphan ran (the fake manifest says it
    # started at a.now - 1).
    future = a.now + 10
    os.utime(inp, (future, future))
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    b.submit(
        Job(
            jobid=1,
            output=[IOFile("res/0/out.txt")],
            input={"x": IOFile("in.txt")},
            wildcards={"i": "0"},
        )
    )
    b.cycle()
    assert b.host.kinds("success") == []
    assert "is newer than the orphan run" in b.host.messages("info")


def test_live_orphan_blocks_and_is_not_rerun(tmp_path: Path, rigs: list[Rig]) -> None:
    """R4: an adopted orphan's tasks block overlapping new jobs; when it
    finishes, the blocked jobs are checked against the match map before
    they are unblocked: not run again."""
    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    sbatches = sbatch_count(b)
    b.submit(*jobs(2))
    b.cycle()
    b.cycle()
    assert b.host.kinds("submission") == []
    assert all(e.blocked for e in b.engine.entries.values())
    a.finish(worker, {})
    make_outputs(a, 2)
    b.cycle()
    assert sorted(b.host.kinds("success")) == [1, 2]
    assert sbatch_count(b) == sbatches
    assert b.engine.adopted_names == set()
    events = index_events(b.engine.state, b.engine.run_id)
    assert [type(e).__name__ for e in events] == [
        "RunIndexAdopted",
        "RunIndexCollected",
    ]
    b.close()
    assert str(b.engine.run_id) in ended_runs(b.engine.state)


def test_failed_live_orphan_unblocks_and_reruns(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    a, worker = first_run_with_worker(tmp_path, rigs, n=1)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    sbatches = sbatch_count(b)
    b.submit(*jobs(1))
    b.cycle()
    a.finish(worker, {"1-1": "error"})
    b.cycle()
    b.cycle()
    assert b.host.kinds("success") == []
    assert sbatch_count(b) == sbatches + 1


def test_unsubmitted_worker_detected(tmp_path: Path, rigs: list[Rig]) -> None:
    """A worker whose run died between `submitting` and sbatch: the
    existence check (tombstone first) finds nothing → never submitted
    (S14): scancel by name, files removed; a job that appears later is
    cancelled at once (U1)."""
    a = rig(tmp_path)
    rigs.append(a)
    a.engine.start()
    a.submit(*jobs(1))
    a.cluster.fail.add("sbatch")
    a.cycle()
    a.cluster.fail.clear()
    die(a)
    name = str(WorkerName.make(a.engine.run_id, 1))
    worker = a.engine.state.worker_dir(a.engine.run_id, 1)
    # A's own existence check found it not found and abandoned it... or not:
    # remove what A wrote after `submitting` to model a kill before sbatch.
    path = a.engine.state.run_index(a.engine.run_id)
    lines = path.read_bytes().split(b"\n")
    keep = [ln for ln in lines if b'"abandoned"' not in ln]
    path.write_bytes(b"\n".join(keep))
    (worker / "batch.abandoned").rename(worker / "batch.json")
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert ("scancel", "--me", f"--name={name}") in slurm_of(b).scancels()
    assert not worker.exists()
    assert b.engine.adopted_names == set()
    # The late job: cancelled by the first poll that lists it.
    late = slurm_of(b).add(name)
    b.cycle()
    assert ("scancel", late) in slurm_of(b).scancels()


def test_inconclusive_check_never_concludes_unsubmitted(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """T13: squeue -t all and sacct fail: the worker is adopted (its tasks
    block), tombstoned, and checked again every poll; only an answering
    check decides."""
    a = rig(tmp_path)
    rigs.append(a)
    a.engine.start()
    a.submit(*jobs(1))
    a.cluster.sbatch_hook = lambda: a.cluster.fail.add("sbatch")
    a.cycle()
    die(a)
    # A died right after `submitting` (before sbatch returned).
    path = a.engine.state.run_index(a.engine.run_id)
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join(ln for ln in lines if b'"submitted"' not in ln))
    a.cluster.fail.clear()
    worker = a.engine.state.worker_dir(a.engine.run_id, 1)
    slurm = a.cluster
    assert isinstance(slurm, Slurm)
    slurm.jobs.clear()
    slurm.fail.update({"sacct"})
    b = second_run(tmp_path, rigs, a)
    real = slurm.__call__

    def failing_all(argv: Sequence[str], stdin: str | None, t: float) -> CmdResult:
        if argv[0] == "squeue" and "-t" in argv:
            return CmdResult(tuple(argv), 1, "", "squeue: error")
        return real(argv, stdin, t)

    b.engine.slurm = SlurmCli(5, failing_all)
    b.engine.start()
    name = str(WorkerName.make(a.engine.run_id, 1))
    assert b.engine.adopted_names == {name}
    assert (worker / "batch.abandoned").exists()
    b.submit(*jobs(1))
    b.cycle()
    b.cycle()
    assert b.host.kinds("submission") == []
    # The check answers: not found → never submitted; the job runs here.
    slurm.fail.clear()
    b.engine.slurm = SlurmCli(5, slurm)
    b.cycle()
    b.cycle()
    assert b.engine.adopted_names == set()
    assert b.host.kinds("submission") == [1]
    assert any(
        type(e).__name__ == "RunIndexAbandoned"
        for e in index_events(b.engine.state, b.engine.run_id)
    )


def test_sbatch_failed_but_job_created(tmp_path: Path, rigs: list[Rig]) -> None:
    """S2 during recovery: no id in the index, but the job exists: the
    batch is renamed back and the worker adopted; then collected."""
    a = rig(tmp_path)
    rigs.append(a)
    a.engine.start()
    a.submit(*jobs(1))
    a.cycle()
    die(a)
    path = a.engine.state.run_index(a.engine.run_id)
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join(ln for ln in lines if b'"submitted"' not in ln))
    worker = a.engine.state.worker_dir(a.engine.run_id, 1)
    for job in a.cluster.jobs.values():
        job["state"] = "RUNNING"
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert (worker / "batch.json").exists()
    assert len(b.engine.adopted_names) == 1
    a.finish(worker, {})
    make_outputs(a, 1)
    b.submit(*jobs(1))
    b.cycle()
    b.cycle()
    assert b.host.kinds("success") == [1]


def test_abandoned_skipped_after_scancel(tmp_path: Path, rigs: list[Rig]) -> None:
    a = rig(tmp_path)
    rigs.append(a)
    a.engine.start()
    a.submit(*jobs(1))
    a.cluster.fail.add("sbatch")
    a.cycle()  # sbatch fails; the existence check finds nothing: abandoned
    a.cluster.fail.clear()
    die(a)
    name = str(WorkerName.make(a.engine.run_id, 1))
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert ("scancel", "--me", f"--name={name}") in slurm_of(b).scancels()
    assert b.engine.adopted_names == set()
    assert not a.engine.state.worker_dir(a.engine.run_id, 1).exists()


def test_squeue_failure_during_recovery_adopts(tmp_path: Path, rigs: list[Rig]) -> None:
    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    a.cluster.fail.add("squeue")
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert len(b.engine.adopted_names) == 1
    assert "squeue failed during recovery" in b.host.messages("warning")
    a.cluster.fail.clear()
    a.finish(worker, {})
    b.cycle()
    assert b.engine.adopted_names == set()


def test_chain_of_dead_runs(tmp_path: Path, rigs: list[Rig]) -> None:
    """A dies; B adopts A's worker and dies; C recovers B and finds A's
    worker through B's `adopted` line."""
    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    die(b)
    c = second_run(tmp_path, rigs, a)
    c.now = b.now + 100
    c.engine.start()
    name = str(WorkerName.make(a.engine.run_id, 1))
    assert c.engine.adopted_names == {name}
    assert str(b.engine.run_id) in ended_runs(c.engine.state)
    a.finish(worker, {})
    c.cycle()
    assert c.engine.adopted_names == set()


def test_recovery_write_order(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """T6: `adopted` (our index, fsynced) → `ended recovered_by` (dead
    index) → `end` (active.jsonl)."""
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    order: list[str] = []
    real_append = statefiles.RunIndex.append
    real_line = getattr(recovery, "append_line")  # noqa: B009
    real_sync = getattr(recovery, "append_and_sync")  # noqa: B009

    def index_append(self: statefiles.RunIndex, line: Any) -> None:
        order.append(f"own:{type(line).__name__}")
        real_append(self, line)

    def line_append(fd: int, line: Any) -> None:
        order.append(f"dead:{type(line).__name__}")
        real_line(fd, line)

    def active_append(path: Path, line: Any) -> None:
        order.append(f"active:{line.event}")
        real_sync(path, line)

    monkeypatch.setattr(statefiles.RunIndex, "append", index_append)
    monkeypatch.setattr(recovery, "append_line", line_append)
    monkeypatch.setattr(recovery, "append_and_sync", active_append)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert order == [
        "own:RunIndexAdopted",
        "dead:RunIndexEnded",
        "active:end",
    ]


def test_claimed_run_ended_meanwhile_is_left_alone(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    real = recovery.Recovery._claim

    def claim_then_end(self: recovery.Recovery, run_id: RunId) -> Any:
        got = real(self, run_id)
        statefiles.append_and_sync(
            self.state.active, ActiveLine(event="end", run_id=run_id, at=1.0)
        )
        return got

    monkeypatch.setattr(recovery.Recovery, "_claim", claim_then_end)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.adopted_names == set()


def test_no_directory_listing_during_recovery(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, worker = first_run_with_worker(tmp_path, rigs)
    a.finish(worker, {})
    die(a)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("directory listing")

    b = second_run(tmp_path, rigs, a)
    monkeypatch.setattr(os, "listdir", forbidden)
    monkeypatch.setattr(os, "scandir", forbidden)
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.compaction_started()
    monkeypatch.undo()
    assert str(a.engine.run_id) in ended_runs(b.engine.state)


# ---------------------------------------------------------------------------
# History compaction (plan §5.3).


def history_record(run: RunId, task: int) -> HistoryRecord:
    return HistoryRecord(
        at=1.0,
        run_id=run,
        worker=WorkerName.make(run, 1),
        task_id=f"{task}-1",  # type: ignore[arg-type]
        rule="r",
        version_hash="v1",
        version_first_seen=1.0,
        wildcards=[],
        params=[],
        threads=1,
        attempt=1,
        outcome="ok",
        wall_s=1.0,
        overhead_s=0.0,
        peak_rss_bytes=1,
        time_limit_s=60.0,
        mem_limit_bytes=1 << 20,
        host="h",
    )


def ended_history(state: statefiles.StateDir) -> RunId:
    old = RunId.from_parts(1_700_000_000, 3)
    state.runs.mkdir(parents=True, exist_ok=True)
    for event in ("start", "end"):
        statefiles.append_and_sync(
            state.active,
            ActiveLine(event=event, run_id=old, at=1.0),
        )
    directory = state.history_dir("r")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{old}.jsonl").write_bytes(
        b"".join(to_line(history_record(old, i)) for i in range(3))
    )
    return old


def test_compaction(tmp_path: Path, rigs: list[Rig]) -> None:
    """R9: at start-up, the ended runs' history files are merged into a
    compacted file named by compacted.json; the run file is unlinked."""
    b = rig(tmp_path)
    rigs.append(b)
    old = ended_history(b.engine.state)
    b.engine.rule_names = ["r", "local_rule", "../x"]
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.shutdown()  # waits for the child
    directory = b.engine.state.history_dir("r")
    pointer = parse_document(
        HistoryCompacted, (directory / "compacted.json").read_text()
    )
    assert pointer.files == [f"compacted-{b.engine.run_id}.jsonl"]
    assert not (directory / f"{old}.jsonl").exists()
    lines = read_self_describing(
        HistoryRecord, (directory / pointer.files[0]).read_bytes()
    ).lines
    assert len(lines) == 3
    assert not b.engine.state.history_dir("local_rule").exists()


def test_compaction_claim(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the holder of the rule's .compacting flock compacts; in
    heartbeat mode it also needs the O_EXCL claim file, released after."""
    b = rig(tmp_path)
    rigs.append(b)
    old = ended_history(b.engine.state)
    directory = b.engine.state.history_dir("r")
    fd = os.open(directory / ".compacting", os.O_RDWR | os.O_CREAT)
    assert recovery.try_flock(fd)
    b.engine.rule_names = ["r"]
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.compaction_started()
    assert b.engine.recovery is not None
    assert b.engine.recovery.compaction is None
    assert (directory / f"{old}.jsonl").exists()
    os.close(fd)
    monkeypatch.setenv("SLS_TEST_LIVENESS", "heartbeat")
    c = rig(tmp_path)
    rigs.append(c)
    c.engine.rule_names = ["r"]
    c.engine.start()
    assert c.engine.recovery is not None
    c.engine.recovery.compaction_started()
    assert c.engine.recovery is not None
    assert c.engine.recovery.compaction is not None
    assert (directory / ".compacting.1").exists()
    c.engine.recovery.shutdown()
    assert not (directory / ".compacting.1").exists()
    assert not (directory / f"{old}.jsonl").exists()


def test_compaction_lock_outlives_main_process(tmp_path: Path, rigs: list[Rig]) -> None:
    """The compaction child inherits the lock: while it runs, the rule is
    locked even if the plugin closed its own fd."""
    b = rig(tmp_path)
    rigs.append(b)
    ended_history(b.engine.state)
    b.engine.rule_names = ["r"]
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.compaction_started()
    assert b.engine.recovery is not None
    c = b.engine.recovery.compaction
    assert c is not None
    assert c.proc.args[1] == "compact"  # type: ignore[index]
    b.engine.recovery.shutdown()
    assert c.proc.returncode == 0


def test_dead_run_stays_open_when_our_index_fails(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """T6: if our `adopted` line cannot be written (Engine._index returns
    False), the dead run is not marked as recovered."""
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)

    def failing(self: Any, line: Any) -> bool:
        self.index_failed = True
        return False

    monkeypatch.setattr(type(b.engine), "_index", failing)
    b.engine.start()
    assert str(a.engine.run_id) not in ended_runs(b.engine.state)
    dead = index_events(a.engine.state, a.engine.run_id)
    assert not any(isinstance(e, RunIndexEnded) for e in dead)
    assert "cannot check or recover run" in b.host.messages("error")


def test_garbled_squeue_line_of_an_adopted_worker_fails_the_poll(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """Fail closed (P6 #17 B3) also for adopted workers of dead runs: a
    garbled squeue line carrying their prefix is a failed poll, never "the
    worker has left the queue"; once it reads again, the worker is still
    adopted, and is collected only when it has really ended."""
    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    slurm = slurm_of(a)
    name = str(WorkerName.make(a.engine.run_id, 1))
    slurm.garble.add(name)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    # Also during recovery: the worker is adopted, not collected.
    assert b.engine.adopted_names == {name}
    assert "squeue failed during recovery" in b.host.messages("warning")
    b.cycle()
    assert b.engine.adopted_names == {name}
    assert "status cycle failed" in b.host.messages("warning")
    slurm.garble.clear()
    b.cycle(advance=400)
    assert b.engine.adopted_names == {name}
    a.finish(worker, {})
    b.cycle(advance=400)
    assert b.engine.adopted_names == set()
    # The dead run's prefix is dropped once it has no orphan left.
    assert b.engine.slurm.adopted_prefixes == set()


def test_collection_retry_writes_history_once(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A collection that fails after the history was written and is retried
    writes each task's history line once (as Worker.recorded)."""
    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    a.finish(worker, {})
    assert b.engine.recovery is not None
    real = recovery.Recovery._retention
    calls = []

    def failing_once(self: Any, *args: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("injected")
        real(self, *args)

    monkeypatch.setattr(recovery.Recovery, "_retention", failing_once)
    b.cycle()
    b.cycle(advance=400)
    assert b.engine.adopted_names == set()
    path = b.engine.state.history_dir("r") / f"{b.engine.run_id}.jsonl"
    records = read_self_describing(HistoryRecord, path.read_bytes()).lines
    assert len(records) == 2


# ---------------------------------------------------------------------------
# Review round 1 (#18): the reviewers' repros, inverted.


def test_review_p7_1_fatal_pending_orphan_is_cancelled(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """An adopted orphan pending for a fatal reason is cancelled like an own
    worker (A1); once it has left the queue the blocked jobs run here."""
    a, _worker = first_run_with_worker(tmp_path, rigs, state="PENDING")
    for j in a.cluster.jobs.values():
        j["reason"] = "PartitionConfig"
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.adopted_names
    before = sbatch_count(b)
    b.submit(*jobs(2))
    for _ in range(3):
        b.cycle(advance=600.0)
    assert ("scancel", "100") in slurm_of(b).scancels()
    assert "PartitionConfig" in b.host.messages("error")
    assert "of the dead run" in b.host.messages("error")
    slurm_of(b).jobs["100"]["state"] = "DONE"
    b.cycle(advance=600.0)
    b.cycle(advance=600.0)
    assert b.engine.adopted_names == set()
    assert sbatch_count(b) == before + 1
    assert any(
        type(e).__name__ == "RunIndexWorkerCancelled"
        for e in index_events(b.engine.state, b.engine.run_id)
    )


def test_review_p7_2_unreadable_tasks_json_blocks_everything(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """A live orphan whose .tasks.json cannot be read blocks every new job
    and is cancelled; the jobs run only after it has left the queue."""
    a, _worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    tj = a.engine.state.tasks_json(a.engine.run_id, 1)
    tj.write_text(tj.read_text().replace('"version":1', '"version":2'))
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.adopted_names
    assert ("scancel", "100") in slurm_of(b).scancels()
    assert "cannot be read" in b.host.messages("error")
    before = sbatch_count(b)
    b.submit(*jobs(2), *jobs(1, prefix="elsewhere"))
    b.cycle()
    b.cycle()
    assert sbatch_count(b) == before  # nothing runs while it is listed
    slurm_of(b).jobs["100"]["state"] = "DONE"
    b.cycle()
    b.cycle()
    assert b.engine.adopted_names == set()
    assert sbatch_count(b) > before


def test_review_p7_3_always_respects_live_claims(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    c = rig(tmp_path)  # a live run, its claim pretends another host
    rigs.append(c)
    c.engine.start()
    b = rig(tmp_path, slurm_of(c), recover_foreign_runs="always")
    rigs.append(b)
    b.engine.start()
    assert b.engine.recovery is not None
    target = "20261201T000000Z-0000000000000000"
    base = b.engine.state.runs / f"{target}.recovering"
    live = Claim(
        purpose="recovery",
        target=target,
        claimant=c.engine.run_id,
        host="otherhost",
        boot_id=None,
        pid=1,
        pid_start_ticks=1,
        at=time.time(),
    )
    Path(f"{base}.1").write_text(to_canonical(live) + "\n")
    got = acquire_claim(
        base,
        b.engine.recovery._claim_record("recovery", target),
        b.engine.recovery._claimant_alive,
    )
    assert got is None


def test_review_p7_4_unreadable_manifest_is_retried(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """A finished orphan whose manifest is unreadable at start-up (torn
    header) is adopted and collected again at the next poll (#17 B8)."""
    a, worker = first_run_with_worker(tmp_path, rigs)
    a.finish(worker, {})
    die(a)
    make_outputs(a, 2)
    m = worker / "manifest.jsonl"
    good = m.read_bytes()
    m.write_bytes(good[:20])
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert "collecting it again" in b.host.messages("warning")
    m.write_bytes(good)
    before = sbatch_count(b)
    b.submit(*jobs(2))
    b.cycle()
    b.cycle()
    assert sorted(b.host.kinds("success")) == [1, 2]
    assert sbatch_count(b) == before


def test_review_p7_5_compaction_output_never_blocks(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """Many rules with output: the child writes to a log file, not a pipe,
    and finishes."""
    b = rig(tmp_path)
    rigs.append(b)
    old = ended_history(b.engine.state)
    # Few rules keep the test fast (a claim file each); the output goes to
    # a file, so its size never matters.
    rules = [f"rule_{i:05d}" for i in range(200)]
    for r in rules:
        d = b.engine.state.history_dir(r)
        d.mkdir(parents=True, exist_ok=True)
        (d / f".model.json.{old}.tmp").write_text("x")
    b.engine.rule_names = rules
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.compaction_started()
    rec = b.engine.recovery
    assert rec is not None
    assert rec.compaction is not None
    assert rec.compaction.proc.wait(timeout=120) == 0
    assert rec.compaction.proc.stdout is None
    rec.tick()
    assert rec.compaction is None
    left = sum(
        (b.engine.state.history_dir(r) / f".model.json.{old}.tmp").exists()
        for r in rules
    )
    assert left == 0
    assert not (b.engine.state.runs / f"{b.engine.run_id}.compact.log").exists()


def test_review_p7_6_compaction_claim_names_the_child(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLS_TEST_LIVENESS", "heartbeat")
    b = rig(tmp_path)
    rigs.append(b)
    ended_history(b.engine.state)
    b.engine.rule_names = ["r"]
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.compaction_started()
    rec = b.engine.recovery
    assert rec is not None
    assert rec.compaction is not None
    (claim,) = rec.compaction.claims
    held = parse_document(Claim, claim.read_text().strip())
    assert held.pid == rec.compaction.proc.pid
    assert held.claimant == b.engine.run_id
    rec.shutdown()
    assert not claim.exists()


def test_review_p7_7_forget_looks_only_at_matching_jobs(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    import types

    a, _worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    rec_r = b.engine.recovery
    assert rec_r is not None
    rec = b.evaluator.evaluate(jobs(1, prefix="other")[0])
    fake = types.SimpleNamespace(state="held", rec=rec)
    n = 200_000
    for i in range(n):
        b.engine.entries[("fake", i)] = fake  # type: ignore[assignment]
    orphan = next(iter(rec_r.orphans.values()))
    orphan.match_keys.append(match_key(["/nonexistent"], "0" * 64))
    rec_r.matches[orphan.match_keys[0]] = OrphanSuccess(
        a.engine.run_id, orphan.name, "1-1", 0.0
    )
    t0 = time.perf_counter()
    rec_r._forget(orphan)
    dt = time.perf_counter() - t0
    for i in range(n):
        del b.engine.entries[("fake", i)]
    assert dt < 0.05


def test_review_p7_9_claim_errors_do_not_stop_the_start(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    (a.engine.state.history_dir("r") / f"{a.engine.run_id}.jsonl").unlink(
        missing_ok=True
    )

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError(28, "No space left on device")

    monkeypatch.setenv("SLS_TEST_LIVENESS", "heartbeat")
    monkeypatch.setattr(recovery, "acquire_claim", broken)
    b = second_run(tmp_path, rigs, a)
    b.engine.rule_names = ["r"]
    ended_history(b.engine.state)
    b.engine.start()
    assert b.engine.started
    assert b.engine.recovery is not None
    b.engine.recovery.compaction_started()
    assert "cannot check or recover run" in b.host.messages("error")
    assert "not compacted" in b.host.messages("warning")
    assert str(a.engine.run_id) not in ended_runs(b.engine.state)


# ---------------------------------------------------------------------------
# Review round 2 (#18): the reviewers' repros, inverted.


def no_flock(monkeypatch: pytest.MonkeyPatch) -> None:
    """A file system without flock support (Lustre mounted with neither
    flock nor localflock): flock() fails with ENOSYS."""
    import errno
    import fcntl

    real = fcntl.flock

    def flock(fd: int, op: int) -> None:
        if op & fcntl.LOCK_UN:
            return real(fd, op)
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(fcntl, "flock", flock)


def test_review_r2_1_no_flock_heartbeat_recovers(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heartbeat mode because flock does not work at all: recovery relies
    on the claim files; the live orphan is adopted and not duplicated."""
    no_flock(monkeypatch)
    a, worker = first_run_with_worker(tmp_path, rigs)
    assert a.engine.index is not None
    assert a.engine.index.liveness == "heartbeat"
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert len(b.engine.adopted_names) == 1
    assert str(a.engine.run_id) in ended_runs(b.engine.state)
    before = sbatch_count(b)
    b.submit(*jobs(2))
    b.cycle()
    b.cycle()
    assert sbatch_count(b) == before
    a.finish(worker, {})
    make_outputs(a, 2)
    b.cycle()
    assert sorted(b.host.kinds("success")) == [1, 2]


def test_review_r2_1_no_flock_heartbeat_compacts(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_flock(monkeypatch)
    b = rig(tmp_path)
    rigs.append(b)
    old = ended_history(b.engine.state)
    b.engine.rule_names = ["r"]
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.compaction_started()
    rec = b.engine.recovery
    assert rec is not None
    assert rec.compaction is not None
    rec.shutdown()
    assert not (b.engine.state.history_dir("r") / f"{old}.jsonl").exists()
    assert "not compacted" not in b.host.messages("warning")


def test_review_r2_2_unreadable_orphan_is_cancelled_again(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """The cancel of an orphan with an unreadable task list is repeated
    while it is listed (the fatal re-cancel path)."""
    a, _worker = first_run_with_worker(tmp_path, rigs, state="PENDING")
    die(a)
    tj = a.engine.state.tasks_json(a.engine.run_id, 1)
    tj.write_text(tj.read_text().replace('"version":1', '"version":2'))
    b = second_run(tmp_path, rigs, a)
    slurm_of(b).fail.add("scancel")
    b.engine.start()
    slurm_of(b).fail.discard("scancel")
    n = len(slurm_of(b).scancels())
    b.submit(*jobs(2), *jobs(1, prefix="elsewhere"))
    b.cycle(advance=600.0)
    assert len(slurm_of(b).scancels()) > n
    # No user-facing layout warning for the `/` entry (P7R2-6).
    assert "conflict in / " not in b.host.messages("warning")
    assert not b.engine.conflicts.pairs
    slurm_of(b).jobs["100"]["state"] = "DONE"
    before = sbatch_count(b)
    b.cycle(advance=600.0)
    b.cycle(advance=600.0)
    assert sbatch_count(b) > before


def test_review_r2_3_transient_index_error_fails_safe(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An I/O error reading a dead run's index blocks every new job; the
    claim is tried again at the next poll, which adopts the live orphan:
    nothing runs twice."""
    import errno

    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    real = recovery.open_index
    dead = a.engine.run_id

    def flaky(state: Any, run_id: Any, write: bool) -> Any:
        if run_id == dead and write:
            raise OSError(errno.EIO, "Input/output error")
        return real(state, run_id, write)

    monkeypatch.setattr(recovery, "open_index", flaky)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert "cannot check or recover run" in b.host.messages("error")
    before = sbatch_count(b)
    b.submit(*jobs(2))
    b.cycle()
    assert sbatch_count(b) == before
    monkeypatch.setattr(recovery, "open_index", real)
    b.cycle()
    assert len(b.engine.adopted_names) == 1
    assert str(dead) in ended_runs(b.engine.state)
    b.cycle()
    assert sbatch_count(b) == before
    a.finish(worker, {})
    make_outputs(a, 2)
    b.cycle()
    b.cycle()
    assert sorted(b.host.kinds("success")) == [1, 2]
    assert sbatch_count(b) == before


def test_review_r2_3_persistent_index_error_stops_the_run(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    a, _worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    real = recovery.open_index
    dead = a.engine.run_id

    def broken(state: Any, run_id: Any, write: bool) -> Any:
        if run_id == dead and write:
            raise OSError(errno.EIO, "Input/output error")
        return real(state, run_id, write)

    monkeypatch.setattr(recovery, "open_index", broken)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    b.submit(*jobs(2))
    for _ in range(int(recovery.UNCLAIMED_STOP_S / 61) + 3):
        b.cycle()
    assert "could not be checked or recovered" in b.host.messages("error")
    assert sorted(j for j, _ in b.host.kinds("error")) == [1, 2]


def test_review_r2_4_ended_unreadable_orphan_dir_is_kept(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    a, worker = first_run_with_worker(tmp_path, rigs)
    a.finish(worker, {})
    die(a)
    tj = a.engine.state.tasks_json(a.engine.run_id, 1)
    tj.write_text(tj.read_text().replace('"version":1', '"version":2'))
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert (worker / "manifest.jsonl").exists()
    assert tj.exists()


def test_review_r2_5_ended_unreadable_orphan_retry_is_quiet(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    a, worker = first_run_with_worker(tmp_path, rigs)
    a.finish(worker, {})
    die(a)
    tj = a.engine.state.tasks_json(a.engine.run_id, 1)
    tj.write_text(tj.read_text().replace('"version":1', '"version":2'))
    m = worker / "manifest.jsonl"
    m.write_bytes(m.read_bytes()[:20])
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert "is still in Slurm" not in b.host.messages("error")
    assert ("scancel", "100") not in slurm_of(b).scancels()


def test_review_r2_7_orphan_cancel_names_its_run(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    from snakemake_executor_plugin_slurm_lustre.formats import (
        RunIndexWorkerCancelled,
    )

    a, _worker = first_run_with_worker(tmp_path, rigs, state="PENDING")
    for j in a.cluster.jobs.values():
        j["reason"] = "PartitionConfig"
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    for _ in range(3):
        b.cycle(advance=600.0)
    (line,) = [
        e
        for e in index_events(b.engine.state, b.engine.run_id)
        if isinstance(e, RunIndexWorkerCancelled)
    ]
    assert line.run_id == a.engine.run_id
    assert len(line.jobs) == 2
    assert "Affected jobs (0)" not in b.host.messages("error")
    assert "reported as errors" not in b.host.messages("error")


def test_review_r2_8_compaction_logs_of_dead_runs_are_deleted(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """A compaction log a dead run left goes when the run is recovered
    (P7R5-5: no per-ended-run unlinks at every start)."""
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    log = a.engine.state.runs / f"{a.engine.run_id}.compact.log"
    log.write_text("compact: an old error\n")
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert str(a.engine.run_id) in ended_runs(b.engine.state)
    assert not log.exists()


# ---------------------------------------------------------------------------
# Review round 3 (#18): the reviewers' repros, inverted.


def test_review_r3_1_leaked_own_claim_is_reused(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A claim whose directory fsync failed is unlinked; the retry claims
    again (an own claim left behind would be reused) and adopts the live
    orphan: no duplicate."""
    import errno

    monkeypatch.setenv("SLS_TEST_LIVENESS", "heartbeat")
    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    real = getattr(recovery, "fsync_dir")  # noqa: B009
    failed: list[Path] = []

    def flaky(path: Path) -> None:
        if not failed and path == a.engine.state.runs:
            failed.append(path)
            raise OSError(errno.EIO, "Input/output error")
        real(path)

    monkeypatch.setattr(recovery, "fsync_dir", flaky)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert failed
    assert not (b.engine.state.runs / f"{a.engine.run_id}.recovering.1").exists()
    before = sbatch_count(b)
    b.submit(*jobs(2))
    b.cycle()
    b.cycle()
    assert len(b.engine.adopted_names) == 1
    assert str(a.engine.run_id) in ended_runs(b.engine.state)
    assert sbatch_count(b) == before
    a.finish(worker, {})
    make_outputs(a, 2)
    b.cycle()
    assert sorted(b.host.kinds("success")) == [1, 2]


def two_dead_runs(tmp_path: Path, rigs: list[Rig]) -> tuple[Rig, Rig, str]:
    """Two dead runs; the one sorted first has a finished worker, the other
    a live one. Returns them and the output prefix of the live one's job."""
    a1, w1 = first_run_with_worker(tmp_path, rigs, n=1)
    a2 = rig(tmp_path, slurm_of(a1))
    a2.now = a1.now + 5
    rigs.append(a2)
    a2.engine.start()
    a2.submit(*jobs(1, prefix="other"))
    a2.cycle()
    a2.cycle()
    (w2,) = a2.worker_dirs()
    for j in a2.cluster.jobs.values():
        j["state"] = "RUNNING"
    pairs = sorted(
        [(a1, w1, "res"), (a2, w2, "other")], key=lambda x: str(x[0].engine.run_id)
    )
    pairs[0][0].finish(pairs[0][1], {})
    die(a1)
    die(a2)
    return pairs[0][0], pairs[1][0], pairs[1][2]


def test_review_r3_2_history_error_is_advisory(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A history write error during recovery is a warning: the live orphan
    of the other dead run is still adopted."""
    import errno

    _done, live, _w = two_dead_runs(tmp_path, rigs)

    def broken(self: Any, record: Any) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(statefiles.HistoryWriter, "append", broken)
    b = second_run(tmp_path, rigs, live)
    b.engine.start()
    assert "cannot write history records" in b.host.messages("warning")
    assert len(b.engine.adopted_names) == 1


def test_review_r3_2_any_recovery_error_fails_safe(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any exception inside the recovery keeps every new job waiting and is
    retried at the next poll; then the live orphan is adopted."""
    _done, live, prefix = two_dead_runs(tmp_path, rigs)
    real = recovery.Recovery._collect
    calls: list[int] = []

    def failing_once(self: Any, *args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("injected")
        real(self, *args, **kwargs)

    monkeypatch.setattr(recovery.Recovery, "_collect", failing_once)
    b = second_run(tmp_path, rigs, live)
    b.engine.start()
    assert "cannot check or recover run" in b.host.messages("error")
    before = sbatch_count(b)
    b.submit(*jobs(1, prefix=prefix))  # the live orphan's job
    b.cycle()
    b.cycle()
    assert len(b.engine.adopted_names) == 1
    assert sbatch_count(b) == before
    assert ended_runs(b.engine.state)


def test_review_r3_3_compaction_respects_claims_in_flock_mode(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """A flock-mode compactor creates and respects claim files too: a live
    heartbeat-mode compactor's claim (flock invisible) keeps it away."""
    b = rig(tmp_path)
    rigs.append(b)
    old = ended_history(b.engine.state)
    directory = b.engine.state.history_dir("r")
    claim = claim_of("20261201T000000Z-00000000000000aa", os.getpid())
    claim = Claim(**{**claim.__dict__, "purpose": "compaction", "target": "r"})
    (directory / ".compacting.1").write_text(to_canonical(claim) + "\n")
    b.engine.rule_names = ["r"]
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.compaction_started()
    assert b.engine.index is not None
    assert b.engine.index.liveness == "flock"
    assert b.engine.recovery is not None
    assert b.engine.recovery.compaction is None
    assert (directory / f"{old}.jsonl").exists()


def test_review_r3_3_flock_recoverer_creates_a_claim_file(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    created: list[Path | None] = []
    real = recovery.acquire_claim

    def spy(*args: Any, **kwargs: Any) -> Any:
        got = real(*args, **kwargs)
        created.append(got)
        return got

    monkeypatch.setattr(recovery, "acquire_claim", spy)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.index is not None
    assert b.engine.index.liveness == "flock"
    assert created
    assert created[0] == b.engine.state.runs / f"{a.engine.run_id}.recovering.1"
    assert not created[0].exists()  # released after the `end` line


def test_review_r3_4_retry_adoption_is_quiet(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Orphans adopted by a retry are younger than the held jobs: their
    conflicts are still quiet; the held jobs are entered again behind the
    orphans and wait only for what they really conflict with (P7R3-6)."""
    import errno

    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    real = recovery.open_index
    dead = a.engine.run_id

    def flaky(state: Any, run_id: Any, write: bool) -> Any:
        if run_id == dead and write:
            raise OSError(errno.EIO, "Input/output error")
        return real(state, run_id, write)

    monkeypatch.setattr(recovery, "open_index", flaky)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    before = sbatch_count(b)
    b.submit(*jobs(2), *jobs(1, prefix="elsewhere"))
    b.cycle()
    assert sbatch_count(b) == before
    monkeypatch.setattr(recovery, "open_index", real)
    b.cycle()
    b.cycle()
    assert len(b.engine.adopted_names) == 1
    assert not b.engine.conflicts.pairs
    # The unrelated job runs; the orphan's two wait for it.
    assert sbatch_count(b) == before + 1
    assert sum(1 for e in b.engine.entries.values() if e.blocked) == 2
    a.finish(worker, {})
    make_outputs(a, 2)
    b.cycle()
    assert 1 in b.host.kinds("success")
    assert 2 in b.host.kinds("success")


def test_review_r4_2_many_released_jobs_one_unblock_line_each_chunk(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Releasing many jobs sends `unblock` lines (UNBLOCK_CHUNK ids each),
    never one `update` per job and never a restart (P7R4-2)."""
    from snakemake_executor_plugin_slurm_lustre import core
    from snakemake_executor_plugin_slurm_lustre.formats import (
        UnblockRequest,
        UpdateRequest,
    )

    monkeypatch.setattr(core, "UNBLOCK_CHUNK", 2)
    a, worker = first_run_with_worker(tmp_path, rigs, n=1)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    # Jobs that read where the orphan writes (each in its own dir).
    b.submit(
        *[
            Job(
                jobid=10 + i,
                output=[IOFile(f"res/y{i}/o.txt")],
                input={"x": IOFile("res/0/out.txt")},
                wildcards={"i": str(i)},
            )
            for i in range(5)
        ]
    )
    b.cycle()
    assert all(e.blocked for e in b.engine.entries.values())
    plan = b.engine.plan
    assert plan is not None
    sent: list[str] = []
    real = plan.request

    def spy(make: Any, expect: Any) -> Any:
        sent.append(type(make(0)).__name__)
        return real(make, expect)

    monkeypatch.setattr(plan, "request", spy)
    a.finish(worker, {"1-1": "error"})
    b.cycle()
    assert b.engine.plan is plan
    assert not any(e.blocked for e in b.engine.entries.values())
    assert sent.count(UnblockRequest.__name__) == 3
    assert UpdateRequest.__name__ not in sent


def test_review_r4_2_replay_is_chunked(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The replay after a co-process restart (and every `add`) is sent in
    chunks below the line limit (test hook: 2 kB chunks)."""

    monkeypatch.setenv("SLS_TEST_PLAN_CHUNK_BYTES", "2000")
    b = rig(tmp_path, hold_time=10_000)
    rigs.append(b)
    b.engine.start()
    from snakemake_executor_plugin_slurm_lustre import coprocess

    sizes: list[int] = []
    real = coprocess.PlanProcess.request_line

    def spy(self: Any, make: Any, expect: Any) -> Any:
        line = make(0)
        if b'"op":"add"' in line:
            sizes.append(len(line))
        return real(self, make, expect)

    monkeypatch.setattr(coprocess.PlanProcess, "request_line", spy)
    b.submit(*jobs(40))
    b.cycle()
    drained = len(sizes)
    assert drained >= 2  # the drain's add, chunked
    assert b.engine.plan is not None
    b.engine.plan.kill()
    b.cycle()  # restarts plan --serve and replays the held jobs
    assert b.engine.plan is not None
    assert b.engine.plan.alive()
    assert len(sizes) - drained >= 2  # the replay, chunked
    assert max(sizes) <= 2000 + 100  # exactly measured chunks
    assert len(b.engine.entries) == 40
    assert all(e.prediction is not None for e in b.engine.entries.values())


# ---------------------------------------------------------------------------
# Review round 4 (#18): the reviewers' repros, inverted.


def test_review_r4_1_claim_held_between_retries(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a recovery fails after it adopted a live orphan, the claim on
    the dead run is kept: another run started meanwhile does not recover
    it again; our retry finishes it."""
    import errno

    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    real = recovery.Recovery._update_prefixes
    calls: list[int] = []

    def failing_once(self: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise OSError(errno.EIO, "Input/output error")
        real(self)

    monkeypatch.setattr(recovery.Recovery, "_update_prefixes", failing_once)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert "cannot check or recover run" in b.host.messages("error")
    assert len(b.engine.adopted_names) == 1
    assert list(b.engine.state.runs.glob(f"{a.engine.run_id}.recovering.*"))
    c = rig(tmp_path, slurm_of(a))
    c.now = b.now + 1
    rigs.append(c)
    c.engine.start()
    assert c.engine.adopted_names == set()
    b.cycle()
    assert str(a.engine.run_id) in ended_runs(b.engine.state)
    assert b.engine.recovery is not None
    assert not b.engine.recovery.claims
    assert not list(b.engine.state.runs.glob(f"{a.engine.run_id}.recovering.*"))
    before = sbatch_count(b)
    b.submit(*jobs(2))
    a.finish(worker, {})
    make_outputs(a, 2)
    b.cycle()
    b.cycle()
    assert sorted(b.host.kinds("success")) == [1, 2]
    assert sbatch_count(b) == before


def test_review_r4_1_failed_end_keeps_the_claim(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    real = getattr(recovery, "append_and_sync")  # noqa: B009
    calls: list[int] = []

    def failing_once(path: Path, line: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise OSError(5, "Input/output error")
        real(path, line)

    monkeypatch.setattr(recovery, "append_and_sync", failing_once)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.recovery is not None
    assert a.engine.run_id in b.engine.recovery.claims
    c = rig(tmp_path, slurm_of(a))
    rigs.append(c)
    c.engine.start()
    assert c.engine.adopted_names == set()
    b.cycle()
    assert str(a.engine.run_id) in ended_runs(b.engine.state)
    assert not b.engine.recovery.claims


def test_review_r4_3_enolck_file_system_recovers(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """flock() always fails with ENOLCK: the run's own index flock decided
    "no flock" (heartbeat mode); recovery and compaction rely on the claim
    files and work."""
    import errno
    import fcntl

    real = fcntl.flock

    def flock(fd: int, op: int) -> None:
        if op & fcntl.LOCK_UN:
            return real(fd, op)
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", flock)
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)
    old = ended_history(b.engine.state)
    b.engine.rule_names = ["r"]
    b.engine.start()
    assert b.engine.index is not None
    assert b.engine.index.flock_errno == errno.ENOLCK
    assert len(b.engine.adopted_names) == 1
    assert b.engine.recovery is not None
    b.engine.recovery.shutdown()
    assert not (b.engine.state.history_dir("r") / f"{old}.jsonl").exists()


def test_review_r4_4_no_claims_without_work(tmp_path: Path, rigs: list[Rig]) -> None:
    b = rig(tmp_path)
    rigs.append(b)
    directory = b.engine.state.history_dir("quiet")
    directory.mkdir(parents=True)
    b.engine.rule_names = ["quiet"]
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.compaction_started()
    assert b.engine.recovery.compaction is None
    assert not (directory / ".compacting").exists()
    assert not (directory / ".compacting.1").exists()


def test_review_r4_5_forget_keeps_the_map_consistent(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """If telling plan --serve fails while an orphan is forgotten, its
    conflict keys are gone anyway (no job waits for ever)."""
    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    b.submit(*jobs(2))
    b.cycle()
    a.finish(worker, {"1-1": "error", "2-1": "error"})

    def broken(keys: Any) -> None:
        raise RuntimeError("injected")

    monkeypatch.setattr(b.engine, "_unblock", broken)
    b.cycle()
    assert b.engine.adopted_names == set()
    assert not any(
        isinstance(k, tuple) and str(k[0]).startswith("orphan")
        for k in b.engine.conflicts._by_key
    )
    assert not any(e.blocked for e in b.engine.entries.values())


def test_review_r4_6_remedy_names_workers_and_active(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    a, _worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    real = recovery.open_index
    dead = a.engine.run_id

    def broken(state: Any, run_id: Any, write: bool) -> Any:
        if run_id == dead and write:
            raise OSError(errno.EIO, "Input/output error")
        return real(state, run_id, write)

    monkeypatch.setattr(recovery, "open_index", broken)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    for _ in range(int(recovery.UNCLAIMED_STOP_S / 61) + 3):
        b.cycle()
    message = b.host.messages("error")
    assert str(WorkerName.make(dead, 1)) in message
    assert "active.jsonl" in message
    assert '"event":"end"' in message


def test_review_r4_7_stale_claims_are_removed(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stale recovery claims go with the run's `end`; MAX_CLAIMS stale
    claims are an error (fail safe), never "busy"."""
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    base = a.engine.state.runs / f"{a.engine.run_id}.recovering"
    stale = claim_of(str(RunId.from_parts(1_800_000_050, 7)), dead_pid())
    stale = Claim(**{**stale.__dict__, "target": str(a.engine.run_id)})
    Path(f"{base}.1").write_text(to_canonical(stale) + "\n")
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert len(b.engine.adopted_names) == 1
    assert not Path(f"{base}.1").exists()
    assert not Path(f"{base}.2").exists()
    monkeypatch.setattr(recovery, "MAX_CLAIMS", 40)
    other = tmp_path / "x.recovering"
    for n in range(1, recovery.MAX_CLAIMS + 1):
        Path(f"{other}.{n}").write_text(to_canonical(stale) + "\n")
    with pytest.raises(OSError, match="stale claims"):
        acquire_claim(other, claim_of(str(RunId.from_parts(1, 1)), 1), lambda c: False)


def test_review_r4_8_job_without_files_waits_for_unknown_orphan(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    from snakemake_executor_plugin_slurm_lustre.conflicts import ConflictMap, JobDirs

    m = ConflictMap()
    m.add("orphan", JobDirs(write_trees=frozenset({"/"})), quiet=True)
    assert m.add("job", JobDirs())
    assert m.is_blocked("job")
    assert not m.pairs


def test_review_r4_9_tombstone_failure_still_collects(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A persistent tombstone error only makes "not found" inconclusive: a
    worker that squeue shows ended is still collected."""
    import errno

    a = rig(tmp_path)
    rigs.append(a)
    a.engine.start()
    a.submit(*jobs(1))
    a.cycle()
    die(a)
    path = a.engine.state.run_index(a.engine.run_id)
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join(ln for ln in lines if b'"submitted"' not in ln))
    worker = a.engine.state.worker_dir(a.engine.run_id, 1)
    for j in a.cluster.jobs.values():
        j["state"] = "RUNNING"

    def broken(d: Path) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(recovery, "tombstone", broken)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert len(b.engine.adopted_names) == 1
    a.finish(worker, {})
    b.cycle()
    assert b.engine.adopted_names == set()


# ---------------------------------------------------------------------------
# Review round 5 (#18): the reviewers' repros, inverted.


def test_review_r5_1_unblock_reaches_a_later_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal in one `add` chunk releases a job of a later chunk: that
    chunk is built when it is sent, so the job is added unblocked and runs."""
    import dataclasses

    from snakemake_executor_plugin_slurm_lustre import coprocess
    from snakemake_executor_plugin_slurm_lustre.formats import AddRequest, TaskId

    monkeypatch.setenv("SLS_TEST_PLAN_CHUNK_BYTES", "1")  # one task per add
    r = Rig(tmp_path)
    r.engine.start()
    try:
        from snakemake_executor_plugin_slurm_lustre.formats import (
            PlanRequest,
            parse_line,
            to_line,
        )

        refuse = str(TaskId.make(1, 1))
        real = coprocess.PlanProcess.request_line

        def spy(self: Any, make: Any, expect: Any) -> Any:
            if b'"op":"add"' not in make(0):
                return real(self, make, expect)

            def changed(i: int) -> bytes:
                request = parse_line(PlanRequest, make(i).decode())
                assert isinstance(request, AddRequest)
                tasks = [
                    dataclasses.replace(
                        t, features=dataclasses.replace(t.features, threads=100_000)
                    )
                    if str(t.task_id) == refuse
                    else t
                    for t in request.tasks
                ]
                return to_line(dataclasses.replace(request, tasks=tasks))

            return real(self, changed, expect)

        monkeypatch.setattr(coprocess.PlanProcess, "request_line", spy)
        r.submit(
            Job(jobid=1, output=[IOFile("shared/a.txt")], wildcards={"i": "a"}),
            Job(jobid=2, output=[IOFile("shared/b.txt")], wildcards={"i": "b"}),
        )
        r.cycle()
        assert [e[0] for e in r.host.kinds("error")] == [1]
        for _ in range(3):
            r.cycle(advance=600)
        assert 2 in r.host.kinds("submission")
    finally:
        if r.engine.plan is not None:
            r.engine.plan.kill()
        if r.engine.index is not None and r.engine.index.fd >= 0:
            r.engine.index.close()


def test_review_r5_2_freed_claim_number_does_not_give_two_holders(
    tmp_path: Path,
) -> None:
    base = tmp_path / ".compacting"
    stale = claim_of(str(RunId.from_parts(1_800_000_000, 1)), dead_pid())
    Path(f"{base}.1").write_text(to_canonical(stale) + "\n")
    a_claim = claim_of(str(RunId.from_parts(1_800_000_000, 2)), dead_pid())
    b_claim = claim_of(str(RunId.from_parts(1_800_000_000, 3)), dead_pid())
    got: dict[str, Any] = {}

    def b_alive(c: Any) -> bool:
        if "a" not in got:
            got["a"] = acquire_claim(
                base,
                a_claim,
                lambda c: str(c.claimant) == str(b_claim.claimant),
            )
        return str(c.claimant) == str(a_claim.claimant)

    got["b"] = acquire_claim(base, b_claim, b_alive)
    holders = [k for k in ("a", "b") if got[k] is not None]
    assert len(holders) == 1, got


def test_review_r5_3_brief_probe_flock_keeps_the_block(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead run's index flocked for a moment (a liveness probe) during a
    retry is no proof of life: the block stays and the next retry adopts
    the live worker; nothing runs twice."""
    import errno
    import fcntl

    a, worker = first_run_with_worker(tmp_path, rigs)
    die(a)
    real = recovery.open_index
    calls: list[int] = []

    def failing_once(state: Any, run_id: Any, write: bool) -> Any:
        if str(run_id) == str(a.engine.run_id) and not calls:
            calls.append(1)
            raise OSError(errno.EIO, "Input/output error")
        return real(state, run_id, write)

    monkeypatch.setattr(recovery, "open_index", failing_once)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.recovery is not None
    before = sbatch_count(b)
    fd = os.open(b.engine.state.run_index(a.engine.run_id), os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    b.cycle()
    os.close(fd)
    assert a.engine.run_id in b.engine.recovery.unclaimed
    b.submit(*jobs(2))
    b.cycle()
    b.cycle()
    assert len(b.engine.adopted_names) == 1
    assert sbatch_count(b) == before
    a.finish(worker, {})
    make_outputs(a, 2)
    b.cycle()
    assert sorted(b.host.kinds("success")) == [1, 2]


def test_review_r5_4_pending_end_keeps_our_run_open(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead run whose `end` cannot be written at shutdown: this run does
    not end cleanly either (a later run recovers both together)."""
    a, worker = first_run_with_worker(tmp_path, rigs)
    a.finish(worker, {})
    die(a)

    def broken(path: Path, line: Any) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(recovery, "append_and_sync", broken)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    b.cycle()
    b.cycle()
    assert b.host.messages("warning").count("cannot mark run") == 1
    b.close()
    assert str(b.engine.run_id) not in ended_runs(b.engine.state)


def test_review_r5_5_compaction_check_skips_runs_compacted_before(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "r"
    directory.mkdir()
    old = RunId.from_parts(1_700_000_000, 1)
    (directory / f"{old}.jsonl").write_text("")
    assert recovery.needs_compaction(directory, [(old, 1_700_000_100.0)])
    pointer = HistoryCompacted(
        rule="r",
        files=[],
        obsolete=[],
        written_at=1_800_000_000.0,
        written_by=RunId.from_parts(1_800_000_000, 2),
    )
    (directory / "compacted.json").write_text(to_canonical(pointer))
    # Ended a day before the last compaction: not looked at.
    assert not recovery.needs_compaction(directory, [(old, 1_700_000_100.0)])
    # Ended after it: looked at.
    assert recovery.needs_compaction(directory, [(old, 1_800_000_100.0)])


# ---------------------------------------------------------------------------
# Review round 6 (#18): the reviewers' repros, inverted.


def test_review_r6_2_chunks_are_measured_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tasks with large params between small ones: every `add` line stays
    within the chunk size (one task alone excepted); a task larger than the
    per-task limit is a job error, the others are planned."""
    from snakemake_executor_plugin_slurm_lustre import coprocess

    limit = 20_000
    monkeypatch.setenv("SLS_TEST_PLAN_CHUNK_BYTES", str(limit))
    monkeypatch.setenv("SLS_TEST_PLAN_TASK_BYTES", "60000")
    r = Rig(tmp_path, hold_time=10_000)
    r.engine.start()
    try:
        sizes: list[int] = []
        real = coprocess.PlanProcess.request_line

        def spy(self: Any, make: Any, expect: Any) -> Any:
            line = make(0)
            if b'"op":"add"' in line:
                sizes.append(len(line))
            return real(self, make, expect)

        monkeypatch.setattr(coprocess.PlanProcess, "request_line", spy)
        small = [
            Job(jobid=i + 1, output=[IOFile(f"s/{i}.txt")], wildcards={"i": str(i)})
            for i in range(400)
        ]
        big = [
            Job(
                rule="big",
                jobid=1000 + i,
                output=[IOFile(f"b/{i}.txt")],
                wildcards={"i": str(i)},
                params={"samples": ",".join(f"sample{k:05d}" for k in range(500))},
            )
            for i in range(40)
        ]
        huge = Job(
            rule="huge",
            jobid=5000,
            output=[IOFile("h/0.txt")],
            wildcards={"i": "0"},
            params={"samples": ",".join(f"sample{k:05d}" for k in range(6000))},
        )
        r.submit(*small, *big, huge)
        r.cycle()
        one_task = max(sizes)  # a single big task may exceed
        assert all(s <= limit + 100 or s == one_task for s in sizes)
        assert max(sizes) < 60_000 + 100
        assert [e[0] for e in r.host.kinds("error")] == [5000]
        assert "more than plan --serve accepts" in str(r.host.kinds("error"))
        assert all(e.prediction is not None for e in r.engine.entries.values())
        assert len(r.engine.entries) == 440
    finally:
        if r.engine.plan is not None:
            r.engine.plan.kill()
        if r.engine.index is not None and r.engine.index.fd >= 0:
            r.engine.index.close()


def test_review_r6_1_deleted_claims_cannot_give_two_holders(tmp_path: Path) -> None:
    """Stale claims are skipped, never deleted: with stale claims at 1 and
    2, the first live claimant takes 3 and the second yields to it."""
    base = tmp_path / ".compacting"
    for k in (1, 2):
        stale = claim_of(str(RunId.from_parts(1_800_000_000, k)), dead_pid())
        Path(f"{base}.{k}").write_text(to_canonical(stale) + "\n")
    f = claim_of(str(RunId.from_parts(1_800_000_000, 3)), dead_pid())
    h = claim_of(str(RunId.from_parts(1_800_000_000, 4)), dead_pid())
    live = {str(f.claimant), str(h.claimant)}

    def alive(c: Any) -> bool:
        return str(c.claimant) in live

    assert acquire_claim(base, f, alive) == Path(f"{base}.3")
    assert acquire_claim(base, h, alive) is None
    assert Path(f"{base}.1").exists()


def test_review_r6_3_import_keeps_unmerged_runs_visible(tmp_path: Path) -> None:
    """The cutoff is the time of the last merging compaction: a pointer
    without one (an import only: written_at 0) hides nothing."""
    d = tmp_path / "rule"
    d.mkdir()
    run = RunId.from_parts(1_800_000_000, 1)
    (d / f"{run}.jsonl").write_text("")
    pointer = HistoryCompacted(
        rule="rule",
        files=["imported-1.jsonl"],
        obsolete=[],
        written_at=0.0,
        written_by=RunId.from_parts(1_800_000_000, 2),
    )
    (d / "compacted.json").write_text(to_canonical(pointer) + "\n")
    assert recovery.needs_compaction(d, [(run, 1_800_000_000.0 + 86_400)])


def test_review_r6_5_held_claim_keeps_our_run_open(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a)
    b.engine.start()
    assert b.engine.recovery is not None
    assert not b.engine.recovery.pending()
    fake = next(iter(b.engine.recovery.claims.values()), None)
    assert fake is None
    b.engine.recovery.claims[a.engine.run_id] = recovery.Claimed(
        recovery.RunView(a.engine.run_id, None, [], 0.0), None, "test"
    )
    assert b.engine.recovery.pending()


# ---------------------------------------------------------------------------
# Review round 7 (#18): the reviewers' repros, inverted.


def test_review_r7_1_sizes_are_utf8_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-ASCII params: chunks and the per-task limit count UTF-8 bytes."""
    from snakemake_executor_plugin_slurm_lustre import coprocess

    limit = 20_000
    monkeypatch.setenv("SLS_TEST_PLAN_CHUNK_BYTES", str(limit))
    monkeypatch.setenv("SLS_TEST_PLAN_TASK_BYTES", "6000")
    r = Rig(tmp_path, hold_time=10_000)
    r.engine.start()
    try:
        sizes: list[int] = []
        real = coprocess.PlanProcess.request_line

        def spy(self: Any, make: Any, expect: Any) -> Any:
            line = make(0)
            if b'"op":"add"' in line:
                sizes.append(len(line))
            return real(self, make, expect)

        monkeypatch.setattr(coprocess.PlanProcess, "request_line", spy)
        euro = [
            Job(
                rule="euro",
                jobid=i + 1,
                output=[IOFile(f"e/{i}.txt")],
                wildcards={"i": str(i)},
                params={"text": "€" * 1000},  # 1000 chars, 3000 bytes
            )
            for i in range(30)
        ]
        huge = Job(
            rule="huge",
            jobid=500,
            output=[IOFile("h/0.txt")],
            wildcards={"i": "0"},
            params={"text": "€" * 2500},  # 2500 chars < 6000, 7500 bytes
        )
        r.submit(*euro, huge)
        r.cycle()
        assert max(sizes) <= limit + 100
        assert [e[0] for e in r.host.kinds("error")] == [500]
        assert len(r.engine.entries) == 30
    finally:
        if r.engine.plan is not None:
            r.engine.plan.kill()
        if r.engine.index is not None and r.engine.index.fd >= 0:
            r.engine.index.close()


def stale_compaction_claim(k: int) -> Claim:
    c = claim_of(str(RunId.from_parts(1_800_000_000, k)), dead_pid())
    return Claim(**{**c.__dict__, "purpose": "compaction", "target": "r"})


def test_review_r7_2_compaction_deletes_stale_claims(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verified compaction holder deletes the stale claims (also beyond
    MAX_CLAIMS of them): the rule is compacted, and nothing is left."""
    monkeypatch.setattr(recovery, "MAX_CLAIMS", 5)
    b = rig(tmp_path)
    rigs.append(b)
    old = ended_history(b.engine.state)
    directory = b.engine.state.history_dir("r")
    for k in (1, 2, 4, 5, 7):  # gaps included
        (directory / f".compacting.{k}").write_text(
            to_canonical(stale_compaction_claim(k)) + "\n"
        )
    b.engine.rule_names = ["r"]
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.shutdown()
    assert "not compacted" not in b.host.messages("warning")
    assert not (directory / f"{old}.jsonl").exists()
    assert not list(directory.glob(".compacting.*"))


def test_review_r7_2_listed_check_sees_claims_above_a_gap(tmp_path: Path) -> None:
    """With listing, a live claim above a gap makes a new claimant yield."""
    base = tmp_path / ".compacting"
    live = stale_compaction_claim(9)
    Path(f"{base}.3").write_text(to_canonical(live) + "\n")
    me = stale_compaction_claim(8)

    def alive(c: Any) -> bool:
        return str(c.claimant) == str(live.claimant)

    assert acquire_claim(base, me, alive, listed=True) is None
    assert not Path(f"{base}.1").exists()
    assert Path(f"{base}.3").exists()


def test_review_r9_1_stale_claim_of_a_live_run_is_kept(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """A stale compaction claim (its child exited) of a run that still
    lives is not deleted: that run may still release it by name. Once the
    run is dead (or ended, or its index is gone), it may go."""
    c = rig(tmp_path)
    rigs.append(c)
    c.engine.start()
    b = rig(tmp_path, slurm_of(c))
    rigs.append(b)
    old = ended_history(b.engine.state)
    directory = b.engine.state.history_dir("r")
    child = Claim(
        **{
            **stale_compaction_claim(1).__dict__,
            "claimant": c.engine.run_id,
        }
    )
    (directory / ".compacting.1").write_text(to_canonical(child) + "\n")
    b.engine.rule_names = ["r"]
    b.engine.start()
    assert b.engine.recovery is not None
    b.engine.recovery.shutdown()
    assert "not compacted" not in b.host.messages("warning")
    assert not (directory / f"{old}.jsonl").exists()
    assert sorted(p.name for p in directory.glob(".compacting.*")) == [".compacting.1"]
    released = b.engine.recovery._run_released
    assert not released(child, set())
    assert released(child, {c.engine.run_id})
    gone = stale_compaction_claim(2)  # no index
    assert released(gone, set())
    die(c)
    assert released(child, set())


def _set_header_host(r: Rig, host: str) -> None:
    """Rewrites the header of ``r``'s index in place (same inode: its flock
    stays held) to name another host."""
    path = r.engine.state.run_index(r.engine.run_id)
    first, rest = path.read_bytes().split(b"\n", 1)
    header = parse_document(RunIndexHeader, first.decode())
    import dataclasses

    header = dataclasses.replace(header, host=host)
    with open(path, "r+b") as f:
        f.write(to_line(header) + rest)
        f.truncate()


def test_review_r10_5_run_released_on_another_host(
    tmp_path: Path, rigs: list[Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_run_released` for a run of another host: by its index flock when
    both use flock, else by its heartbeat silence; an index without a
    header keeps the claim."""
    c = rig(tmp_path)
    rigs.append(c)
    c.engine.start()
    b = rig(tmp_path, slurm_of(c))
    rigs.append(b)
    b.engine.start()
    assert b.engine.recovery is not None
    released = b.engine.recovery._run_released
    child = Claim(**{**stale_compaction_claim(1).__dict__, "claimant": c.engine.run_id})
    _set_header_host(c, "elsewhere")
    assert not released(child, set())  # its flock is held
    die(c, host="elsewhere")
    assert released(child, set())  # its flock is free
    # Heartbeat mode on another host: silence.
    monkeypatch.setenv("SLS_TEST_LIVENESS", "heartbeat")
    h = rig(tmp_path, slurm_of(c))
    rigs.append(h)
    h.engine.start()
    assert h.engine.index is not None
    assert h.engine.index.liveness == "heartbeat"
    die(h, host="elsewhere")
    monkeypatch.delenv("SLS_TEST_LIVENESS")
    beat = Claim(**{**stale_compaction_claim(2).__dict__, "claimant": h.engine.run_id})
    b.now = h.now + 600
    assert not released(beat, set())
    b.now = h.now + 901
    assert released(beat, set())
    # An index without a header (torn): kept.
    torn = stale_compaction_claim(3)
    b.engine.state.run_index(torn.claimant).write_bytes(b"")
    assert not released(torn, set())


def test_review_r10_3_reassign_skips_a_replaced_claim(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """`_reassign_claim` does not overwrite a claim that is no longer ours
    (our number deleted and taken again)."""
    b = rig(tmp_path)
    rigs.append(b)
    b.engine.start()
    assert b.engine.recovery is not None
    recovery_ = b.engine.recovery
    base = tmp_path / ".compacting"
    held = acquire_claim(
        base, recovery_._claim_record("compaction", "r"), recovery_._claimant_alive
    )
    assert held is not None
    os.link(held, tmp_path / "keep")  # keep our inode allocated
    os.unlink(held)
    other = stale_compaction_claim(4)
    held.write_text(to_canonical(other) + "\n")
    recovery_._reassign_claim(held, os.getpid())
    assert parse_document(Claim, held.read_text().strip()) == other
    assert not list(tmp_path.glob(".*.tmp.*"))
    # Our own claim is rewritten with the child's pid.
    release_claim(held)
    assert held.exists()
    held.unlink()
    mine = acquire_claim(
        base, recovery_._claim_record("compaction", "r"), recovery_._claimant_alive
    )
    assert mine is not None
    recovery_._reassign_claim(mine, os.getppid())
    assert parse_document(Claim, mine.read_text().strip()).pid == os.getppid()
    release_claim(mine)
    assert not mine.exists()


def test_review_r7_3_oversized_blocker_releases_a_job_sent_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An oversized job that blocks another one is reported after the add:
    the job it releases is known to plan --serve, unblocked, and runs."""
    monkeypatch.setenv("SLS_TEST_PLAN_TASK_BYTES", "3000")
    r = Rig(tmp_path)
    r.engine.start()
    try:
        big = Job(
            jobid=1,
            output=[IOFile("shared/a.txt")],
            wildcards={"i": "a"},
            params={"text": "x" * 4000},
        )
        small = Job(jobid=2, output=[IOFile("shared/b.txt")], wildcards={"i": "b"})
        r.submit(big, small)
        r.cycle()
        assert [e[0] for e in r.host.kinds("error")] == [1]
        r.cycle()
        assert 2 in r.host.kinds("submission")
    finally:
        if r.engine.plan is not None:
            r.engine.plan.kill()
        if r.engine.index is not None and r.engine.index.fd >= 0:
            r.engine.index.close()


def test_adopted_worker_takes_a_slot_until_it_leaves(
    tmp_path: Path, rigs: list[Rig]
) -> None:
    """P10 (review P10R1-4): a worker adopted by the real recovery path
    counts against max_workers until it has left the queue."""
    from test_core import jobs

    a, _ = first_run_with_worker(tmp_path, rigs)
    die(a)
    b = second_run(tmp_path, rigs, a, max_workers=1)
    b.engine.start()
    assert len(b.engine.adopted_names) == 1
    assert b.engine.active_workers() == 1
    b.submit(*jobs(4, prefix="new"))
    before = len([c for c in b.cluster.calls if c[0] == "sbatch"])
    b.cycle(advance=100.0)
    b.cycle(advance=100.0)
    assert len([c for c in b.cluster.calls if c[0] == "sbatch"]) == before
    for job in b.cluster.jobs.values():
        job["state"] = "DONE"
    b.cycle(advance=100.0)
    b.cycle(advance=100.0)
    assert b.engine.active_workers() <= 1
    assert len([c for c in b.cluster.calls if c[0] == "sbatch"]) == before + 1
