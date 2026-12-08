"""e2e: restart and recovery (plan §2, §6 P7): the Snakemake main process
dies (SIGKILL) or is cancelled while its workers run or have finished; the
next run (``--rerun-incomplete``, ``--nolock`` because the killed run left
Snakemake's lock behind) finds them, waits for the ones still running and
collects them (history only). The plugin never reports a job successful
without running it: Snakemake decides what to rerun, and with
``--rerun-incomplete`` it reruns the jobs the dead run started — after
their orphans have ended, never at the same time (no two writers).

Each task appends ``run`` to ``c/<i>.count``, sleeps ``$SLEEP_S`` seconds
(the environment reaches the task through the fake sbatch's
``--export=ALL``) and appends ``end``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

from e2e_harness import Workflow, marked_processes
from snakemake_executor_plugin_slurm_lustre.formats import (
    ActiveLine,
    RunIndexHeader,
    RunIndexLine,
    read_self_describing,
    read_with_header,
)

COUNTED = """
rule all:
    input: expand("c/{i}/out.txt", i=range(N))

rule c:
    output: "c/{i}/out.txt"
    shell: "echo run >> c/{wildcards.i}.count; sleep ${{SLEEP_S:-0.2}}; echo end >> c/{wildcards.i}.count; echo done > {output}"
"""

RESTART = ("--rerun-incomplete", "--nolock")


def counted(wf: Workflow, n: int = 2) -> None:
    wf.write(COUNTED.replace("range(N)", f"range({n})"))
    (wf.dir / "c").mkdir()


def count_lines(wf: Workflow, i: int) -> list[str]:
    path = wf.dir / f"c/{i}.count"
    return path.read_text().splitlines() if path.exists() else []


def counts(wf: Workflow, n: int = 2) -> list[int]:
    """How often each task started."""
    return [count_lines(wf, i).count("run") for i in range(n)]


def serial(wf: Workflow, n: int = 2) -> bool:
    """Whether every run of each task ended before the next one started
    (no two writers): ``run``, ``end``, ``run``, ``end``, ..."""
    for i in range(n):
        lines = count_lines(wf, i)
        if len(lines) % 2 or lines != ["run", "end"] * (len(lines) // 2):
            return False
    return True


def outputs_done(wf: Workflow, n: int = 2) -> bool:
    return all((wf.dir / f"c/{i}/out.txt").exists() for i in range(n))


def sbatch_running(wf: Workflow) -> bool:
    """Whether an sbatch of this test is running (hanging)."""
    for pid in marked_processes(wf.mark):
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(a.endswith(b"sbatch") for a in argv):
            return True
    return False


def kill(wf: Workflow, proc: subprocess.Popen[str]) -> None:
    """SIGKILL of the main process (its process group; Slurm commands and
    plan --serve run in their own sessions)."""
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def active(wf: Workflow) -> list[ActiveLine]:
    data = (wf.state / "runs" / "active.jsonl").read_bytes()
    return list(read_self_describing(ActiveLine, data).lines)


def runs(wf: Workflow) -> list[str]:
    return [str(x.run_id) for x in active(wf) if x.event == "start"]


def ends(wf: Workflow) -> dict[str, str | None]:
    return {
        str(x.run_id): (str(x.by) if x.by else None)
        for x in active(wf)
        if x.event == "end"
    }


def events(wf: Workflow, run_id: str) -> list[RunIndexLine]:
    data = (wf.state / "runs" / f"{run_id}.jsonl").read_bytes()
    return list(read_with_header(RunIndexHeader, RunIndexLine, data).lines)


def names(wf: Workflow, run_id: str) -> list[str]:
    return [type(e).__name__.removeprefix("RunIndex") for e in events(wf, run_id)]


def index_has(wf: Workflow, event: str) -> bool:
    for path in (wf.state / "runs").glob("*Z-*.jsonl"):
        if f'"event":"{event}"' in path.read_text():
            return True
    return False


def test_e2e_restart_collects_finished_workers_and_reruns(wf: Workflow) -> None:
    """A8, R4: the workers finished (ok, outputs written) after the main
    process died; the next run collects them for their history records,
    and Snakemake (--rerun-incomplete) runs their jobs again: the plugin
    never reports a job successful without running it."""
    counted(wf)
    proc = wf.start(settings={"slurm-poll-interval": 600})
    wf.wait_for(
        lambda: bool(wf.jobs()) and all(j.state == "COMPLETED" for j in wf.jobs()),
        what="the worker to finish",
    )
    kill(wf, proc)
    assert counts(wf) == [1, 1]
    assert outputs_done(wf)
    first = runs(wf)[0]
    result = wf.run(*RESTART)
    assert result.returncode == 0, result
    assert counts(wf) == [2, 2]
    assert serial(wf)
    assert len(wf.jobs()) == 2
    assert "not run again" not in result.output
    second = runs(wf)[1]
    assert ends(wf) == {first: second, second: None}
    assert names(wf, second)[0] == "Collected"
    # History: the orphans' records (with the dead run's id) and the
    # second run's own records, both in the second run's file.
    history = (wf.state / "history" / "c" / f"{second}.jsonl").read_text()
    assert history.count(f'"run_id":"{first}"') == 2
    assert history.count(f'"run_id":"{second}"') == 2


def test_e2e_orphan_finishes_later_then_reruns(wf: Workflow) -> None:
    """R4: the worker still runs when the next run starts: it is adopted,
    and the new jobs for the same outputs wait until it has ended (no two
    writers); then they run again (Snakemake decides, not the plugin)."""
    counted(wf)
    proc = wf.start(env={"SLEEP_S": "8"})
    wf.wait_for(lambda: counts(wf) == [1, 1], what="running tasks")
    kill(wf, proc)
    result = wf.run(*RESTART)
    assert result.returncode == 0, result
    assert counts(wf) == [2, 2]
    # The orphan's task ended before the new one started.
    assert serial(wf), [count_lines(wf, i) for i in range(2)]
    assert len(wf.jobs()) == 2
    second = runs(wf)[1]
    assert names(wf, second)[:2] == ["Adopted", "Collected"]
    assert "not run again" not in result.output


def test_e2e_sigkill_with_held_jobs(wf: Workflow) -> None:
    """H8: held jobs live only in memory; Snakemake schedules them again."""
    counted(wf)
    proc = wf.start(settings={"hold-time": 600, "calibration-runs": 0})
    wf.wait_for(lambda: "holding 2 jobs" in wf.output(), what="held jobs")
    kill(wf, proc)
    assert wf.jobs() == []
    result = wf.run(*RESTART)
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]
    first = runs(wf)[0]
    assert ends(wf)[first] == runs(wf)[1]


def test_e2e_sigkill_while_submitting(wf: Workflow) -> None:
    """S14: killed between `submitting` and a job: the existence check finds
    nothing; the worker counts as never submitted and its tasks run here."""
    counted(wf)
    wf.fake.add_fault("sbatch", result="hang", create="never", count=1)
    proc = wf.start()
    wf.wait_for(lambda: sbatch_running(wf), what="the hanging sbatch")
    kill(wf, proc)
    result = wf.run(*RESTART)
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]
    assert "1 never submitted" in result.output


def test_e2e_sbatch_failed_but_job_created(wf: Workflow) -> None:
    """S2: sbatch hung (and would fail) but created the job; the main
    process died meanwhile. Recovery's existence check finds the job, renames
    the batch back and adopts it: the new jobs wait until it has ended,
    then Snakemake runs them again."""
    counted(wf)
    wf.fake.add_fault("sbatch", result="hang", create="now", count=1)
    proc = wf.start(env={"SLEEP_S": "4"})
    wf.wait_for(lambda: len(wf.jobs()) == 1, what="the created job")
    kill(wf, proc)
    result = wf.run(*RESTART, env={"SLEEP_S": "4"})
    assert result.returncode == 0, result
    # Once by the adopted job (unless it started while its batch was
    # tombstoned: then it ran nothing), once by the new run; never at once.
    assert all(c in (1, 2) for c in counts(wf)), counts(wf)
    assert serial(wf)
    assert len(wf.jobs()) == 2
    second = runs(wf)[1]
    assert "Adopted" in names(wf, second)


def test_e2e_late_job_during_recovery(wf: Workflow) -> None:
    """U1: the crashed run's sbatch creates its job only after recovery
    concluded "not found": the tombstoned batch makes it run nothing, and
    the next poll cancels it. Each task runs once."""
    counted(wf)
    wf.fake.add_fault("sbatch", result="hang", create="later", create_delay=6, count=1)
    proc = wf.start()
    wf.wait_for(lambda: sbatch_running(wf), what="the hanging sbatch")
    kill(wf, proc)
    # The second run keeps polling until the late job has appeared.
    wf.write(
        COUNTED.replace("range(N)", "range(2)")
        + '\nrule wait:\n    output: "w/done"\n    shell: "sleep 10; touch {output}"\n'
    )
    result = wf.run(*RESTART, "c/0/out.txt", "c/1/out.txt", "w/done")
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]
    assert "never submitted" in result.output
    first = runs(wf)[0]
    late = [j for j in wf.jobs() if j.name == f"sls-{first}-1"]
    assert late, wf.jobs()


def test_e2e_restart_on_the_same_host(wf: Workflow) -> None:
    """The same host, flock mode: dead because its index lock is free and
    its pid is gone."""
    counted(wf)
    proc = wf.start(env={"SLEEP_S": "5"})
    wf.wait_for(lambda: counts(wf) == [1, 1], what="running tasks")
    kill(wf, proc)
    result = wf.run(*RESTART)
    assert result.returncode == 0, result
    assert "its process is gone" in result.output
    assert counts(wf) == [2, 2]
    assert serial(wf)


def test_e2e_restart_simulated_foreign_host(wf: Workflow) -> None:
    """A run of another host (SLS_TEST_HOSTNAME): in flock mode the free
    index lock proves it dead."""
    counted(wf)
    proc = wf.start(env={"SLEEP_S": "5", "SLS_TEST_HOSTNAME": "elsewhere"})
    wf.wait_for(lambda: counts(wf) == [1, 1], what="running tasks")
    kill(wf, proc)
    result = wf.run(*RESTART)
    assert result.returncode == 0, result
    assert "its run index is not locked" in result.output
    assert counts(wf) == [2, 2]
    assert serial(wf)
    assert len(wf.jobs()) == 2


def test_e2e_heartbeat_foreign_host(wf: Workflow) -> None:
    """R3: a heartbeat-mode run of another host is recovered once it has
    been silent long enough (15 min, here 4 s)."""
    counted(wf)
    proc = wf.start(
        env={
            "SLEEP_S": "12",
            "SLS_TEST_HOSTNAME": "elsewhere",
            "SLS_TEST_LIVENESS": "heartbeat",
            "SLS_TEST_HEARTBEAT_S": "1",
        }
    )
    wf.wait_for(lambda: counts(wf) == [1, 1], what="running tasks")
    wf.wait_for(lambda: index_has(wf, "alive"), what="a heartbeat")
    kill(wf, proc)
    time.sleep(5)
    result = wf.run(*RESTART, env={"SLS_TEST_FOREIGN_SILENCE_S": "4"})
    assert result.returncode == 0, result
    assert "it has been silent for" in result.output
    assert counts(wf) == [2, 2]
    assert serial(wf)
    assert len(wf.jobs()) == 2
    first = runs(wf)[0]
    assert not (wf.state / "runs" / f"{first}.recovering.1").exists()


def test_e2e_cancelled_run_recovered(wf: Workflow) -> None:
    """S10: a cancelled run (Ctrl-C) has no `end`; the next run recovers
    it (its workers were cancelled: their tasks run again)."""
    counted(wf)
    # Without waiting for the cancelled workers (cancel_wait 0): no `end`.
    proc = wf.start(env={"SLEEP_S": "60"}, settings={"cancel-wait": 0})
    wf.wait_for(lambda: counts(wf) == [1, 1], what="running tasks")
    os.killpg(proc.pid, signal.SIGINT)
    assert wf.wait(proc, timeout=120).returncode != 0
    first = runs(wf)[0]
    assert first not in ends(wf)
    result = wf.run(*RESTART)
    assert result.returncode == 0, result
    assert counts(wf) == [2, 2]
    assert ends(wf)[first] == runs(wf)[1]


TWO = """
rule a:
    input: expand("a/{i}/out.txt", i=range(2))

rule b:
    input: expand("b/{i}/out.txt", i=range(2))

rule c:
    output: "{g}/{i}/out.txt"
    shell: "echo run >> {wildcards.g}/{wildcards.i}.count; sleep ${{SLEEP_S:-0.2}}; echo done > {output}"
"""


def group_counts(wf: Workflow, g: str) -> list[int]:
    return [
        len(p.read_text().splitlines())
        if (p := wf.dir / f"{g}/{i}.count").exists()
        else 0
        for i in range(2)
    ]


def test_e2e_two_concurrent_runs(wf: Workflow) -> None:
    """#4 P8: two live runs in one workdir do not recover each other, and
    a cancel touches only the cancelled run's workers."""
    wf.write(TWO)
    for g in "ab":
        (wf.dir / g).mkdir()
    pa = wf.start("a", "--nolock", env={"SLEEP_S": "60"})
    wf.wait_for(lambda: group_counts(wf, "a") == [1, 1], what="run a")
    pb = wf.start("b", "--nolock", env={"SLEEP_S": "6"})
    wf.wait_for(lambda: group_counts(wf, "b") == [1, 1], what="run b")
    os.killpg(pa.pid, signal.SIGINT)
    assert wf.wait(pa, timeout=120).returncode != 0
    rb = wf.wait(pb)
    assert rb.returncode == 0, rb
    assert "recovered runs" not in rb.output
    states = {j.name.rsplit("-", 2)[0]: j.state for j in wf.jobs()}
    assert sorted(states.values()) == ["CANCELLED", "COMPLETED"], wf.jobs()
    assert group_counts(wf, "b") == [1, 1]
    ra_id, rb_id = runs(wf)
    # Run a collected its cancelled worker before it exited (P12 X4): both
    # runs ended on their own.
    assert ends(wf) == {ra_id: None, rb_id: None}


def test_e2e_two_simultaneous_recoveries(wf: Workflow, tmp_path: Path) -> None:
    """Two runs start while the dead run is unrecovered: the one holding the
    claim recovers it; the other skips it (busy)."""
    wf.write(TWO)
    for g in "ab":
        (wf.dir / g).mkdir()
    p1 = wf.start("a", env={"SLEEP_S": "5"})
    wf.wait_for(lambda: group_counts(wf, "a") == [1, 1], what="run 1")
    kill(wf, p1)
    hold = tmp_path / "hold"
    hold.mkdir()
    p2 = wf.start("a", *RESTART, env={"SLS_TEST_RECOVERY_HOLD": str(hold)})
    wf.wait_for(lambda: any(hold.iterdir()), what="run 2 holding its claim")
    p3 = wf.start("b", "--nolock")
    r3 = wf.wait(p3)
    (hold / "release").touch()
    r2 = wf.wait(p2)
    assert r2.returncode == 0, r2
    assert r3.returncode == 0, r3
    first, second, third = runs(wf)
    assert ends(wf)[first] == second
    # Run 1's tasks ran to the end (adopted), then again in run 2.
    assert group_counts(wf, "a") == [2, 2]
    assert group_counts(wf, "b") == [1, 1]
    assert names(wf, third)[0] == "Submitting"


def test_e2e_claimant_killed_during_recovery(wf: Workflow, tmp_path: Path) -> None:
    """S1: the recovering run dies after adopting (its flock claim goes with
    it); the next run recovers both dead runs and adopts the worker once."""
    counted(wf)
    p1 = wf.start(env={"SLEEP_S": "10"})
    wf.wait_for(lambda: counts(wf) == [1, 1], what="running tasks")
    kill(wf, p1)
    hold = tmp_path / "hold"
    hold.mkdir()
    p2 = wf.start(*RESTART, env={"SLS_TEST_RECOVERY_HOLD": str(hold)})
    wf.wait_for(lambda: any(hold.iterdir()), what="run 2 holding its claim")
    kill(wf, p2)
    result = wf.run(*RESTART)
    assert result.returncode == 0, result
    first, second, third = runs(wf)
    # Run 2 adopted, then died; run 3 marked it as recovered.
    assert names(wf, second) == ["Adopted", "Ended"]
    assert ends(wf)[first] == third
    assert ends(wf)[second] == third
    assert names(wf, third).count("Adopted") == 1
    assert counts(wf) == [2, 2]
    assert serial(wf)
    assert len(wf.jobs()) == 2
