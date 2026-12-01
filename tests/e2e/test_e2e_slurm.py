"""e2e: Slurm going wrong (plan §1.1: existence check, fatal pending
reasons, worker states, cycle errors, co-process crashes)."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

from e2e_harness import Workflow
from snakemake_executor_plugin_slurm_lustre.formats import (
    RunIndexCancelled,
    RunIndexHeader,
    RunIndexLine,
    read_with_header,
)

COUNTED = """
rule all:
    input: expand("c/{i}/out.txt", i=range(2))

rule c:
    output: "c/{i}/out.txt"
    shell: "echo run >> c/{wildcards.i}.count; sleep 0.5; echo done > {output}"
"""


def counts(wf: Workflow) -> list[int]:
    return [
        len((wf.dir / f"c/{i}.count").read_text().splitlines())
        if (wf.dir / f"c/{i}.count").exists()
        else 0
        for i in range(2)
    ]


def index_lines(wf: Workflow) -> list[RunIndexLine]:
    (path,) = (wf.state / "runs").glob("*Z-*.jsonl")
    read = read_with_header(RunIndexHeader, RunIndexLine, path.read_bytes())
    return list(read.strict().lines)


def events(wf: Workflow) -> list[str]:
    return [type(line).__name__.removeprefix("RunIndex") for line in index_lines(wf)]


def test_e2e_sbatch_backoff(wf: Workflow) -> None:
    """An sbatch that fails without creating a job: not found, abandoned,
    released with a backoff, submitted again."""
    wf.write(COUNTED)
    (wf.dir / "c").mkdir()
    wf.fake.add_fault("sbatch", result="fail", create="never", count=1)
    result = wf.run(env={"SLS_TEST_BACKOFF_MIN_S": "2"})
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]
    assert events(wf)[:4] == ["Submitting", "Abandoned", "Submitting", "Submitted"]
    assert "sbatch of worker" in result.output
    assert len(wf.jobs()) == 1


def test_e2e_late_job_completes_before_sbatch_failure(wf: Workflow) -> None:
    """U1/V1: sbatch reports failure only after the job it created has run
    to completion. The existence check finds it ended and collects it; the
    tasks run once."""
    wf.write(COUNTED)
    (wf.dir / "c").mkdir()
    wf.fake.add_fault(
        "sbatch", result="fail", create="now", result_after_job_end=True, count=1
    )
    result = wf.run()
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]
    assert len(wf.jobs()) == 1
    assert "Abandoned" not in events(wf)
    assert events(wf)[:3] == ["Submitting", "Submitted", "Collected"]


def test_e2e_sbatch_failed_but_job_exists(wf: Workflow) -> None:
    """S2: sbatch fails, but the job exists and is still running: it is
    treated as submitted (batch.json renamed back) and collected normally."""
    wf.write(COUNTED.replace("sleep 0.5", "sleep 3"))
    (wf.dir / "c").mkdir()
    wf.fake.add_fault("sbatch", result="fail", create="now", count=1)
    # The job is still CONFIGURING when the check renames batch.json back,
    # so its worker finds it (a worker that starts while the batch is
    # tombstoned runs nothing; its tasks are simply held again).
    wf.fake.configure(configuring_time=3.0)
    result = wf.run()
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]
    assert len(wf.jobs()) == 1
    assert "exists although sbatch failed" in result.output


def test_e2e_late_created_job_is_cancelled(wf: Workflow) -> None:
    """T1: the job appears only after the client gave up. The existence
    check says not found (abandoned); when it appears, it is cancelled, and
    its tombstoned batch makes the worker run nothing. Each task runs once."""
    wf.write(COUNTED)
    (wf.dir / "c").mkdir()
    wf.fake.add_fault("sbatch", result="fail", create="later", create_delay=4, count=1)
    result = wf.run(env={"SLS_TEST_BACKOFF_MIN_S": "6"})
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]
    assert "Abandoned" in events(wf)


def test_e2e_fatal_pending_reason(wf: Workflow) -> None:
    wf.write(COUNTED)
    wf.fake.add_rule(
        name="sls-*", pending_forever=True, pending_reason="BadConstraints"
    )
    result = wf.run(settings={"fatal-pending-min-s": 2}, timeout=120)
    assert result.returncode != 0
    out = result.output
    # The cancel is logged at error level with everything needed to trace it.
    assert "cancelling worker sls-" in out, out
    assert "'BadConstraints'" in out
    assert "Slurm job 1000" in out
    assert "Submitted at" in out
    assert "rule c, jobid" in out
    assert "wildcards i=" in out
    assert "it was cancelled for the pending reason 'BadConstraints'" in out
    (job,) = wf.jobs()
    assert job.state == "CANCELLED"
    (cancel,) = [
        line for line in index_lines(wf) if isinstance(line, RunIndexCancelled)
    ]
    fatal = cancel.fatal_pending
    assert fatal is not None
    assert fatal.reason == "BadConstraints"
    assert fatal.slurm_job_id == "1000"
    assert fatal.last_seen_at - fatal.first_seen_at >= 2
    assert len(fatal.jobs) == 2


def test_e2e_transient_pending_reason_is_not_fatal(wf: Workflow) -> None:
    """A1: a fatal reason that disappears before it was confirmed (2 polls
    spanning fatal_pending_min_s) does not cancel the worker."""
    wf.write(COUNTED)
    wf.fake.add_rule(name="sls-*", pending_time=3, pending_reason="BadConstraints")
    result = wf.run(settings={"fatal-pending-min-s": 30})
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]
    assert "cancelling worker" not in result.output


def test_pending_reason_is_not_a_failure(wf: Workflow) -> None:
    wf.write(COUNTED)
    wf.fake.add_rule(name="sls-*", pending_time=3, pending_reason="ReqNodeNotAvail")
    result = wf.run(settings={"fatal-pending-min-s": 0})
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]


def test_e2e_suspended_worker_is_not_ended(wf: Workflow) -> None:
    """W1: SUSPENDED (and CONFIGURING, COMPLETING) are not ended: never
    collected or re-held."""
    wf.write(COUNTED.replace("sleep 0.5", "sleep 4"))
    (wf.dir / "c").mkdir()
    proc = wf.start()
    wf.wait_for(
        lambda: any(j.state == "RUNNING" for j in wf.jobs()), what="a running worker"
    )
    (job,) = wf.jobs()
    time.sleep(1)
    wf.fake.suspend(job.id)
    time.sleep(4)  # several polls while suspended
    assert wf.fake.job(job.id).state == "SUSPENDED"
    wf.fake.resume(job.id)
    result = wf.wait(proc)
    assert result.returncode == 0, result
    assert counts(wf) == [1, 1]
    assert len(wf.jobs()) == 1


FIRST_RUN_SLOW = COUNTED.replace(
    "sleep 0.5",
    "if [ $(wc -l < c/{wildcards.i}.count) -le 1 ]; then sleep 60; fi",
)


def test_e2e_preempted_worker_is_rerun(wf: Workflow) -> None:
    """--no-requeue: a preempted worker ends PREEMPTED (never requeued by
    Slurm); its interrupted tasks are held again and run in a new worker."""
    wf.write(FIRST_RUN_SLOW)
    (wf.dir / "c").mkdir()
    proc = wf.start()
    wf.wait_for(
        lambda: (wf.dir / "c/0.count").exists() and (wf.dir / "c/1.count").exists(),
        what="tasks started",
    )
    (job,) = wf.jobs()
    wf.fake.preempt(job.id)
    result = wf.wait(proc)
    assert result.returncode == 0, result
    assert wf.fake.job(job.id).state == "PREEMPTED"
    assert len(wf.jobs()) == 2
    assert counts(wf) == [2, 2]
    # A censored "interrupted" observation was written for each task.
    history = "".join(
        p.read_text() for p in (wf.state / "history" / "c").glob("*Z-*.jsonl")
    )
    assert history.count('"outcome":"interrupted"') == 2
    assert history.count('"outcome":"ok"') == 2


def test_e2e_cycle_error_budget(wf: Workflow) -> None:
    """D11: with squeue failing, cycles fail; after max_cycle_error_time the
    held jobs are reported as errors."""
    wf.write(COUNTED)
    wf.fake.add_fault("squeue", result="fail", count=None)
    result = wf.run(settings={"max-cycle-error-time": 4}, timeout=120)
    assert result.returncode != 0
    assert "status cycle failed" in result.output
    assert "max_cycle_error_time" in result.output
    assert wf.jobs() == []


def plan_pids(wf: Workflow, snakemake_pid: int) -> list[int]:
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            cmd = Path(f"/proc/{entry}/cmdline").read_bytes().split(b"\0")
            stat = Path(f"/proc/{entry}/stat").read_text()
        except OSError:
            continue
        ppid = int(stat[stat.rindex(")") + 2 :].split()[1])
        if ppid == snakemake_pid and b"--serve" in cmd:
            found.append(int(entry))
    return found


def test_e2e_coprocess_crash_and_replay(wf: Workflow) -> None:
    wf.write(COUNTED)
    (wf.dir / "c").mkdir()
    proc = wf.start(settings={"hold-time": 6})
    wf.wait_for(lambda: "holding 2 jobs" in wf.output(), what="held jobs")
    (pid,) = plan_pids(wf, proc.pid)
    os.kill(pid, signal.SIGKILL)
    result = wf.wait(proc)
    assert result.returncode == 0, result
    assert "restarting plan --serve" in result.output
    assert counts(wf) == [1, 1]
