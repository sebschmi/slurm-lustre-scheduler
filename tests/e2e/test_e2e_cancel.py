"""e2e: stopping (plan §1.1 cancel, D22, R2)."""

from __future__ import annotations

import os
import signal

from e2e_harness import Workflow

LONG = """
rule all:
    input: expand("l/{i}/out.txt", i=range(2))

rule l:
    output: "l/{i}/out.txt"
    shell: "echo started > l/{wildcards.i}.started; sleep 120; echo ok > {output}"
"""


def active_has_end(wf: Workflow) -> bool:
    return '"event":"end"' in (wf.state / "runs" / "active.jsonl").read_text()


def index_text(wf: Workflow) -> str:
    (path,) = (wf.state / "runs").glob("*Z-*.jsonl")
    return path.read_text()


def test_e2e_ctrl_c_cancels_workers(wf: Workflow) -> None:
    wf.write(LONG)
    (wf.dir / "l").mkdir()
    proc = wf.start()
    wf.wait_for(
        lambda: (wf.dir / "l/0.started").exists() and (wf.dir / "l/1.started").exists(),
        what="running tasks",
    )
    os.killpg(proc.pid, signal.SIGINT)  # Ctrl-C: the foreground process group
    result = wf.wait(proc, timeout=120)
    assert result.returncode != 0
    assert all(job.state == "CANCELLED" for job in wf.jobs()), wf.jobs()
    assert '"event":"cancelled"' in index_text(wf)
    assert "cancelled 1 workers" in result.output
    # Pilot S4 (#28): the run waits for its cancelled workers, collects
    # them (interrupted: history records) and ends with an `end` record, so
    # the next run has nothing to recover.
    assert active_has_end(wf), result
    assert '"event":"collected"' in index_text(wf)
    history = "".join(p.read_text() for p in (wf.state / "history").rglob("*Z-*.jsonl"))
    assert history.count('"outcome":"interrupted"') == 2, history
    assert not list((wf.state / "workers").glob("*/*")), "worker dirs left"


def test_e2e_ctrl_c_without_waiting_leaves_the_run_to_recovery(wf: Workflow) -> None:
    """S10: with cancel_wait 0 the cancelled run gets no `end`; the next run
    recovers it (a kill -9 leaves the same state)."""
    wf.write(LONG)
    (wf.dir / "l").mkdir()
    proc = wf.start(settings={"cancel-wait": 0})
    wf.wait_for(
        lambda: (wf.dir / "l/0.started").exists() and (wf.dir / "l/1.started").exists(),
        what="running tasks",
    )
    os.killpg(proc.pid, signal.SIGINT)
    result = wf.wait(proc, timeout=120)
    assert result.returncode != 0
    assert not active_has_end(wf)


def test_e2e_ctrl_c_during_submit(wf: Workflow) -> None:
    """R2: Ctrl-C while sbatch hangs. sbatch runs in its own session and is
    not killed by the Ctrl-C; the status thread finishes the call (timeout),
    finds the job that sbatch created, and cancels it."""
    wf.write(LONG)
    (wf.dir / "l").mkdir()
    wf.fake.add_fault("sbatch", result="hang", create="now", count=1)
    proc = wf.start(settings={"slurm-cmd-timeout": 5})
    wf.wait_for(lambda: len(wf.jobs()) == 1, what="the created job")
    os.killpg(proc.pid, signal.SIGINT)
    result = wf.wait(proc, timeout=150)
    assert result.returncode != 0
    (job,) = wf.jobs()
    wf.fake.wait(job.id, timeout=60)
    assert wf.fake.job(job.id).state == "CANCELLED"
    # The worker never ran: collected while the run waits, then `end`.
    assert active_has_end(wf), result


def test_e2e_graceful_sigterm(wf: Workflow) -> None:
    """D22: SIGTERM to Snakemake (graceful stop): no more workers are
    submitted, held jobs are reported as errors, the running worker runs to
    completion."""
    wf.write(
        """
rule all:
    input: "same/a.txt", "same/b.txt"

rule s:
    output: "same/{n}.txt"
    shell: "touch {output}.started; sleep 6; echo ok > {output}"
"""
    )
    proc = wf.start()
    wf.wait_for(
        lambda: any((wf.dir / f"same/{n}.txt.started").exists() for n in "ab"),
        what="the first task",
    )
    os.kill(proc.pid, signal.SIGTERM)
    result = wf.wait(proc, timeout=120)
    assert result.returncode != 0
    done = [n for n in "ab" if (wf.dir / f"same/{n}.txt").exists()]
    assert len(done) == 1, result
    assert "Not run: Snakemake is terminating" in result.output
    assert len(wf.jobs()) == 1
    assert wf.jobs()[0].state == "COMPLETED"
    assert active_has_end(wf)


def test_e2e_error_without_keep_going_reports_held_jobs(wf: Workflow) -> None:
    wf.write(
        """
rule all:
    input: "same/a.txt", "same/b.txt"

rule s:
    output: "same/{n}.txt"
    shell: "exit 1"
"""
    )
    result = wf.run()
    assert result.returncode != 0
    assert "Not run: a job failed and --keep-going is not set" in result.output
    assert len(wf.jobs()) == 1
