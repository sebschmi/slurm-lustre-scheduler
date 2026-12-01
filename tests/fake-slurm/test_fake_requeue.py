"""Requeue (JobRequeue=1, PreemptMode=REQUEUE on turso, #14 F2)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm, FakeSlurmError
from fake_slurm.testing import wait_file, write_script


def runs_script(workdir: Path) -> Path:
    log = workdir / "runs.log"
    return write_script(
        workdir / "r.sh",
        f'echo "run ${{SLURM_RESTART_COUNT:-0}}" >> {log}\n'
        'echo "out ${SLURM_RESTART_COUNT:-0}"\n'
        # Run 0 ignores SIGTERM (so it is SIGKILLed after KillWait); later
        # runs exit at once and leave a process behind (killed at once).
        'if [ "${SLURM_RESTART_COUNT:-0}" = 0 ]; then\n'
        "  trap '' TERM; while :; do sleep 0.05; done\n"
        "fi\n"
        "sleep 30 &\n",
    )


def sacct_rows(fake: FakeSlurm, job_id: int, *extra: str) -> list[str]:
    res = fake.run(
        "sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "JobID,State", *extra
    )
    assert res.returncode == 0
    return res.stdout.splitlines()


def test_requeue_is_the_default(fake: FakeSlurm, workdir: Path) -> None:
    script = write_script(workdir / "a.sh", ":\n")
    assert fake.job(fake.sbatch(script, cwd=workdir)).requeue is True
    assert fake.job(fake.sbatch(script, "--no-requeue", cwd=workdir)).requeue is False
    assert fake.job(fake.sbatch(script, "--requeue", cwd=workdir)).requeue is True
    no = write_script(workdir / "n.sh", ":\n", "#SBATCH --no-requeue\n")
    assert fake.job(fake.sbatch(no, cwd=workdir)).requeue is False
    res = fake.run(
        "sbatch",
        "--parsable",
        str(no),
        cwd=workdir,
        env={**os.environ, "SBATCH_REQUEUE": "1"},
    )
    assert fake.job(int(res.stdout)).requeue is True
    fake.configure(job_requeue=False)
    assert fake.job(fake.sbatch(script, cwd=workdir)).requeue is False


@pytest.mark.parametrize("how", ["preempt", "node_fail", "requeue"])
def test_requeued_job_runs_again(fake: FakeSlurm, workdir: Path, how: str) -> None:
    """A requeueable job that is preempted, hit by a node failure, or
    requeued runs again under the same id; sacct shows the latest record,
    and with -D also the earlier run with its PREEMPTED / NODE_FAIL /
    REQUEUED state."""
    log = workdir / "runs.log"
    job_id = fake.sbatch(runs_script(workdir), "-J", "rq", cwd=workdir)
    wait_file(log)
    fake.wait(job_id, {"RUNNING"})
    getattr(fake, how)(job_id)
    expected = {"preempt": "PREEMPTED", "node_fail": "NODE_FAIL"}.get(how, "REQUEUED")
    if how != "node_fail":
        # Requeue in progress: squeue shows REQUEUED while the processes are
        # being terminated (not ended, W1).
        job = fake.wait(job_id, lambda j: j.display_state == "REQUEUED")
        res = fake.run("squeue", "-h", "-o", "%T", "-j", str(job_id))
        assert res.stdout in ("REQUEUED\n", "PENDING\n")
    job = fake.wait(job_id, {"PENDING"})
    assert job.reason == "BeginTime"
    assert job.restart_count == 1
    res = fake.run("squeue", "-h", "-o", "%i|%T|%r")
    assert res.stdout == f"{job_id}|PENDING|BeginTime\n"
    assert sacct_rows(fake, job_id, "-D") == [
        f"{job_id}|{expected}",
        f"{job_id}|PENDING",
    ]
    job = fake.wait(job_id)
    assert job.state == "COMPLETED"
    assert wait_file(log, lines=2) == ["run 0", "run 1"]
    assert sacct_rows(fake, job_id) == [f"{job_id}|COMPLETED"]
    assert sacct_rows(fake, job_id, "--duplicates") == [
        f"{job_id}|{expected}",
        f"{job_id}|COMPLETED",
    ]
    # The output of the requeued run is appended.
    assert (workdir / f"slurm-{job_id}.out").read_text() == "out 0\nout 1\n"
    assert len(fake.jobs()) == 1
    # Each run's SIGKILL is recorded (#14 J1).
    kills = [s["t"] for s in job.signals if s["sig"] == "KILL"]
    assert len(kills) == 2
    assert job.start_time is not None
    assert kills[0] < job.start_time <= kills[1]


def test_scancel_wins_over_a_requeue_in_progress(
    fake: FakeSlurm, workdir: Path
) -> None:
    """A scancel while a requeue is in progress ends the job CANCELLED; it is
    not requeued (Slurm's job_signal, #14 J2)."""
    fake.configure(kill_wait=120)  # 2 s
    log = workdir / "runs.log"
    job_id = fake.sbatch(runs_script(workdir), cwd=workdir)
    wait_file(log)
    fake.wait(job_id, {"RUNNING"})
    fake.preempt(job_id)
    fake.wait(job_id, lambda j: j.display_state == "REQUEUED")
    assert fake.run("scancel", str(job_id)).returncode == 0
    res = fake.run("squeue", "-h", "-o", "%T", "-j", str(job_id))
    assert res.stdout == "COMPLETING\n"
    job = fake.wait(job_id)
    assert job.state == "CANCELLED"
    assert job.restart_count == 0
    assert log.read_text() == "run 0\n"
    res = fake.run("sacct", "-j", str(job_id), "-X", "-n", "-P", "-D", "-o", "State")
    assert res.stdout == f"CANCELLED by {os.getuid()}\n"


def test_not_requeueable_jobs_end(fake: FakeSlurm, workdir: Path) -> None:
    script = runs_script(workdir)
    a = fake.sbatch(script, "--no-requeue", cwd=workdir)
    fake.wait(a, {"RUNNING"})
    fake.preempt(a)
    assert fake.wait(a).state == "PREEMPTED"
    with pytest.raises(FakeSlurmError, match="not requeueable"):
        fake.requeue(a)


def test_requests_refused_while_pending(fake: FakeSlurm, workdir: Path) -> None:
    fake.add_rule(name="held", pending_forever=True)
    job_id = fake.sbatch(
        write_script(workdir / "a.sh", ":\n"), "-J", "held", cwd=workdir
    )
    for request in (fake.preempt, fake.node_fail, fake.suspend):
        with pytest.raises(FakeSlurmError, match="PENDING"):
            request(job_id)
