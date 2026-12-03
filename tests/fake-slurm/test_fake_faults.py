"""Failure injection: sbatch, squeue, sacct and scancel (S2, T1, U1, V1)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm, FakeSlurmError
from fake_slurm.testing import write_script

SQ_ALL = ("squeue", "--me", "-t", "all", "--noheader", "-o", "%i|%j|%T")
SBATCH_ERROR = (
    "sbatch: error: Batch job submission failed: "
    "Socket timed out on send/recv operation\n"
)


def sacct_name(fake: FakeSlurm, name: str) -> str:
    res = fake.run("sacct", f"--name={name}", "-X", "-n", "-P", "-o", "JobID,State")
    assert res.returncode == 0
    return res.stdout


def test_sbatch_fails_but_job_exists(fake: FakeSlurm, workdir: Path) -> None:
    """sbatch exits non-zero although the job was created and runs (S2)."""
    fake.add_fault("sbatch", result="fail", create="now")
    script = write_script(workdir / "s.sh", "sleep 30\n")
    res = fake.run("sbatch", "--parsable", "-J", "sls-r-1", str(script), cwd=workdir)
    assert (res.returncode, res.stdout, res.stderr) == (1, "", SBATCH_ERROR)
    [job] = fake.jobs()
    fake.wait(job.id, {"RUNNING"})
    res = fake.run("squeue", "--me", "-h", "--name=sls-r-1", "-o", "%i|%T")
    assert res.stdout == f"{job.id}|RUNNING\n"
    # The fault was used up: the next sbatch works.
    assert fake.sbatch(script, cwd=workdir) == job.id + 1


def test_sbatch_hangs(fake: FakeSlurm, workdir: Path) -> None:
    """sbatch hangs (the client times out); with create=now the job exists
    anyway, with create=never it does not."""
    script = write_script(workdir / "s.sh", "sleep 30\n")
    fake.add_fault("sbatch", result="hang", create="now", name="made")
    fake.add_fault("sbatch", result="hang", create="never", name="lost")
    with pytest.raises(subprocess.TimeoutExpired):
        fake.run("sbatch", "-J", "made", str(script), cwd=workdir, timeout=0.5)
    with pytest.raises(subprocess.TimeoutExpired):
        fake.run("sbatch", "-J", "lost", str(script), cwd=workdir, timeout=0.5)
    [job] = fake.jobs()
    assert job.name == "made"
    fake.wait(job.id, {"RUNNING"})
    assert fake.run(*SQ_ALL).stdout == f"{job.id}|made|RUNNING\n"


def test_sbatch_hang_has_a_bound(fake: FakeSlurm, workdir: Path) -> None:
    fake.configure(hang_seconds=0.3)
    fake.add_fault("sbatch", result="hang", create="never")
    script = write_script(workdir / "s.sh", ":\n")
    t0 = time.monotonic()
    res = fake.run("sbatch", str(script), cwd=workdir)
    assert res.returncode == 1
    assert time.monotonic() - t0 >= 0.3


def test_late_job(fake: FakeSlurm, workdir: Path) -> None:
    """The job appears only after the client gave up (T1, U1): nothing in
    squeue or sacct right after the failed sbatch, the job later."""
    fake.add_fault("sbatch", result="fail", create="later", create_delay=60)
    script = write_script(workdir / "s.sh", "sleep 30\n")
    t0 = time.time()
    res = fake.run("sbatch", "--parsable", "-J", "late", str(script), cwd=workdir)
    assert (res.returncode, res.stdout) == (1, "")
    assert fake.run(*SQ_ALL).stdout == ""
    assert sacct_name(fake, "late") == ""
    [job] = fake.wait_for_job_count(1, timeout=10)
    assert job.submit_time - t0 >= fake.real(60)
    fake.wait(job.id, {"RUNNING"})
    assert fake.run(*SQ_ALL).stdout == f"{job.id}|late|RUNNING\n"
    assert sacct_name(fake, "late") == f"{job.id}|RUNNING\n"


def test_late_job_after_hang(fake: FakeSlurm, workdir: Path) -> None:
    fake.add_fault("sbatch", result="hang", create="later", create_delay=30)
    script = write_script(workdir / "s.sh", ":\n")
    with pytest.raises(subprocess.TimeoutExpired):
        fake.run("sbatch", "-J", "late2", str(script), cwd=workdir, timeout=0.2)
    assert fake.jobs() == []
    [job] = fake.wait_for_job_count(1, timeout=10)
    assert fake.wait(job.id).state == "COMPLETED"


def test_late_job_completes_before_failure(fake: FakeSlurm, workdir: Path) -> None:
    """The job runs to completion before sbatch reports its failure (V1):
    afterwards squeue -t all (within MinJobAge) and sacct show it ended."""
    fake.add_fault("sbatch", result="fail", create="now", result_after_job_end=True)
    out = workdir / "ran"
    script = write_script(workdir / "s.sh", f"touch {out}\n")
    res = fake.run("sbatch", "--parsable", "-J", "quick", str(script), cwd=workdir)
    assert (res.returncode, res.stderr) == (1, SBATCH_ERROR)
    assert out.exists()
    [job] = fake.jobs()
    assert job.state == "COMPLETED"
    assert fake.run(*SQ_ALL).stdout == f"{job.id}|quick|COMPLETED\n"
    assert fake.run("squeue", "--me", "-h").stdout == ""
    assert sacct_name(fake, "quick") == f"{job.id}|COMPLETED\n"


def test_sbatch_result_delay(fake: FakeSlurm, workdir: Path) -> None:
    """A slow but successful sbatch."""
    fake.add_fault("sbatch", result="ok", create="now", result_delay=30)
    script = write_script(workdir / "s.sh", ":\n")
    t0 = time.monotonic()
    res = fake.run("sbatch", "--parsable", str(script), cwd=workdir)
    assert res.returncode == 0
    assert int(res.stdout) == fake.jobs()[0].id
    assert time.monotonic() - t0 >= fake.real(30)


@pytest.mark.parametrize("command", ["squeue", "sacct"])
def test_squeue_sacct_fail_or_hang(fake: FakeSlurm, command: str) -> None:
    """squeue/sacct fail (exit 1, Slurm-like message) or hang; counts limit
    how many calls are affected (S2)."""
    fake.add_fault(command, result="fail", count=2)
    fake.add_fault(command, result="hang", count=1)
    for _ in range(2):
        res = fake.run(command)
        assert res.returncode == 1
        assert res.stdout == ""
        assert res.stderr.startswith(
            "slurm_load_jobs error:" if command == "squeue" else "sacct: error:"
        )
    with pytest.raises(subprocess.TimeoutExpired):
        fake.run(command, timeout=0.5)
    assert fake.run(command).returncode == 0
    assert all(f.count == 0 for f in fake.config.faults)


def test_unlimited_fault_until_cleared(fake: FakeSlurm) -> None:
    fake.add_fault("squeue", result="fail", count=None)
    for _ in range(3):
        assert fake.run("squeue").returncode == 1
    fake.clear_faults()
    assert fake.run("squeue").returncode == 0


def test_scancel_fails(fake: FakeSlurm, workdir: Path) -> None:
    """scancel fails, either without effect or after cancelling anyway."""
    script = write_script(workdir / "s.sh", "sleep 30\n")
    job_id = fake.sbatch(script, cwd=workdir)
    fake.wait(job_id, {"RUNNING"})
    fake.add_fault("scancel", result="fail")
    res = fake.run("scancel", str(job_id))
    assert res.returncode == 1
    assert res.stderr.startswith("scancel: error:")
    time.sleep(0.2)
    assert fake.job(job_id).state == "RUNNING"
    fake.add_fault("scancel", result="fail", effect=True)
    assert fake.run("scancel", str(job_id)).returncode == 1
    assert fake.wait(job_id).state == "CANCELLED"


def test_fault_validation(fake: FakeSlurm) -> None:
    with pytest.raises(FakeSlurmError):
        fake.add_fault("srun")
    with pytest.raises(FakeSlurmError):
        fake.add_fault("sbatch", result="ok", create="later")
    with pytest.raises(FakeSlurmError):
        fake.add_fault("sbatch", result="ok", create="never")
    with pytest.raises(FakeSlurmError):
        fake.configure(no_such_setting=1)


@pytest.mark.parametrize("command", ["squeue", "sacct", "scancel"])
def test_slow_but_successful(fake: FakeSlurm, command: str) -> None:
    fake.add_fault(command, result="ok", result_delay=60)  # 1 s
    t0 = time.monotonic()
    args = ["--me"] if command == "scancel" else []
    res = fake.run(command, *args)
    assert res.returncode == 0, res.stderr
    assert time.monotonic() - t0 >= 1.0
