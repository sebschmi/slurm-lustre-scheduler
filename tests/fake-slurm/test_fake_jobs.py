"""Job states: pending, fatal reasons, MinJobAge, COMPLETING, SUSPENDED,
injected terminal states, accounting lag."""

from __future__ import annotations

import time
from pathlib import Path

from fake_slurm import FakeSlurm
from fake_slurm.testing import proc_state, wait_file, write_script

SQ = ("squeue", "--me", "--noheader", "-o", "%i|%j|%T|%r")
SQ_ALL = ("squeue", "--me", "-t", "all", "--noheader", "-o", "%i|%j|%T")


def test_squeue_states_all_vs_default(fake: FakeSlurm, workdir: Path) -> None:
    """Plain squeue lists pending, running, suspended and completing jobs;
    -t all also lists ended jobs (within MinJobAge) in their terminal state
    (V1, W1)."""
    fake.add_rule(name="held", pending_forever=True)
    fake.configure(completing_time=600)  # 10 s in COMPLETING
    ok = fake.sbatch(write_script(workdir / "a.sh", ":\n"), "-J", "ok", cwd=workdir)
    bad = fake.sbatch(
        write_script(workdir / "b.sh", "exit 3\n"), "-J", "fails", cwd=workdir
    )
    held = fake.sbatch(write_script(workdir / "c.sh", ":\n"), "-J", "held", cwd=workdir)
    run = fake.sbatch(
        write_script(workdir / "d.sh", "sleep 30\n"), "-J", "run", cwd=workdir
    )
    fake.wait(run, {"RUNNING"})
    fake.wait(ok, {"COMPLETING"})
    fake.wait(bad, {"COMPLETING"})
    lines = set(fake.run(*SQ).stdout.splitlines())
    assert lines == {
        f"{ok}|ok|COMPLETING|None",
        f"{bad}|fails|COMPLETING|None",
        f"{held}|held|PENDING|Priority",
        f"{run}|run|RUNNING|None",
    }
    fake.configure(completing_time=0)
    # COMPLETING ends after completing_time as set when it began; end it now.
    for job_id in (ok, bad):
        with fake.state.locked_job(job_id) as job:
            job.completing_until = 0.0
    assert fake.wait(ok).state == "COMPLETED"
    assert fake.wait(bad).state == "FAILED"
    assert fake.job(bad).exit_code == "3:0"
    lines = set(fake.run(*SQ).stdout.splitlines())
    assert lines == {f"{held}|held|PENDING|Priority", f"{run}|run|RUNNING|None"}
    lines = set(fake.run(*SQ_ALL).stdout.splitlines())
    assert lines == {
        f"{ok}|ok|COMPLETED",
        f"{bad}|fails|FAILED",
        f"{held}|held|PENDING",
        f"{run}|run|RUNNING",
    }
    res = fake.run("squeue", "-t", "all", "-h", "-o", "%i|%r", "-j", str(bad))
    assert res.stdout == f"{bad}|NonZeroExitCode\n"
    # A single id of an ended job: listed with -t all, empty (rc 0) without,
    # as on turso.
    res = fake.run("squeue", "-h", "-o", "%i", "-j", str(ok))
    assert (res.returncode, res.stdout) == (0, "")


def test_min_job_age(fake: FakeSlurm, workdir: Path) -> None:
    """Ended jobs stay in squeue -t all for MinJobAge, then only sacct
    knows them; a single purged id makes squeue fail like real squeue."""
    fake.configure(min_job_age=90)  # 1.5 s
    job_id = fake.sbatch(write_script(workdir / "a.sh", ":\n"), "-J", "j", cwd=workdir)
    job = fake.wait(job_id)
    assert job.end_time is not None
    assert fake.run(*SQ).stdout == ""
    assert fake.run(*SQ_ALL).stdout == f"{job_id}|j|COMPLETED\n"
    time.sleep(max(0.0, job.end_time + fake.real(90) + 0.1 - time.time()))
    assert fake.run(*SQ_ALL).stdout == ""
    res = fake.run("squeue", "-j", str(job_id), "-t", "all")
    assert res.returncode == 1
    assert "Invalid job id specified" in res.stderr
    res = fake.run("sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "JobID,State")
    assert res.stdout == f"{job_id}|COMPLETED\n"
    # scancel of a purged id: invalid job id (rc 1).
    assert fake.run("scancel", str(job_id)).returncode == 1


def test_pending_and_fatal_reasons(fake: FakeSlurm, workdir: Path) -> None:
    """A configurable pending time and reason; a fatal reason never resolves
    until the job is cancelled (D19, U1)."""
    fake.add_rule(name="slow", pending_time=60, pending_reason="Resources")
    fake.add_rule(name="bad", pending_forever=True, pending_reason="BadConstraints")
    script = write_script(workdir / "s.sh", "sleep 30\n")
    slow = fake.sbatch(script, "-J", "slow", cwd=workdir)
    bad = fake.sbatch(script, "-J", "bad", cwd=workdir)
    t0 = time.time()
    assert set(fake.run(*SQ).stdout.splitlines()) == {
        f"{slow}|slow|PENDING|Resources",
        f"{bad}|bad|PENDING|BadConstraints",
    }
    job = fake.wait(slow, {"RUNNING"})
    assert job.start_time is not None
    assert job.start_time - job.submit_time >= fake.real(60)
    assert time.time() - t0 < fake.real(60) + 2
    time.sleep(0.5)
    assert f"{bad}|bad|PENDING|BadConstraints" in fake.run(*SQ).stdout
    res = fake.run("squeue", "-h", "-o", "%R", "-j", str(bad))
    assert res.stdout == "(BadConstraints)\n"
    assert fake.run("scancel", str(bad)).returncode == 0
    # A pending job is cancelled at once (no processes, no COMPLETING).
    job = fake.job(bad)
    assert job.state == "CANCELLED"
    assert job.start_time is None
    assert fake.run(*SQ).stdout.splitlines() == [f"{slow}|slow|RUNNING|None"]
    res = fake.run("sacct", "-j", str(bad), "-X", "-n", "-P", "-o", "State,Start")
    assert res.stdout.startswith("CANCELLED by ")
    assert res.stdout.endswith("|Unknown\n")


def test_default_pending_time(fake: FakeSlurm, workdir: Path) -> None:
    fake.configure(pending_time=30, pending_reason="Priority")
    job_id = fake.sbatch(write_script(workdir / "a.sh", ":\n"), cwd=workdir)
    assert fake.run(*SQ).stdout == f"{job_id}|a.sh|PENDING|Priority\n"
    job = fake.wait(job_id)
    assert job.start_time is not None
    assert job.start_time - job.submit_time >= fake.real(30)


def test_completing_kills_leftovers(fake: FakeSlurm, workdir: Path) -> None:
    """When the batch script exits, processes it left behind are killed
    (as slurmstepd does for the step), and the job is COMPLETING until
    they are gone."""
    pids = workdir / "pids"
    script = write_script(
        workdir / "s.sh",
        f"sleep 300 & echo $! >> {pids}\n"
        f"setsid sleep 300 & echo $! >> {pids}\n"
        "exit 0\n",
    )
    job_id = fake.sbatch(script, cwd=workdir)
    job = fake.wait(job_id)
    assert job.state == "COMPLETED"
    for pid in map(int, pids.read_text().split()):
        assert proc_state(pid) in (None, "Z", "X")


def test_completing_time(fake: FakeSlurm, workdir: Path) -> None:
    fake.configure(completing_time=60)
    job_id = fake.sbatch(write_script(workdir / "a.sh", ":\n"), "-J", "c", cwd=workdir)
    job = fake.wait(job_id, {"COMPLETING"})
    assert fake.run("squeue", "-h", "-o", "%t").stdout == "CG\n"
    # sacct (slurmdbd) still sees the job running until it has completed.
    res = fake.run("sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "State")
    assert res.stdout == "RUNNING\n"
    job = fake.wait(job_id)
    assert job.state == "COMPLETED"
    t_cg = next(t for t, s in job.history if s == "COMPLETING")
    assert job.end_time is not None
    assert job.end_time - t_cg >= fake.real(60)


def test_sacct_injected_states(fake: FakeSlurm, workdir: Path) -> None:
    """Injected terminal states for jobs whose script ended by itself, e.g.
    OUT_OF_MEMORY (no cgroups here), with sacct's exit code 0:125."""
    fake.add_rule(name="oom-*", final_state="OUT_OF_MEMORY")
    fake.add_rule(name="dl", final_state="DEADLINE", final_exit_code="0:0")
    fake.add_rule(name="bf", final_state="BOOT_FAIL")
    script = write_script(workdir / "s.sh", "exit 0\n")
    ids = {
        name: fake.sbatch(script, "-J", name, cwd=workdir)
        for name in ("oom-1", "dl", "bf", "plain")
    }
    for job_id in ids.values():
        fake.wait(job_id)
    res = fake.run(
        "sacct",
        "-X",
        "-n",
        "-P",
        "-o",
        "JobName,State,ExitCode",
        "-j",
        ",".join(map(str, ids.values())),
    )
    assert res.stdout.splitlines() == [
        "oom-1|OUT_OF_MEMORY|0:125",
        "dl|DEADLINE|0:0",
        "bf|BOOT_FAIL|0:0",
        "plain|COMPLETED|0:0",
    ]
    res = fake.run(*SQ_ALL)
    assert f"{ids['oom-1']}|oom-1|OUT_OF_MEMORY" in res.stdout.splitlines()


def test_sacct_lag(fake: FakeSlurm, workdir: Path) -> None:
    """The accounting view lags behind slurmctld by sacct_lag."""
    fake.configure(sacct_lag=60)  # 1 s
    job_id = fake.sbatch(write_script(workdir / "a.sh", ":\n"), "-J", "l", cwd=workdir)
    q = ("sacct", "--name=l", "-X", "-n", "-P", "-o", "JobID,State")
    assert fake.run(*q).stdout == ""
    job = fake.wait(job_id)
    assert fake.run(*SQ_ALL).stdout == f"{job_id}|l|COMPLETED\n"
    assert job.end_time is not None
    if time.time() < job.end_time + fake.real(60) - 0.2:
        assert fake.run(*q).stdout != f"{job_id}|COMPLETED\n"
    time.sleep(max(0.0, job.end_time + fake.real(60) + 0.1 - time.time()))
    assert fake.run(*q).stdout == f"{job_id}|COMPLETED\n"


def test_suspend_resume(fake: FakeSlurm, workdir: Path) -> None:
    """Injected suspension: processes stopped, state SUSPENDED (listed by
    plain squeue: not ended, W1); resume continues and extends the time
    limit by the suspended time."""
    out = workdir / "ticks"
    script = write_script(
        workdir / "s.sh",
        f"echo $$ > {out}.pid\nwhile :; do echo tick >> {out}; sleep 0.05; done\n",
    )
    job_id = fake.sbatch(script, "--time=1", "-J", "susp", cwd=workdir)
    wait_file(out)
    pid = int((workdir / "ticks.pid").read_text())
    fake.suspend(job_id)
    job = fake.wait(job_id, {"SUSPENDED"})
    term_before = job.term_at
    assert fake.run(*SQ).stdout == f"{job_id}|susp|SUSPENDED|None\n"
    assert proc_state(pid) == "T"
    n = len(out.read_text().splitlines())
    time.sleep(0.5)
    assert len(out.read_text().splitlines()) == n
    fake.resume(job_id)
    job = fake.wait(job_id, {"RUNNING"})
    assert job.term_at is not None
    assert term_before is not None
    assert job.term_at - term_before >= 0.4
    wait_file(out, lines=n + 2)
    assert fake.wait(job_id).state == "TIMEOUT"


def test_late_jobs_have_increasing_ids(fake: FakeSlurm, workdir: Path) -> None:
    script = write_script(workdir / "a.sh", ":\n")
    a = fake.sbatch(script, cwd=workdir)
    b = fake.sbatch(script, cwd=workdir)
    assert b == a + 1
    assert a == fake.config.first_job_id
