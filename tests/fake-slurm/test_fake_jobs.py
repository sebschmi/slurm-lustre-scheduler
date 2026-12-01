"""Job states: pending, fatal reasons, MinJobAge, COMPLETING, SUSPENDED,
injected terminal states, accounting lag."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm, FakeSlurmError, procs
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
    """While the job is COMPLETING, sacct already shows its final state and
    End (as on turso, #14 F1); only the .batch step is still running."""
    fake.configure(completing_time=60)
    job_id = fake.sbatch(write_script(workdir / "a.sh", ":\n"), "-J", "c", cwd=workdir)
    job = fake.wait(job_id, {"COMPLETING"})
    assert fake.run("squeue", "-h", "-o", "%t").stdout == "CG\n"
    res = fake.run("sacct", "-j", str(job_id), "-n", "-P", "-o", "JobID,State,End")
    rows = [line.split("|") for line in res.stdout.splitlines()]
    assert rows[0][:2] == [str(job_id), "COMPLETED"]
    assert rows[0][2] != "Unknown"
    assert rows[1] == [f"{job_id}.batch", "RUNNING", "Unknown"]
    job = fake.wait(job_id)
    assert job.state == "COMPLETED"
    t_cg = next(t for t, s in job.history if s == "COMPLETING")
    assert job.end_time is not None
    assert job.end_time - t_cg >= fake.real(60)
    assert job.acct_end == t_cg
    res = fake.run("sacct", "-j", str(job_id), "-n", "-P", "-o", "JobID,State")
    assert res.stdout.splitlines()[:2] == [
        f"{job_id}|COMPLETED",
        f"{job_id}.batch|COMPLETED",
    ]


def test_default_completing_time_is_random_per_job(
    fake: FakeSlurm, workdir: Path
) -> None:
    """Default: COMPLETING lasts a seeded random 1-5 Slurm seconds."""
    script = write_script(workdir / "a.sh", ":\n")
    durations = []
    for _ in range(3):
        job = fake.wait(fake.sbatch(script, cwd=workdir))
        t_cg = next(t for t, s in job.history if s == "COMPLETING")
        assert job.end_time is not None
        durations.append(job.end_time - t_cg)
    for d in durations:
        assert fake.real(1) <= d <= fake.real(5) + 0.3
    assert len({round(d, 3) for d in durations}) > 1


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


def test_configuring_then_whole_second_start(fake: FakeSlurm, workdir: Path) -> None:
    """PrologFlags=Alloc: the allocation (SLURM_JOB_START_TIME, sacct Start)
    happens on a whole second, then the job is CONFIGURING (CF, node shown)
    for configuring_time, then the script starts."""
    fake.configure(configuring_time=90)  # 1.5 s
    out = workdir / "start"
    script = write_script(
        workdir / "a.sh", f"echo $SLURM_JOB_START_TIME $(date +%s.%N) > {out}\n"
    )
    job_id = fake.sbatch(script, "-J", "cf", cwd=workdir)
    fake.wait(job_id, {"CONFIGURING"})
    assert fake.run(*SQ).stdout == f"{job_id}|cf|CONFIGURING|None\n"
    assert fake.run("squeue", "-h", "-t", "CF", "-o", "%t|%R|%N").stdout == (
        "CF|fakenode01|fakenode01\n"
    )
    res = fake.run("sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "State,Start")
    state, start = res.stdout.strip().split("|")
    assert state == "RUNNING"
    assert start != "Unknown"
    job = fake.wait(job_id)
    start_env, launched = wait_file(out)[0].split()
    assert job.start_time is not None
    assert float(start_env) == job.start_env
    t_cf = next(t for t, s in job.history if s == "CONFIGURING")
    assert t_cf == job.start_time
    assert 0 <= job.start_time - float(start_env) < 0.2
    t_run = next(t for t, s in job.history if s == "RUNNING")
    assert t_run - t_cf >= fake.real(90)
    assert fake.real(90) <= float(launched) - float(start_env) < fake.real(90) + 0.4


def test_unaligned_start(fake: FakeSlurm, workdir: Path) -> None:
    fake.configure(align_start=False, configuring_time=0)
    job = fake.wait(fake.sbatch(write_script(workdir / "a.sh", ":\n"), cwd=workdir))
    assert job.start_time is not None
    assert job.start_env == int(job.start_time)
    assert job.start_time - job.submit_time < 0.3


def test_cancel_while_configuring(fake: FakeSlurm, workdir: Path) -> None:
    fake.configure(configuring_time=600)
    job_id = fake.sbatch(write_script(workdir / "a.sh", "touch ran\n"), cwd=workdir)
    fake.wait(job_id, {"CONFIGURING"})
    assert fake.run("scancel", str(job_id)).returncode == 0
    job = fake.wait(job_id)
    assert job.state == "CANCELLED"
    assert not (workdir / "ran").exists()


def test_show_state_rule(fake: FakeSlurm, workdir: Path) -> None:
    """A rule shows an arbitrary listed state (here STAGE_OUT) for a while;
    plain squeue lists it (not ended) and -t accepts every state name."""
    fake.add_rule(
        name="so", show_state="STAGE_OUT", show_state_after=0, show_state_for=60
    )
    job_id = fake.sbatch(
        write_script(workdir / "a.sh", "sleep 30\n"), "-J", "so", cwd=workdir
    )
    fake.wait(job_id, lambda j: j.display_state == "STAGE_OUT")
    assert fake.run(*SQ).stdout == f"{job_id}|so|STAGE_OUT|None\n"
    assert fake.run("squeue", "-h", "-t", "SO", "-o", "%t").stdout == "SO\n"
    assert fake.run("squeue", "-h", "-t", "running", "-o", "%t").stdout == ""
    fake.wait(job_id, lambda j: j.state == "RUNNING" and j.display_state is None)
    assert fake.run(*SQ).stdout == f"{job_id}|so|RUNNING|None\n"
    for name in (
        "CONFIGURING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESIZING",
        "REVOKED", "SIGNALING", "SPECIAL_EXIT", "STAGE_OUT", "STOPPED",
        "RESV_DEL_HOLD", "BOOT_FAIL", "DEADLINE", "OOM", "rq", "st", "si",
    ):  # fmt: skip
        assert fake.run("squeue", "-t", name).returncode == 0, name
    with pytest.raises(FakeSlurmError):
        fake.add_rule(name="x", show_state="COMPLETED")


def test_owner_death_stops_runners(tmp_path: Path, workdir: Path) -> None:
    """When the process that created the instance dies without shutdown,
    the runners kill their jobs and exit (#14 F9)."""
    code = (
        "import os, sys, time\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from pathlib import Path\n"
        "from fake_slurm import FakeSlurm\n"
        "from fake_slurm.testing import write_script\n"
        f"fs = FakeSlurm(Path({str(tmp_path / 'owned')!r}), time_factor=60)\n"
        "fs.add_rule(name='held', pending_forever=True)\n"
        f"w = Path({str(workdir)!r})\n"
        "s = write_script(w / 's.sh', 'sleep 300\\n')\n"
        "fs.sbatch(s, '-J', 'held', cwd=w)\n"
        "j = fs.sbatch(s, cwd=w)\n"
        "fs.wait(j, {'RUNNING'})\n"
        "print(fs.instance, flush=True)\n"
        "os.kill(os.getpid(), 9)\n"
    )
    res = subprocess.run(  # noqa: PLW1510
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    instance = res.stdout.strip()
    assert len(instance) == 16, res.stderr
    deadline = time.monotonic() + 10
    while procs.find(env_name="FAKE_SLURM_INSTANCE", env_value=instance):
        assert time.monotonic() < deadline, "runners outlived their owner"
        time.sleep(0.05)
