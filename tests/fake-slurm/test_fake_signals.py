"""Signals and process tracking: --signal jitter, SIGTERM to all processes
then SIGKILL after KillWait (walltime, scancel, preemption), NODE_FAIL,
subreaper + tag tracking, runner death, cleanup."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path
from typing import Any

import pytest

from fake_slurm import FakeSlurm
from fake_slurm.runner import usr1_jitter
from fake_slurm.testing import pid_alive, wait_file, write_script

# How late the runner may act on a deadline (tick 20 ms plus a loaded CI
# machine).
LATE = 0.3

# A helper that ignores SIGTERM (logging it) and runs until SIGKILL.
STUBBORN = """#!/bin/bash
trap 'echo "$1 TERM $(date +%s.%N)" >> "$2"' TERM
echo $$ > "$3"
while :; do sleep 0.05; done
"""


def stubborn(workdir: Path) -> Path:
    path = workdir / "stubborn.sh"
    path.write_text(STUBBORN)
    path.chmod(0o755)
    return path


def term_times(log: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if log.exists():
        for line in log.read_text().splitlines():
            who, _, t = line.split()
            out.setdefault(who, float(t))
    return out


def signal_times(job_signals: list[dict[str, Any]], sig: str) -> list[float]:
    return [s["t"] for s in job_signals if s["sig"] == sig]


def test_usr1_jitter(fake: FakeSlurm, workdir: Path) -> None:
    """--signal=B:USR1@T reaches the batch shell at a seeded random point in
    [T+60 s, T] before the end time (R6), here scaled by the time factor."""
    log = workdir / "usr1.log"
    script = write_script(
        workdir / "u.sh",
        f"trap 'echo $SLURM_JOB_ID $(date +%s.%N) >> {log}; exit 0' USR1\n"
        "while :; do sleep 0.02; done\n",
        "#SBATCH --time=3\n#SBATCH --signal=B:USR1@60\n",
    )
    ids = [fake.sbatch(script, cwd=workdir) for _ in range(5)]
    lines = wait_file(log, lines=len(ids), timeout=15)
    arrived = {int(a): float(b) for a, b in (line.split() for line in lines)}
    jitters = []
    for job_id in ids:
        job = fake.wait(job_id)
        assert job.state == "COMPLETED"
        assert job.end_env is not None
        assert job.usr1_jitter is not None
        assert job.usr1_at is not None
        jitters.append(job.usr1_jitter)
        # Deterministic for (seed, job id), within [0, 60].
        assert job.usr1_jitter == usr1_jitter(1, job_id, 60.0)
        assert 0.0 <= job.usr1_jitter <= 60.0
        nominal = job.end_env - fake.real(60)
        assert job.usr1_at == pytest.approx(nominal - fake.real(job.usr1_jitter))
        assert nominal - fake.real(60) - 0.01 <= arrived[job_id]
        assert arrived[job_id] <= nominal + 0.4
        assert arrived[job_id] >= job.usr1_at - 0.01
        [usr1] = [s for s in job.signals if s["sig"] == "USR1"]
        assert usr1["to"] == "batch"
        assert usr1["pids"] == [job.batch_pid]
    assert len(set(jitters)) == len(jitters)
    assert usr1_jitter(2, ids[0], 60.0) != jitters[0]


def test_usr1_fixed_jitter_and_steps(fake: FakeSlurm, workdir: Path) -> None:
    """A rule can fix the jitter; without B: the signal goes to the job
    steps only, and the fake has none, so no process gets it."""
    fake.add_rule(name="*", usr1_jitter=0)
    nolog = workdir / "nousr1.log"
    quiet = write_script(
        workdir / "q.sh",
        f"trap 'echo got >> {nolog}' USR1\n"
        f"bash -c 'trap \"echo got >> {nolog}\" USR1; sleep 3' &\nsleep 1.5\n",
        "#SBATCH --time=1\n#SBATCH --signal=USR1@30\n",
    )
    quiet_id = fake.sbatch(quiet, cwd=workdir)
    log = workdir / "usr1.log"
    child = workdir / "child.sh"
    child.write_text(
        f"#!/bin/bash\ntrap 'echo child $(date +%s.%N) >> {log}; exit 0' USR1\n"
        "while :; do sleep 0.02; done\n"
    )
    child.chmod(0o755)
    script = write_script(
        workdir / "u.sh",
        f"trap 'echo batch $(date +%s.%N) >> {log}; exit 0' USR1\n{child} &\n"
        "while :; do sleep 0.02; done\n",
        "#SBATCH --time=2\n#SBATCH --signal=B:USR1@30\n",
    )
    job_id = fake.sbatch(script, cwd=workdir)
    [line] = wait_file(log)
    who, t = line.split()
    job = fake.wait(job_id)
    assert who == "batch"
    assert job.end_env is not None
    assert job.usr1_jitter == 0
    assert float(t) == pytest.approx(job.end_env - fake.real(30), abs=0.3)
    quiet_job = fake.wait(quiet_id)
    [usr1] = [s for s in quiet_job.signals if s["sig"] == "USR1"]
    assert (usr1["to"], usr1["pids"]) == ("steps", [])
    assert not nolog.exists()


@pytest.mark.parametrize("how", ["walltime", "scancel", "preempt"])
def test_sigterm_all_then_killwait(fake: FakeSlurm, workdir: Path, how: str) -> None:
    """Walltime end, scancel and preemption send SIGTERM to every process of
    the job (the batch shell included), then SIGKILL after KillWait
    (#4 P3, D9). Walltime: at END + OverTimeLimit."""
    log = workdir / "term.log"
    helper = stubborn(workdir)
    script = write_script(
        workdir / "s.sh",
        f"setsid {helper} child {log} {workdir}/child.pid &\n"
        f"exec {helper} batch {log} {workdir}/batch.pid\n",
        "#SBATCH --time=1\n",
    )
    job_id = fake.sbatch(script, "-J", how, "--no-requeue", cwd=workdir)
    wait_file(workdir / "child.pid")
    wait_file(workdir / "batch.pid")
    pids = [int((workdir / f"{w}.pid").read_text()) for w in ("batch", "child")]
    t_req = time.time()
    if how == "scancel":
        assert fake.run("scancel", str(job_id)).returncode == 0
        expected_state = "CANCELLED"
    elif how == "preempt":
        fake.preempt(job_id)
        expected_state = "PREEMPTED"
    else:
        expected_state = "TIMEOUT"
    job = fake.wait(job_id)
    assert job.state == expected_state
    assert job.end_env is not None
    [t_term] = signal_times(job.signals, "TERM")
    [t_kill] = signal_times(job.signals, "KILL")
    if how == "walltime":
        expected = job.end_env + fake.real(60)
        assert expected <= t_term <= expected + LATE
        assert job.reason == "TimeLimit"
    else:
        assert t_req - 0.05 <= t_term <= t_req + 0.5
    assert fake.real(30) <= t_kill - t_term <= fake.real(30) + LATE
    terms = term_times(log)
    assert set(terms) == {"batch", "child"}
    for t in terms.values():
        assert t_term - 0.05 <= t < t_kill
    term = next(s for s in job.signals if s["sig"] == "TERM")
    assert set(pids) <= set(term["pids"])
    for pid in pids:
        assert not pid_alive(pid)
    assert job.exit_code == "0:9"


def test_preempt_after_rule(fake: FakeSlurm, workdir: Path) -> None:
    fake.add_rule(name="victim", preempt_after=30)
    job_id = fake.sbatch(
        write_script(workdir / "s.sh", "sleep 30\n"),
        "-J",
        "victim",
        "--no-requeue",
        cwd=workdir,
    )
    job = fake.wait(job_id)
    assert job.state == "PREEMPTED"
    assert job.start_time is not None
    [t_term] = signal_times(job.signals, "TERM")
    assert fake.real(30) <= t_term - job.start_time <= fake.real(30) + LATE
    res = fake.run("sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "State")
    assert res.stdout == "PREEMPTED\n"


@pytest.mark.parametrize("injected", ["request", "rule"])
def test_node_fail(fake: FakeSlurm, workdir: Path, injected: str) -> None:
    """NODE_FAIL: every process of the job is killed with SIGKILL at once,
    nothing gets SIGTERM."""
    if injected == "rule":
        fake.add_rule(name="nf", node_fail_after=30)
    log = workdir / "term.log"
    helper = stubborn(workdir)
    script = write_script(
        workdir / "s.sh",
        f"setsid {helper} child {log} {workdir}/child.pid &\n"
        f"exec {helper} batch {log} {workdir}/batch.pid\n",
    )
    job_id = fake.sbatch(script, "-J", "nf", "--no-requeue", cwd=workdir)
    wait_file(workdir / "child.pid")
    wait_file(workdir / "batch.pid")
    pids = [int((workdir / f"{w}.pid").read_text()) for w in ("batch", "child")]
    if injected == "request":
        fake.node_fail(job_id)
    job = fake.wait(job_id)
    assert job.state == "NODE_FAIL"
    assert job.reason == "NodeDown"
    assert signal_times(job.signals, "TERM") == []
    assert not log.exists()
    for pid in pids:
        assert not pid_alive(pid)
    res = fake.run("sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "State")
    assert res.stdout == "NODE_FAIL\n"
    res = fake.run("squeue", "-t", "all", "-h", "-o", "%T|%r")
    assert res.stdout == "NODE_FAIL|NodeDown\n"


def test_job_processes_tracked(fake: FakeSlurm, workdir: Path) -> None:
    """Processes are tracked by subreaper and the job tag, so setsid, a
    double fork and a cleared environment do not escape (R22)."""
    helper = stubborn(workdir)
    log = workdir / "term.log"
    script = write_script(
        workdir / "s.sh",
        # The batch shell must outlive the SIGTERM until KillWait: a shell
        # that dies at once gets its leftovers SIGKILLed (like slurmstepd)
        # before the helpers' traps can log their SIGTERM.
        "trap ':' TERM\n"
        f"{helper} plain {log} {workdir}/plain.pid &\n"
        f"setsid {helper} setsid {log} {workdir}/setsid.pid &\n"
        # Double fork with a cleared environment: no tag, reparented to the
        # runner (subreaper) when the subshell exits.
        f"( env -i {helper} envless {log} {workdir}/envless.pid & )\n"
        f"( setsid {helper} daemon {log} {workdir}/daemon.pid & )\n"
        "while :; do sleep 0.05; done\n",
    )
    job_id = fake.sbatch(script, cwd=workdir)
    names = ("plain", "setsid", "envless", "daemon")
    for name in names:
        wait_file(workdir / f"{name}.pid")
    pids = {n: int((workdir / f"{n}.pid").read_text()) for n in names}
    job = fake.job(job_id)
    assert job.runner_pid is not None
    for name in ("envless", "daemon"):
        with open(f"/proc/{pids[name]}/stat") as f:
            ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        assert ppid == job.runner_pid, name
    with open(f"/proc/{pids['envless']}/environ", "rb") as f:
        assert b"SLURM_JOB_ID" not in f.read()
    fake.run("scancel", str(job_id))
    job = fake.wait(job_id)
    assert job.state == "CANCELLED"
    assert set(term_times(log)) == set(names)
    for name, pid in pids.items():
        assert not pid_alive(pid), name


def test_runner_death_is_node_fail(fake: FakeSlurm, workdir: Path) -> None:
    """If the runner dies (kill -9), the next squeue marks the job NODE_FAIL
    and kills its processes found by the SLURM_JOB_ID tag."""
    helper = stubborn(workdir)
    log = workdir / "term.log"
    script = write_script(
        workdir / "s.sh",
        f"setsid {helper} child {log} {workdir}/child.pid &\n"
        "while :; do sleep 0.05; done\n",
    )
    job_id = fake.sbatch(script, cwd=workdir)
    wait_file(workdir / "child.pid")
    child = int((workdir / "child.pid").read_text())
    job = fake.wait(job_id, lambda j: j.runner_pid is not None)
    assert job.runner_pid is not None
    os.kill(job.runner_pid, signal.SIGKILL)
    deadline = time.monotonic() + 5
    while pid_alive(job.runner_pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert pid_alive(child)
    res = fake.run("squeue", "-t", "all", "-h", "-o", "%i|%T")
    assert res.stdout == f"{job_id}|NODE_FAIL\n"
    deadline = time.monotonic() + 5
    while pid_alive(child) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not pid_alive(child)


def test_shutdown_leaves_nothing(fake: FakeSlurm, workdir: Path) -> None:
    """FakeSlurm.shutdown() stops runners (which kill their jobs, also
    untagged processes) and late-job runners; nothing is left over."""
    fake.add_rule(name="held", pending_forever=True)
    helper = stubborn(workdir)
    log = workdir / "term.log"
    script = write_script(
        workdir / "s.sh",
        f"( env -i {helper} envless {log} {workdir}/envless.pid & )\n"
        "while :; do sleep 0.05; done\n",
    )
    running = fake.sbatch(script, cwd=workdir)
    held = fake.sbatch(script, "-J", "held", cwd=workdir)
    fake.add_fault("sbatch", result="fail", create="later", create_delay=3600)
    assert fake.run("sbatch", str(script), cwd=workdir).returncode == 1
    wait_file(workdir / "envless.pid")
    envless = int((workdir / "envless.pid").read_text())
    assert fake.processes()
    assert fake.shutdown() == []
    assert fake.processes() == {}
    assert not pid_alive(envless)
    assert fake.job(running).state == "NODE_FAIL"
    assert fake.job(held).ended


def test_leftovers_killed_once_batch_exits(fake: FakeSlurm, workdir: Path) -> None:
    """After scancel, a batch shell that exits on SIGTERM leaves a child
    that ignores it: the child is killed at once, not after KillWait
    (#14 F5)."""
    fake.configure(kill_wait=600)  # 10 s
    helper = stubborn(workdir)
    log = workdir / "term.log"
    script = write_script(
        workdir / "s.sh",
        f"trap 'exit 0' TERM\n{helper} child {log} {workdir}/child.pid &\n"
        "while :; do sleep 0.02; done\n",
    )
    job_id = fake.sbatch(script, cwd=workdir)
    wait_file(workdir / "child.pid")
    child = int((workdir / "child.pid").read_text())
    t0 = time.time()
    fake.run("scancel", str(job_id))
    job = fake.wait(job_id, timeout=5)
    assert job.state == "CANCELLED"
    assert not pid_alive(child)
    [t_kill] = signal_times(job.signals, "KILL")
    assert t_kill - t0 < 1.0


def test_real_time_kill_wait_and_over_time_limit(
    fake: FakeSlurm, workdir: Path
) -> None:
    """kill_wait_real / over_time_limit_real are unscaled seconds (#14 F6)."""
    fake.configure(kill_wait_real=0.8, over_time_limit_real=0.3)
    script = write_script(
        workdir / "s.sh",
        "trap '' TERM\nwhile :; do sleep 0.02; done\n",
        "#SBATCH -t 1\n",
    )
    job = fake.wait(fake.sbatch(script, cwd=workdir))
    assert job.state == "TIMEOUT"
    assert job.end_env is not None
    [t_term] = signal_times(job.signals, "TERM")
    [t_kill] = signal_times(job.signals, "KILL")
    assert job.end_env + 0.3 <= t_term <= job.end_env + 0.3 + LATE
    assert 0.8 <= t_kill - t_term <= 0.8 + LATE


def test_timeout_jitter(fake: FakeSlurm, workdir: Path) -> None:
    """The time limit may be enforced up to timeout_jitter_max late."""
    fake.configure(timeout_jitter_max=30)
    script = write_script(workdir / "s.sh", "sleep 30\n", "#SBATCH -t 1\n")
    jobs = [fake.sbatch(script, cwd=workdir) for _ in range(3)]
    lates = []
    for job_id in jobs:
        job = fake.wait(job_id)
        assert job.state == "TIMEOUT"
        assert job.term_at is not None
        assert job.end_env is not None
        late = job.term_at - job.end_env - fake.real(60)
        assert 0 <= late <= fake.real(30)
        lates.append(late)
    assert len(set(lates)) == len(lates)


def test_node_fail_with_delayed_or_no_kill(fake: FakeSlurm, workdir: Path) -> None:
    """The node can fail with the processes still running: NODE_FAIL at
    once, the processes are killed later, or never (#14 F11)."""
    pids = workdir / "pids"
    script = write_script(
        workdir / "s.sh", f"echo $$ >> {pids}\nwhile :; do sleep 0.02; done\n"
    )
    late = fake.sbatch(script, cwd=workdir)
    never = fake.sbatch(script, cwd=workdir)
    lines = wait_file(pids, lines=2)
    fake.wait(late, {"RUNNING"})
    fake.wait(never, {"RUNNING"})
    by_job = {fake.job(j).batch_pid: j for j in (late, never)}
    pid_of = {by_job[int(p)]: int(p) for p in lines}
    fake.node_fail(late, kill_after=60)  # 1 s
    fake.node_fail(never, kill_after=None)
    for job_id in (late, never):
        job = fake.wait(job_id)
        assert job.state == "NODE_FAIL"
        assert job.restart_count == 0  # not requeued while processes run
        assert pid_alive(pid_of[job_id])
    deadline = time.monotonic() + 5
    while pid_alive(pid_of[late]) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not pid_alive(pid_of[late])
    assert pid_alive(pid_of[never])
    assert fake.shutdown() == []
    assert not pid_alive(pid_of[never])
