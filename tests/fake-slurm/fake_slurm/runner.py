"""The detached per-job runner: plays slurmctld + slurmstepd for one job.

Started by sbatch in its own session. It waits out the pending time, runs
the batch script as its child (in a new session, with the SLURM_* variables),
delivers ``--signal``, enforces the time limit (SIGTERM to every process of
the job at END + OverTimeLimit, SIGKILL after KillWait), carries out
requests (scancel, preemption, NODE_FAIL, suspend/resume, scancel -s), and
writes every state change into the job record. It is a
``PR_SET_CHILD_SUBREAPER``, so it reaps and tracks daemonised descendants.

It exits when the job has ended and no process of the job is left, and
also, after killing the whole job, on SIGTERM/SIGINT/SIGHUP, when the state
directory disappears or when ``<state>/shutdown`` exists.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path
from types import FrameType

from . import procs
from .clock import Clock
from .model import (
    INSTANCE_ENV,
    JOB_KEY_ENV,
    TIME_FACTOR_ENV,
    Config,
    Job,
    State,
    now,
)
from .submit import create_job, load_incoming

SIGKILL = int(signal.SIGKILL)
SIGTERM = int(signal.SIGTERM)
SIGCONT = int(signal.SIGCONT)
SIGSTOP = int(signal.SIGSTOP)


def log(msg: str) -> None:
    t = time.time()
    stamp = time.strftime("%H:%M:%S", time.localtime(t))
    millis = int(t * 1000) % 1000
    sys.stderr.write(f"{stamp}.{millis:03d} [{os.getpid()}] {msg}\n")
    sys.stderr.flush()


def expand_path(pattern: str, job: Job, node: str) -> str:
    """Replace the filename patterns of --output/--error."""
    out = []
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "%" and i + 1 < len(pattern):
            n = pattern[i + 1]
            repl = {
                "%": "%",
                "j": str(job.id),
                "A": str(job.id),
                "x": job.name,
                "u": job.user,
                "N": node,
                "n": "0",
                "t": "0",
                "s": "batch",
            }.get(n)
            if repl is not None:
                out.append(repl)
                i += 2
                continue
        out.append(c)
        i += 1
    path = "".join(out)
    return path if os.path.isabs(path) else os.path.join(job.workdir, path)


class Runner:
    def __init__(self, state: State, job_id: int) -> None:
        self.state = state
        self.job_id = job_id
        self.cfg: Config = state.config()
        job = state.read_job(job_id)
        assert job is not None
        self.key = job.key
        self.clock = Clock(job.time_factor)
        self.jitter = usr1_jitter(self.cfg.seed, job_id, self.cfg.signal_jitter_max)
        self.batch_pid: int | None = None
        self.batch_status: int | None = None
        self.stop_signal: int | None = None

    # Processes -----------------------------------------------------------

    def find(self) -> dict[int, procs.ProcInfo]:
        return procs.find(root=os.getpid(), env_name=JOB_KEY_ENV, env_value=self.key)

    def reap(self) -> None:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            if pid == self.batch_pid:
                self.batch_status = status

    @property
    def batch_done(self) -> bool:
        return self.batch_pid is None or self.batch_status is not None

    def signal_all(self, job: Job, sig: int, t: float, what: str = "all") -> None:
        found = self.find()
        if what == "batch":
            found = {p: i for p, i in found.items() if p == self.batch_pid}
        elif what == "steps":
            found = {p: i for p, i in found.items() if p != self.batch_pid}
        sent = procs.send(found, sig)
        job.signals.append(
            {"t": t, "sig": procs.signal_name(sig), "to": what, "pids": sorted(sent)}
        )
        log(f"sent {procs.signal_name(sig)} to {what}: {sorted(sent)}")

    def kill_all_sync(self) -> None:
        for _ in range(500):
            found = self.find()
            if not found:
                break
            procs.send(found, SIGKILL)
            self.reap()
            time.sleep(0.01)
        self.reap()

    # Job phases ----------------------------------------------------------

    def start(self, job: Job, t: float) -> None:
        env: dict[str, str] = json.loads(
            (self.state.job_dir(job.id) / "env.json").read_text()
        )
        start_env, end_env = self.clock.env_times(t, job.time_limit_min)
        cpus = job.cpus_per_task or 1
        node = self.cfg.node_name
        slurm_env = {
            "SLURM_JOB_ID": str(job.id),
            "SLURM_JOBID": str(job.id),
            "SLURM_JOB_NAME": job.name,
            "SLURM_JOB_USER": job.user,
            "SLURM_JOB_UID": str(job.uid),
            "SLURM_JOB_PARTITION": job.partition,
            "SLURM_JOB_QOS": "default",
            "SLURM_JOB_ACCOUNT": "fake",
            "SLURM_CLUSTER_NAME": self.cfg.cluster,
            "SLURM_SUBMIT_DIR": job.workdir,
            "SLURM_SUBMIT_HOST": os.uname().nodename,
            "SLURM_JOB_NUM_NODES": "1",
            "SLURM_NNODES": "1",
            "SLURM_JOB_NODELIST": node,
            "SLURM_NODELIST": node,
            "SLURMD_NODENAME": node,
            "SLURM_CPUS_ON_NODE": str(cpus),
            "SLURM_JOB_CPUS_PER_NODE": str(cpus),
            "SLURM_JOB_START_TIME": str(start_env),
            "ENVIRONMENT": "BATCH",
            JOB_KEY_ENV: job.key,
            INSTANCE_ENV: self.cfg.instance,
            TIME_FACTOR_ENV: repr(job.time_factor),
        }
        if end_env is not None:
            slurm_env["SLURM_JOB_END_TIME"] = str(end_env)
        if job.cpus_per_task is not None:
            slurm_env["SLURM_CPUS_PER_TASK"] = str(job.cpus_per_task)
        if job.mem_mib is not None:
            slurm_env["SLURM_MEM_PER_NODE"] = str(job.mem_mib)
        for name in list(env):
            if name.startswith(("SLURM_", "SBATCH_")):
                del env[name]
        env.update(slurm_env)
        output = expand_path(job.output, job, node)
        error = None if job.error is None else expand_path(job.error, job, node)
        flags = os.O_WRONLY | os.O_CREAT
        flags |= os.O_APPEND if job.open_mode == "append" else os.O_TRUNC

        pid = os.fork()
        if pid == 0:  # pragma: no cover - child
            try:
                os.setsid()
                for s in (
                    signal.SIGPIPE,
                    signal.SIGXFSZ,
                    signal.SIGINT,
                    signal.SIGTERM,
                ):
                    signal.signal(s, signal.SIG_DFL)
                signal.pthread_sigmask(signal.SIG_SETMASK, set())
                os.chdir(job.workdir)
                fd = os.open("/dev/null", os.O_RDONLY)
                os.dup2(fd, 0)
                fd = os.open(output, flags, 0o644)
                os.dup2(fd, 1)
                if error is None:
                    os.dup2(fd, 2)
                else:
                    os.dup2(os.open(error, flags, 0o644), 2)
                os.execve(job.script, [job.script, *job.args], env)
            except BaseException as e:
                with contextlib.suppress(BaseException):
                    os.write(2, f"slurmstepd: error: {e}\n".encode())
            os._exit(1)
        self.batch_pid = pid
        job.batch_pid = pid
        job.start_time = t
        job.start_env = start_env
        job.end_env = end_env
        job.set_state("RUNNING", t, "None")
        if end_env is not None:
            if job.signal is not None:
                _, _, offset, _ = job.signal
                jitter = job.rule.usr1_jitter
                if jitter is None:
                    jitter = self.jitter
                job.usr1_jitter = jitter
                job.usr1_at = end_env - self.clock.real(offset + jitter)
            job.term_at = end_env + self.clock.real(self.cfg.over_time_limit)
        log(f"started batch pid {pid}, end {end_env}, usr1_at {job.usr1_at}")

    def terminate(self, job: Job, final: str, t: float, reason: str | None) -> None:
        """Begin SIGTERM-all, then SIGKILL after KillWait."""
        if job.terminating is not None:
            return
        job.terminating = final
        job.final_state = final
        job.set_state("COMPLETING", t, reason)
        log(f"terminating: {final}")

    def handle_requests(self, job: Job, t: float) -> bool:
        """Carry out queued requests. True if the job ended."""
        requests, job.requests = job.requests, []
        for req in requests:
            log(f"request {req}")
            if req == "suspend" and job.state == "RUNNING":
                self.signal_all(job, SIGSTOP, t)
                job.suspended_at = t
                job.set_state("SUSPENDED", t, "None")
            elif req == "resume" and job.state == "SUSPENDED":
                self.signal_all(job, SIGCONT, t)
                shift = t - (job.suspended_at or t)
                if job.usr1_at is not None:
                    job.usr1_at += shift
                if job.term_at is not None:
                    job.term_at += shift
                job.suspended_at = None
                job.set_state("RUNNING", t, "None")
            elif req == "preempt" and job.state in ("RUNNING", "SUSPENDED"):
                self.terminate(job, "PREEMPTED", t, None)
            elif req == "node_fail" and not job.ended:
                self.node_fail(job, t)
                return True
            elif req.startswith("signal:"):
                _, num, what = req.split(":")
                self.signal_all(job, int(num), t, what)
        return False

    def node_fail(self, job: Job, t: float) -> None:
        self.kill_all_sync()
        job.signals.append({"t": t, "sig": "KILL", "to": "all", "pids": []})
        job.final_state = "NODE_FAIL"
        job.set_state("NODE_FAIL", t, "NodeDown")
        job.end_time = now()
        if self.batch_status is not None:
            job.exit_code = exit_code(self.batch_status)

    def step(self, job: Job, t: float) -> bool:
        """One tick. True when the job has ended."""
        if job.ended:
            return True
        cfg = self.cfg
        rule = job.rule
        if job.state == "PENDING":
            if rule.pending_forever:
                return False
            pending = rule.pending_time
            if pending is None:
                pending = cfg.pending_time
            if t >= job.submit_time + self.clock.real(pending):
                self.start(job, t)
            return False

        if self.handle_requests(job, t):
            return True

        if job.state == "RUNNING" and job.terminating is None:
            assert job.start_time is not None
            since = t - job.start_time
            if rule.node_fail_after is not None and since >= self.clock.real(
                rule.node_fail_after
            ):
                self.node_fail(job, t)
                return True
            if rule.preempt_after is not None and since >= self.clock.real(
                rule.preempt_after
            ):
                self.terminate(job, "PREEMPTED", t, None)
            elif job.usr1_at is not None and not job.usr1_sent and t >= job.usr1_at:
                assert job.signal is not None
                num, _, _, batch_only = job.signal
                job.usr1_sent = True
                self.signal_all(job, num, t, "batch" if batch_only else "steps")
            if job.term_at is not None and t >= job.term_at:
                self.terminate(job, "TIMEOUT", t, "TimeLimit")

        if job.terminating is None and job.final_state is None and self.batch_done:
            # The batch script ended by itself: kill what is left (as
            # slurmstepd does with the step's cgroup).
            status = self.batch_status if self.batch_status is not None else 1 << 8
            job.exit_code = exit_code(status)
            if rule.final_state is not None:
                job.final_state = rule.final_state
                if rule.final_exit_code is not None:
                    job.exit_code = rule.final_exit_code
                elif rule.final_state == "OUT_OF_MEMORY":
                    job.exit_code = "0:125"
            elif os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0:
                job.final_state = "COMPLETED"
            else:
                job.final_state = "FAILED"
            job.kill_at = t
            job.set_state(
                "COMPLETING",
                t,
                "NonZeroExitCode" if job.final_state == "FAILED" else "None",
            )
            log(f"batch ended with {job.exit_code} -> {job.final_state}")

        if job.terminating is not None and not job.term_sent:
            job.term_sent = True
            job.kill_at = t + self.clock.real(cfg.kill_wait)
            self.signal_all(job, SIGTERM, t)
            self.signal_all(job, SIGCONT, t)

        if job.state != "COMPLETING":
            return False

        found = self.find()
        if found:
            if job.kill_at is not None and t >= job.kill_at:
                procs.send(found, SIGKILL)
                if not any(s["sig"] == "KILL" for s in job.signals):
                    job.signals.append(
                        {"t": t, "sig": "KILL", "to": "all", "pids": sorted(found)}
                    )
                    log(f"sent KILL to all: {sorted(found)}")
            return False
        if not self.batch_done:
            return False
        if job.completing_until is None:
            job.completing_until = t + self.clock.real(cfg.completing_time)
        if t < job.completing_until:
            return False
        if self.batch_status is not None and job.terminating is not None:
            job.exit_code = exit_code(self.batch_status)
        assert job.final_state is not None
        job.set_state(job.final_state, t)
        job.end_time = t
        log(f"ended: {job.state} {job.exit_code}")
        return True

    def stop_requested(self) -> bool:
        return (
            self.stop_signal is not None
            or not self.state.root.exists()
            or self.state.shutdown_path.exists()
        )

    def run(self) -> None:
        with self.state.locked_job(self.job_id) as job:
            job.runner_pid = os.getpid()
            job.runner_start = procs.starttime(os.getpid())
        while True:
            self.reap()
            if self.stop_requested():
                log(f"stopping (signal {self.stop_signal})")
                self.kill_all_sync()
                with (
                    contextlib.suppress(Exception),
                    self.state.locked_job(self.job_id) as job,
                ):
                    if not job.ended:
                        job.set_state("NODE_FAIL", now(), "NodeDown")
                        job.end_time = now()
                return
            with self.state.locked_job(self.job_id) as job:
                done = self.step(job, now())
            if done:
                break
            time.sleep(self.cfg.tick)
        self.kill_all_sync()


def usr1_jitter(seed: int, job_id: int, jitter_max: float) -> float:
    """How early (Slurm seconds, in [0, jitter_max]) the --signal of a job
    is sent; deterministic for a seed and job id."""
    return random.Random(f"{seed}:{job_id}").uniform(0.0, jitter_max)


def exit_code(status: int) -> str:
    if os.WIFSIGNALED(status):
        return f"0:{os.WTERMSIG(status)}"
    return f"{os.WEXITSTATUS(status)}:0"


def main(argv: list[str]) -> int:
    """runner <state> job <id> | runner <state> incoming <dir> <delay>"""
    state = State(argv[0])
    runner_box: list[Runner] = []
    stop: list[int] = []

    def on_signal(signum: int, frame: FrameType | None) -> None:
        stop.append(signum)
        for r in runner_box:
            r.stop_signal = signum

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, on_signal)
    try:
        procs.set_subreaper()
        if argv[1] == "job":
            job_id = int(argv[2])
        else:
            incoming = Path(argv[2])
            deadline = time.time() + float(argv[3])
            while time.time() < deadline:
                if stop or state.shutdown_path.exists() or not state.root.exists():
                    return 0
                time.sleep(min(0.05, max(0.0, deadline - time.time())))
            sub = load_incoming(incoming)
            job_id = create_job(state, sub, state.config()).id
            log(f"late job {job_id} created")
        runner = Runner(state, job_id)
        runner_box.append(runner)
        if stop:
            runner.stop_signal = stop[0]
        runner.run()
        return 0
    except BaseException:
        log(traceback.format_exc())
        for r in runner_box:
            with contextlib.suppress(BaseException):
                r.kill_all_sync()
        raise
