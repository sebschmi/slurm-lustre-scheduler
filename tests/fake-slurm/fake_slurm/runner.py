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
import math
import os
import random
import select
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


# How often the runner looks for leftover processes while COMPLETING.
SCAN_INTERVAL = 0.1
# Longest sleep of the runner loop (owner checks, missed pokes).
IDLE_TICK = 0.5
# How often it checks that the owner of the instance is still alive.
OWNER_CHECK_INTERVAL = 0.25
REQUEUE_STATES = ("PREEMPTED", "NODE_FAIL", "REQUEUED")


def seeded_uniform(seed: int, job_id: int, what: str, low: float, high: float) -> float:
    if high <= low:
        return low
    return random.Random(f"{seed}:{job_id}:{what}").uniform(low, high)


def usr1_jitter(seed: int, job_id: int, jitter_max: float) -> float:
    """How early (Slurm seconds, in [0, jitter_max]) the --signal of a job
    is sent; deterministic for a seed and job id."""
    return random.Random(f"{seed}:{job_id}").uniform(0.0, jitter_max)


class Runner:
    def __init__(self, state: State, job_id: int) -> None:
        self.state = state
        self.job_id = job_id
        self.cfg: Config = state.config()
        cfg = self.cfg
        job = state.read_job(job_id)
        assert job is not None
        self.key = job.key
        self.clock = Clock(job.time_factor)
        self.jitter = usr1_jitter(cfg.seed, job_id, cfg.signal_jitter_max)
        self.timeout_jitter = self.clock.real(
            seeded_uniform(cfg.seed, job_id, "timeout", 0.0, cfg.timeout_jitter_max)
        )
        completing = cfg.completing_time
        if completing is None:
            completing = seeded_uniform(
                cfg.seed, job_id, "completing", cfg.completing_min, cfg.completing_max
            )
        self.completing = self.clock.real(completing)
        self.kill_wait = (
            cfg.kill_wait_real
            if cfg.kill_wait_real is not None
            else self.clock.real(cfg.kill_wait)
        )
        self.over_time = (
            cfg.over_time_limit_real
            if cfg.over_time_limit_real is not None
            else self.clock.real(cfg.over_time_limit)
        )
        self.batch_pid: int | None = None
        self.batch_status: int | None = None
        self.stop_signal: int | None = None
        self.procs_gone = False
        self.next_scan = 0.0
        self.owner_ok = True
        self.next_owner_check = 0.0
        # After a NODE_FAIL that leaves the processes running: when to kill
        # them (inf: never, i.e. at shutdown).
        self.orphan_kill_at: float | None = None

    # Processes -----------------------------------------------------------

    def find(self) -> dict[int, procs.ProcInfo]:
        return procs.find(root=os.getpid(), env_name=JOB_KEY_ENV, env_value=self.key)

    def reap(self) -> bool:
        """Reap children; True if the batch shell has just ended."""
        ended = False
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return ended
            if pid == 0:
                return ended
            if pid == self.batch_pid:
                self.batch_status = status
                ended = True

    @property
    def batch_done(self) -> bool:
        return self.batch_pid is None or self.batch_status is not None

    def signal_all(self, job: Job, sig: int, t: float, what: str = "all") -> None:
        """Signal ``all`` processes, the ``batch`` shell, or the ``steps``
        (the fake has no job steps, so that signals nothing)."""
        if what == "steps":
            found: dict[int, procs.ProcInfo] = {}
        else:
            found = self.find()
            if what == "batch":
                found = {p: i for p, i in found.items() if p == self.batch_pid}
        sent = procs.send(found, sig)
        job.signals.append(
            {"t": t, "sig": procs.signal_name(sig), "to": what, "pids": sorted(sent)}
        )
        log(f"sent {procs.signal_name(sig)} to {what}: {sorted(sent)}")

    def kill_all_sync(self) -> list[int]:
        killed: set[int] = set()
        for _ in range(500):
            found = self.find()
            if not found:
                break
            killed.update(procs.send(found, SIGKILL))
            self.reap()
            time.sleep(0.01)
        self.reap()
        return sorted(killed)

    # Job phases ----------------------------------------------------------

    def allocate(self, job: Job, t: float, start_env: int) -> None:
        """The job gets its allocation: start time (SLURM_JOB_START_TIME),
        end time, deadlines; it is CONFIGURING until the prolog is done."""
        _, end_env = self.clock.env_times(start_env, job.time_limit_min)
        job.start_time = t
        job.start_env = start_env
        job.end_env = end_env
        job.configuring_until = t + self.clock.real(self.cfg.configuring_time)
        job.set_state("CONFIGURING", t, "None")
        if end_env is not None:
            if job.signal is not None:
                _, _, offset, _ = job.signal
                jitter = job.rule.usr1_jitter
                if jitter is None:
                    jitter = self.jitter
                job.usr1_jitter = jitter
                job.usr1_at = end_env - self.clock.real(offset + jitter)
            job.term_at = end_env + self.over_time + self.timeout_jitter

    def launch(self, job: Job, t: float) -> None:
        """Start the batch script (after CONFIGURING)."""
        env: dict[str, str] = json.loads(
            (self.state.job_dir(job.id) / "env.json").read_text()
        )
        start_env, end_env = job.start_env, job.end_env
        assert start_env is not None
        cpus = job.cpus_per_task or 1
        cfg = self.cfg
        node = cfg.node_name
        # The submitter's environment is passed on (--export=ALL), including
        # SLURM_* variables that this job does not set itself.
        env.update(
            {
                "SLURM_JOB_ID": str(job.id),
                "SLURM_JOBID": str(job.id),
                "SLURM_JOB_NAME": job.name,
                "SLURM_JOB_USER": job.user,
                "SLURM_JOB_UID": str(job.uid),
                "SLURM_JOB_PARTITION": job.partition,
                "SLURM_JOB_QOS": "default",
                "SLURM_JOB_ACCOUNT": "fake",
                "SLURM_CLUSTER_NAME": cfg.cluster,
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
                INSTANCE_ENV: cfg.instance,
                TIME_FACTOR_ENV: repr(job.time_factor),
            }
        )
        if end_env is not None:
            env["SLURM_JOB_END_TIME"] = str(end_env)
        if job.cpus_per_task is not None:
            env["SLURM_CPUS_PER_TASK"] = str(job.cpus_per_task)
        if job.mem_mib is not None:
            env["SLURM_MEM_PER_NODE"] = str(job.mem_mib)
        else:
            env["SLURM_MEM_PER_CPU"] = str(job.mem_per_cpu_mib or cfg.def_mem_per_cpu)
        if job.restart_count:
            env["SLURM_RESTART_COUNT"] = str(job.restart_count)
        output = expand_path(job.output, job, node)
        error = None if job.error is None else expand_path(job.error, job, node)
        flags = os.O_WRONLY | os.O_CREAT
        append = job.open_mode == "append" or (
            job.restart_count > 0 and cfg.requeue_output_append
        )
        flags |= os.O_APPEND if append else os.O_TRUNC

        pid = os.fork()
        if pid == 0:  # pragma: no cover - child
            try:
                os.setsid()
                for s in (
                    signal.SIGPIPE,
                    signal.SIGXFSZ,
                    signal.SIGINT,
                    signal.SIGTERM,
                    signal.SIGHUP,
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
        self.batch_status = None
        self.procs_gone = False
        job.batch_pid = pid
        job.set_state("RUNNING", t, "None")
        log(f"started batch pid {pid}, start {start_env}, end {end_env}")

    def will_requeue(self, job: Job, final: str) -> bool:
        return job.requeue and final in REQUEUE_STATES

    def terminate(self, job: Job, final: str, t: float, reason: str | None) -> None:
        """Begin SIGTERM-all, then SIGKILL after KillWait."""
        if job.terminating is not None:
            return
        job.terminating = final
        job.display_state = "REQUEUED" if self.will_requeue(job, final) else None
        job.enter_completing(final, t, reason)
        log(f"terminating: {final}")

    def requeue(self, job: Job, t: float) -> None:
        """Archive this run's accounting record and queue the job again
        (same id; the script runs again from the start)."""
        assert job.final_state is not None
        if self.batch_status is not None:
            job.exit_code = exit_code(self.batch_status)
        job.set_state(job.final_state, t)
        job.end_time = t
        if job.acct_end is None:
            job.acct_end = t
        job.runs.append(job.acct_record())
        job.restart_count += 1
        job.submit_time = t
        job.eligible_time = t + self.clock.real(self.cfg.requeue_delay)
        for name in (
            "start_time",
            "start_env",
            "end_env",
            "end_time",
            "acct_end",
            "terminating",
            "kill_at",
            "final_state",
            "completing_until",
            "cancel_uid",
            "batch_pid",
            "usr1_at",
            "usr1_jitter",
            "term_at",
            "suspended_at",
            "display_state",
            "configuring_until",
        ):
            setattr(job, name, None)
        job.term_sent = False
        job.usr1_sent = False
        job.kill_recorded = False
        job.exit_code = "0:0"
        job.set_state("PENDING", t, "BeginTime")
        self.batch_pid = None
        self.batch_status = None
        self.procs_gone = False
        log(f"requeued (restart {job.restart_count})")

    def node_fail(self, job: Job, t: float, kill_after: float | None) -> bool:
        """The node fails. kill_after: real seconds until the processes are
        killed (None: never). True if the job has ended."""
        job.display_state = None
        if kill_after is not None and kill_after <= 0:
            killed = self.kill_all_sync()
            job.signals.append({"t": t, "sig": "KILL", "to": "all", "pids": killed})
            if job.requeue:
                job.terminating = "NODE_FAIL"
                job.enter_completing("NODE_FAIL", t, "NodeDown")
                self.requeue(job, t)
                return False
        else:
            self.orphan_kill_at = float("inf") if kill_after is None else t + kill_after
        if self.batch_status is not None:
            job.exit_code = exit_code(self.batch_status)
        job.final_state = "NODE_FAIL"
        job.acct_end = t
        job.set_state("NODE_FAIL", t, "NodeDown")
        job.end_time = t
        return True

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
            elif req == "requeue" and job.state in ("RUNNING", "SUSPENDED"):
                self.terminate(job, "REQUEUED", t, None)
            elif req.startswith("node_fail") and job.state != "COMPLETING":
                arg = req.partition(":")[2]
                kill_after = None if arg == "never" else float(arg or 0)
                if self.node_fail(job, t, kill_after):
                    return True
            elif req.startswith("signal:"):
                _, num, what = req.split(":")
                self.signal_all(job, int(num), t, what)
        return False

    def running_timers(self, job: Job, t: float) -> bool:
        """Deadlines of a running job. True if the job has ended."""
        rule = job.rule
        assert job.start_time is not None
        since = t - job.start_time
        real = self.clock.real
        if rule.show_state is not None and job.display_state in (None, rule.show_state):
            after = real(rule.show_state_after or 0.0)
            until = after + real(rule.show_state_for or 0.0)
            job.display_state = rule.show_state if after <= since < until else None
        # Failure rules apply to the first run only (no endless requeues).
        first = job.restart_count == 0
        if (
            first
            and rule.node_fail_after is not None
            and since >= real(rule.node_fail_after)
        ):
            kill_after = (
                None
                if rule.node_fail_never_kill
                else real(rule.node_fail_kill_after or 0.0)
            )
            return self.node_fail(job, t, kill_after)
        if (
            first
            and rule.preempt_after is not None
            and since >= real(rule.preempt_after)
        ):
            self.terminate(job, "PREEMPTED", t, None)
            return False
        if job.usr1_at is not None and not job.usr1_sent and t >= job.usr1_at:
            assert job.signal is not None
            num, _, _, batch_only = job.signal
            job.usr1_sent = True
            self.signal_all(job, num, t, "batch" if batch_only else "steps")
        if job.term_at is not None and t >= job.term_at:
            self.terminate(job, "TIMEOUT", t, "TimeLimit")
        return False

    def natural_end(self, job: Job, t: float) -> None:
        """The batch script ended by itself."""
        rule = job.rule
        status = self.batch_status if self.batch_status is not None else 1 << 8
        job.exit_code = exit_code(status)
        if rule.final_state is not None:
            final = rule.final_state
            if rule.final_exit_code is not None:
                job.exit_code = rule.final_exit_code
            elif final == "OUT_OF_MEMORY":
                job.exit_code = "0:125"
        elif os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0:
            final = "COMPLETED"
        else:
            final = "FAILED"
        job.kill_at = t
        job.display_state = None
        job.enter_completing(
            final, t, "NonZeroExitCode" if final == "FAILED" else "None"
        )
        log(f"batch ended with {job.exit_code} -> {final}")

    def step(self, job: Job, t: float) -> bool:
        """One tick. True when the job has ended."""
        if job.ended:
            return True
        cfg = self.cfg
        rule = job.rule
        if job.state == "PENDING":
            if job.eligible_time is None:
                if rule.pending_forever:
                    return False
                pending = rule.pending_time
                if pending is None:
                    pending = cfg.pending_time
                job.eligible_time = job.submit_time + self.clock.real(pending)
            # With align_start the allocation happens on a whole second,
            # so SLURM_JOB_START_TIME is exactly the allocation time.
            alloc = job.eligible_time
            if cfg.align_start:
                alloc = float(math.ceil(alloc))
            if t >= alloc:
                self.allocate(job, t, int(alloc) if cfg.align_start else math.floor(t))
            return False
        if job.state == "CONFIGURING":
            assert job.configuring_until is not None
            if t >= job.configuring_until:
                self.launch(job, t)
            return False

        if self.handle_requests(job, t):
            return True
        if job.state == "PENDING":  # requeued after a NODE_FAIL
            return False

        if job.state == "RUNNING" and job.terminating is None:
            if self.running_timers(job, t):
                return True
            if job.state == "PENDING":
                return False

        if job.terminating is None and job.final_state is None and self.batch_done:
            self.natural_end(job, t)

        if job.terminating is not None and not job.term_sent:
            job.term_sent = True
            job.kill_at = t + self.kill_wait
            self.signal_all(job, SIGTERM, t)
            self.signal_all(job, SIGCONT, t)

        if job.state != "COMPLETING":
            return False

        if not self.procs_gone:
            # Once the batch shell has exited, what is left is killed at
            # once (as slurmstepd does with the step), else after KillWait.
            kill_due = self.batch_done or (job.kill_at is not None and t >= job.kill_at)
            if not kill_due and t < self.next_scan:
                return False
            self.next_scan = t + SCAN_INTERVAL
            found = self.find()
            if found:
                if kill_due:
                    procs.send(found, SIGKILL)
                    if not job.kill_recorded:
                        job.kill_recorded = True
                        job.signals.append(
                            {"t": t, "sig": "KILL", "to": "all", "pids": sorted(found)}
                        )
                        log(f"sent KILL to all: {sorted(found)}")
                return False
            if not self.batch_done:
                return False
            self.procs_gone = True
        if job.completing_until is None:
            job.completing_until = t + self.completing
        if t < job.completing_until:
            return False
        assert job.final_state is not None
        if job.terminating is not None and self.will_requeue(job, job.terminating):
            self.requeue(job, t)
            return False
        if self.batch_status is not None and job.terminating is not None:
            job.exit_code = exit_code(self.batch_status)
        job.display_state = None
        job.set_state(job.final_state, t)
        job.end_time = t
        log(f"ended: {job.state} {job.exit_code}")
        return True

    def owner_alive(self) -> bool:
        cfg = self.cfg
        if cfg.owner_pid is None:
            return True
        t = time.monotonic()
        if t >= self.next_owner_check:
            self.next_owner_check = t + OWNER_CHECK_INTERVAL
            self.owner_ok = procs.alive(cfg.owner_pid, cfg.owner_start)
        return self.owner_ok

    def stop_requested(self) -> bool:
        return (
            self.stop_signal is not None
            or not self.state.root.exists()
            or self.state.shutdown_path.exists()
            or not self.owner_alive()
        )

    def stop(self) -> None:
        log(f"stopping (signal {self.stop_signal})")
        self.kill_all_sync()
        with (
            contextlib.suppress(Exception),
            self.state.locked_job(self.job_id) as job,
        ):
            if not job.ended:
                t = now()
                job.display_state = None
                job.set_state("NODE_FAIL", t, "NodeDown")
                job.end_time = t
                job.acct_end = t

    def next_wakeup(self, job: Job, t: float) -> float:
        """When the next step is due if nothing changes (the job record,
        the batch shell, a poke)."""
        tick = self.cfg.tick
        real = self.clock.real
        due: list[float] = []
        if job.state == "PENDING":
            if job.eligible_time is not None:
                due.append(
                    math.ceil(job.eligible_time)
                    if self.cfg.align_start
                    else job.eligible_time
                )
        elif job.state == "CONFIGURING" and job.configuring_until is not None:
            due.append(job.configuring_until)
        elif job.state == "RUNNING" and job.terminating is None:
            rule = job.rule
            start = job.start_time or t
            if job.usr1_at is not None and not job.usr1_sent:
                due.append(job.usr1_at)
            if job.term_at is not None:
                due.append(job.term_at)
            if job.restart_count == 0:
                for after in (rule.node_fail_after, rule.preempt_after):
                    if after is not None:
                        due.append(start + real(after))
            if rule.show_state is not None:
                after = real(rule.show_state_after or 0.0)
                due += [start + after, start + after + real(rule.show_state_for or 0.0)]
        elif job.state == "SUSPENDED":
            pass
        else:  # COMPLETING: short phases, scans are throttled separately
            return t + tick
        return min([d for d in due if d > t] + [t + IDLE_TICK])

    def run(self) -> None:
        rfd, wfd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        signal.set_wakeup_fd(wfd)
        # SIGCHLD (batch shell ended) and SIGUSR2 (a CLI call changed the
        # job, see submit.poke) wake the loop at once.
        for s in (signal.SIGCHLD, signal.SIGUSR2):
            signal.signal(s, lambda signum, frame: None)
        job_file = self.state.job_dir(self.job_id) / "job.json"
        with self.state.locked_job(self.job_id) as job:
            job.runner_pid = os.getpid()
            job.runner_start = procs.starttime(os.getpid())
        seen: tuple[int, int] | None = None
        wake_at = 0.0
        dirty = True
        while True:
            if self.reap():
                dirty = True
            if self.stop_requested():
                self.stop()
                return
            try:
                st = job_file.stat()
                stamp: tuple[int, int] | None = (st.st_ino, st.st_mtime_ns)
            except OSError:
                stamp = None
            t = now()
            if dirty or stamp != seen or t >= wake_at:
                with self.state.locked_job(self.job_id) as job:
                    done = self.step(job, t)
                    wake_at = self.next_wakeup(job, t)
                if done:
                    break
                with contextlib.suppress(OSError):
                    st = job_file.stat()
                    seen = (st.st_ino, st.st_mtime_ns)
                dirty = False
            timeout = max(0.0, min(wake_at - now(), IDLE_TICK))
            ready, _, _ = select.select([rfd], [], [], timeout)
            if ready:
                with contextlib.suppress(BlockingIOError):
                    if int(signal.SIGUSR2) in os.read(rfd, 512):
                        dirty = True
        # After a NODE_FAIL that left the processes running.
        while self.orphan_kill_at is not None and now() < self.orphan_kill_at:
            self.reap()
            if self.stop_requested():
                break
            time.sleep(min(0.05, max(0.0, self.orphan_kill_at - now())))
        killed = self.kill_all_sync()
        if self.orphan_kill_at is not None:
            with (
                contextlib.suppress(Exception),
                self.state.locked_job(self.job_id) as job,
            ):
                job.signals.append(
                    {"t": now(), "sig": "KILL", "to": "all", "pids": killed}
                )


def exit_code(status: int) -> str:
    if os.WIFSIGNALED(status):
        return f"0:{os.WTERMSIG(status)}"
    return f"{os.WEXITSTATUS(status)}:0"


def owner_gone(state: State) -> bool:
    return state.owner_gone()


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
                if (
                    stop
                    or state.shutdown_path.exists()
                    or not state.root.exists()
                    or owner_gone(state)
                ):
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
