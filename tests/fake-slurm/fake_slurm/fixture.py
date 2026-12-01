"""Test-side control of a fake Slurm instance."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from . import procs
from .cli import COMMANDS
from .model import (
    INSTANCE_ENV,
    STATE_ENV,
    TERMINAL_STATES,
    Config,
    FakeSlurmError,
    Fault,
    Job,
    JobRule,
    State,
)
from .submit import PACKAGE_PARENT, poke


def install_bin(bin_dir: Path, python: str = sys.executable) -> Path:
    """Write sbatch, squeue, sacct and scancel shims into ``bin_dir``.

    The shims run with ``python`` in isolated mode (-I), so neither the
    caller's working directory nor PYTHONPATH can shadow modules.
    """
    bin_dir.mkdir(parents=True, exist_ok=True)
    for command in COMMANDS:
        path = bin_dir / command
        path.write_text(
            f"#!{python} -I\n"
            "import sys\n"
            f"sys.path.insert(0, {PACKAGE_PARENT!r})\n"
            "from fake_slurm.cli import main\n"
            f"sys.exit(main({command!r}, sys.argv[1:]))\n"
        )
        path.chmod(0o755)
    return bin_dir


class FakeSlurm:
    """One fake Slurm: a state dir, CLI shims and helpers for tests.

    ``root`` must be a fresh directory under the test's tmp dir (never
    /tmp itself). Config fields can be passed as keyword arguments.
    Always call :meth:`shutdown` (the pytest fixture does), which kills
    every runner and job process of this instance. The creating process is
    the instance's owner: if it dies without a shutdown, the runners kill
    their jobs and exit by themselves (``owner=False`` turns that off).
    """

    def __init__(self, root: Path, *, owner: bool = True, **config: Any) -> None:
        self.root = Path(root)
        self.state_dir = self.root / "state"
        self.bin_dir = install_bin(self.root / "bin")
        cfg = Config()
        if owner:
            cfg.owner_pid = os.getpid()
            cfg.owner_start = procs.starttime(os.getpid())
        for key, value in config.items():
            if not hasattr(cfg, key):
                raise FakeSlurmError(f"unknown config key {key}")
            setattr(cfg, key, value)
        self.state = State.init(self.state_dir, cfg)
        self.instance = self.state.config().instance

    # Environment and commands ---------------------------------------------

    def env(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ if base is None else base)
        env["PATH"] = f"{self.bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env[STATE_ENV] = str(self.state_dir)
        env[INSTANCE_ENV] = self.instance
        return env

    def run(
        self,
        command: str,
        *args: str,
        timeout: float = 30.0,
        input: str | None = None,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run a fake CLI command (raises TimeoutExpired after ``timeout``)."""
        return subprocess.run(
            [str(self.bin_dir / command), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            input=input,
            cwd=cwd,
            env=self.env(env),
            check=False,
        )

    def sbatch(self, script: Path | str, *args: str, cwd: Path | None = None) -> int:
        """Submit with --parsable and return the job id (must succeed)."""
        res = self.run("sbatch", "--parsable", *args, str(script), cwd=cwd)
        if res.returncode != 0:
            raise AssertionError(f"sbatch failed: {res.stderr}")
        return int(res.stdout.strip())

    # Configuration ----------------------------------------------------------

    @property
    def config(self) -> Config:
        return self.state.config()

    def configure(self, **values: Any) -> None:
        def apply(cfg: Config) -> None:
            for key, value in values.items():
                if not hasattr(cfg, key):
                    raise FakeSlurmError(f"unknown config key {key}")
                setattr(cfg, key, value)

        self.state.update_config(apply)

    def add_rule(self, **fields: Any) -> None:
        rule = JobRule(**fields)
        self.state.update_config(lambda cfg: cfg.job_rules.append(rule))

    def add_fault(self, command: str, **fields: Any) -> None:
        fault = Fault(command=command, **fields)
        self.state.update_config(lambda cfg: cfg.faults.append(fault))

    def clear_faults(self) -> None:
        def clear(cfg: Config) -> None:
            cfg.faults.clear()

        self.state.update_config(clear)

    def real(self, slurm_seconds: float) -> float:
        """Real seconds for a Slurm duration."""
        return slurm_seconds / self.config.time_factor

    # Jobs -------------------------------------------------------------------

    def job(self, job_id: int) -> Job:
        job = self.state.read_job(job_id)
        if job is None:
            raise FakeSlurmError(f"no job {job_id}")
        return job

    def jobs(self) -> list[Job]:
        return self.state.jobs()

    def wait(
        self,
        job_id: int,
        until: Callable[[Job], bool] | Iterable[str] = TERMINAL_STATES,
        timeout: float = 30.0,
    ) -> Job:
        """Wait until the job satisfies ``until`` (a predicate or a set of
        states; default: ended)."""
        if callable(until):
            pred = until
        else:
            states = frozenset(until)

            def pred(job: Job) -> bool:
                return job.state in states

        deadline = time.monotonic() + timeout
        while True:
            job = self.state.read_job(job_id)
            if job is not None and pred(job):
                return job
            if time.monotonic() > deadline:
                raise TimeoutError(f"job {job_id}: {job}")
            time.sleep(0.02)

    def wait_for_job_count(self, count: int, timeout: float = 30.0) -> list[Job]:
        deadline = time.monotonic() + timeout
        while True:
            jobs = self.jobs()
            if len(jobs) >= count:
                return jobs
            if time.monotonic() > deadline:
                raise TimeoutError(f"{len(jobs)} jobs, wanted {count}")
            time.sleep(0.02)

    def _request(self, job_id: int, request: str) -> None:
        """Queue a request for the job's runner. Refused while the job is
        PENDING or has ended; queued while it is CONFIGURING (carried out
        once it runs)."""
        with self.state.locked_job(job_id) as job:
            if job.state == "PENDING" or job.ended:
                raise FakeSlurmError(f"job {job_id} is {job.state}")
            job.requests.append(request)
        poke(job)

    def preempt(self, job_id: int) -> None:
        """Preempt a running job: SIGTERM all, SIGKILL after KillWait, then
        PREEMPTED, or requeued if the job is requeueable."""
        self._request(job_id, "preempt")

    def requeue(self, job_id: int) -> None:
        """Requeue a running job (like ``scontrol requeue``; the old run's
        record says REQUEUED). Only for requeueable jobs."""
        if not self.job(job_id).requeue:
            raise FakeSlurmError(f"job {job_id} is not requeueable")
        self._request(job_id, "requeue")

    def node_fail(self, job_id: int, kill_after: float | None = 0.0) -> None:
        """Fail the node: state NODE_FAIL at once. The job's processes are
        killed with SIGKILL ``kill_after`` Slurm seconds later (default: at
        once; None: never, i.e. only at shutdown). With an immediate kill a
        requeueable job is requeued; otherwise it stays NODE_FAIL."""
        arg = "never" if kill_after is None else repr(self.real(kill_after))
        self._request(job_id, f"node_fail:{arg}")

    def suspend(self, job_id: int) -> None:
        self._request(job_id, "suspend")

    def resume(self, job_id: int) -> None:
        self._request(job_id, "resume")

    # Cleanup ----------------------------------------------------------------

    def processes(self) -> dict[int, procs.ProcInfo]:
        """Every live process of this instance (runners, jobs, hung calls)."""
        return procs.find(env_name=INSTANCE_ENV, env_value=self.instance)

    def shutdown(self, timeout: float = 10.0) -> list[int]:
        """Stop all runners (they kill their jobs), then kill whatever is left.
        Returns the pids that had to be killed in the second step."""
        with contextlib.suppress(OSError):
            self.state.shutdown_path.touch()
        for job in self.jobs():
            if job.runner_pid is not None and procs.alive(
                job.runner_pid, job.runner_start
            ):
                with contextlib.suppress(OSError):
                    os.kill(job.runner_pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout
        killed: set[int] = set()
        while time.monotonic() < deadline:
            left = self.processes()
            if not left:
                break
            if time.monotonic() > deadline - timeout / 2:
                killed.update(procs.send(left, signal.SIGKILL))
            time.sleep(0.05)
        return sorted(killed)
