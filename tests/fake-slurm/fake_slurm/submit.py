"""Creating jobs and starting their detached runners."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import procs
from .model import (
    INSTANCE_ENV,
    JOB_KEY_ENV,
    TERMINAL_STATES,
    Config,
    Job,
    State,
    now,
    write_json_atomic,
)

PACKAGE_PARENT = str(Path(__file__).resolve().parent.parent)


@dataclass
class Submission:
    """What sbatch parsed from its command line and the #SBATCH lines."""

    name: str
    workdir: str
    args: list[str]
    output: str
    error: str | None
    open_mode: str
    cpus_per_task: int | None
    mem_mib: int | None
    mem_per_cpu_mib: int | None
    time_limit_min: int
    constraint: str | None
    requeue: bool
    signal: tuple[int, str, int, bool] | None
    comment: str | None
    partition: str
    script_text: str
    env: dict[str, str]

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Submission:
        data = dict(data)
        if data["signal"] is not None:
            num, name, offset, batch = data["signal"]
            data["signal"] = (int(num), str(name), int(offset), bool(batch))
        return cls(**data)


def create_job(state: State, sub: Submission, cfg: Config) -> Job:
    """Allocate an id and write the job record (state PENDING)."""
    job_id = state.allocate_id()
    job_dir = state.job_dir(job_id)
    job_dir.mkdir()
    script = job_dir / "script"
    script.write_text(sub.script_text)
    script.chmod(0o700)
    write_json_atomic(job_dir / "env.json", sub.env)
    rule = cfg.rule_for(sub.name)
    t = now()
    job = Job(
        id=job_id,
        key=f"{cfg.instance}:{job_id}",
        name=sub.name,
        user=cfg.user,
        uid=cfg.uid,
        partition=sub.partition,
        workdir=sub.workdir,
        script=str(script),
        args=sub.args,
        output=sub.output,
        error=sub.error,
        open_mode=sub.open_mode,
        cpus_per_task=sub.cpus_per_task,
        mem_mib=sub.mem_mib,
        mem_per_cpu_mib=sub.mem_per_cpu_mib,
        time_limit_min=sub.time_limit_min,
        constraint=sub.constraint,
        requeue=sub.requeue,
        signal=sub.signal,
        comment=sub.comment,
        rule=rule,
        time_factor=cfg.time_factor,
        submit_time=t,
        reason=rule.pending_reason or cfg.pending_reason,
        history=[(t, "PENDING")],
    )
    # job.json last: a job is listed only once its record exists.
    state.write_job(job)
    return job


def save_incoming(state: State, sub: Submission) -> Path:
    path = state.incoming_dir / secrets.token_hex(8)
    path.mkdir()
    write_json_atomic(path / "spec.json", sub.to_json())
    return path


def load_incoming(path: Path) -> Submission:
    sub = Submission.from_json(json.loads((path / "spec.json").read_text()))
    shutil.rmtree(path, ignore_errors=True)
    return sub


def spawn_runner(state: State, cfg: Config, args: list[str], log: Path) -> None:
    """Start a detached runner (new session, not a child of the caller's
    process group, survives the caller)."""
    boot = (
        f"import sys; sys.path.insert(0, {PACKAGE_PARENT!r}); "
        "from fake_slurm.runner import main; sys.exit(main(sys.argv[1:]))"
    )
    env = dict(os.environ)
    env.pop(JOB_KEY_ENV, None)
    env[INSTANCE_ENV] = cfg.instance
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as out:
        subprocess.Popen(
            [sys.executable, "-I", "-c", boot, str(state.root), *args],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            start_new_session=True,
            close_fds=True,
            cwd=state.root,
            env=env,
        )


def poke(job: Job) -> None:
    """Wake the job's runner after changing its record (SIGUSR2)."""
    if job.runner_pid is not None and procs.alive(job.runner_pid, job.runner_start):
        with contextlib.suppress(OSError):
            os.kill(job.runner_pid, signal.SIGUSR2)


def reconcile(state: State, job: Job) -> Job:
    """A job whose runner died without ending it becomes NODE_FAIL."""
    if job.ended or job.runner_pid is None:
        return job
    if procs.alive(job.runner_pid, job.runner_start):
        return job
    with state.locked_job(job.id) as locked:
        if (
            locked.state not in TERMINAL_STATES
            and locked.runner_pid is not None
            and not procs.alive(locked.runner_pid, locked.runner_start)
        ):
            leftovers = procs.find(env_name=JOB_KEY_ENV, env_value=locked.key)
            procs.send(leftovers, 9)
            t = now()
            locked.display_state = None
            locked.set_state("NODE_FAIL", t, "NodeDown")
            locked.end_time = t
            locked.acct_end = t
        job = locked
    return job


def load_jobs(state: State) -> list[Job]:
    jobs = []
    for job in state.jobs():
        try:
            jobs.append(reconcile(state, job))
        except Exception:  # a racing runner may have ended the job
            jobs.append(job)
    return jobs
