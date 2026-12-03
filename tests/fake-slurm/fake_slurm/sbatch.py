"""Fake sbatch."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import time
from typing import Any

from .common import (
    FAULT_MESSAGES,
    ExitError,
    SlurmArgParser,
    interruptible_sleep,
    write,
)
from .model import JOB_KEY_ENV, Config, State
from .submit import Submission, create_job, save_incoming, spawn_runner
from .timefmt import ParseError, parse_mem_mib, parse_signal, parse_time_limit

NOT_A_SCRIPT = (
    "sbatch: error: This does not look like a batch script.  The first\n"
    "sbatch: error: line must start with #! followed by the path to an "
    "interpreter.\n"
    "sbatch: error: For instance: #!/bin/sh"
)


def make_parser(positionals: bool) -> SlurmArgParser:
    p = SlurmArgParser("sbatch")
    a = p.add_argument
    a("-J", "--job-name", dest="job_name")
    a("-c", "--cpus-per-task", dest="cpus_per_task", type=int)
    a("--mem", dest="mem")
    a("--mem-per-cpu", dest="mem_per_cpu")
    a("-t", "--time", dest="time")
    a("-C", "--constraint", dest="constraint")
    a("--requeue", dest="requeue", action="store_const", const=True)
    a("--no-requeue", dest="requeue", action="store_const", const=False)
    a("--signal", dest="signal")
    a("-o", "--output", dest="output")
    a("-e", "--error", dest="error")
    a("--open-mode", dest="open_mode", choices=["append", "truncate"])
    a("-D", "--chdir", dest="chdir")
    a("-p", "--partition", dest="partition")
    a("--parsable", dest="parsable", action="store_const", const=True)
    a("--wrap", dest="wrap")
    a("--export", dest="export")
    a("-n", "--ntasks", dest="ntasks", type=int)
    a("-N", "--nodes", dest="nodes")
    a("-q", "--qos", dest="qos")
    a("-A", "--account", dest="account")
    a("--comment", dest="comment")
    a("--mail-type", dest="mail_type")
    a("--mail-user", dest="mail_user")
    a("-Q", "--quiet", dest="quiet", action="store_const", const=True)
    if positionals:
        a("command", nargs=argparse.REMAINDER)
    return p


def directives(script: str) -> list[str]:
    """The #SBATCH arguments, up to the first command line."""
    args: list[str] = []
    for line in script.splitlines()[1:]:
        s = line.strip()
        if s.startswith("#SBATCH"):
            args.extend(shlex.split(s[len("#SBATCH") :], comments=True))
        elif s == "" or s.startswith("#"):
            continue
        else:
            break
    return args


# Input environment variables (man sbatch) the fake understands: name ->
# option dest. They override #SBATCH lines; the command line overrides them.
ENV_OPTIONS = {
    "SBATCH_TIMELIMIT": "time",
    "SBATCH_JOB_NAME": "job_name",
    "SBATCH_CONSTRAINT": "constraint",
    "SBATCH_PARTITION": "partition",
    "SBATCH_SIGNAL": "signal",
    "SBATCH_OPEN_MODE": "open_mode",
    "SBATCH_MEM_PER_NODE": "mem",
    "SBATCH_MEM_PER_CPU": "mem_per_cpu",
    "SBATCH_EXPORT": "export",
    "SBATCH_ACCOUNT": "account",
    "SBATCH_QOS": "qos",
    "SBATCH_OUTPUT": "output",
    "SBATCH_ERROR": "error",
}
# Variables without an effect here (binding, debugging).
ENV_IGNORED_PREFIXES = ("SBATCH_MEM_BIND", "SBATCH_DEBUG", "SBATCH_CPU_BIND")


def env_options(environ: dict[str, str]) -> dict[str, Any]:
    opts: dict[str, Any] = {}
    for name, value in environ.items():
        if not name.startswith("SBATCH_") or name.startswith(ENV_IGNORED_PREFIXES):
            continue
        if name in ENV_OPTIONS:
            opts[ENV_OPTIONS[name]] = value
        elif name == "SBATCH_REQUEUE":
            opts["requeue"] = True
        elif name == "SBATCH_NO_REQUEUE":
            opts["requeue"] = False
        else:
            raise ExitError(
                f"sbatch: error: input environment variable {name} is not "
                "supported by the fake Slurm"
            )
    return opts


def build_submission(argv: list[str], cfg: Config) -> tuple[Submission, bool]:
    cmd = make_parser(True).parse_args(argv)
    command: list[str] = cmd.command or []
    if cmd.wrap is not None:
        if command:
            raise ExitError("sbatch: error: script arguments not permitted with --wrap")
        script_text = (
            f"#!/bin/sh\n# This script was created by sbatch --wrap.\n\n{cmd.wrap}\n"
        )
        default_name = "wrap"
        args: list[str] = []
    elif command:
        try:
            with open(command[0]) as f:
                script_text = f.read()
        except OSError as e:
            raise ExitError(
                f"sbatch: error: Unable to open file {command[0]}: {e.strerror}"
            ) from e
        default_name = os.path.basename(command[0])
        args = command[1:]
    else:
        script_text = sys.stdin.read()
        default_name = "sbatch"
        args = []
    if not script_text.startswith("#!"):
        raise ExitError(NOT_A_SCRIPT)
    dirs = make_parser(False).parse_args(directives(script_text))
    from_env = env_options(dict(os.environ))
    opts: dict[str, Any] = {}
    for key, value in vars(dirs).items():
        override = getattr(cmd, key)
        if override is None:
            override = from_env.get(key)
        opts[key] = override if override is not None else value

    if opts["export"] not in (None, "ALL") and not str(opts["export"]).startswith(
        "ALL,"
    ):
        raise ExitError("sbatch: error: the fake supports only --export=ALL[,...]")
    if opts["open_mode"] not in (None, "append", "truncate"):
        raise ExitError(f"sbatch: error: Invalid --open-mode: {opts['open_mode']}")
    if opts["nodes"] not in (None, "1", "1-1"):
        raise ExitError("sbatch: error: the fake runs single-node jobs only")
    try:
        time_limit = (
            parse_time_limit(opts["time"])
            if opts["time"] is not None
            else cfg.default_time_limit_min
        )
    except ParseError as e:
        raise ExitError("sbatch: error: Invalid --time specification") from e
    cpus = opts["cpus_per_task"]
    if cpus is not None and cpus < 1:
        raise ExitError("sbatch: error: Invalid --cpus-per-task argument")
    mem = None
    mem_per_cpu = None
    try:
        if opts["mem"] is not None:
            mem = parse_mem_mib(opts["mem"])
        elif opts["mem_per_cpu"] is not None:
            mem_per_cpu = parse_mem_mib(opts["mem_per_cpu"])
    except ParseError as e:
        raise ExitError("sbatch: error: invalid memory constraint") from e
    sig = None
    if opts["signal"] is not None:
        try:
            sig = parse_signal(opts["signal"])
        except ParseError as e:
            raise ExitError(
                f"sbatch: error: Invalid --signal specification: {opts['signal']}"
            ) from e
    env = dict(os.environ)
    env.pop(JOB_KEY_ENV, None)
    if opts["export"] and "," in opts["export"]:
        for item in opts["export"].split(",")[1:]:
            name, eq, value = item.partition("=")
            if eq:
                env[name] = value
    workdir = os.path.abspath(opts["chdir"] or os.getcwd())
    sub = Submission(
        name=opts["job_name"] or default_name,
        workdir=workdir,
        args=args,
        output=opts["output"] or "slurm-%j.out",
        error=opts["error"],
        open_mode=opts["open_mode"] or "truncate",
        cpus_per_task=cpus,
        mem_mib=mem,
        mem_per_cpu_mib=mem_per_cpu,
        time_limit_min=time_limit,
        constraint=opts["constraint"],
        requeue=cfg.job_requeue if opts["requeue"] is None else opts["requeue"],
        signal=sig,
        comment=opts["comment"],
        partition=opts["partition"] or cfg.partition,
        script_text=script_text,
        env=env,
    )
    return sub, bool(opts["parsable"])


def main(argv: list[str]) -> int:
    state = State.from_env()
    cfg = state.config()
    sub, parsable = build_submission(argv, cfg)
    fault = state.take_fault("sbatch", sub.name)
    logs = state.root / "logs"

    job_id: int | None = None
    if fault is None or fault.create == "now":
        job = create_job(state, sub, cfg)
        job_id = job.id
        spawn_runner(state, cfg, ["job", str(job.id)], logs / f"runner-{job.id}.log")
    elif fault.create == "later":
        incoming = save_incoming(state, sub)
        delay = fault.create_delay / cfg.time_factor
        spawn_runner(
            state,
            cfg,
            ["incoming", str(incoming), repr(delay)],
            logs / f"runner-late-{incoming.name}.log",
        )

    if fault is not None:
        if fault.result == "hang":
            interruptible_sleep(state, cfg.hang_seconds)
            raise ExitError(FAULT_MESSAGES["sbatch"])
        if fault.result_delay > 0:
            interruptible_sleep(state, fault.result_delay / cfg.time_factor)
        if fault.result_after_job_end and job_id is not None:
            deadline = time.time() + cfg.hang_seconds
            while time.time() < deadline and not state.should_stop():
                record = state.read_job(job_id)
                if record is not None and record.ended:
                    break
                time.sleep(cfg.tick)
        if fault.result == "fail":
            raise ExitError(FAULT_MESSAGES["sbatch"])
        if job_id is None:
            return 0
    assert job_id is not None
    write(f"{job_id}\n" if parsable else f"Submitted batch job {job_id}\n")
    return 0
