"""Fake squeue."""

from __future__ import annotations

import re
from collections.abc import Callable

from .common import ExitError, SlurmArgParser, apply_fault, split_list, write
from .model import ACTIVE_STATES, STATE_CODES, Config, Job, State, now
from .submit import load_jobs
from .timefmt import fmt_duration, fmt_timestamp

DEFAULT_FORMAT = "%.18i %.9P %.8j %.8u %.2t %.10M %.6D %R"
INVALID_JOB_ID = "slurm_load_jobs error: Invalid job id specified"
_CODE_TO_STATE = {code: state for state, code in STATE_CODES.items()}


def _reason(job: Job) -> str:
    return job.reason if job.state == "PENDING" or job.ended else "None"


def _time_used(job: Job, t: float) -> str:
    if job.start_time is None:
        return "0:00"
    end = job.end_time if job.end_time is not None else t
    return fmt_duration(end - job.start_time, always_hours=False)


def _limit(job: Job) -> str:
    if job.time_limit_min == 0:
        return "UNLIMITED"
    return fmt_duration(job.time_limit_min * 60, always_hours=False)


def fields(cfg: Config, t: float) -> dict[str, tuple[str, Callable[[Job], str]]]:
    def nodelist(job: Job) -> str:
        return cfg.node_name if job.start_time is not None else ""

    return {
        "i": ("JOBID", lambda j: str(j.id)),
        "A": ("JOBID", lambda j: str(j.id)),
        "j": ("NAME", lambda j: j.name),
        "T": ("STATE", lambda j: j.shown_state),
        "t": ("ST", lambda j: STATE_CODES[j.shown_state]),
        "r": ("REASON", _reason),
        "R": (
            "NODELIST(REASON)",
            lambda j: f"({j.reason})" if j.state == "PENDING" else nodelist(j),
        ),
        "u": ("USER", lambda j: j.user),
        "P": ("PARTITION", lambda j: j.partition),
        "M": ("TIME", lambda j: _time_used(j, t)),
        "l": ("TIME_LIMIT", _limit),
        "D": ("NODES", lambda j: "1"),
        "C": ("CPUS", lambda j: str(j.cpus_per_task or 1)),
        "m": ("MIN_MEMORY", lambda j: f"{j.mem_mib}M" if j.mem_mib else "0"),
        "S": ("START_TIME", lambda j: fmt_timestamp(j.start_time, "N/A")),
        "e": ("END_TIME", lambda j: fmt_timestamp(j.end_time, "N/A")),
        "V": ("SUBMIT_TIME", lambda j: fmt_timestamp(j.submit_time)),
        "N": ("NODELIST", nodelist),
        "Z": ("WORK_DIR", lambda j: j.workdir),
        "o": ("COMMAND", lambda j: j.script),
        "k": ("COMMENT", lambda j: j.comment or "(null)"),
        "f": ("AVAIL_FEATURES", lambda j: j.constraint or "(null)"),
    }


_SPEC = re.compile(r"%(\.?)(\d*)([A-Za-z%])")


def render(fmt: str, jobs: list[Job], header: bool, cfg: Config, t: float) -> str:
    table = fields(cfg, t)
    parts: list[tuple[str, str, bool, int | None]] = []  # (literal|field, ...)
    pos = 0
    for m in _SPEC.finditer(fmt):
        if m.start() > pos:
            parts.append(("lit", fmt[pos : m.start()], False, None))
        letter = m.group(3)
        if letter == "%":
            parts.append(("lit", "%", False, None))
        elif letter not in table:
            raise ExitError(
                f"squeue: error: Invalid job format specification: {letter}"
            )
        else:
            width = int(m.group(2)) if m.group(2) else None
            parts.append(("field", letter, m.group(1) == ".", width))
        pos = m.end()
    if pos < len(fmt):
        parts.append(("lit", fmt[pos:], False, None))

    def line(values: Callable[[str], str]) -> str:
        out = []
        for kind, text, right, width in parts:
            if kind == "lit":
                out.append(text)
                continue
            value = values(text)
            if width is not None:
                value = value[:width]
                value = value.rjust(width) if right else value.ljust(width)
            out.append(value)
        return "".join(out)

    lines = []
    if header:
        lines.append(line(lambda letter: table[letter][0]))
    for job in jobs:
        lines.append(line(lambda letter, job=job: table[letter][1](job)))  # type: ignore[misc]
    return "".join(f"{x}\n" for x in lines)


def parse_states(values: list[str]) -> set[str] | None:
    """-t values -> set of extended state names (None: all)."""
    states: set[str] = set()
    for value in values:
        v = value.upper()
        if v == "ALL":
            return None
        if v in STATE_CODES:
            states.add(v)
        elif v in _CODE_TO_STATE:
            states.add(_CODE_TO_STATE[v])
        else:
            raise ExitError(f"squeue: error: Invalid job state specified: {value}")
    return states


def main(argv: list[str]) -> int:
    p = SlurmArgParser("squeue")
    a = p.add_argument
    a("--me", action="store_true")
    a("-u", "--user", action="append")
    a("-t", "--states", action="append")
    a("-n", "--name", action="append")
    a("-j", "--jobs", action="append", nargs="?", const="")
    a("-p", "--partition", action="append")
    a("-h", "--noheader", action="store_true")
    a("-o", "--format")
    a("-a", "--all", action="store_true")
    a("-r", "--array", action="store_true")
    a("-l", "--long", action="store_true")
    a("--sort")
    a("ids", nargs="*")
    opts = p.parse_args(argv)
    state = State.from_env()
    apply_fault(state, state.take_fault("squeue"), "squeue")
    cfg = state.config()

    ids_text = split_list(opts.jobs)
    if opts.ids:
        if opts.jobs is None:
            raise ExitError(f"squeue: error: Unrecognized option: {opts.ids[0]}")
        ids_text += split_list(opts.ids)
    try:
        ids = {int(x) for x in ids_text}
    except ValueError as e:
        raise ExitError("squeue: error: Invalid job id specified") from e
    users = set(split_list(opts.user))
    names = set(split_list(opts.name))
    partitions = set(split_list(opts.partition))
    states = (
        parse_states(split_list(opts.states)) if opts.states else set(ACTIVE_STATES)
    )

    t = now()
    min_age = cfg.min_job_age / cfg.time_factor

    def purged(job: Job) -> bool:
        return job.end_time is not None and t - job.end_time >= min_age

    jobs = [j for j in load_jobs(state) if not purged(j)]
    if len(ids) == 1 and not any(j.id in ids for j in jobs):
        raise ExitError(INVALID_JOB_ID)
    selected = []
    for job in jobs:
        if ids and job.id not in ids:
            continue
        if opts.me and job.uid != cfg.uid:
            continue
        if users and job.user not in users:
            continue
        if names and job.name not in names:
            continue
        if partitions and job.partition not in partitions:
            continue
        if states is not None and job.shown_state not in states:
            continue
        selected.append(job)
    fmt = opts.format or DEFAULT_FORMAT
    if opts.long and not opts.format:
        fmt = "%.18i %.9P %.8j %.8u %.8T %.10M %.9l %.6D %R"
    write(render(fmt, selected, not opts.noheader, cfg, t))
    return 0
