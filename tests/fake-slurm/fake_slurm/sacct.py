"""Fake sacct (the accounting database view, with an optional lag)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .common import ExitError, SlurmArgParser, apply_fault, split_list, write
from .model import STATE_CODES, TERMINAL_STATES, Config, Job, State, now
from .submit import load_jobs
from .timefmt import ParseError, fmt_duration, fmt_timestamp, parse_sacct_time

DEFAULT_FIELDS = "JobID,JobName,Partition,Account,AllocCPUS,State,ExitCode"
BRIEF_FIELDS = "JobID,State,ExitCode"


@dataclass
class Row:
    """One sacct line: the job allocation or one of its steps, of one
    accounting record (a requeued job has one record per run)."""

    job: Job
    rec: dict[str, Any]
    step: str | None  # None, "batch" or "extern"
    state: str
    start: float | None
    end: float | None


# name -> (default width, right-justified, value). As on turso: JobID is
# left-justified, every other column right-justified (headers too).
FieldFn = Callable[[Row, float, Config], str]


def _jobid(r: Row, t: float, c: Config) -> str:
    return str(r.job.id) if r.step is None else f"{r.job.id}.{r.step}"


def _state(r: Row, t: float, c: Config) -> str:
    uid = r.rec["cancel_uid"]
    if r.state == "CANCELLED" and r.step is None and uid is not None:
        return f"CANCELLED by {uid}"
    return r.state


def _elapsed(r: Row, t: float, c: Config) -> str:
    if r.start is None:
        return "00:00:00"
    end = r.end if r.end is not None else t
    return fmt_duration(end - r.start)


def _timelimit(r: Row, t: float, c: Config) -> str:
    if r.step is not None:
        return ""
    if r.job.time_limit_min == 0:
        return "UNLIMITED"
    return fmt_duration(r.job.time_limit_min * 60)


def _mem(mib: int | None) -> str:
    if not mib:
        return "0"
    if mib % (1024 * 1024) == 0:
        return f"{mib // (1024 * 1024)}T"
    if mib % 1024 == 0:
        return f"{mib // 1024}G"
    return f"{mib}M"


def _exit(r: Row, t: float, c: Config) -> str:
    if r.step == "extern" or r.state not in TERMINAL_STATES:
        return "0:0"
    return str(r.rec["exit_code"])


FIELDS: dict[str, tuple[int, bool, FieldFn]] = {
    "jobid": (12, False, _jobid),
    "jobidraw": (12, False, _jobid),
    "jobname": (
        10,
        True,
        lambda r, t, c: r.job.name if r.step is None else r.step,
    ),
    "state": (10, True, _state),
    "exitcode": (8, True, _exit),
    "submit": (19, True, lambda r, t, c: fmt_timestamp(r.rec["submit"])),
    "start": (19, True, lambda r, t, c: fmt_timestamp(r.start)),
    "end": (19, True, lambda r, t, c: fmt_timestamp(r.end)),
    "elapsed": (10, True, _elapsed),
    "timelimit": (10, True, _timelimit),
    "partition": (
        10,
        True,
        lambda r, t, c: r.job.partition if r.step is None else "",
    ),
    "account": (10, True, lambda r, t, c: "fake"),
    "alloccpus": (10, True, lambda r, t, c: str(r.job.cpus_per_task or 1)),
    "reqcpus": (8, True, lambda r, t, c: str(r.job.cpus_per_task or 1)),
    "reqmem": (
        10,
        True,
        lambda r, t, c: _mem(r.job.mem_mib),
    ),
    "user": (9, True, lambda r, t, c: r.job.user if r.step is None else ""),
    "uid": (6, True, lambda r, t, c: str(r.job.uid)),
    "nodelist": (
        15,
        True,
        lambda r, t, c: c.node_name if r.start else "None assigned",
    ),
    "workdir": (10, True, lambda r, t, c: r.job.workdir),
    "comment": (10, True, lambda r, t, c: r.job.comment or ""),
    "reason": (10, True, lambda r, t, c: r.job.reason),
    "constraints": (19, True, lambda r, t, c: r.job.constraint or ""),
}
HEADERS = {
    "jobid": "JobID",
    "jobidraw": "JobIDRaw",
    "jobname": "JobName",
    "state": "State",
    "exitcode": "ExitCode",
    "submit": "Submit",
    "start": "Start",
    "end": "End",
    "elapsed": "Elapsed",
    "timelimit": "Timelimit",
    "partition": "Partition",
    "account": "Account",
    "alloccpus": "AllocCPUS",
    "reqcpus": "ReqCPUS",
    "reqmem": "ReqMem",
    "user": "User",
    "uid": "UID",
    "nodelist": "NodeList",
    "workdir": "WorkDir",
    "comment": "Comment",
    "reason": "Reason",
    "constraints": "Constraints",
}


def _visible(t: float | None, at: float) -> float | None:
    return t if t is not None and t <= at else None


def rows_for(job: Job, rec: dict[str, Any], at: float, steps: bool) -> list[Row]:
    """The view of one accounting record as of time ``at`` (empty if the
    database does not know it yet).

    As on turso, the job row gets its final state and End as soon as the
    job enters COMPLETING; the .batch step stays RUNNING until the job's
    processes are gone, the .extern step ends with the job."""
    shown = None
    for when, st in rec["history"]:
        if when <= at:
            shown = st
        else:
            break
    if shown is None:
        return []
    if shown == "COMPLETING":
        shown = rec["final"]
    elif shown == "CONFIGURING":
        shown = "RUNNING"
    start = _visible(rec["start"], at)
    acct_end = _visible(rec["acct_end"], at)
    rows = [Row(job, rec, None, shown, start, acct_end)]
    if steps and start is not None:
        end = _visible(rec["end"], at)
        batch = shown if end is not None else "RUNNING"
        rows.append(Row(job, rec, "batch", batch, start, end))
        extern = "COMPLETED" if end is not None else "RUNNING"
        rows.append(Row(job, rec, "extern", extern, start, end))
    return rows


def parse_fields(spec: str) -> list[tuple[str, int]]:
    out = []
    for item in spec.split(","):
        if not item:
            continue
        name, _, width = item.partition("%")
        key = name.lower()
        if key not in FIELDS:
            raise ExitError(f'sacct: error: Invalid field requested: "{name}"')
        out.append((key, int(width) if width else FIELDS[key][0]))
    return out


def main(argv: list[str]) -> int:
    p = SlurmArgParser("sacct")
    a = p.add_argument
    a("-j", "--jobs", action="append")
    a("--name", action="append")
    a("-S", "--starttime")
    a("-E", "--endtime")
    a("-X", "--allocations", action="store_true")
    a("-n", "--noheader", action="store_true")
    a("-o", "--format", action="append")
    a("-P", "--parsable2", action="store_true")
    a("-p", "--parsable", action="store_true")
    a("--delimiter", default="|")
    a("-s", "--state", action="append")
    a("-u", "--user", action="append")
    a("-a", "--allusers", action="store_true")
    a("-b", "--brief", action="store_true")
    a("-D", "--duplicates", action="store_true")
    a("-L", "--allclusters", action="store_true")
    opts = p.parse_args(argv)
    state = State.from_env()
    apply_fault(state, state.take_fault("sacct"), "sacct")
    cfg = state.config()

    t = now()
    ids_text = split_list(opts.jobs)
    try:
        ids = {int(x.split(".")[0]) for x in ids_text}
    except ValueError as e:
        raise ExitError("sacct: error: Invalid job id specified") from e
    try:
        if opts.starttime is not None:
            start = parse_sacct_time(opts.starttime, t)
        elif ids:
            start = 0.0
        else:
            start = (
                dt.datetime.fromtimestamp(t)
                .replace(hour=0, minute=0, second=0, microsecond=0)
                .timestamp()
            )
        end = parse_sacct_time(opts.endtime, t) if opts.endtime is not None else t
    except ParseError as e:
        raise ExitError(f"Invalid time specification (pos=0): {e}") from e
    if start > end:
        raise ExitError(
            f"sacct: error: Start time ({fmt_timestamp(start)}) requested is after "
            f"end time ({fmt_timestamp(end)})."
        )
    names = set(split_list(opts.name))
    users = set(split_list(opts.user))
    states = set()
    code_to_state = {c: n for n, c in STATE_CODES.items()}
    for value in split_list(opts.state):
        upper = value.upper()
        states.add(code_to_state.get(upper, upper))
    fmt = ",".join(opts.format) if opts.format else None
    if fmt is None:
        fmt = BRIEF_FIELDS if opts.brief else DEFAULT_FIELDS
    fields = parse_fields(fmt)

    at = t - cfg.sacct_lag / cfg.time_factor
    rows: list[Row] = []
    for job in load_jobs(state):
        if ids and job.id not in ids:
            continue
        if names and job.name not in names:
            continue
        if users and job.user not in users:
            continue
        # One record per run of a requeued job; without -D only the most
        # recent one the database knows.
        views = [
            v
            for rec in [*job.runs, job.acct_record()]
            if (v := rows_for(job, rec, at, steps=not opts.allocations))
        ]
        if not opts.duplicates:
            views = views[-1:]
        for job_rows in views:
            main_row = job_rows[0]
            # The time window: the record was known before `end` and had
            # not ended before `start`.
            if main_row.rec["submit"] > end:
                continue
            if main_row.end is not None and main_row.end < start:
                continue
            if states and main_row.state not in states:
                continue
            rows.extend(job_rows)

    lines = []
    if opts.parsable or opts.parsable2:
        sep = opts.delimiter
        tail = sep if opts.parsable else ""
        if not opts.noheader:
            lines.append(sep.join(HEADERS[k] for k, _ in fields) + tail)
        for row in rows:
            values = (FIELDS[k][2](row, t, cfg) for k, _ in fields)
            lines.append(sep.join(values) + tail)
    else:

        def cell(text: str, key: str, width: int) -> str:
            if len(text) > width:
                text = text[: width - 1] + "+"
            return text.rjust(width) if FIELDS[key][1] else text.ljust(width)

        if not opts.noheader:
            lines.append("".join(cell(HEADERS[k], k, w) + " " for k, w in fields))
            lines.append("".join("-" * w + " " for _, w in fields))
        for row in rows:
            lines.append(
                "".join(cell(FIELDS[k][2](row, t, cfg), k, w) + " " for k, w in fields)
            )
    write("".join(f"{x}\n" for x in lines))
    return 0
