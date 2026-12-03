"""Fake scancel."""

from __future__ import annotations

import sys

from .common import ExitError, SlurmArgParser, apply_fault, split_list
from .model import ACTIVE_STATES, Job, State, now
from .squeue import parse_states
from .submit import load_jobs, poke
from .timefmt import ParseError, parse_signal


def cancel(state: State, job_id: int, uid: int) -> str | None:
    """Cancel one job. Returns an error text, or None.

    A pending job ends at once; a running or suspended one becomes
    COMPLETING and its runner sends SIGTERM to all processes, then SIGKILL
    after KillWait. Cancelling a job that has already ended is silently
    ignored, as real scancel ignores ESLURM_ALREADY_DONE when cancelling.
    """
    with state.locked_job(job_id) as job:
        t = now()
        if job.state == "PENDING":
            job.cancel_uid = uid
            job.final_state = "CANCELLED"
            job.set_state("CANCELLED", t)
            job.end_time = t
            job.acct_end = t
        elif (
            job.state in ("CONFIGURING", "RUNNING", "SUSPENDED")
            and job.terminating is None
        ):
            job.cancel_uid = uid
            job.terminating = "CANCELLED"
            job.display_state = None
            job.enter_completing("CANCELLED", t)
        elif job.state == "COMPLETING" and job.display_state == "REQUEUED":
            # A requeue in progress: the cancel wins (Slurm's job_signal),
            # the job ends CANCELLED instead of being requeued.
            job.cancel_uid = uid
            job.terminating = "CANCELLED"
            job.final_state = "CANCELLED"
            job.display_state = None
    poke(job)
    return None


def signal_job(state: State, job_id: int, sig: int, what: str) -> str | None:
    with state.locked_job(job_id) as job:
        if job.state not in ("CONFIGURING", "RUNNING", "SUSPENDED", "COMPLETING"):
            return (
                f"scancel: error: Kill job error on job id {job_id}: "
                "Job/step already completing or completed"
                if job.ended
                else None
            )
        job.requests.append(f"signal:{sig}:{what}")
    poke(job)
    return None


def main(argv: list[str]) -> int:
    p = SlurmArgParser("scancel")
    a = p.add_argument
    a("--me", action="store_true")
    a("-u", "--user", action="append")
    a("-n", "--name", "--jobname", dest="name", action="append")
    a("-t", "--state", action="append")
    a("-p", "--partition", action="append")
    a("-s", "--signal")
    a("-b", "--batch", action="store_true")
    a("-f", "--full", action="store_true")
    a("-Q", "--quiet", action="store_true")
    a("-v", "--verbose", action="count", default=0)
    a("ids", nargs="*")
    opts = p.parse_args(argv)
    state = State.from_env()
    cfg = state.config()

    ids_text = split_list(opts.ids)
    try:
        ids = [int(x.split("_")[0].split(".")[0]) for x in ids_text]
    except ValueError as e:
        raise ExitError(f"scancel: error: Invalid job id {ids_text[0]}") from e
    names = set(split_list(opts.name))
    users = set(split_list(opts.user))
    partitions = set(split_list(opts.partition))
    states = parse_states(split_list(opts.state)) if opts.state else None
    if not ids and not (opts.me or names or users or partitions or states):
        raise ExitError("scancel: error: No job identification provided")
    sig = None
    if opts.signal is not None:
        try:
            sig = parse_signal(opts.signal)[0]
        except ParseError as e:
            raise ExitError(f"scancel: error: Invalid signal {opts.signal}") from e

    fault = state.take_fault("scancel")
    if fault is not None and not fault.effect:
        apply_fault(state, fault, "scancel")

    t = now()
    min_age = cfg.min_job_age / cfg.time_factor
    jobs = {j.id: j for j in load_jobs(state)}

    def matches(job: Job) -> bool:
        if job.ended or job.state not in ACTIVE_STATES:
            return False
        if opts.me and job.uid != cfg.uid:
            return False
        if names and job.name not in names:
            return False
        if users and job.user not in users:
            return False
        if partitions and job.partition not in partitions:
            return False
        return states is None or job.state in states

    targets: list[int] = []
    errors: list[str] = []
    if ids:
        for job_id in ids:
            job = jobs.get(job_id)
            if job is None or (
                job.end_time is not None and t - job.end_time >= min_age
            ):
                errors.append(
                    f"scancel: error: Kill job error on job id {job_id}: "
                    "Invalid job id specified"
                )
            elif matches(job) or job.ended:
                targets.append(job_id)
    else:
        targets = [j.id for j in jobs.values() if matches(j)]

    what = "full" if opts.full else "batch" if opts.batch else "steps"
    for job_id in targets:
        if sig is None or (sig == 9 and not (opts.batch or opts.full)):
            err = cancel(state, job_id, cfg.uid)
        else:
            err = signal_job(state, job_id, sig, what)
        if err:
            errors.append(err)
    if fault is not None and fault.effect:
        apply_fault(state, fault, "scancel")
    for err in errors:
        if not opts.quiet:
            sys.stderr.write(err + "\n")
    return 1 if errors else 0
