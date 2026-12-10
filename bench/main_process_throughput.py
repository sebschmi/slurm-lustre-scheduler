"""Main-process throughput (D14): how many trivial jobs per second Snakemake +
the plugin push through, and the CPU time and peak memory of the Snakemake
main process and of ``plan --serve``.

A LOCAL benchmark and a pilot tool, not run in CI (a smoke test runs it at a
tiny size against the fake Slurm). With ``--slurm fake`` (default) the jobs
run on this machine under the fake Slurm (tests/fake-slurm); with
``--slurm real`` it submits real Slurm jobs (the pilot on turso, see the
real-cluster test plan) - never run that by accident.

usage:
  python bench/main_process_throughput.py --workdir DIR --jobs N
      [--slurm fake|real] [--snakemake-jobs J] [--rate R/1s]
      [--scheduler greedy|ilp] [--scheduler-subsample N] [--timeout S]
      [--max-workers N] [--job-sleep S] [--input-files K] [--input-dir DIR]
      [--binary PATH] [--json FILE] [-- extra snakemake args]

The workflow: N independent remote jobs ``results/{i}/out.txt`` (one
directory per job, so nothing conflicts), each ``echo`` into its output
(after ``sleep S`` with ``--job-sleep``), plus one local target rule ``all``
with all N outputs as inputs. Snakemake's ``--jobs`` defaults to 10^7 (P10:
``jobs:`` very high, the plugin caps the workers with ``max_workers``, set
by ``--max-workers``; default: the plugin's default).

``--input-files K`` gives every job K small input files
``<input-dir>/<i // 1000>/<i>.<k>.txt`` (created before Snakemake starts;
``--input-dir`` defaults to ``<workdir>/inputs``): Snakemake's scheduler
then stats real files (``update_input_sizes``: exists and size of every
input of the ready jobs it considers, in every selection pass), as TSE's
jobs with inputs on Lustre do. Point ``--input-dir`` at the file system
to measure (on turso: a directory on Lustre).
Measured (from /proc, sampled every 0.5 s, and Snakemake's log time stamps,
1 s resolution):

- the remote jobs alone: the span from the first to the last finished
  remote job, jobs/s over it (``remote_jobs_per_s``), the Snakemake
  process's CPU (with its finished children) per remote job from its start
  (``remote_cpu_ms_per_job``, DAG building included) and between the first
  and the last finished remote job (``remote_steady_cpu_ms_per_job``);
- the aggregate target: the time from the last remote job to the end of
  ``all`` (``aggregate_s``). Snakemake's handling of one job with N inputs
  is quadratic in N (``Job.is_pipe_or_service_input``), so this part is
  reported separately;
- the selector: ``--scheduler`` (default ``greedy``, as in the TSE profile)
  and ``--scheduler-subsample`` are passed to Snakemake and recorded. With
  ``ilp`` the solver writes its model files into TMPDIR (``<workdir>/tmp``)
  every selection cycle: never use it with a workdir on Lustre;
- CPU: of the Snakemake process plus its finished children (the ILP solver,
  Slurm commands); ``plan --serve`` separately;
- overall: wall time, all finished jobs over the whole span (``jobs_per_s``,
  kept for comparison), total CPU seconds and peak RSS of Snakemake and of
  ``plan --serve``, the number of workers;
- submissions (P10, a stall shows here): from the plugin's "submitted
  worker" log lines, read with each sample: the time from the start to the
  first submission (``first_submission_s``) and the longest gap between two
  samples that saw new submissions (``max_submission_gap_s``).

Stopping: at ``--timeout``, or on Ctrl-C of the bench (Snakemake runs in its
own session and does not see a terminal's Ctrl-C), the bench sends SIGINT to
Snakemake's process group, again every 10 s until Snakemake logs that it is
terminating (stock Snakemake 9.27 defers a SIGINT that arrives while one of
its coroutines runs, e.g. while it prepares a job with very many inputs; both
stock and the fork lose one that arrives while Snakemake writes a log line,
which is likely during the burst of job lines after "Execute N jobs"), and
waits up to 60 s in all (600 s with ``--slurm real``, while Snakemake cancels
its workers; with the fake Slurm the plugin waits at most 30 s for them,
``cancel_wait``). ``stop_s`` is the time from the first SIGINT to
Snakemake's end, split into ``terminating_s`` (until its "Terminating" line;
Snakemake's part) and ``drain_s`` (from there to the end; the plugin's
cancel), with the number of SIGINTs sent (``sigints``). A Ctrl-C while the
bench is already stopping (after the timeout or a first Ctrl-C), or the end
of that wait, SIGKILLs Snakemake (with real
Slurm its workers then keep running: cancel them by hand). The result is
written in every case, with ``timed_out``, ``interrupted`` and ``killed``.

The workdir is created and must not exist.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CLK_TCK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")

SNAKEFILE = """\
N = {n}

rule all:
    input: expand("results/{{i}}/out.txt", i=range(N))

rule work:
    output: "results/{{i}}/out.txt"
    input: {inputs}
    threads: 1
    resources: runtime=10, mem_mb=100
    shell: "{sleep}echo {{wildcards.i}} > {{output}}"
"""

#: Settings for a local run (seconds instead of minutes); a real run keeps
#: the defaults unless the caller passes its own. The wait for cancelled
#: workers after a stop is shorter than the bench's grace (60 s), so that
#: Snakemake itself reports workers it could not collect instead of being
#: SIGKILLed at the same moment.
FAKE_SETTINGS = [
    "--slurm-lustre-status-interval=1",
    "--slurm-lustre-slurm-poll-interval=2",
    "--slurm-lustre-hold-time=2",
    "--slurm-lustre-calibration-runs=0",
    "--slurm-lustre-cancel-wait=30",
]


@dataclass
class ProcStats:
    cpu_s: float = 0.0
    peak_rss: int = 0


#: The plugin's log line for every submitted worker.
SUBMITTED = b"slurm-lustre: submitted worker"


def make_inputs(directory: Path, jobs: int, per_job: int) -> None:
    """The jobs' small input files (``--input-files``)."""
    for i in range(jobs):
        sub = directory / str(i // 1000)
        if i % 1000 == 0:
            sub.mkdir(parents=True, exist_ok=True)
        for k in range(per_job):
            (sub / f"{i}.{k}.txt").write_bytes(b"x\n")


def max_gap(submissions: list[tuple[float, int]]) -> float | None:
    """The longest time between two samples that saw new submissions."""
    if len(submissions) < 2:
        return None
    return round(max(b[0] - a[0] for a, b in itertools.pairwise(submissions)), 1)


def _children(pid: int) -> list[int]:
    found = []
    with contextlib.suppress(OSError):
        for task in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{task}/children") as f:
                found += [int(p) for p in f.read().split()]
    return found


def _cmdline(pid: int) -> list[str]:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
    except OSError:
        return []


#: Snakemake's log line once it handles a SIGINT.
TERMINATING = b"Terminating processes on user request"


def _default_sigint() -> None:
    """A bench started from a non-interactive background shell inherits
    SIGINT ignored, and Python keeps that; so would Snakemake, which then
    ignores the timeout's SIGINT (review P8R4-7). A handled signal is reset
    to its default at exec, so handling it here gives the child SIGINT's
    default (no preexec_fn, which is unsafe with the fake Slurm's threads)."""
    if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)


def _cpu(pid: int, children: bool = False) -> float | None:
    """utime + stime of ``pid``; with ``children`` also the CPU of its
    waited-for children (cutime + cstime: the ILP solver, Slurm commands)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
    except OSError:
        return None
    ticks = int(fields[11]) + int(fields[12])
    if children:
        ticks += int(fields[13]) + int(fields[14])
    return ticks / CLK_TCK


def _rss(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/statm") as f:
            return int(f.read().split()[1]) * PAGE
    except OSError:
        return 0


def find_binary(explicit: str | None) -> str:
    if explicit:
        return explicit
    candidate = Path(sys.prefix) / "bin" / "slurm-lustre-scheduler"
    if candidate.exists():
        return str(candidate)
    raise SystemExit("no slurm-lustre-scheduler binary: pass --binary")


TIMESTAMP = re.compile(r"^\[(\w{3} \w{3}\s+\d+ \d\d:\d\d:\d\d \d{4})\]")


FINISHED = re.compile(r"^Finished jobid: \S+ \(Rule: ([^)]+)\)")


def finished_stamps(log: str) -> list[tuple[float, str]]:
    """(time stamp, rule) of every 'Finished jobid' block of the log."""
    stamps: list[tuple[float, str]] = []
    current: float | None = None
    for line in log.splitlines():
        m = TIMESTAMP.match(line)
        if m:
            current = time.mktime(time.strptime(m.group(1), "%a %b %d %H:%M:%S %Y"))
            continue
        f = FINISHED.match(line)
        if f and current is not None:
            stamps.append((current, f.group(1)))
    return stamps


def finished_span(log: str) -> tuple[float | None, int]:
    """Seconds between the first and the last 'Finished jobid' block (by
    Snakemake's timestamps, 1 s resolution) and the number of finished
    jobs."""
    stamps = finished_stamps(log)
    if len(stamps) < 2:
        return None, len(stamps)
    return stamps[-1][0] - stamps[0][0], len(stamps)


def cpu_at(samples: list[tuple[float, float]], when: float) -> float | None:
    """The sampled CPU seconds at wall-clock time ``when`` (the last sample
    up to it)."""
    best = None
    for t, cpu in samples:
        if t <= when:
            best = cpu
    return best


def run(args: argparse.Namespace, extra: list[str]) -> dict[str, Any]:  # noqa: PLR0912, PLR0915
    workdir: Path = args.workdir.resolve()
    workdir.mkdir(parents=True)
    inputs = "[]"
    if args.input_files:
        input_dir = (args.input_dir or workdir / "inputs").resolve()
        make_inputs(input_dir, args.jobs, args.input_files)
        inputs = (
            f"lambda wc: [f'{input_dir}/{{int(wc.i) // 1000}}/{{wc.i}}.{{k}}.txt' "
            f"for k in range({args.input_files})]"
        )
    sleep = f"sleep {args.job_sleep:g}; " if args.job_sleep else ""
    (workdir / "Snakefile").write_text(
        SNAKEFILE.format(n=args.jobs, inputs=inputs, sleep=sleep)
    )
    tmp = workdir / "tmp"
    tmp.mkdir()
    env = dict(os.environ)
    env["TMPDIR"] = str(tmp)
    env.pop("SNAKEMAKE_PROFILE", None)
    fake = None
    settings: list[str] = []
    if args.slurm == "fake":
        sys.path.insert(0, str(ROOT / "tests" / "fake-slurm"))
        from fake_slurm import FakeSlurm

        fake = FakeSlurm(
            workdir / "slurm",
            time_factor=1.0,
            seed=1,
            configuring_time=0.1,
            completing_min=0.1,
            completing_max=0.3,
            align_start=False,
            kill_wait_real=25.0,
            signal_jitter_max=0.0,
        )
        env.update(fake.env())
        env["TMPDIR"] = str(tmp)
        settings = FAKE_SETTINGS
    argv = [
        sys.executable,
        "-m",
        "snakemake",
        "--executor",
        "slurm-lustre",
        "--jobs",
        str(args.snakemake_jobs),
        "--max-jobs-per-timespan",
        args.rate,
        "--latency-wait",
        "5",
        "--rerun-incomplete",
        "--scheduler",
        args.scheduler,
        *(
            ["--scheduler-subsample", str(args.scheduler_subsample)]
            if args.scheduler_subsample
            else []
        ),
        "--slurm-lustre-binary",
        find_binary(args.binary),
        *settings,
        *(
            [f"--slurm-lustre-max-workers={args.max_workers}"]
            if args.max_workers
            else []
        ),
        *extra,
    ]
    log_path = workdir / "snakemake.log"
    main = ProcStats()
    children_cpu = 0.0
    timed_out = False
    interrupted = False
    killed = False
    #: When the first SIGINT was sent (the timeout or a Ctrl-C).
    stop_at: float | None = None
    #: When the bench saw "Terminating processes on user request" in the log.
    terminating_at: float | None = None
    #: SIGINTs sent to Snakemake (the first one and the resends).
    sigints = 0
    serve = ProcStats()
    serve_cpu: dict[int, float] = {}
    cpu_samples: list[tuple[float, float]] = []
    #: (seconds since the start, submissions seen so far) at each sample
    #: that saw new "submitted worker" lines.
    submissions: list[tuple[float, int]] = []
    submitted = 0
    start = time.monotonic()
    try:
        with open(log_path, "w") as log:
            _default_sigint()
            proc = subprocess.Popen(
                argv,
                cwd=workdir,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            grace = 60 if args.slurm == "fake" else 600
            # Stop state, kept across stop() calls (review P8R6-2/-3).
            stopping = False
            terminating = False
            log_tail = b""

            def kill() -> None:
                nonlocal killed
                with contextlib.suppress(OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                killed = True

            def stop() -> None:
                # SIGINT, as a Ctrl-C would: Snakemake cancels its workers
                # (with real Slurm that takes a while), then exits. Stock
                # Snakemake 9.27 defers a SIGINT that arrives while one of its
                # coroutines runs (asyncio.Runner turns the first one into a
                # task cancellation, which takes effect only when the
                # coroutine waits or ends; a second SIGINT interrupts at
                # once). Stock and the fork before 9.27.2+sls2 also lose a
                # SIGINT that arrives while Snakemake writes a log line (its
                # log handler swallows KeyboardInterrupt), e.g. during the
                # burst of job lines after "Execute N jobs"; sls2 fixes that.
                # So SIGINT is sent again every
                # 10 s until the log shows that Snakemake is terminating, and
                # never after that (it would abort the plugin's cancel). After
                # the grace: SIGKILL. The log is checked every 0.25 s, for
                # ``terminating_s``.
                nonlocal stopping, terminating, log_tail, stop_at, terminating_at
                nonlocal sigints
                stopping = True
                stop_at = time.monotonic()
                deadline = stop_at + grace
                resend = stop_at
                with open(log_path, "rb") as follow:
                    follow.seek(0, os.SEEK_END)
                    while True:
                        if not terminating and time.monotonic() >= resend:
                            os.killpg(proc.pid, signal.SIGINT)
                            sigints += 1
                            resend = time.monotonic() + 10.0
                        try:
                            proc.wait(max(0.05, min(0.25, deadline - time.monotonic())))
                            return
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= deadline:
                                kill()
                                return
                        if not terminating:
                            # the new log lines; a tail is enough for the marker
                            log_tail = (log_tail + follow.read())[-4096:]
                            terminating = TERMINATING in log_tail
                            if terminating:
                                terminating_at = time.monotonic()

            sub_log = open(log_path, "rb")  # noqa: SIM115
            sub_tail = b""
            try:
                while proc.poll() is None:
                    chunk = sub_log.read()
                    if chunk:
                        lines = (sub_tail + chunk).split(b"\n")
                        sub_tail = lines.pop()
                        new = sum(1 for line in lines if SUBMITTED in line)
                        if new:
                            submitted += new
                            submissions.append((time.monotonic() - start, submitted))
                    cpu = _cpu(proc.pid)
                    with_children = _cpu(proc.pid, children=True)
                    if cpu is not None and with_children is not None:
                        main.cpu_s = cpu
                        children_cpu = with_children - cpu
                        cpu_samples.append((time.time(), with_children))
                    main.peak_rss = max(main.peak_rss, _rss(proc.pid))
                    for child in _children(proc.pid):
                        cmd = _cmdline(child)
                        if "plan" in cmd and "--serve" in cmd:
                            c = _cpu(child)
                            if c is not None:
                                serve_cpu[child] = c
                            serve.peak_rss = max(serve.peak_rss, _rss(child))
                    if time.monotonic() - start > args.timeout:
                        timed_out = True
                        stop()
                        break
                    time.sleep(0.5)
            except KeyboardInterrupt:
                # Ctrl-C reaches only the bench (Snakemake has its own
                # session). The first one is passed on as SIGINT, and the
                # bench waits so that Snakemake cancels its workers (review
                # P8R5-3). A Ctrl-C while the bench is already stopping
                # (after the timeout or a first Ctrl-C) SIGKILLs Snakemake.
                # The result is written in every case.
                interrupted = True
                if stopping:
                    kill()
                else:
                    try:
                        stop()
                    except KeyboardInterrupt:
                        kill()
            except BaseException:
                with contextlib.suppress(OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                raise
            finally:
                sub_log.close()
    finally:
        exited = time.monotonic()  # before the fake Slurm's shutdown
        if fake is not None:
            fake.shutdown()
    # Snakemake has ended: a late Ctrl-C must not lose the result.
    previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    wall = time.monotonic() - start
    text = log_path.read_text(errors="replace")
    span, finished = finished_span(text)
    stamps = finished_stamps(text)
    remote = [t for t, rule in stamps if rule != "all"]
    aggregate = [t for t, rule in stamps if rule == "all"]
    remote_span = remote[-1] - remote[0] if len(remote) > 1 else None
    # The log stamps have 1 s resolution: allow for the last second.
    remote_cpu = cpu_at(cpu_samples, remote[-1] + 1) if remote else None
    first_cpu = cpu_at(cpu_samples, remote[0]) if remote else None
    steady = (
        round((remote_cpu - first_cpu) / (len(remote) - 1) * 1000, 2)
        if remote_cpu is not None and first_cpu is not None and len(remote) > 1
        else None
    )
    serve.cpu_s = sum(serve_cpu.values())
    result = {
        "jobs": args.jobs,
        "slurm": args.slurm,
        "snakemake_jobs": args.snakemake_jobs,
        "rate": args.rate,
        "scheduler": args.scheduler,
        "scheduler_subsample": args.scheduler_subsample,
        # The fork (9.27.2+sls2) or stock (P11); Snakemake runs as
        # `python -m snakemake` in this environment.
        "snakemake_version": version("snakemake"),
        "timed_out": timed_out,
        "interrupted": interrupted,
        "killed": killed,
        "returncode": proc.returncode,
        # From the first SIGINT to Snakemake's end (SIGKILL included).
        "stop_s": round(exited - stop_at, 2) if stop_at is not None else None,
        # Its two parts: Snakemake's (from the first SIGINT to its
        # "Terminating" line, resends included) and the plugin's (from that
        # line to the end: cancelling and collecting the workers). None if
        # the line never came.
        "terminating_s": (
            round(terminating_at - stop_at, 2)
            if stop_at is not None and terminating_at is not None
            else None
        ),
        "drain_s": (
            round(exited - terminating_at, 2) if terminating_at is not None else None
        ),
        "sigints": sigints,
        "wall_s": round(wall, 2),
        "finished_jobs": finished,
        "finish_span_s": span,
        "jobs_per_s": round(finished / span, 2) if span else None,
        "jobs_per_s_wall": round(args.jobs / wall, 2),
        "remote_finished": len(remote),
        "remote_finish_span_s": remote_span,
        "remote_jobs_per_s": (
            round(len(remote) / remote_span, 2) if remote_span else None
        ),
        "snakemake_cpu_s_remote": remote_cpu,
        "remote_cpu_ms_per_job": (
            round(remote_cpu / len(remote) * 1000, 2) if remote_cpu else None
        ),
        "remote_steady_cpu_ms_per_job": steady,
        "aggregate_s": (aggregate[-1] - remote[-1]) if aggregate and remote else None,
        "snakemake_cpu_s": round(main.cpu_s, 2),
        "snakemake_children_cpu_s": round(children_cpu, 2),
        "snakemake_peak_rss_mb": round(main.peak_rss / 2**20, 1),
        "plan_serve_cpu_s": round(serve.cpu_s, 2),
        "plan_serve_peak_rss_mb": round(serve.peak_rss / 2**20, 1),
        "workers": text.count("slurm-lustre: submitted worker"),
        "max_workers": args.max_workers,
        "job_sleep_s": args.job_sleep,
        "input_files": args.input_files,
        "first_submission_s": (round(submissions[0][0], 1) if submissions else None),
        "max_submission_gap_s": max_gap(submissions),
        "cap_held_lines": text.count("until a worker ends"),
        "log": str(log_path),
    }
    signal.signal(signal.SIGINT, previous_sigint)
    return result


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1 :]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, required=True, help="Snakemake jobs")
    parser.add_argument("--slurm", choices=("fake", "real"), default="fake")
    parser.add_argument(
        "--snakemake-jobs",
        type=int,
        default=10_000_000,
        help="Snakemake's --jobs (default 10^7: very high, P10)",
    )
    parser.add_argument(
        "--rate", default="1000/1s", help="Snakemake's --max-jobs-per-timespan"
    )
    parser.add_argument(
        "--scheduler",
        choices=("greedy", "ilp"),
        default="greedy",
        help="Snakemake's job selector (default greedy, as the TSE profile; ilp "
        "writes solver files into TMPDIR every selection cycle)",
    )
    parser.add_argument(
        "--scheduler-subsample",
        type=int,
        help="Snakemake's --scheduler-subsample (ready jobs considered per cycle)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        help="the plugin's max_workers (default: the plugin's default)",
    )
    parser.add_argument(
        "--job-sleep",
        type=float,
        default=0.0,
        help="seconds each job sleeps before its echo (keeps workers busy)",
    )
    parser.add_argument(
        "--input-files",
        type=int,
        default=0,
        help="small input files per job (Snakemake stats them every pass)",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="directory of the input files (default <workdir>/inputs)",
    )
    parser.add_argument("--binary", help="slurm-lustre-scheduler binary")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    result = run(args, extra)
    print(json.dumps(result, indent=1))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    return 0 if result["returncode"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
