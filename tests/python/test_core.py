"""The engine (plan §1.1) driven cycle by cycle, with a fake host, a
scripted Slurm and the real plan --serve."""

from __future__ import annotations

import dataclasses
import os
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from snakemake_executor_plugin_slurm_lustre import core
from snakemake_executor_plugin_slurm_lustre.core import (
    Engine,
    job_options,
    job_script,
)
from snakemake_executor_plugin_slurm_lustre.formats import (
    ActiveLine,
    ManifestFinished,
    ManifestHeader,
    ManifestInterrupted,
    ManifestRetried,
    RunIndexHeader,
    RunIndexLine,
    read_self_describing,
    read_with_header,
    to_line,
)
from snakemake_executor_plugin_slurm_lustre.settings import (
    ExecutorSettings,
    parse_settings,
)
from snakemake_executor_plugin_slurm_lustre.slurm import CmdResult, SlurmCli
from snakemake_executor_plugin_slurm_lustre.statefiles import StateDir
from snakemake_executor_plugin_slurm_lustre.taskbuild import Deployment, Evaluator
from test_coprocess import find_binary
from test_taskbuild import SHELL, IOFile, Job


class Host:
    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []
        self.logs: list[tuple[str, str]] = []
        self.stop_reason: str | None = None
        self.stops_on_error = False
        self.aux: list[list[str]] = []
        self.quiet_errors = 0

    def report_submission(self, job: Any, external_jobid: str) -> Any:
        info = {"job": job, "name": external_jobid}
        self.events.append(("submission", job.jobid))
        return info

    def report_success(self, info: Any) -> None:
        self.events.append(("success", info["job"].jobid))

    def report_error(
        self,
        job: Any,
        info: Any | None,
        message: str,
        aux_logs: list[str],
        quiet: bool = False,
    ) -> None:
        self.events.append(("error", (job.jobid, message)))
        self.aux.append(aux_logs)
        if quiet:
            self.quiet_errors += 1

    def stopping_reason(self) -> str | None:
        return self.stop_reason

    def error_stops(self, job: Any) -> bool:
        return self.stops_on_error

    def info(self, message: str) -> None:
        self.logs.append(("info", message))

    def warning(self, message: str) -> None:
        self.logs.append(("warning", message))

    def error(self, message: str) -> None:
        self.logs.append(("error", message))

    def debug(self, message: str) -> None:
        self.logs.append(("debug", message))

    def kinds(self, kind: str) -> list[Any]:
        return [v for k, v in self.events if k == kind]

    def messages(self, level: str | None = None) -> str:
        return "\n".join(m for lvl, m in self.logs if level in (None, lvl))


class Cluster:
    """A scripted Slurm: sbatch assigns ids, squeue lists the jobs not
    finished by the test."""

    def __init__(self) -> None:
        self.next_id = 100
        self.jobs: dict[str, dict[str, str]] = {}
        self.scripts: list[str] = []
        self.calls: list[tuple[str, ...]] = []
        self.sbatch_hook: Callable[[], None] | None = None
        self.fail: set[str] = set()
        #: sinfo -N -o '%N|%P|%m|%f' (turso's ukko nodes).
        self.nodes = "ukko3-801|turso*|514000|c,amd,zen2,u8,ukko\n"
        #: sacct --jobs answers: job id -> (state, exit code).
        self.acct_states: dict[str, tuple[str, str]] = {}

    def __call__(
        self, argv: Sequence[str], stdin: str | None, timeout: float
    ) -> CmdResult:
        argv = tuple(argv)
        self.calls.append(argv)
        cmd = argv[0]
        if cmd in self.fail:
            return CmdResult(argv, 1, "", f"{cmd}: error")
        if cmd == "sbatch":
            assert stdin is not None
            self.scripts.append(stdin)
            name = next(
                line.split("=", 1)[1]
                for line in stdin.splitlines()
                if line.startswith("#SBATCH --job-name=")
            )
            job_id = str(self.next_id)
            self.next_id += 1
            self.jobs[job_id] = {"name": name, "state": "PENDING", "reason": "Priority"}
            if self.sbatch_hook is not None:
                self.sbatch_hook()
            return CmdResult(argv, 0, f"{job_id}\n", "")
        if cmd == "sinfo":
            return CmdResult(argv, 0, self.nodes, "")
        if cmd == "sacct" and argv[1].startswith("--jobs="):
            ids = argv[1].split("=", 1)[1].split(",")
            rows = [
                f"{i}|{self.jobs[i]['name']}|{st}|{code}|None"
                for i, (st, code) in self.acct_states.items()
                if i in ids
            ]
            return CmdResult(argv, 0, "\n".join(rows) + "\n", "")
        if cmd == "squeue":
            fmt = argv[argv.index("-o") + 1]
            every = "-t" in argv
            names = next(
                (
                    a.split("=", 1)[1].split(",")
                    for a in argv
                    if a.startswith("--name=")
                ),
                None,
            )
            rows = []
            for i, j in self.jobs.items():
                if j["state"] == "DONE" and not every:
                    continue
                if names is not None and j["name"] not in names:
                    continue
                state = "COMPLETED" if j["state"] == "DONE" else j["state"]
                values = {"%i": i, "%j": j["name"], "%T": state, "%r": j["reason"]}
                rows.append("|".join(values[f] for f in fmt.split("|")))
            return CmdResult(argv, 0, "\n".join(rows) + "\n", "")
        return CmdResult(argv, 0, "", "")

    def by_name(self, name: str) -> str:
        return next(i for i, j in self.jobs.items() if j["name"] == name)


class Rig:
    def __init__(self, tmp_path: Path, **settings: Any) -> None:
        self.tmp = tmp_path
        values: dict[str, Any] = {"calibration_runs": 0, "hold_time": 0}
        values.update(settings)
        self.settings = parse_settings(ExecutorSettings(**values))
        self.host = Host()
        self.cluster = Cluster()
        self.now = 1_800_000_000.0
        self.engine = Engine(
            settings=self.settings,
            host=self.host,
            state=StateDir(tmp_path / "state"),
            binary=find_binary(),
            snakemake_version="9.27.1",
            slurm=SlurmCli(5, self.cluster),
            now=lambda: self.now,
            sleep=lambda s: None,  # no real waits (cancel_wait)
        )
        self.evaluator = Evaluator(
            self.settings,
            str(tmp_path / "wf"),
            Deployment(),
            lambda job: "python -m snakemake",
            info=self.host.info,
            warning=self.host.warning,
            shell_info=lambda: SHELL,
        )

    def submit(self, *jobs: Job) -> None:
        for job in jobs:
            self.engine.inbox.put(self.evaluator.evaluate(job))

    def cycle(self, advance: float = 61.0) -> None:
        self.now += advance
        self.engine.cycle()

    def worker_dirs(self) -> list[Path]:
        root = self.engine.state.run_workers_dir(self.engine.run_id)
        return sorted(p for p in root.iterdir()) if root.exists() else []

    def finish(
        self, worker: Path, outcomes: dict[str, str], maxrss: int | None = None
    ) -> None:
        """Writes a manifest as the worker would and ends the job."""
        import json

        batch = json.loads((worker / "batch.json").read_text())
        spec = batch["worker"]
        lines = [
            to_line(
                ManifestHeader(
                    worker=spec["name"],
                    run_id=spec["run_id"],
                    seq=spec["seq"],
                    host="node1",
                    pid=1,
                    started_at=self.now,
                    plugin_version="0.1.0",
                )
            )
        ]
        # The tasks' stdout interleaves in output.out, two chunks each.
        out = bytearray()
        extents: dict[str, list[tuple[int, int]]] = {
            t["task_id"]: [] for t in batch["tasks"]
        }
        for round_ in range(2):
            for task in batch["tasks"]:
                chunk = f"{task['task_id']} line {round_}\n".encode()
                spans = extents[task["task_id"]]
                if spans and spans[-1][0] + spans[-1][1] == len(out):
                    spans[-1] = (spans[-1][0], spans[-1][1] + len(chunk))
                else:
                    spans.append((len(out), len(chunk)))
                out += chunk
        (worker / "output.out").write_bytes(bytes(out))
        (worker / "output.err").write_bytes(b"")
        for task in batch["tasks"]:
            outcome = outcomes.get(task["task_id"], "ok")
            if outcome == "interrupted":
                lines.append(
                    to_line(
                        ManifestInterrupted(
                            task_id=task["task_id"],
                            at=self.now,
                            started_at=self.now - 1,
                            wall_s=1.0,
                            cpu_s=1.0,
                            peak_rss_bytes=1 << 20,
                            overhead_s=0.0,
                            stdout_extents=extents[task["task_id"]],
                            stderr_extents=[],
                            output_complete=False,
                        )
                    )
                )
                continue
            lines.append(
                to_line(
                    ManifestFinished(
                        task_id=task["task_id"],
                        at=self.now,
                        started_at=self.now - 1,
                        outcome=outcome,  # type: ignore[arg-type]
                        exit_code=0 if outcome == "ok" else 1,
                        wall_s=1.0,
                        cpu_s=1.0,
                        peak_rss_bytes=1 << 20,
                        maxrss_bytes=maxrss,
                        overhead_s=0.0,
                        stdout_extents=extents[task["task_id"]],
                        stderr_extents=[],
                        output_complete=True,
                    )
                )
            )
        (worker / "manifest.jsonl").write_bytes(b"".join(lines))
        self.cluster.jobs[self.cluster.by_name(spec["name"])]["state"] = "DONE"

    def index(self) -> list[str]:
        path = self.engine.state.run_index(self.engine.run_id)
        read = read_with_header(RunIndexHeader, RunIndexLine, path.read_bytes())
        return [type(x).__name__.removeprefix("RunIndex") for x in read.strict().lines]

    def close(self) -> None:
        self.engine.shutdown()


@pytest.fixture
def rig(tmp_path: Path) -> Any:
    r = Rig(tmp_path)
    r.engine.start()
    yield r
    if r.engine.plan is not None:
        r.engine.plan.kill()


def jobs(n: int, prefix: str = "res") -> list[Job]:
    return [
        Job(
            jobid=i + 1,
            output=[IOFile(f"{prefix}/{i}/out.txt")],
            wildcards={"i": str(i)},
        )
        for i in range(n)
    ]


def test_startup_order(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.engine.start()
    try:
        # The index and the start line exist before plan --serve answers.
        active = read_self_describing(
            ActiveLine, r.engine.state.active.read_bytes()
        ).strict()
        assert [line.event for line in active.lines] == ["start"]
        assert r.engine.plan is not None
        assert r.engine.plan.alive()
    finally:
        r.close()


@pytest.mark.parametrize(
    "message",
    [
        "rule a: the cold time fit has diverged (mu 20.85 not in [-13.82, 17.27]); "
        "its time is predicted as a cold start (declared resources)",
        "rule a: the warm-started memory fit has diverged "
        "(mu 50 not in [0.00, 41.59]); refitting cold",
        "rule a: the previous time fit has diverged "
        "(mu 5000000 not in [-13.82, 17.27]); "
        "fitting cold instead of warm-starting from it",
        "/state/history/a/model.json: ignored: unusable model snapshot: rule a: "
        "the time fit has diverged (mu 5000000 not in [-13.82, 17.27])",
        "rule a: the time prediction is not plausible (log median 20.2, log sd 0.23; "
        "plausible log median -13.82 to 17.27); predicted as a cold start "
        "(declared resources)",
    ],
)
def test_plan_divergence_warnings_reach_the_snakemake_log(
    rig: Rig, message: str
) -> None:
    """plan --serve's divergence warnings (plan §5.1; the Rust test
    `divergence_events_are_logged_as_warnings` checks they are written) are
    Snakemake warnings with the plugin's prefix."""
    rig.host.logs.clear()
    rig.engine._plan_log(f"slurm-lustre-scheduler plan: warning: {message}")
    assert rig.host.logs == [
        ("warning", f"slurm-lustre: slurm-lustre-scheduler plan: warning: {message}")
    ]


def test_run_jobs_only_enqueues(rig: Rig) -> None:
    before = list(rig.cluster.calls)
    rig.submit(*jobs(2))
    assert rig.host.events == []
    assert rig.cluster.calls == before
    # The only Slurm call so far is start-up's node memory query.
    assert [c[0] for c in before] == ["sinfo"]


def test_submit_sequence(rig: Rig) -> None:
    rig.submit(*jobs(3))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    assert (worker / "batch.json").exists()
    assert rig.engine.state.tasks_json(rig.engine.run_id, 1).exists()
    assert rig.index() == ["Submitting", "Submitted"]
    # Every job was reported as submitted before sbatch ran.
    assert sorted(rig.host.kinds("submission")) == [1, 2, 3]
    assert [c[0] for c in rig.cluster.calls].count("sbatch") == 1
    # The output parent dirs exist (Q1), the worker's tmp/ does not (I3).
    assert (rig.tmp / "wf/res/0").is_dir()
    assert not (worker / "tmp").exists()
    assert "submitted worker" in rig.host.messages("info")


def test_held_jobs_reported_only_when_packed(tmp_path: Path) -> None:
    r = Rig(tmp_path, hold_time=1000)
    r.engine.start()
    try:
        r.submit(*jobs(2))
        r.cycle(advance=1)
        assert r.host.events == []
        msgs = r.host.messages("info")
        assert msgs.count("holding 2 jobs") == 1
        r.cycle(advance=1)
        assert r.host.messages("info").count("holding") == 1  # once per episode
    finally:
        r.close()


def test_one_squeue_per_poll_and_collection(rig: Rig) -> None:
    rig.submit(*jobs(2))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    squeues = [c for c in rig.cluster.calls if c[0] == "squeue"]
    assert all(
        c == ("squeue", "--me", "--noheader", "-o", "%i|%T|%r|%j") for c in squeues
    )
    rig.finish(worker, {})
    rig.cycle()
    assert sorted(rig.host.kinds("success")) == [1, 2]
    # One batched sacct for diagnostics.
    sacct = next(c for c in rig.cluster.calls if c[0] == "sacct")
    assert sacct[1].startswith("--jobs=")
    assert rig.index()[-1] == "Collected"
    # Retention: the worker dir and the .tasks.json are gone.
    assert not worker.exists()
    assert not rig.engine.state.tasks_json(rig.engine.run_id, 1).exists()


def test_worker_dir_not_read_before_gone_from_squeue(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    reads: list[str] = []
    original = Path.read_bytes

    def tracking(self: Path) -> bytes:
        reads.append(str(self))
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", tracking)
    next(iter(rig.cluster.jobs.values()))["state"] = "RUNNING"
    rig.cycle()
    rig.cycle()
    assert not [r for r in reads if str(worker) in r]
    monkeypatch.setattr(Path, "read_bytes", original)
    rig.finish(worker, {})
    rig.cycle()
    assert rig.host.kinds("success") == [1]


def test_no_directory_listing(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("directory listing")

    rig.submit(*jobs(2))
    rig.cycle()
    monkeypatch.setattr(os, "listdir", forbidden)
    monkeypatch.setattr(os, "scandir", forbidden)
    rig.cycle()
    monkeypatch.undo()
    (worker,) = rig.worker_dirs()
    monkeypatch.setattr(os, "listdir", forbidden)
    monkeypatch.setattr(os, "scandir", forbidden)
    rig.finish(worker, {})
    rig.cycle()
    assert sorted(rig.host.kinds("success")) == [1, 2]


def test_error_reported_with_retention_kept(rig: Rig) -> None:
    rig.submit(*jobs(2))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    rig.finish(worker, {"2-1": "error"})
    rig.cycle()
    assert rig.host.kinds("success") == [1]
    ((jobid, message),) = rig.host.kinds("error")
    assert jobid == 2
    assert "exit code 1" in message
    assert worker.exists()  # keep_worker_dirs = failed
    # Q8: the worker wrote no per-task files (e.g. it was SIGKILLed): the
    # plugin rebuilt the failed task's from its extents, exactly its output.
    assert (worker / "tasks" / "2-1.out").read_text() == "2-1 line 0\n2-1 line 1\n"
    assert (worker / "tasks" / "2-1.err").read_text() == ""
    assert not (worker / "tasks" / "1-1.out").exists()
    assert rig.host.aux[-1] == [
        str(worker / "tasks/2-1.out"),
        str(worker / "tasks/2-1.err"),
    ]


def test_cycle_exceptions_are_caught(rig: Rig) -> None:
    rig.submit(*jobs(1))
    rig.cluster.fail.add("squeue")
    rig.cycle()
    assert "status cycle failed" in rig.host.messages("warning")
    rig.cluster.fail.clear()
    rig.cycle(advance=400)
    assert rig.host.kinds("submission") == [1]


def test_cycle_error_budget(tmp_path: Path) -> None:
    r = Rig(tmp_path, max_cycle_error_time=100)
    r.engine.start()
    try:
        r.submit(*jobs(2))
        r.cluster.fail.add("squeue")
        r.cycle(advance=1)
        r.cycle(advance=50)
        assert r.host.kinds("error") == []
        r.cycle(advance=400)
        assert sorted(j for j, _ in r.host.kinds("error")) == [1, 2]
    finally:
        r.close()


def test_sbatch_id_after_stop_is_cancelled(rig: Rig) -> None:
    rig.submit(*jobs(1))
    rig.cluster.sbatch_hook = rig.engine.stop.set
    rig.cycle()
    scancels = [c for c in rig.cluster.calls if c[0] == "scancel"]
    assert ("scancel", "100") in scancels


def test_cancel_work_and_ack(rig: Rig) -> None:
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    rig.engine.stop.set()
    rig.cycle()
    assert rig.engine.ack.is_set()
    assert ("scancel", "100") in rig.cluster.calls
    assert rig.index()[-1] == "Cancelled"
    rig.close()
    active = rig.engine.state.active.read_text()
    assert '"event":"end"' not in active  # S10


def test_cancel_ack_timeout_best_effort(rig: Rig) -> None:
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    rig.engine.best_effort_cancel()
    assert ("scancel", "100") in rig.cluster.calls


def test_run_lifecycle_end_line(rig: Rig) -> None:
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    assert len(rig.worker_dirs()) == 1
    rig.close()  # an uncollected worker: no end line
    assert '"event":"end"' not in rig.engine.state.active.read_text()


def test_stop_reports_held_jobs(rig: Rig) -> None:
    rig.host.stop_reason = "a job failed and --keep-going is not set"
    rig.submit(*jobs(2))
    rig.cycle()
    assert sorted(j for j, _ in rig.host.kinds("error")) == [1, 2]
    assert rig.cluster.scripts == []


def test_index_write_failure_stops_submission(rig: Rig) -> None:
    rig.submit(*jobs(1))
    assert rig.engine.index is not None
    os.close(rig.engine.index.fd)
    rig.cycle()
    rig.cycle()
    assert [j for j, _ in rig.host.kinds("error")] == [1]
    assert rig.cluster.scripts == []
    rig.engine.index.fd = -1


def test_no_extra_threads(rig: Rig) -> None:
    before = threading.active_count()
    rig.submit(*jobs(3))
    for _ in range(3):
        rig.cycle()
    assert threading.active_count() == before


def test_job_script_sbatch_options(tmp_path: Path) -> None:
    options = job_options(
        cores=16,
        mem_bytes=(64 << 30) + 1,
        walltime_s=3601,
        constraint="ukko&c",
        grace_s=300,
        worker_dir=tmp_path / "w",
        name="sls-x-1",
    )
    script = job_script(
        options,
        worker_dir=tmp_path / "w",
        binary=Path("/opt/bin/slurm-lustre-scheduler"),
    )
    assert script.splitlines() == [
        "#!/bin/bash",
        "#SBATCH --cpus-per-task=16",
        f"#SBATCH --mem={(64 << 10) + 1}M",
        "#SBATCH --time=61",
        "#SBATCH --constraint=ukko&c",
        "#SBATCH --no-requeue",
        "#SBATCH --signal=B:USR1@300",
        f"#SBATCH --output={tmp_path}/w/sls-x-1.out",
        "#SBATCH --job-name=sls-x-1",
        f"exec /opt/bin/slurm-lustre-scheduler run {tmp_path}/w",
    ]


def test_job_script_has_no_srun() -> None:
    options = job_options(
        cores=1,
        mem_bytes=1 << 20,
        walltime_s=60,
        constraint=None,
        grace_s=0,
        worker_dir=Path("/w"),
        name="n",
    )
    script = job_script(options, worker_dir=Path("/w"), binary=Path("/b"))
    assert "srun" not in script
    assert "--constraint" not in script


def test_sbatch_options_also_on_the_command_line(rig: Rig) -> None:
    """B3: SBATCH_* variables cannot override the critical options."""
    rig.submit(
        Job(
            jobid=1,
            output=[IOFile("res/0/out.txt")],
            resources={"constraint": "ukko&c"},
        )
    )
    rig.cycle()
    argv = next(c for c in rig.cluster.calls if c[0] == "sbatch")
    for option in ("--no-requeue", "--constraint=ukko&c", "--signal=B:USR1@300"):
        assert option in argv
    assert any(a.startswith("--job-name=sls-") for a in argv)
    assert any(a.startswith("--time=") for a in argv)


def test_plan_defaults_to_the_coprocess() -> None:
    s = core.plan_settings(parse_settings(ExecutorSettings()))
    s.validate()
    assert s.max_worker_overhead_bytes == 19 << 30
    caps = core.caps_of(parse_settings(ExecutorSettings()))
    assert caps.mem_cap_bytes == (500 - 19) << 30


def test_abandoned_workers_cleaned_at_end(rig: Rig) -> None:
    """S2/U5: an sbatch that failed without a job: not found, abandoned and
    released; the abandoned worker's dir goes when the run ends."""
    rig.submit(*jobs(1))
    rig.cluster.fail.add("sbatch")
    rig.cycle()
    assert rig.index() == ["Submitting", "Abandoned"]
    (abandoned,) = rig.worker_dirs()
    assert (abandoned / "batch.abandoned").exists()
    name = f"sls-{rig.engine.run_id}-1"
    assert ("scancel", "--me", f"--name={name}") in rig.cluster.calls
    rig.cluster.fail.clear()
    rig.cycle(advance=10)  # within the backoff: nothing is submitted
    assert rig.cluster.scripts == []
    rig.cycle(advance=60)
    worker = rig.engine.state.worker_dir(rig.engine.run_id, 2)
    rig.finish(worker, {})
    rig.cycle()
    assert rig.host.kinds("success") == [1]
    rig.close()
    assert not abandoned.exists()
    assert '"event":"end"' in rig.engine.state.active.read_text()


def test_sbatch_failures_batched(rig: Rig) -> None:
    """W8: after the first sbatch failure no more workers are submitted in
    that cycle."""
    rig.engine.settings.raw.max_tasks_per_worker = 1
    rig.engine.plan_settings = core.plan_settings(rig.engine.settings)
    rig.submit(*jobs(3))
    rig.cluster.fail.add("sbatch")
    rig.cycle()
    assert [c[0] for c in rig.cluster.calls].count("sbatch") == 1


def test_fatal_pending_reason_needs_confirmation(rig: Rig) -> None:
    rig.submit(*jobs(1))
    rig.cycle()
    job = next(iter(rig.cluster.jobs.values()))
    job["reason"] = "BadConstraints"
    rig.cycle(advance=61)
    job["reason"] = "Priority"  # transient: the count resets
    rig.cycle(advance=200)
    job["reason"] = "BadConstraints"
    rig.cycle(advance=100)
    assert not any(c[0] == "scancel" for c in rig.cluster.calls)
    rig.cycle(advance=301)
    assert ("scancel", "100") in rig.cluster.calls
    errors = rig.host.messages("error")
    assert "'BadConstraints'" in errors
    assert "rule r, jobid 1, wildcards i=0" in errors
    assert rig.index()[-1] == "WorkerCancelled"
    job["state"] = "DONE"
    rig.cycle()
    ((_, message),) = rig.host.kinds("error")
    assert "BadConstraints" in message


def test_squeue_at_most_once_per_poll_interval(rig: Rig) -> None:
    """A4: one squeue per slurm_poll_interval (60 s), also right after a
    submission."""
    rig.submit(*jobs(2))
    for _ in range(10):
        rig.cycle(advance=5)
    squeues = [c for c in rig.cluster.calls if c[0] == "squeue"]
    assert len(squeues) == 1 + 50 // 60
    assert len(rig.cluster.scripts) == 1


def test_squeue_filtered_by_name_prefix(rig: Rig) -> None:
    """R1: other jobs of the user (other runs, other workflows) are ignored."""
    rig.cluster.jobs["7"] = {
        "name": "sls-other-run-1",
        "state": "RUNNING",
        "reason": "",
    }
    rig.cluster.jobs["8"] = {"name": "my-job", "state": "PENDING", "reason": "x"}
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    assert rig.host.kinds("success") == []
    assert len(rig.engine.workers) == 1


def test_partial_task_file_is_rebuilt(tmp_path: Path) -> None:
    from snakemake_executor_plugin_slurm_lustre.core import rebuild_task_file

    stream = tmp_path / "output.out"
    stream.write_bytes(b"aaXXbbYYcc")
    target = tmp_path / "tasks" / "1-1.out"
    assert rebuild_task_file(target, stream, [(0, 2), (4, 2), (8, 2)])
    assert target.read_bytes() == b"aabbcc"
    # The right size already: kept as the worker wrote it.
    assert not rebuild_task_file(target, stream, [(0, 2), (4, 2), (8, 2)])
    target.write_bytes(b"aab")  # partial
    assert rebuild_task_file(target, stream, [(0, 2), (4, 2), (8, 2)])
    assert target.read_bytes() == b"aabbcc"


def test_refused_add_is_a_job_error(rig: Rig) -> None:
    """P5 contract: a task missing from the add reply was refused; the
    plugin reports the job as an error with the reason from stderr."""
    rig.engine.plan_settings = core.plan_settings(rig.engine.settings)
    big = Job(jobid=9, threads=4, output=[IOFile("big/out")])
    rig.submit(big)
    # Make the co-process refuse: more threads than its max_worker_cores.
    assert rig.engine.plan is not None
    rig.engine.plan.close()
    rig.engine.plan = None
    rig.engine.plan_settings = dataclasses.replace(
        rig.engine.plan_settings,
        max_worker_cores=2,
        shapes=[dataclasses.replace(rig.engine.plan_settings.shapes[0], cores=2)],
    )
    rig.cycle()
    ((jobid, message),) = rig.host.kinds("error")
    assert jobid == 9
    assert "plan --serve refused the job" in message
    assert "max_worker_cores" in message


# --- Review round 1 (#17) -------------------------------------------------


def test_submit_exception_does_not_strand_jobs(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A1/B1: batch.json cannot be written once (EDQUOT): the half-made worker
    dir is removed and the jobs are held again and submitted later."""
    rig.submit(*jobs(2))
    from snakemake_executor_plugin_slurm_lustre import statefiles

    real = statefiles.write_document
    calls = {"n": 0}

    def failing(path: Path, record: Any, **kw: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(122, "Disk quota exceeded")
        real(path, record, **kw)

    monkeypatch.setattr(
        "snakemake_executor_plugin_slurm_lustre.core.write_document", failing
    )
    rig.cycle()
    assert "cannot prepare worker" in rig.host.messages("warning")
    assert not rig.engine.state.worker_dir(rig.engine.run_id, 1).exists()
    assert rig.cluster.scripts == []
    for _ in range(3):
        rig.cycle(advance=60)
    assert len(rig.cluster.scripts) == 1
    assert sorted(rig.host.kinds("submission")) == [1, 2]


def test_unwritable_output_dir_fails_only_its_job(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    good, bad = jobs(2)
    real = os.makedirs

    def makedirs(path: Any, *args: Any, **kw: Any) -> None:
        if str(path).endswith("res/1"):
            raise PermissionError(13, "Permission denied", str(path))
        real(path, *args, **kw)

    monkeypatch.setattr(os, "makedirs", makedirs)
    rig.submit(good, bad)
    rig.cycle()
    ((jobid, message),) = rig.host.kinds("error")
    assert jobid == 2
    assert "Permission denied" in message
    assert rig.host.kinds("submission") == [1]
    assert len(rig.cluster.scripts) == 1


def test_bad_record_does_not_block_the_others(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A1: an exception while accepting one record is that job's error."""
    real = rig.engine.first_seen.get

    def get(rule: str, version: str) -> float:
        if get.calls == 0:  # type: ignore[attr-defined]
            get.calls += 1  # type: ignore[attr-defined]
            raise OSError(5, "EIO")
        return real(rule, version)

    get.calls = 0  # type: ignore[attr-defined]
    monkeypatch.setattr(rig.engine.first_seen, "get", get)
    rig.submit(*jobs(2))
    rig.cycle()
    assert [j for j, _ in rig.host.kinds("error")] == [1]
    assert rig.host.kinds("submission") == [2]


def test_plan_error_reply_restarts_and_replays(rig: Rig) -> None:
    """A1: an error reply is treated like a crash: restart and replay."""
    from snakemake_executor_plugin_slurm_lustre.coprocess import PlanCrash
    from snakemake_executor_plugin_slurm_lustre.formats import UpdateRequest

    rig.submit(*jobs(1))
    rig.engine.cycle()  # hold_time 0: submitted
    assert rig.engine.plan is not None
    first = rig.engine.plan
    with pytest.raises(PlanCrash):
        rig.engine._ack(
            lambda i: UpdateRequest(
                id=i,
                task_id="99-1",  # type: ignore[arg-type]
                flags=rig.engine.entries[next(iter(rig.engine.entries))].rec.flags(
                    False, False
                ),
            )
        )
    assert not first.alive()
    rig.cycle()
    assert rig.engine.plan is not first
    assert "restarting plan --serve" in rig.host.messages("warning")


def test_index_failure_after_sbatch_still_collects(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: a failed index write after sbatch stops submission only."""
    from snakemake_executor_plugin_slurm_lustre.formats import RunIndexSubmitted
    from snakemake_executor_plugin_slurm_lustre.statefiles import IndexWriteError

    assert rig.engine.index is not None
    real = rig.engine.index.append

    def append(line: Any) -> None:
        if isinstance(line, RunIndexSubmitted):
            raise IndexWriteError(5, "EIO")
        real(line)

    monkeypatch.setattr(rig.engine.index, "append", append)
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    rig.finish(worker, {})
    for _ in range(3):
        rig.cycle()
    assert rig.host.kinds("success") == [1]
    assert rig.engine.index_failed


def test_unparseable_squeue_line_is_a_failed_poll(rig: Rig) -> None:
    """B3: an empty or garbled listing is never "the job is not listed"."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    orig = rig.cluster.__call__

    def garbled(argv: Any, stdin: Any, timeout: float) -> CmdResult:
        r = orig(argv, stdin, timeout)
        if argv[0] == "squeue":
            name = rig.engine.workers[1].name
            return CmdResult(r.argv, 0, f"100 {name} PENDING\n", "")
        return r

    rig.engine.slurm.runner = garbled
    rig.cycle()
    assert rig.engine.workers, "worker collected although still in Slurm"
    assert "squeue failed" in rig.host.messages("warning")


def test_fatal_scancel_is_retried_while_listed(rig: Rig) -> None:
    """B4/B7: the fatal-pending scancel is re-issued (at most once a minute)
    while the job is still listed; one sacct with Reason."""
    rig.submit(*jobs(1))
    rig.cycle()
    job = next(iter(rig.cluster.jobs.values()))
    job["reason"] = "BadConstraints"
    rig.cluster.fail.add("scancel")
    for _ in range(8):
        rig.cycle(advance=100)
    rig.cluster.fail.discard("scancel")
    scancels = [c for c in rig.cluster.calls if c[0] == "scancel"]
    assert len(scancels) >= 3
    sacct = [c for c in rig.cluster.calls if c[0] == "sacct"]
    assert any("JobID,JobName,State,ExitCode,Reason" in c for c in sacct)
    assert rig.index().count("WorkerCancelled") == 1


def test_rehold_after_stop_is_reported(rig: Rig) -> None:
    """B6: a task held again while the plugin stops submitting is an error."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    rig.host.stop_reason = "Snakemake is terminating"
    rig.finish(worker, {"1-1": "interrupted"})
    rig.cycle()
    ((jobid, message),) = rig.host.kinds("error")
    assert jobid == 1
    assert "Not retried" in message


def test_unreadable_manifest_is_retried(rig: Rig) -> None:
    """B8: an invalid manifest header is retried, then counts as missing,
    and the worker dir is kept."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    rig.finish(worker, {})
    good = (worker / "manifest.jsonl").read_bytes()
    (worker / "manifest.jsonl").write_bytes(b'{"format":"sls-manifest","version":1}\n')
    rig.cycle()
    assert rig.engine.workers  # not collected yet
    (worker / "manifest.jsonl").write_bytes(good)
    rig.cycle()
    assert rig.host.kinds("success") == [1]
    assert not rig.engine.workers


def test_collection_is_not_repeated_after_a_plan_crash(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B12: plan --serve crashes in the middle of a collection: the jobs are
    reported once."""
    from snakemake_executor_plugin_slurm_lustre.coprocess import PlanCrash

    rig.submit(*jobs(2))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    rig.finish(worker, {})
    real = rig.engine._ack

    def ack(make: Any) -> None:
        request = make(0)
        if type(request).__name__ == "ObserveRequest":
            assert rig.engine.plan is not None
            rig.engine.plan.kill()
            raise PlanCrash("boom")
        real(make)

    monkeypatch.setattr(rig.engine, "_ack", ack)
    rig.cycle()
    monkeypatch.setattr(rig.engine, "_ack", real)
    for _ in range(3):
        rig.cycle()
    assert sorted(rig.host.kinds("success")) == [1, 2]


def test_history_peak_includes_maxrss(rig: Rig) -> None:
    """A2: a short task's peak is max(sampled peak, maxrss)."""
    from snakemake_executor_plugin_slurm_lustre.formats import (
        HistoryRecord,
        read_self_describing,
    )

    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    rig.finish(worker, {}, maxrss=200 << 20)
    rig.cycle()
    path = rig.engine.state.history_dir("r") / f"{rig.engine.run_id}.jsonl"
    (record,) = read_self_describing(HistoryRecord, path.read_bytes()).strict().lines
    assert record.peak_rss_bytes == 200 << 20


# --- Review round 2 (#17) -------------------------------------------------


def conflicting() -> list[Job]:
    """Two jobs writing into the same directory: job 2 waits for job 1."""
    return [
        Job(jobid=1, output=[IOFile("res/a.txt")], wildcards={"i": "a"}),
        Job(jobid=2, output=[IOFile("res/b.txt")], wildcards={"i": "b"}),
    ]


def crash_once_on(rig: Rig, monkeypatch: pytest.MonkeyPatch, op: str) -> None:
    """plan --serve dies on the first request of type ``op``."""
    from snakemake_executor_plugin_slurm_lustre.coprocess import PlanCrash

    real = rig.engine._ack
    state = {"done": False}

    def ack(make: Any) -> None:
        request = make(0)
        if not state["done"] and type(request).__name__ == op:
            state["done"] = True
            assert rig.engine.plan is not None
            rig.engine.plan.kill()
            raise PlanCrash("boom")
        real(make)

    monkeypatch.setattr(rig.engine, "_ack", ack)


def test_conflict_released_after_collection(rig: Rig) -> None:
    rig.submit(*conflicting())
    rig.cycle()
    rig.cycle()
    (w1,) = rig.worker_dirs()
    rig.finish(w1, {})
    for _ in range(4):
        rig.cycle()
    assert sorted(rig.host.kinds("submission")) == [1, 2]


@pytest.mark.parametrize("op", ["ObserveRequest", "CollectedRequest", "UpdateRequest"])
def test_plan_crash_in_collection_never_leaves_jobs_blocked(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """R2-1: a crash at any request of a collection: the job released from
    the conflict map is still submitted (its flag is cleared at once and
    the restarted co-process gets it by replay)."""
    rig.submit(*conflicting())
    rig.cycle()
    rig.cycle()
    (w1,) = rig.worker_dirs()
    rig.finish(w1, {})
    crash_once_on(rig, monkeypatch, op)
    for _ in range(8):
        rig.cycle()
    blocked = [e.rec.jobid for e in rig.engine.entries.values() if e.blocked]
    assert rig.host.kinds("success") == [1]
    assert sorted(rig.host.kinds("submission")) == [1, 2], blocked


def test_history_write_failure_never_blocks_collection(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-2: history is advisory: EDQUOT on the history file is warned about
    once and the jobs are reported."""
    import errno

    rig.submit(*jobs(2))
    rig.cycle()
    rig.cycle()
    (w1,) = rig.worker_dirs()
    rig.finish(w1, {})
    assert rig.engine.history is not None

    def append(record: Any) -> None:
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    monkeypatch.setattr(rig.engine.history, "append", append)
    for _ in range(3):
        rig.cycle()
    assert sorted(rig.host.kinds("success")) == [1, 2]
    assert rig.host.messages("warning").count("cannot write the history") == 1
    assert rig.engine.history_errors == 2


def test_decisions_are_made_once_per_worker_task(rig: Rig) -> None:
    """R2-2: a repeated collection never counts an interruption twice."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (w1,) = rig.worker_dirs()
    rig.finish(w1, {"1-1": "interrupted"})
    worker = rig.engine.workers[1]
    rig.cycle()
    entry = next(iter(rig.engine.entries.values()))
    assert entry.counters.interruptions == 1
    # The same worker collected again (as after an exception mid-way).
    rig.engine.workers[1] = worker
    entry.worker, entry.state = 1, "submitted"
    entry.task_id = worker.task_ids[0]
    rig.engine.by_task[entry.task_id] = entry
    rig.engine._collect_worker(worker, None)
    assert entry.counters.interruptions == 1


def test_retention_error_never_strands_reheld_jobs(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-3: an unlink error (EIO) in retention: the interrupted job is held
    again and submitted to a new worker."""
    import errno

    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (w1,) = rig.worker_dirs()
    rig.finish(w1, {"1-1": "interrupted"})
    real = os.unlink
    state = {"n": 0}

    def unlink(path: Any, *a: Any, **kw: Any) -> None:
        if str(path).endswith("manifest.jsonl") and state["n"] == 0:
            state["n"] += 1
            raise OSError(errno.EIO, "Input/output error", str(path))
        real(path, *a, **kw)

    monkeypatch.setattr(os, "unlink", unlink)
    for _ in range(4):
        rig.cycle()
    assert rig.host.kinds("submission").count(1) == 2, rig.host.events


def test_plan_crash_while_failing_held_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-5: Snakemake stops; a plan crash in the middle of failing the held
    jobs still reports every held job."""
    r = Rig(tmp_path, hold_time=1000)
    r.engine.start()
    try:
        r.submit(*conflicting())
        r.cycle(advance=1)
        assert r.host.events == []
        crash_once_on(r, monkeypatch, "RemoveRequest")
        r.host.stop_reason = "a job failed and --keep-going is not set"
        for _ in range(3):
            r.cycle()
        assert sorted(j for j, _ in r.host.kinds("error")) == [1, 2]
    finally:
        if r.engine.plan is not None:
            r.engine.plan.kill()


def test_drain_error_that_stops_snakemake_prevents_submission(rig: Rig) -> None:
    """R2-8: a refusal in the drain that puts Snakemake into its error state
    (no --keep-going) stops submission in the same cycle."""
    rig.host.stops_on_error = True
    rig.submit(Job(jobid=1, resources={"gpu": 1}), *jobs(1, prefix="other"))
    rig.cycle()
    assert rig.cluster.scripts == []
    assert rig.engine.predicted_stop is not None


def test_inconclusive_worker_tasks_return_after_a_plan_restart(rig: Rig) -> None:
    """R2-9: the tasks of a worker whose existence check is pending are not
    replayed; when the worker turns out not to exist, release reports them
    unknown and they are added again."""
    rig.submit(*jobs(1))
    rig.cluster.fail.update({"sbatch", "sacct"})
    rig.cycle()
    assert rig.engine.workers[1].needs_check
    assert rig.engine.plan is not None
    rig.engine.plan.kill()
    rig.cluster.fail.clear()
    for _ in range(4):
        rig.cycle(advance=61)
    assert rig.index().count("Abandoned") == 1
    assert len(rig.cluster.scripts) == 1  # the failed sbatch created nothing
    assert rig.host.kinds("submission").count(1) == 2


def test_cancel_resolves_idless_workers_with_one_squeue(rig: Rig) -> None:
    """R2-10: id-less workers are cancelled by id after one squeue, not one
    scancel --name (up to slurm_cmd_timeout each) per worker."""
    rig.submit(*jobs(1))
    rig.cluster.fail.update({"sbatch", "sacct"})
    rig.cycle()  # sbatch "failed"; the check is inconclusive
    # ... but the job exists (created late).
    name = rig.engine.workers[1].name
    rig.cluster.jobs["100"] = {"name": name, "state": "PENDING", "reason": "x"}
    rig.cluster.fail.clear()
    rig.engine.stop.set()
    rig.cycle()
    assert ("scancel", "100") in rig.cluster.calls
    assert not any(c[:2] == ("scancel", "--me") for c in rig.cluster.calls[-2:])


# --- Review round 3 (#17) -------------------------------------------------


def test_foreign_het_and_array_jobs_never_fail_the_poll(rig: Rig) -> None:
    """R3-1: the user's heterogeneous or array job being the only other
    listed job: the run still submits and collects."""
    rig.cluster.jobs["555+0"] = {"name": "het", "state": "RUNNING", "reason": "None"}
    rig.cluster.jobs["555+1"] = {"name": "het", "state": "RUNNING", "reason": "None"}
    rig.cluster.jobs["123_[1-5]"] = {"name": "arr", "state": "PENDING", "reason": "x"}
    rig.submit(*jobs(1))
    for _ in range(3):
        rig.cycle()
    (w1,) = rig.worker_dirs()
    rig.finish(w1, {})
    for _ in range(3):
        rig.cycle()
    assert rig.host.kinds("success") == [1]
    assert "squeue failed" not in rig.host.messages("warning")


def test_unstartable_plan_still_reports_every_job(tmp_path: Path) -> None:
    """R3-2: plan --serve dies and cannot be started again: the submitted
    worker is still collected, and new and held jobs are reported once
    max_cycle_error_time has passed."""
    r = Rig(tmp_path)
    r.engine.start()
    try:
        r.submit(*jobs(1))
        r.cycle()
        r.cycle()
        (w1,) = r.worker_dirs()
        r.finish(w1, {})
        r.engine.binary = tmp_path / "gone"
        assert r.engine.plan is not None
        r.engine.plan.kill()
        r.submit(Job(jobid=7, output=[IOFile("x/7/o.txt")], wildcards={"i": "7"}))
        for _ in range(40):
            r.cycle(advance=120)
        assert r.host.kinds("success") == [1]
        assert [j for j, _ in r.host.kinds("error")] == [7]
    finally:
        if r.engine.plan is not None:
            r.engine.plan.kill()


def test_error_stops_is_read_before_the_report(rig: Rig) -> None:
    """R3-3: Snakemake may raise job.attempt as soon as the error is
    queued; error_stops is evaluated before report_error."""
    order: list[str] = []
    real_report = rig.host.report_error
    real_stops = rig.host.error_stops

    def report_error(*args: Any) -> None:
        order.append("report")
        real_report(*args)

    def error_stops(job: Any) -> bool:
        order.append("stops")
        return real_stops(job)

    rig.host.report_error = report_error  # type: ignore[method-assign,assignment]
    rig.host.error_stops = error_stops  # type: ignore[method-assign]
    rig.submit(Job(jobid=1, resources={"gpu": 1}))
    rig.submit(*jobs(1, prefix="other"))
    rig.cycle()
    (worker,) = rig.worker_dirs()
    rig.finish(worker, {"1-1": "error"})
    rig.cycle()
    assert order == ["stops", "report", "stops", "report"]


def test_worker_found_running_is_untombstoned_despite_a_plan_crash(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-4: the existence check finds the job running and the
    ``submitted`` request crashes plan --serve: the batch is renamed back
    and the index has the ``submitted`` line all the same."""
    rig.submit(*jobs(1))
    orig = rig.cluster.__call__

    def sbatch_fails_but_creates(argv: Any, stdin: Any, timeout: float) -> CmdResult:
        r = orig(argv, stdin, timeout)
        if argv[0] == "sbatch":
            return CmdResult(r.argv, 1, "", "sbatch: error: timeout")
        return r

    rig.engine.slurm.runner = sbatch_fails_but_creates
    crash_once_on(rig, monkeypatch, "SubmittedRequest")
    rig.cycle()
    (worker,) = rig.worker_dirs()
    assert (worker / "batch.json").exists()
    assert rig.index() == ["Submitting", "Submitted"]
    assert rig.engine.workers[1].state == "submitted"


def test_exists_errors_never_abort_a_collection(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-5: an EIO from a stat in the collection does not abort it, and a
    repeated collection writes no second history line."""
    import errno

    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    rig.finish(worker, {"1-1": "error"})
    real = os.stat

    def stat(path: Any, *a: Any, **kw: Any) -> Any:
        if str(path).endswith("1-1.err"):
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real(path, *a, **kw)

    monkeypatch.setattr(os, "stat", stat)
    rig.cycle()
    monkeypatch.undo()
    assert [j for j, _ in rig.host.kinds("error")] == [1]
    path = rig.engine.state.history_dir("r") / f"{rig.engine.run_id}.jsonl"
    assert len(path.read_text().splitlines()) == 1


# --- Review round 4 (#17) -------------------------------------------------


def test_failed_restart_counts_one_crash(tmp_path: Path) -> None:
    """R4-3: a crash and the failed restart right after it are one event."""
    r = Rig(tmp_path)
    r.engine.start()
    try:
        assert r.engine.plan is not None
        r.engine.plan.kill()
        r.engine.binary = tmp_path / "gone"
        r.cycle()
        assert len(r.engine.crashes.times) == 1
        r.cycle(advance=400)
        assert len(r.engine.crashes.times) == 2
    finally:
        if r.engine.plan is not None:
            r.engine.plan.kill()


def test_unexpected_submit_error_restarts_plan(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4-5: an unexpected exception in _submit kills plan --serve, so that
    the replay restores the packed tasks as held; they are submitted later."""
    real = rig.engine._submit
    state = {"n": 0}

    def submit(packed: Any) -> Any:
        if state["n"] == 0:
            state["n"] += 1
            raise RuntimeError("unexpected")
        return real(packed)

    monkeypatch.setattr(rig.engine, "_submit", submit)
    rig.submit(*jobs(2))
    rig.cycle()
    assert "status cycle failed" in rig.host.messages("warning")
    for _ in range(3):
        rig.cycle(advance=400)
    assert sorted(rig.host.kinds("submission")) == [1, 2]
    assert "restarting plan --serve" in rig.host.messages("warning")


def test_worker_renamed_back_while_pending_is_not_marked(rig: Rig) -> None:
    """R4-6: sbatch failed, the job exists and is still pending when the
    batch is renamed back: the worker is not 'ever tombstoned'."""
    rig.submit(*jobs(1))
    orig = rig.cluster.__call__

    def sbatch_fails_but_creates(argv: Any, stdin: Any, timeout: float) -> CmdResult:
        r = orig(argv, stdin, timeout)
        if argv[0] == "sbatch":
            return CmdResult(r.argv, 1, "", "sbatch: error: timeout")
        return r

    rig.engine.slurm.runner = sbatch_fails_but_creates
    rig.cycle()
    worker = rig.engine.workers[1]
    assert worker.state == "submitted"
    assert not worker.tombstoned
    assert not worker.ever_tombstoned


def test_index_failure_stops_the_rest_of_the_pack(rig: Rig) -> None:
    """R4-4: after a failed index write the other packed workers of the same
    reply are not passed to _submit (no 'packed unknown tasks' noise)."""
    rig.engine.settings.raw.max_tasks_per_worker = 1
    rig.engine.plan_settings = core.plan_settings(rig.engine.settings)
    rig.submit(*jobs(3))
    assert rig.engine.index is not None
    os.close(rig.engine.index.fd)
    rig.cycle()
    assert sorted(j for j, _ in rig.host.kinds("error")) == [1, 2, 3]
    assert "packed unknown tasks" not in rig.host.messages("warning")
    rig.engine.index.fd = -1


# --- The worker cap (P10) ----------------------------------------------------


def live_workers(rig: Rig) -> int:
    return sum(1 for j in rig.cluster.jobs.values() if j["state"] != "DONE")


def worker_name(worker: Path) -> str:
    import json

    return str(json.loads((worker / "batch.json").read_text())["worker"]["name"])


def drain(rig: Rig, cap: int, rounds: int = 200) -> int:
    """Cycles, finishing the oldest live worker after each cycle, until every
    job was reported; checks the cap after every cycle. Returns the peak
    number of workers in the queue."""
    peak = 0
    for _ in range(rounds):
        rig.cycle()
        live = live_workers(rig)
        assert live <= cap, f"{live} workers in the queue, max_workers {cap}"
        peak = max(peak, live)
        if not rig.engine.entries:
            return peak
        for worker in rig.worker_dirs():
            if not (worker / "batch.json").exists():
                continue
            if (
                rig.cluster.jobs[rig.cluster.by_name(worker_name(worker))]["state"]
                != "DONE"
            ):
                rig.finish(worker, {})
                break
    raise AssertionError(f"not drained: {len(rig.engine.entries)} jobs left")


def test_worker_cap_is_honoured_and_held_jobs_drain(tmp_path: Path) -> None:
    rig = Rig(tmp_path, max_workers=2, max_tasks_per_worker=3)
    rig.engine.start()
    try:
        rig.submit(*jobs(20))
        rig.cycle()
        # Two full workers; the rest is held, not reported as submitted.
        assert live_workers(rig) == 2
        assert len(rig.host.kinds("submission")) == 6
        assert rig.engine.active_workers() == 2
        assert drain(rig, cap=2) == 2
        assert sorted(rig.host.kinds("success")) == list(range(1, 21))
        assert rig.host.kinds("error") == []
    finally:
        rig.close()


def test_worker_cap_logs_rate_limited(tmp_path: Path) -> None:
    rig = Rig(tmp_path, max_workers=1, max_tasks_per_worker=2)
    rig.engine.start()
    try:
        rig.submit(*jobs(10))
        for _ in range(5):
            rig.cycle(advance=61.0)
        capped = [m for lvl, m in rig.host.logs if "until a worker ends" in m]
        assert len(capped) == 1, capped
        assert "1 workers are queued or running (max_workers 1)" in capped[0]
        assert "holding 8 jobs" in capped[0]
        for _ in range(10):
            rig.cycle(advance=61.0)
        capped = [m for lvl, m in rig.host.logs if "until a worker ends" in m]
        assert len(capped) == 2
    finally:
        rig.close()


def test_worker_cap_stuck_warning(tmp_path: Path) -> None:
    rig = Rig(tmp_path, max_workers=1, max_tasks_per_worker=2)
    rig.engine.start()
    try:
        rig.submit(*jobs(4))
        for _ in range(5):
            rig.cycle(advance=1200.0)
        warnings = [m for lvl, m in rig.host.logs if lvl == "warning"]
        stuck = [m for m in warnings if "no worker has ended" in m]
        assert len(stuck) == 1, warnings
        assert "PENDING (Priority) x1" in stuck[0]
        # A worker ends: the clock restarts.
        (worker,) = rig.worker_dirs()
        rig.finish(worker, {})
        for _ in range(2):
            rig.cycle(advance=1200.0)
        stuck = [m for lvl, m in rig.host.logs if "no worker has ended" in m]
        assert len(stuck) == 1
    finally:
        rig.close()


def test_worker_cap_counts_adopted_workers(tmp_path: Path) -> None:
    """Workers adopted from a dead run take slots (they run on the
    cluster); held jobs go out once they are gone."""
    rig = Rig(tmp_path, max_workers=2, max_tasks_per_worker=5)
    rig.engine.start()
    try:
        assert rig.engine.recovery is not None
        adopted = {"n": 2}
        rig.engine.recovery.active_workers = lambda: adopted["n"]  # type: ignore[method-assign]
        rig.submit(*jobs(10))
        rig.cycle()
        rig.cycle()
        assert rig.cluster.scripts == []
        adopted["n"] = 1
        rig.cycle()
        assert live_workers(rig) == 1
        adopted["n"] = 0
        rig.cycle()
        assert live_workers(rig) == 2
    finally:
        rig.close()


def test_worker_cap_counts_fallback_jobs(tmp_path: Path) -> None:
    """A fallback job is a Slurm job of its own: it takes a slot."""
    rig = Rig(tmp_path, max_workers=2)
    rig.engine.start()
    try:
        rig.submit(
            *[
                Job(
                    jobid=i + 1,
                    shellcmd=None,
                    output=[IOFile(f"fb/{i}/out.txt")],
                    wildcards={"i": str(i)},
                )
                for i in range(5)
            ]
        )
        rig.cycle()
        assert live_workers(rig) == 2
        assert drain(rig, cap=2) == 2
        assert sorted(rig.host.kinds("success")) == [1, 2, 3, 4, 5]
    finally:
        rig.close()


def test_worker_cap_with_conflicts_never_deadlocks(tmp_path: Path) -> None:
    """Held jobs that block each other (one directory) still all run with
    one slot: the blocked ones wait for the older held ones, which are not
    blocked and take the slot first."""
    rig = Rig(tmp_path, max_workers=1, max_tasks_per_worker=4)
    rig.engine.start()
    try:
        rig.submit(
            *[
                Job(
                    jobid=i + 1,
                    output=[IOFile(f"same/{i}.txt")],
                    wildcards={"i": str(i)},
                )
                for i in range(6)
            ],
            *jobs(6, prefix="free"),
        )
        drain(rig, cap=1)
        assert len(rig.host.kinds("success")) == 12
    finally:
        rig.close()


def test_worker_cap_with_calibration_never_deadlocks(tmp_path: Path) -> None:
    rig = Rig(tmp_path, max_workers=1, max_tasks_per_worker=4, calibration_runs=3)
    rig.engine.start()
    try:
        rig.submit(*jobs(12))
        drain(rig, cap=1)
        assert len(rig.host.kinds("success")) == 12
    finally:
        rig.close()


def test_stop_reports_many_held_jobs_quietly(tmp_path: Path) -> None:
    """P10: up to 10^6 jobs may be held at a stop; the first few are
    reported with Snakemake's error block, the rest quietly, with one
    summary line."""
    rig = Rig(tmp_path, max_workers=1, max_tasks_per_worker=2)
    rig.engine.start()
    try:
        rig.submit(*jobs(30))
        rig.cycle()
        assert live_workers(rig) == 1
        rig.host.stop_reason = "a job failed and --keep-going is not set"
        rig.cycle()
        errors = rig.host.kinds("error")
        assert len(errors) == 28
        assert all("Not run:" in m for _, m in errors)
        assert rig.host.quiet_errors == 28 - core.NOT_RUN_REPORTED
        assert f"{28 - core.NOT_RUN_REPORTED} more held jobs were not run" in (
            rig.host.messages("warning")
        )
        # The submitted worker runs to completion and is collected.
        (worker,) = rig.worker_dirs()
        rig.finish(worker, {})
        rig.cycle()
        assert len(rig.host.kinds("success")) == 2
        assert len(rig.cluster.scripts) == 1
    finally:
        rig.close()


def test_worker_cap_keep_going_continues(tmp_path: Path) -> None:
    """With --keep-going a failed job does not stop the plugin: the held
    jobs still go out as slots free."""
    rig = Rig(tmp_path, max_workers=1, max_tasks_per_worker=2)
    rig.engine.start()
    try:
        rig.submit(*jobs(6))
        rig.cycle()
        (worker,) = rig.worker_dirs()
        batch = (worker / "batch.json").read_text()
        failed = next(t for t in rig.engine.by_task if f'"{t}"' in batch)
        rig.finish(worker, {str(failed): "error"})
        drain(rig, cap=1)
        assert len(rig.host.kinds("success")) == 5
        assert len(rig.host.kinds("error")) == 1
    finally:
        rig.close()


def test_worker_cap_failed_sbatch_frees_its_slot(tmp_path: Path) -> None:
    """A worker whose sbatch failed takes its slot only until the existence
    check found it missing (review P10R2 probe); then the jobs drain."""
    rig = Rig(tmp_path, max_workers=1, max_tasks_per_worker=2)
    rig.engine.start()
    try:
        rig.submit(*jobs(6))
        rig.cluster.fail.add("sbatch")
        rig.cycle()
        assert rig.engine.active_workers() <= 1
        for _ in range(10):
            rig.cycle(advance=61)
            assert rig.engine.active_workers() <= 1
        rig.cluster.fail.discard("sbatch")
        drain(rig, cap=1, rounds=400)
        assert len(rig.host.kinds("success")) == 6
    finally:
        rig.close()


def _batch_tasks(worker: Path) -> dict[str, Any]:
    import json

    batch = json.loads((worker / "batch.json").read_text())
    return {t["rule"] + ":" + t["task_id"]: t for t in batch["tasks"]}


def test_retry_after_memory_kill_keeps_the_time_limit(rig: Rig) -> None:
    """Pilot S4: a task killed at its memory limit after 0.5 s: its retry
    never gets a time limit below the attempt's own (the killed run's wall
    time is a lower bound only), and the memory limit is escalated."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    first = next(iter(_batch_tasks(worker).values()))
    rig.finish(worker, {"1-1": "mem_limit"})
    rig.cycle()
    (entry,) = rig.engine.entries.values()
    task = rig.engine._plan_task(entry)
    assert task.escalated is not None
    assert task.escalated.time_limit_s == first["time_limit_s"]
    # Only a time escalation raises the planned time.
    assert task.escalated.time_exceeded_s is None
    assert task.escalated.mem_limit_bytes == 2 * first["mem_limit_bytes"]
    rig.cycle()
    retry = rig.worker_dirs()[-1]
    assert retry != worker
    (second,) = _batch_tasks(retry).values()
    assert second["time_limit_s"] >= first["time_limit_s"]
    assert second["mem_limit_bytes"] >= 2 * first["mem_limit_bytes"]


def test_retry_after_interruption_keeps_both_limits(rig: Rig) -> None:
    """A re-held task never gets lower limits than its last attempt."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    first = next(iter(_batch_tasks(worker).values()))
    rig.finish(worker, {"1-1": "interrupted"})
    rig.cycle()
    (entry,) = rig.engine.entries.values()
    task = rig.engine._plan_task(entry)
    assert task.escalated is not None
    assert task.escalated.time_limit_s == first["time_limit_s"]
    assert task.escalated.mem_limit_bytes == first["mem_limit_bytes"]
    assert task.escalated.time_exceeded_s is None


def test_retry_log_names_the_enforced_limits(rig: Rig) -> None:
    """Pilot S4: the log of a retry names the limits its worker enforces
    (those of batch.json and of the history record), not only the
    escalated one."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    rig.finish(worker, {"1-1": "mem_limit"})
    rig.cycle()
    rig.cycle()
    retry = rig.worker_dirs()[-1]
    (second,) = _batch_tasks(retry).values()
    log = rig.host.messages("info")
    assert "hit its memory limit" in log
    mib = second["mem_limit_bytes"] >> 20
    secs = second["time_limit_s"]
    assert f"memory limit {mib} MiB, time limit {secs:.0f} s" in log, log
    # The history record of the retry carries the same limits.
    rig.finish(retry, {})
    rig.cycle()
    import json

    records = [
        json.loads(line)
        for p in (rig.engine.state.root / "history").rglob("*Z-*.jsonl")
        for line in p.read_text().splitlines()
    ]
    ok = [r for r in records if r["outcome"] == "ok"]
    assert len(ok) == 1
    assert ok[0]["mem_limit_bytes"] == second["mem_limit_bytes"]
    assert ok[0]["time_limit_s"] == second["time_limit_s"]


# In-worker retries (Q9, revisited 2026-12-10)


def _attempt_lines(
    rig: Rig, worker: Path, attempts: list[tuple[str, dict[str, Any] | None]]
) -> None:
    """Writes the manifest of a one-task worker whose task ran the given
    attempts: (outcome, the retried line's limits or None)."""
    import json

    batch = json.loads((worker / "batch.json").read_text())
    spec = batch["worker"]
    (task,) = batch["tasks"]
    lines = [
        to_line(
            ManifestHeader(
                worker=spec["name"],
                run_id=spec["run_id"],
                seq=spec["seq"],
                host="node1",
                pid=1,
                started_at=rig.now,
                plugin_version="0.1.0",
            )
        )
    ]
    for n, (outcome, retried) in enumerate(attempts, start=2):
        if outcome:
            lines.append(
                to_line(
                    ManifestFinished(
                        task_id=task["task_id"],
                        at=rig.now,
                        started_at=rig.now - 1,
                        outcome=outcome,  # type: ignore[arg-type]
                        exit_code=0 if outcome == "ok" else None,
                        signal=None if outcome == "ok" else 9,
                        wall_s=1.0,
                        cpu_s=1.0,
                        peak_rss_bytes=1 << 20,
                        overhead_s=0.0,
                        stdout_extents=[],
                        stderr_extents=[],
                        output_complete=True,
                    )
                )
            )
        if retried is not None:
            lines.append(
                to_line(
                    ManifestRetried(
                        task_id=task["task_id"],
                        at=rig.now,
                        attempt=n,
                        time_limit_s=retried["time_limit_s"],
                        mem_limit_bytes=retried["mem_limit_bytes"],
                        admission_mem_bytes=retried["mem_limit_bytes"],
                        planned_time_s=1.0,
                    )
                )
            )
    (worker / "output.out").write_bytes(b"")
    (worker / "output.err").write_bytes(b"")
    (worker / "manifest.jsonl").write_bytes(b"".join(lines))
    rig.cluster.jobs[rig.cluster.by_name(spec["name"])]["state"] = "DONE"


def _history_records(rig: Rig) -> list[dict[str, Any]]:
    import json

    return [
        json.loads(line)
        for p in sorted((rig.engine.state.root / "history").rglob("*Z-*.jsonl"))
        for line in p.read_text().splitlines()
    ]


def test_batch_enables_in_worker_retries(rig: Rig, tmp_path: Path) -> None:
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    import json

    batch = json.loads((worker / "batch.json").read_text())
    caps = rig.engine.pool(None).caps
    assert batch["worker"]["retry"] == {
        "time_cap_s": caps.time_cap_s,
        "mem_cap_bytes": caps.mem_cap_whole_mib,
    }
    (task,) = batch["tasks"]
    # Unlimited by default (#45): no *_retries_left.
    assert set(task["retry"]) == {"declared_time_s", "declared_mem_bytes"}
    for settings, check in (
        ({"disable_worker_retries": True}, "off"),
        ({"max_limit_retries": 2}, "limited"),
    ):
        other = Rig(tmp_path / check, **settings)
        other.engine.start()
        try:
            other.submit(*jobs(1))
            other.cycle()
            other.cycle()
            (worker,) = other.worker_dirs()
            batch = json.loads((worker / "batch.json").read_text())
            if check == "off":
                assert "retry" not in batch["worker"]
                assert "retry" not in batch["tasks"][0]
            else:
                retry = batch["tasks"][0]["retry"]
                assert (retry["time_retries_left"], retry["mem_retries_left"]) == (2, 2)
        finally:
            assert other.engine.plan is not None
            other.engine.plan.kill()


def test_in_worker_retries_are_recorded_and_the_job_succeeds(rig: Rig) -> None:
    """The worker retried a memory and a time limit hit itself: one success
    for Snakemake, a history record per attempt with that attempt's limits,
    and the escalation state counts both hits."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    (first,) = _batch_tasks(worker).values()
    second = {
        "time_limit_s": first["time_limit_s"],
        "mem_limit_bytes": 2 * first["mem_limit_bytes"],
    }
    third = {
        "time_limit_s": 2 * first["time_limit_s"],
        "mem_limit_bytes": 2 * first["mem_limit_bytes"],
    }
    _attempt_lines(
        rig, worker, [("mem_limit", second), ("time_limit", third), ("ok", None)]
    )
    rig.cycle()
    assert rig.engine.entries == {}
    assert rig.host.kinds("success") == [1]
    records = _history_records(rig)
    assert [
        (r["outcome"], r.get("worker_attempt"), r["mem_limit_bytes"], r["time_limit_s"])
        for r in records
    ] == [
        ("mem_limit", None, first["mem_limit_bytes"], first["time_limit_s"]),
        ("time_limit", 2, second["mem_limit_bytes"], second["time_limit_s"]),
        ("ok", 3, third["mem_limit_bytes"], third["time_limit_s"]),
    ]
    log = rig.host.messages("info")
    assert "was retried in that worker" in log, log
    (escalation,) = rig.engine.escalations.values()
    assert (escalation.time_retries, escalation.mem_retries) == (1, 1)


def test_a_hit_the_worker_left_to_the_plugin_is_escalated_from_its_last_attempt(
    rig: Rig,
) -> None:
    """After an in-worker retry, a hit that did not fit the worker goes back
    to the plugin: it doubles that attempt's limit, keeps the other one, and
    the next batch carries the retry state again."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    (first,) = _batch_tasks(worker).values()
    second = {
        "time_limit_s": 2 * first["time_limit_s"],
        "mem_limit_bytes": first["mem_limit_bytes"],
    }
    _attempt_lines(rig, worker, [("time_limit", second), ("mem_limit", None)])
    rig.cycle()
    assert rig.host.kinds("success") == []
    rig.cycle()
    retry = rig.worker_dirs()[-1]
    assert retry != worker
    (third,) = _batch_tasks(retry).values()
    assert third["time_limit_s"] >= second["time_limit_s"]
    assert third["mem_limit_bytes"] >= 2 * second["mem_limit_bytes"]
    assert "retry" in third
    records = _history_records(rig)
    assert [(r["outcome"], r.get("worker_attempt")) for r in records] == [
        ("time_limit", None),
        ("mem_limit", 2),
    ]


def test_a_retry_the_worker_could_not_start_is_reheld_with_its_limits(
    rig: Rig,
) -> None:
    """The worker ended after deciding a retry (its last line is
    ``retried``): the job is held again with at least those limits."""
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    (first,) = _batch_tasks(worker).values()
    second = {
        "time_limit_s": first["time_limit_s"],
        "mem_limit_bytes": 2 * first["mem_limit_bytes"],
    }
    _attempt_lines(rig, worker, [("mem_limit", second)])
    rig.cycle()
    assert rig.host.kinds("success") == []
    assert rig.host.kinds("error") == []
    rig.cycle()
    retry = rig.worker_dirs()[-1]
    (again,) = _batch_tasks(retry).values()
    assert again["mem_limit_bytes"] >= second["mem_limit_bytes"]
    assert again["time_limit_s"] >= second["time_limit_s"]


def _cancel(rig: Rig) -> None:
    rig.engine.stop.set()
    rig.cycle()
    assert rig.engine.cancelled


def _active_events(rig: Rig) -> list[str]:
    return [
        line.event
        for line in read_self_describing(
            ActiveLine, rig.engine.state.active.read_bytes()
        )
        .strict()
        .lines
    ]


def test_cancelled_run_ends_after_collecting_its_workers(rig: Rig) -> None:
    """Pilot S4 (#28): after a Ctrl-C the run waits for its cancelled
    workers, collects them (their interrupted tasks give history records,
    nothing is reported to Snakemake) and writes its `end` record."""
    rig.submit(*jobs(2))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    _cancel(rig)
    # The worker got SIGTERM: interrupted lines, then it leaves the queue.
    rig.finish(worker, {"1-1": "interrupted", "2-1": "interrupted"})
    events = len(rig.host.events)
    rig.close()
    assert _active_events(rig) == ["start", "end"]
    assert rig.index()[-3:] == ["Cancelled", "Collected", "Ended"]
    assert len(rig.host.events) == events  # no reports after the cancel
    assert not worker.exists()
    history = "".join(
        p.read_text() for p in (rig.engine.state.root / "history").rglob("*Z-*.jsonl")
    )
    assert history.count('"outcome":"interrupted"') == 2


def test_cancelled_run_collects_a_finished_task_too(rig: Rig) -> None:
    """A cancelled worker whose task finished ok after the last collection
    is collected at shutdown like the others (history only, nothing is
    reported): its job is not left for a later run to reuse (R4, results
    are never reused; Snakemake reruns it), so the run gets its `end`."""
    rig.submit(*jobs(2))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    _cancel(rig)
    rig.finish(worker, {"2-1": "interrupted"})  # 1-1 finished ok
    events = len(rig.host.events)
    rig.close()
    assert _active_events(rig) == ["start", "end"]
    assert len(rig.host.events) == events  # no reports after the cancel
    assert not worker.exists()
    history = "".join(
        p.read_text() for p in (rig.engine.state.root / "history").rglob("*Z-*.jsonl")
    )
    assert history.count('"outcome":"ok"') == 1
    assert history.count('"outcome":"interrupted"') == 1


def test_cancelled_run_gives_up_waiting(rig: Rig) -> None:
    """Workers still listed after cancel_wait: no `end` (a later run
    recovers them); the wait is bounded by the number of polls."""
    slept: list[float] = []
    rig.engine.sleep = slept.append
    rig.submit(*jobs(1))
    rig.cycle()
    rig.cycle()
    _cancel(rig)
    rig.close()
    assert _active_events(rig) == ["start"]
    assert slept
    assert sum(slept) >= rig.settings.raw.cancel_wait
    assert sum(slept) <= rig.settings.raw.cancel_wait + max(slept)


def test_cancelled_before_sbatch_does_not_hold_up_the_wait(rig: Rig) -> None:
    """A worker prepared when the stop came (registered, never sbatched) is
    in no queue: the wait after the cancel finds that out and abandons it,
    instead of waiting all of cancel_wait for it to leave the queue (it made
    Snakemake take 60 s to stop, and the stop benches SIGKILL it then)."""
    slept: list[float] = []
    rig.engine.sleep = slept.append
    rig.submit(*jobs(2))
    report = rig.host.report_submission

    def stop_while_preparing(job: Any, external_jobid: str) -> Any:
        rig.engine.stop.set()
        return report(job, external_jobid)

    rig.host.report_submission = stop_while_preparing  # type: ignore[method-assign]
    rig.cycle()
    assert len(rig.engine.workers) == 1
    assert not any(c[0] == "sbatch" for c in rig.cluster.calls)
    _cancel(rig)
    events = len(rig.host.events)
    rig.close()
    assert not rig.engine.workers
    assert _active_events(rig) == ["start", "end"]
    assert rig.index()[-3:] == ["Cancelled", "Abandoned", "Ended"]
    assert len(rig.host.events) == events  # no reports after the cancel
    assert sum(slept) == 0
    assert not rig.worker_dirs()


def test_cancel_wait_zero_keeps_the_old_behaviour(tmp_path: Path) -> None:
    r = Rig(tmp_path, cancel_wait=0)
    r.engine.start()
    try:
        r.submit(*jobs(1))
        r.cycle()
        r.cycle()
        (worker,) = r.worker_dirs()
        _cancel(r)
        r.finish(worker, {"1-1": "interrupted"})
        r.close()
        assert _active_events(r) == ["start"]
    finally:
        if r.engine.plan is not None:
            r.engine.plan.kill()


# --- Worker memory cap from the nodes (S6) ---------------------------------


def test_node_mem_cap_at_or_above_the_setting_changes_nothing(rig: Rig) -> None:
    """turso: ukko nodes have 514000 MiB, more than max_worker_mem_gib."""
    assert rig.engine.plan_settings.max_worker_mem_bytes == 500 << 30
    assert rig.engine.caps.mem_cap_bytes == (500 - 19) << 30
    assert rig.host.messages("warning") == ""
    assert "514000 MiB" in rig.host.messages("debug")


def _mem_job(i: int, constraint: str | None = None, mem_mb: int = 3000) -> Job:
    resources: dict[str, Any] = {"mem_mb": mem_mb}
    if constraint is not None:
        resources["constraint"] = constraint
    return Job(
        jobid=i + 1,
        output=[IOFile(f"res/{i}/out.txt")],
        wildcards={"i": str(i)},
        resources=resources,
    )


def _sbatch_options(r: Rig) -> list[list[str]]:
    return [list(c[1:]) for c in r.cluster.calls if c[0] == "sbatch"]


def _mem_mib(options: list[str]) -> int:
    mem = next(o for o in options if o.startswith("--mem="))
    return int(mem.split("=", 1)[1].rstrip("M"))


def test_node_mem_cap_splits_workers(tmp_path: Path) -> None:
    """A worker never requests more than the largest node that satisfies
    its jobs' constraint: nodes without the constraint's features do not
    count, and a calibration sample (one wave: the worker gets the sum of
    the sample's memory, S6) that does not fit goes into more workers."""
    r = Rig(tmp_path, calibration_runs=4)
    r.cluster.nodes = (
        "small|turso*|16000|c,amd,ukko\n"
        "big|turso*|3095000|c,intel\n"
        "gpu|gpu|900000|g,ukko,c\n"
    )
    r.engine.start()
    try:
        mib = 1 << 20
        # No constraint: every node of the default partition (big).
        assert r.engine.plan_settings.max_worker_mem_bytes == 500 << 30
        pool = r.engine.pool("ukko&c")
        assert pool.mem_cap.bytes == 16000 * mib
        assert pool.plan is not None
        assert pool.plan.max_worker_mem_bytes == 16000 * mib
        pool.plan.validate()
        overhead = core.max_worker_overhead(16000 * mib)
        assert pool.caps.mem_cap_bytes == 16000 * mib - overhead
        assert "constraint 'ukko&c'" in pool.caps.mem_cap_source
        info = r.host.messages("info")
        assert "workers with constraint 'ukko&c' request at most 16000 MiB" in info
        assert "RealMemory 16000 MiB" in info
        r.submit(*[_mem_job(i, "ukko&c") for i in range(6)])
        for _ in range(5):
            r.cycle(advance=1)
        options = _sbatch_options(r)
        assert options
        assert all("--constraint=ukko&c" in o for o in options)
        mems = [_mem_mib(o) for o in options]
        sample = r.host.messages("info").count("triggered by calibration")
        assert sample >= 2, r.host.messages()
        assert all(m <= 16000 for m in mems), mems
        # One sinfo per run, whatever the number of constraints.
        r.engine.pool("c")
        assert [c[0] for c in r.cluster.calls].count("sinfo") == 1
    finally:
        r.close()


def test_constraints_never_share_a_worker(tmp_path: Path) -> None:
    """Jobs with different constraints (and jobs without one) go into
    different workers, each submitted with its jobs' constraint; a job
    without a constraint gets no --constraint. Each worker's memory is
    capped by its own constraint's nodes."""
    r = Rig(tmp_path)
    r.cluster.nodes = "small|turso*|16000|c,ukko\nbig|turso*|64000|c\n"
    r.engine.start()
    try:
        r.submit(
            _mem_job(0, "ukko&c", 1000),
            _mem_job(1, "c", 1000),
            _mem_job(2, None, 1000),
            _mem_job(3, "ukko&c", 1000),
            _mem_job(4, "c", 1000),
        )
        for _ in range(3):
            r.cycle()
        by_constraint: dict[str | None, list[list[str]]] = {}
        for o in _sbatch_options(r):
            c = next(
                (x.split("=", 1)[1] for x in o if x.startswith("--constraint=")), None
            )
            by_constraint.setdefault(c, []).append(o)
        assert set(by_constraint) == {None, "c", "ukko&c"}
        assert all(len(v) == 1 for v in by_constraint.values()), by_constraint
        # The workers' tasks: by the task files of each worker.
        import json

        constraints = set()
        for wdir in r.worker_dirs():
            batch = json.loads((wdir / "batch.json").read_text())
            tasks = json.loads(
                r.engine.state.tasks_json(
                    r.engine.run_id, batch["worker"]["seq"]
                ).read_text()
            )["tasks"]
            got = {t.get("constraint") for t in tasks}
            assert len(got) == 1, got
            constraints |= got
        assert constraints == {None, "c", "ukko&c"}
        # Pools for the two constraints, sent once.
        assert set(r.engine.pools_sent) == {"c", "ukko&c"}
    finally:
        r.close()


def test_constraint_pools_are_replayed(tmp_path: Path) -> None:
    """After a plan --serve restart the pools are sent again before the
    replayed tasks."""
    r = Rig(tmp_path, hold_time=3600)
    r.cluster.nodes = "small|turso*|16000|c,ukko\nbig|turso*|64000|c\n"
    r.engine.start()
    try:
        r.submit(_mem_job(0, "ukko&c", 1000))
        r.cycle()
        assert r.engine.pools_sent == {"ukko&c"}
        assert r.engine.plan is not None
        r.engine.plan.kill()
        r.cycle()
        assert r.engine.plan is not None
        assert r.engine.plan.alive()
        assert r.engine.pools_sent == {"ukko&c"}
        entry = next(iter(r.engine.entries.values()))
        assert entry.prediction is not None
        # The pool's memory cap applies to the replayed task's limit.
        assert (
            entry.prediction.mem_limit_bytes
            <= r.engine.pool("ukko&c").caps.mem_cap_bytes
        )
    finally:
        r.close()


@pytest.mark.parametrize(
    ("nodes", "fail", "constraint", "warning"),
    [
        ("", True, "ukko&c", "cannot read the node memory"),
        ("n|turso*|8000|c,ukko\n", False, "ukko*2", "unsupported constraint"),
        ("n|turso*|8000|c,kale\n", False, "ukko&c", "matches the constraint"),
    ],
)
def test_node_mem_cap_falls_back_to_the_setting(
    tmp_path: Path, nodes: str, fail: bool, constraint: str, warning: str
) -> None:
    r = Rig(tmp_path)
    r.cluster.nodes = nodes
    if fail:
        r.cluster.fail.add("sinfo")
    r.engine.start()
    try:
        pool = r.engine.pool(constraint)
        assert pool.mem_cap.bytes == 500 << 30
        message = r.host.messages("warning")
        assert warning in message
        assert "max_worker_mem_gib (500 GiB)" in message
        # Once per run.
        r.engine.apply_node_mem_cap()
        r.engine.pool("other")
        assert [c[0] for c in r.cluster.calls].count("sinfo") == 1
    finally:
        r.close()


# --- Workers that end abnormally (S6b) --------------------------------------


@pytest.mark.parametrize(
    ("state", "manifest", "warned"),
    [
        ("FAILED", False, True),  # S6b: FAILED 0:7 (SIGBUS), no results
        ("NODE_FAIL", True, True),
        ("COMPLETED", False, True),  # no manifest at all
        ("TIMEOUT", True, False),  # walltime: interruptions are by design
    ],
)
def test_abnormal_worker_end_is_warned_and_its_dir_kept(
    rig: Rig, state: str, manifest: bool, warned: bool
) -> None:
    rig.submit(*jobs(2))
    rig.cycle()
    rig.cycle()
    (worker,) = rig.worker_dirs()
    job_id = rig.cluster.by_name(f"sls-{rig.engine.run_id}-1")
    rig.cluster.acct_states[job_id] = (state, "0:7" if state == "FAILED" else "0:0")
    if manifest:
        rig.finish(worker, {"1-1": "interrupted", "2-1": "interrupted"})
    else:
        rig.cluster.jobs[job_id]["state"] = "DONE"
    rig.cycle()
    assert rig.host.kinds("error") == []
    warning = rig.host.messages("warning")
    if warned:
        assert f"Slurm job {job_id}, {state}" in warning
        assert "2 unfinished run(s) are held again (jobs 1, 2)" in warning
        assert str(worker) in warning
        assert worker.exists(), "kept for diagnosis (keep_worker_dirs failed)"
    else:
        assert "held again" not in warning
        assert not worker.exists()


def test_crashed_calibration_worker_resamples_its_unended_runs(
    tmp_path: Path,
) -> None:
    """Sebastian (2026-12-08): runs of a calibration worker that ended
    abnormally count as collected only if they ran to an end. The unended
    ones are re-sampled: the group keeps waiting and their re-held tasks go
    out as calibration again."""
    r = Rig(tmp_path, calibration_runs=2)
    # Refits at once (the calibration completes only after a refit).
    r.engine.plan_env = {**os.environ, "SLS_PLAN_MIN_REFIT_S": "0"}
    r.engine.start()
    try:
        r.submit(*jobs(5))
        for _ in range(3):
            r.cycle(advance=1)
        info = r.host.messages("info")
        assert info.count("triggered by calibration") == 1, info
        (worker,) = r.worker_dirs()
        batch = (worker / "batch.json").read_text()
        ok_id, lost_id = sorted(t for t in r.engine.by_task if f'"{t}"' in batch)
        job_id = r.cluster.by_name(f"sls-{r.engine.run_id}-1")
        r.cluster.acct_states[job_id] = ("FAILED", "0:7")
        r.finish(worker, {str(ok_id): "ok", str(lost_id): "interrupted"})
        r.cycle()
        assert "ended FAILED in Slurm" in r.host.messages("warning")
        (group,) = r.engine.mirror.groups.values()
        assert group.state == "sampling"
        (again,) = group.outstanding
        assert again != lost_id
        assert again.jobid == lost_id.jobid
        assert again in group.sample
        assert ok_id in group.sample
        assert len(r.host.kinds("success")) == 1
        # The re-held run goes out as calibration again; the rest waits.
        for _ in range(3):
            r.cycle(advance=1)
        info = r.host.messages("info")
        assert info.count("triggered by calibration") == 2, info
        assert "is calibrated" not in info
        second = r.engine.state.worker_dir(r.engine.run_id, 2)
        assert f'"{again}"' in (second / "batch.json").read_text()
        r.finish(second, {})
        r.cycle()
        for _ in range(100):  # the refit runs in plan --serve's thread
            if "is calibrated" in r.host.messages("info"):
                break
            time.sleep(0.05)
            r.cycle(advance=1)
        assert "is calibrated" in r.host.messages("info")
        drain(r, cap=100)
        assert len(r.host.kinds("success")) == 5
    finally:
        r.close()
