"""The ``slurm-lustre`` executor: Snakemake's side of the plugin (plan §1.1).

- ``run_jobs`` (Snakemake's scheduler thread) prints each job, evaluates it
  (:mod:`.taskbuild`) and puts the record into the engine's inbox. No lock,
  no Slurm call; held jobs are not reported as submitted (D2).
- ``check_active_jobs`` (the status thread) runs the engine's cycle
  (:mod:`.core`): the status thread is the only owner of the plugin state.
  It yields exactly the infos that were in flight before the cycle and
  still are; the engine's registry is authoritative.
- ``cancel_jobs`` sets the engine's stop flag and waits for the status
  thread to acknowledge (R2, U4); ``shutdown`` finishes the run.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from snakemake_interface_common.exceptions import WorkflowError
from snakemake_interface_executor_plugins.executors.base import SubmittedJobInfo
from snakemake_interface_executor_plugins.executors.remote import RemoteExecutor
from snakemake_interface_executor_plugins.jobs import JobExecutorInterface
from snakemake_interface_executor_plugins.settings import SharedFSUsage

from .binary import locate_binary
from .conflicts import JobDirs, normalize
from .core import Engine
from .interpreter import interpreter_warning
from .profile_check import check_profiles
from .selftest import (
    run_scheduler_selftest,
    run_selftest,
    snakemake_version_message,
)
from .settings import (
    SNAKEMAKE_DEFAULT_SECONDS_BETWEEN_STATUS_CHECKS,
    ExecutorSettings,
    ParsedSettings,
    parse_settings,
)
from .statefiles import StateDir
from .taskbuild import Deployment, Evaluator

#: Seconds between two wake-ups of the status thread. A full cycle runs
#: every status interval; the short tick lets a cancel be acknowledged
#: quickly [plan choice].
TICK_S = 1

#: Settings of the stock Slurm plugin that this plugin ignores (plan §1.3).
IGNORED_SLURM_RESOURCES = ("slurm_extra", "constraint", "clusters", "slurm_partition")
IGNORED_SLURM_OPTIONS = ("--slurm-requeue", "slurm-requeue")


def effective_status_interval(
    snakemake_seconds_between_status_checks: int, settings: ExecutorSettings
) -> int:
    """Seconds between status cycles.

    A plugin cannot change the default of Snakemake's
    ``--seconds-between-status-checks`` (10 s); it can only override the value
    at runtime. The plugin's ``status_interval`` (default 5 s) applies unless
    the user set Snakemake's option to something other than its default.
    """
    if (
        snakemake_seconds_between_status_checks
        != SNAKEMAKE_DEFAULT_SECONDS_BETWEEN_STATUS_CHECKS
    ):
        return snakemake_seconds_between_status_checks
    return settings.status_interval


# Shared file system usages the plugin needs (plan §1.1): workers read inputs
# and write outputs in place, and the plugin's state lives in the workdir.
REQUIRED_SHARED_FS_USAGES = (
    ("input-output", SharedFSUsage.INPUT_OUTPUT),
    ("persistence", SharedFSUsage.PERSISTENCE),
)


def check_refusals(remote_execution_settings: Any, storage_settings: Any) -> None:
    """Refuse Snakemake modes the plugin cannot support (plan §1.1).

    - ``--immediate-submit``: the plugin holds jobs and needs to see them end.
    - ``--shared-fs-usage`` without ``input-output`` or ``persistence``: workers
      run the commands in place on the shared file system.
    """
    if getattr(remote_execution_settings, "immediate_submit", False):
        raise WorkflowError(
            "The slurm-lustre executor does not support --immediate-submit: it "
            "holds jobs to batch them and collects their results itself."
        )
    usage = storage_settings.shared_fs_usage
    lacking = [
        name for name, member in REQUIRED_SHARED_FS_USAGES if member not in usage
    ]
    if lacking:
        raise WorkflowError(
            "The slurm-lustre executor needs a shared file system for "
            + " and ".join(lacking)
            + " (--shared-fs-usage): workers run the commands in place."
        )


def ignored_slurm_settings(workflow: Any, argv: list[str]) -> list[str]:
    """The stock Slurm plugin's settings found in this run (X1)."""
    found: set[str] = set()
    wanted = set(IGNORED_SLURM_RESOURCES)
    try:
        defaults = workflow.resource_settings.default_resources
        if defaults is not None and hasattr(defaults, "keys"):
            found |= set(defaults.keys()) & wanted
    except Exception:
        pass
    for rule in getattr(workflow, "rules", []):
        try:
            found |= set(rule.resources.keys()) & wanted
        except Exception:
            continue
    for arg in argv:
        if any(arg.startswith(o) for o in IGNORED_SLURM_OPTIONS):
            found.add("slurm-requeue")
    return sorted(found)


class Executor(RemoteExecutor):  # type: ignore[misc]
    """Batches many Snakemake jobs into few Slurm jobs (workers)."""

    settings: ParsedSettings
    binary: Path
    engine: Engine
    evaluator: Evaluator
    status_interval: int
    workdir: str
    _scheduler_checked: bool = False
    _start_failed: bool = False

    def __init__(self, workflow: Any, logger: Any) -> None:
        # RemoteExecutor.__init__ starts the status thread before it calls
        # __post_init__, so check_active_jobs can run before start-up has
        # finished. Status cycles do nothing until _ready is set.
        self._ready = threading.Event()
        self._cores_override: int | None = None
        self._last_cycle = 0.0
        self._unfiltered = True
        super().__init__(workflow, logger)

    def __post_init__(self) -> None:
        try:
            self._start_up()
        except WorkflowError as e:
            # Snakemake prints the frames of a plugin exception; a settings or
            # start-up error is the user's to fix, so keep only the message.
            raise WorkflowError(str(e)) from None
        self._ready.set()

    def _start_up(self) -> None:
        settings = self.workflow.executor_settings
        if not isinstance(settings, ExecutorSettings):
            raise WorkflowError(
                "The slurm-lustre executor got no settings of its own type."
            )
        check_profiles(sys.argv[1:], self.workflow.main_snakefile)
        self.settings = parse_settings(settings)
        self.settings.check_rule_names(rule.name for rule in self.workflow.rules)
        check_refusals(
            self.workflow.remote_execution_settings, self.workflow.storage_settings
        )
        # Logged before the self-test, so that a self-test failure on an
        # unexpected Snakemake names the version (review P11R1-5).
        from snakemake import __version__ as snakemake_version

        is_warning, message = snakemake_version_message(str(snakemake_version))
        (self.logger.warning if is_warning else self.logger.info)(message)
        run_selftest(self.workflow)
        if not settings.ignore_node_local_python:
            warning = interpreter_warning()
            if warning is not None:
                self.logger.warning(warning)
        self.binary = locate_binary(settings.binary)
        self.status_interval = effective_status_interval(
            self.workflow.remote_execution_settings.seconds_between_status_checks,
            settings,
        )
        self.next_seconds_between_status_checks = min(TICK_S, self.status_interval)
        ignored = ignored_slurm_settings(self.workflow, sys.argv[1:])
        if ignored:
            self.logger.warning(
                "slurm-lustre ignores these settings of the stock Slurm plugin: "
                + ", ".join(ignored)
                + " (workers get --constraint from the slurm-lustre constraint "
                "setting, and are never requeued)."
            )
        workdir = os.path.abspath(os.getcwd())
        self.workdir = workdir
        self.evaluator = Evaluator(
            self.settings,
            workdir,
            Deployment.of(self.workflow),
            self._format_fallback,
            info=self.logger.info,
            warning=self.logger.warning,
        )
        self.engine = Engine(
            settings=self.settings,
            host=_Host(self),
            state=StateDir(Path(workdir) / settings.state_dir),
            binary=self.binary,
            snakemake_version=str(snakemake_version),
        )
        self.engine.rule_names = [rule.name for rule in self.workflow.rules]

    # --- fallback commands ------------------------------------------------

    @property
    def cores(self) -> Any:
        if self._cores_override is not None:
            return self._cores_override
        return super().cores

    def _format_fallback(self, job: Any) -> str:
        """``format_job_exec`` with ``--cores <threads>`` (one Snakemake
        level, the local executor inside the worker)."""
        self._cores_override = max(1, int(job.threads))
        try:
            return str(self.format_job_exec(job))
        finally:
            self._cores_override = None

    # --- scheduler thread --------------------------------------------------

    def run_jobs(self, jobs: list[JobExecutorInterface]) -> None:
        for job in jobs:
            self.run_job_pre(job)
            self.engine.inbox.put(self.evaluator.evaluate(job))

    def run_job(self, job: JobExecutorInterface) -> None:
        self.run_jobs([job])

    # --- status thread -------------------------------------------------------

    async def check_active_jobs(
        self, active_jobs: list[SubmittedJobInfo]
    ) -> AsyncGenerator[SubmittedJobInfo, None]:
        if not self._ready.is_set() or self._start_failed or not self._first_cycle():
            # Start-up has not finished: change nothing.
            for job_info in active_jobs:
                yield job_info
            return
        engine = self.engine
        now = time.monotonic()
        if engine.stop.is_set() or now - self._last_cycle >= self.status_interval:
            self._last_cycle = now
            engine.cycle()
            # Filtered now and at the next tick, which also sees the infos
            # reported during this cycle.
            self._unfiltered = True
        elif self._unfiltered:
            self._unfiltered = False
        else:
            # Only a cycle changes the registry, and what it reported was
            # filtered out at the two ticks after it: until the next cycle
            # every active job is still in flight (no pass over up to 10^6
            # registry entries every second, P10).
            for job_info in active_jobs:
                yield job_info
            return
        in_flight = {
            id(e.info)
            for e in engine.entries.values()
            if e.info is not None and e.state == "submitted"
        }
        for job_info in active_jobs:
            if id(job_info) in in_flight:
                yield job_info

    def _first_cycle(self) -> bool:
        """Start-up work of the first status cycle (plan §1.1, R23): the
        scheduler self-test, then recovery and ``plan --serve``. Returns
        whether the engine runs."""
        if self.engine.started:
            return True
        try:
            if not self._scheduler_checked:
                self._scheduler_checked = run_scheduler_selftest(self.workflow)
                if not self._scheduler_checked:
                    return False
                self._warn_rerun_incomplete()
            self.engine.start()
        except Exception as e:
            self._start_failed = True
            error = (
                e
                if isinstance(e, WorkflowError)
                else WorkflowError(
                    f"slurm-lustre could not start: {type(e).__name__}: {e}"
                )
            )
            scheduler = self.workflow.scheduler
            if scheduler is not None:
                scheduler.executor_error_callback(error)
            return False
        return True

    def _warn_rerun_incomplete(self) -> None:
        """I2: a restart after a crash or kill needs --rerun-incomplete."""
        if not getattr(self.workflow.dag_settings, "force_incomplete", False):
            self.logger.warning(
                "slurm-lustre: --rerun-incomplete is not set. After a crash or "
                "kill of this Snakemake process, restart with --rerun-incomplete "
                "(or 'rerun-incomplete: true' in the profile): otherwise "
                "Snakemake stops on the incomplete markers of the outputs of "
                "running workers before the plugin can recover them."
            )

    # --- cancel and shutdown -------------------------------------------------

    def cancel_jobs(self, active_jobs: list[SubmittedJobInfo]) -> None:
        if not hasattr(self, "engine"):
            return
        engine = self.engine
        engine.stop.set()
        if not engine.started:
            return
        timeout = 4 * self.settings.raw.slurm_cmd_timeout + 30
        if not engine.ack.wait(timeout):
            self.logger.warning(
                "slurm-lustre: the status thread did not acknowledge the cancel "
                f"within {timeout} s; cancelling the known Slurm jobs directly."
            )
            engine.best_effort_cancel()

    def shutdown(self) -> None:
        super().shutdown()
        if hasattr(self, "engine") and self.engine.started:
            self.engine.shutdown(self._local_jobs())

    def _local_jobs(self) -> list[tuple[str, JobDirs, frozenset[Any]]]:
        """The DAG's local jobs that ran (D6, R20), each with the jobs it is
        ordered with (ancestors and descendants)."""
        result: list[tuple[str, JobDirs, frozenset[Any]]] = []
        try:
            dag = self.workflow.dag
            for job in dag.jobs:
                if not job.is_local or not dag.finished(job):
                    continue
                dirs = JobDirs.of(
                    ((normalize(str(f), self.workdir), False) for f in job.output),
                    (normalize(str(f), self.workdir) for f in job.log),
                    ((normalize(str(f), self.workdir), False) for f in job.input),
                )
                related = _closure(job, dag.dependencies) | _closure(job, dag.depending)
                result.append((str(job.name), dirs, frozenset(related)))
        except Exception as e:
            self.logger.debug(f"slurm-lustre: cannot list the local jobs: {e}")
        return result


def _closure(job: Any, edges: Any) -> set[Any]:
    """Every job reachable from ``job`` through ``edges`` (job -> jobs)."""
    seen: set[Any] = set()
    stack = [job]
    while stack:
        for other in edges.get(stack.pop(), ()):
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return seen


class _Host:
    """The engine's view of Snakemake (see :class:`.core.Host`)."""

    def __init__(self, executor: Executor) -> None:
        self.x = executor

    def report_submission(self, job: Any, external_jobid: str) -> Any:
        info = SubmittedJobInfo(job=job, external_jobid=external_jobid or None)
        self.x.report_job_submission(info)
        return info

    def report_success(self, info: Any) -> None:
        self.x.report_job_success(info)

    def report_error(
        self,
        job: Any,
        info: Any | None,
        message: str,
        aux_logs: list[str],
        quiet: bool = False,
    ) -> None:
        if info is None:
            info = SubmittedJobInfo(job=job)
        if quiet:
            # report_job_error without print_job_error (P10: held jobs at a
            # stop beyond the first few; the engine logs one summary).
            self.x.workflow.scheduler.error_callback(info.job)
            return
        self.x.report_job_error(info, msg=message + "\n", aux_logs=aux_logs)

    def stopping_reason(self) -> str | None:
        scheduler = self.x.workflow.scheduler
        if scheduler is None:
            return None
        if getattr(scheduler, "_user_kill", None):
            return "Snakemake is terminating (graceful stop requested)"
        if getattr(scheduler, "_errors", False) and not getattr(
            scheduler, "keepgoing", False
        ):
            return "a job failed and --keep-going is not set"
        return None

    def error_stops(self, job: Any) -> bool:
        """Whether reporting this job's error puts Snakemake into its error
        state: no --keep-going and no restart left (as
        JobScheduler._handle_error decides)."""
        scheduler = self.x.workflow.scheduler
        if scheduler is None or getattr(scheduler, "keepgoing", False):
            return False
        restarts = int(getattr(job, "restart_times", 0) or 0)
        attempt = int(getattr(job, "attempt", 1) or 1)
        return restarts <= attempt - 1

    def info(self, message: str) -> None:
        self.x.logger.info(message)

    def warning(self, message: str) -> None:
        self.x.logger.warning(message)

    def error(self, message: str) -> None:
        self.x.logger.error(message)

    def debug(self, message: str) -> None:
        self.x.logger.debug(message)
