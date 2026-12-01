"""The ``slurm-lustre`` executor (skeleton).

Part P0 only wires up start-up: settings validation, refusal of unsupported
Snakemake modes, the self-test of Snakemake internals (the scheduler part in
the first status cycle) and locating the binary. Submitting and collecting
workers is implemented in part P6 (see docs/plan.md §1.1).
"""

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from snakemake_interface_common.exceptions import WorkflowError
from snakemake_interface_executor_plugins.executors.base import SubmittedJobInfo
from snakemake_interface_executor_plugins.executors.remote import RemoteExecutor
from snakemake_interface_executor_plugins.jobs import JobExecutorInterface
from snakemake_interface_executor_plugins.settings import SharedFSUsage

from .binary import locate_binary
from .selftest import run_scheduler_selftest, run_selftest
from .settings import (
    SNAKEMAKE_DEFAULT_SECONDS_BETWEEN_STATUS_CHECKS,
    ExecutorSettings,
    ParsedSettings,
    parse_settings,
)

NOT_IMPLEMENTED = (
    "The slurm-lustre executor cannot run jobs yet: it is under development "
    "(see https://github.com/sebschmi/slurm-lustre-scheduler/issues/2)."
)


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


class Executor(RemoteExecutor):  # type: ignore[misc]
    """Batches many Snakemake jobs into few Slurm jobs (workers)."""

    settings: ParsedSettings
    binary: Path
    # Class-level default: check_active_jobs may run before __post_init__
    # finishes (Snakemake starts the status thread first).
    _scheduler_checked: bool = False

    def __post_init__(self) -> None:
        settings = self.workflow.executor_settings
        if not isinstance(settings, ExecutorSettings):
            raise WorkflowError(
                "The slurm-lustre executor got no settings of its own type."
            )
        self.settings = parse_settings(settings)
        check_refusals(
            self.workflow.remote_execution_settings, self.workflow.storage_settings
        )
        run_selftest(self.workflow)
        self.binary = locate_binary(settings.binary)
        self.next_seconds_between_status_checks = effective_status_interval(
            self.workflow.remote_execution_settings.seconds_between_status_checks,
            settings,
        )

    def run_jobs(self, jobs: list[JobExecutorInterface]) -> None:
        raise WorkflowError(NOT_IMPLEMENTED)

    def run_job(self, job: JobExecutorInterface) -> None:
        raise WorkflowError(NOT_IMPLEMENTED)

    async def check_active_jobs(
        self, active_jobs: list[SubmittedJobInfo]
    ) -> AsyncGenerator[SubmittedJobInfo, None]:
        self._first_cycle()
        # Nothing is ever submitted yet, so nothing can finish.
        for job_info in active_jobs:
            yield job_info

    def _first_cycle(self) -> None:
        """Start-up work of the first status cycle (plan §1.1): the scheduler
        part of the self-test. Repeated until the scheduler exists.

        A failure raises WorkflowError; RemoteExecutor's status thread passes it
        to the scheduler's executor_error_callback, which stops Snakemake.
        P6 moves this into the cycle's error handling.
        """
        if not self._scheduler_checked:
            self._scheduler_checked = run_scheduler_selftest(self.workflow)

    def cancel_jobs(self, active_jobs: list[SubmittedJobInfo]) -> None:
        # Nothing is ever submitted yet, so there is nothing to cancel.
        pass
