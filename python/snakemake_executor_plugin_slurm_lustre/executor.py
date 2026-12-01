"""The ``slurm-lustre`` executor (skeleton).

Part P0 only wires up start-up: settings validation, the self-test of
Snakemake internals and locating the binary. Submitting and collecting
workers is implemented in part P6 (see docs/plan.md §1.1).
"""

from collections.abc import AsyncGenerator
from pathlib import Path

from snakemake_interface_common.exceptions import WorkflowError
from snakemake_interface_executor_plugins.executors.base import SubmittedJobInfo
from snakemake_interface_executor_plugins.executors.remote import RemoteExecutor
from snakemake_interface_executor_plugins.jobs import JobExecutorInterface

from .binary import locate_binary
from .selftest import run_selftest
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


class Executor(RemoteExecutor):  # type: ignore[misc]
    """Batches many Snakemake jobs into few Slurm jobs (workers)."""

    settings: ParsedSettings
    binary: Path

    def __post_init__(self) -> None:
        settings = self.workflow.executor_settings
        if not isinstance(settings, ExecutorSettings):
            raise WorkflowError(
                "The slurm-lustre executor got no settings of its own type."
            )
        self.settings = parse_settings(settings)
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
        # Nothing is ever submitted yet, so nothing can finish.
        for job_info in active_jobs:
            yield job_info

    def cancel_jobs(self, active_jobs: list[SubmittedJobInfo]) -> None:
        # Nothing is ever submitted yet, so there is nothing to cancel.
        pass
