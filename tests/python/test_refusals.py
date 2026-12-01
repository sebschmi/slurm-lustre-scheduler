"""Tests of the refused Snakemake modes (plan §1.1)."""

from types import SimpleNamespace

import pytest
from snakemake_interface_common.exceptions import WorkflowError
from snakemake_interface_executor_plugins.settings import SharedFSUsage

from snakemake_executor_plugin_slurm_lustre.executor import check_refusals

ALL_USAGES = set(SharedFSUsage)


def remote(immediate_submit: bool = False) -> SimpleNamespace:
    return SimpleNamespace(immediate_submit=immediate_submit)


def storage(usages: set[SharedFSUsage]) -> SimpleNamespace:
    return SimpleNamespace(shared_fs_usage=usages)


def test_default_modes_are_accepted() -> None:
    check_refusals(remote(), storage(ALL_USAGES))


def test_immediate_submit_is_refused() -> None:
    with pytest.raises(WorkflowError, match="--immediate-submit"):
        check_refusals(remote(immediate_submit=True), storage(ALL_USAGES))


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ({SharedFSUsage.INPUT_OUTPUT}, "input-output"),
        ({SharedFSUsage.PERSISTENCE}, "persistence"),
        (ALL_USAGES, "input-output and persistence"),
    ],
)
def test_shared_fs_usage_without_io_or_persistence_is_refused(
    missing: set[SharedFSUsage], message: str
) -> None:
    with pytest.raises(WorkflowError, match=message):
        check_refusals(remote(), storage(ALL_USAGES - missing))


def test_other_shared_fs_usages_are_not_required() -> None:
    check_refusals(
        remote(), storage({SharedFSUsage.INPUT_OUTPUT, SharedFSUsage.PERSISTENCE})
    )
