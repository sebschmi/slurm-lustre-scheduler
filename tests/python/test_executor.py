"""Tests of the Executor skeleton without a Snakemake run."""

import asyncio
import threading
from typing import Any

import pytest
from snakemake_interface_executor_plugins.executors.remote import RemoteExecutor

from snakemake_executor_plugin_slurm_lustre.executor import Executor


async def collect(executor: Executor, active: list[Any]) -> list[Any]:
    return [info async for info in executor.check_active_jobs(active)]


def test_status_cycles_change_nothing_before_start_up_finished() -> None:
    executor = Executor.__new__(Executor)
    executor._ready = threading.Event()
    calls = []

    def first() -> bool:
        calls.append("first")
        return False

    executor._first_cycle = first  # type: ignore[method-assign]
    active = [object(), object()]

    assert asyncio.run(collect(executor, active)) == active
    assert calls == []

    executor._ready.set()
    assert asyncio.run(collect(executor, active)) == active
    assert calls == ["first"]


def test_ready_event_exists_before_the_status_thread_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = {}

    def fake_remote_init(self: Any, workflow: Any, logger: Any) -> None:
        # RemoteExecutor.__init__ starts the status thread here.
        seen["ready"] = getattr(self, "_ready", None)
        self.__post_init__()

    def failing_start_up(self: Any) -> None:
        raise RuntimeError("start-up failed")

    monkeypatch.setattr(RemoteExecutor, "__init__", fake_remote_init)
    monkeypatch.setattr(Executor, "_start_up", failing_start_up)
    with pytest.raises(RuntimeError):
        Executor(workflow=None, logger=None)
    assert isinstance(seen["ready"], threading.Event)
    assert not seen["ready"].is_set()


def test_start_up_errors_are_reraised_without_plugin_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from snakemake_interface_common.exceptions import WorkflowError

    def fake_remote_init(self: Any, workflow: Any, logger: Any) -> None:
        self.__post_init__()

    def failing_start_up(self: Any) -> None:
        raise WorkflowError("Setting slurm-lustre slack must be at least 1.0.")

    monkeypatch.setattr(RemoteExecutor, "__init__", fake_remote_init)
    monkeypatch.setattr(Executor, "_start_up", failing_start_up)
    with pytest.raises(WorkflowError, match="slack must be at least") as excinfo:
        Executor(workflow=None, logger=None)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__
