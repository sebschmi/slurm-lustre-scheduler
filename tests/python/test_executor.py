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


def test_reported_job_not_yielded() -> None:
    """R25: only infos in flight before the cycle and still in flight are
    yielded; the engine's registry is authoritative."""
    from types import SimpleNamespace

    executor = Executor.__new__(Executor)
    executor._ready = threading.Event()
    executor._ready.set()
    executor._last_cycle = 0.0
    executor.status_interval = 1000
    in_flight, finished, held = object(), object(), object()
    executor.engine = SimpleNamespace(  # type: ignore[assignment]
        started=True,
        stop=threading.Event(),
        entries={
            "a": SimpleNamespace(info=in_flight, state="submitted"),
            "c": SimpleNamespace(info=held, state="held"),
        },
        cycle=lambda: None,
    )
    executor._last_cycle = 1e18  # no cycle this time
    executor._unfiltered = True  # the tick after a cycle
    assert asyncio.run(collect(executor, [in_flight, finished, held])) == [in_flight]


def test_ticks_between_cycles_do_not_walk_the_registry() -> None:
    """P10: only a cycle changes the registry; it is filtered at the cycle
    and at the tick after it (which sees the infos reported during the
    cycle), not at every tick (10^6 entries with a high jobs:)."""
    from types import SimpleNamespace

    executor = Executor.__new__(Executor)
    executor._ready = threading.Event()
    executor._ready.set()
    executor.status_interval = 1000
    executor._unfiltered = True
    in_flight, reported = object(), object()
    cycles: list[int] = []
    entries = {"a": SimpleNamespace(info=in_flight, state="submitted")}
    executor.engine = SimpleNamespace(  # type: ignore[assignment]
        started=True,
        stop=threading.Event(),
        entries=entries,
        cycle=lambda: cycles.append(1),
    )
    # Long ago (time.monotonic() can be small on a freshly booted machine).
    executor._last_cycle = -1e18
    # A cycle: filtered.
    assert asyncio.run(collect(executor, [in_flight, reported])) == [in_flight]
    assert cycles == [1]
    # The tick after it: filtered again.
    assert asyncio.run(collect(executor, [in_flight, reported])) == [in_flight]
    # Later ticks: every active job is yielded, the registry is not read.
    executor.engine.entries = None  # type: ignore[assignment]
    assert asyncio.run(collect(executor, [in_flight, reported])) == [
        in_flight,
        reported,
    ]
    assert cycles == [1]


def test_no_lock_in_callbacks() -> None:
    """#4 P7: the plugin adds nothing (no lock) to Snakemake's callbacks."""
    assert Executor.handle_job_success is RemoteExecutor.handle_job_success
    assert Executor.handle_job_error is RemoteExecutor.handle_job_error


def test_profile_slurm_settings_ignored_with_warning() -> None:
    from types import SimpleNamespace

    from snakemake_executor_plugin_slurm_lustre.executor import ignored_slurm_settings

    workflow = SimpleNamespace(
        resource_settings=SimpleNamespace(default_resources={"slurm_partition": "x"}),
        rules=[SimpleNamespace(resources={"slurm_extra": "--qos=a", "mem_mb": 1})],
    )
    assert ignored_slurm_settings(workflow, ["--slurm-requeue"]) == [
        "slurm-requeue",
        "slurm_extra",
        "slurm_partition",
    ]
    assert ignored_slurm_settings(SimpleNamespace(rules=[]), []) == []
