"""The plan --serve co-process from the plugin's side (plan §1.2, §3.5)."""

from __future__ import annotations

import os
import shutil
import signal
import sys
from pathlib import Path

import pytest

from snakemake_executor_plugin_slurm_lustre.coprocess import (
    CrashCounter,
    PlanCrash,
    PlanError,
    PlanProcess,
)
from snakemake_executor_plugin_slurm_lustre.core import plan_settings
from snakemake_executor_plugin_slurm_lustre.formats import (
    AddReply,
    AddRequest,
    ColdStartResources,
    Features,
    PackReply,
    PackRequest,
    PlanTask,
    RunId,
    RunningSummary,
    TaskFlags,
    TaskId,
    UpdateRequest,
)
from snakemake_executor_plugin_slurm_lustre.settings import (
    ExecutorSettings,
    parse_settings,
)


def find_binary() -> Path:
    env = os.environ.get("SLS_BINARY")
    if env:
        return Path(env)
    candidate = Path(sys.prefix) / "bin" / "slurm-lustre-scheduler"
    if candidate.exists():
        return candidate
    found = shutil.which("slurm-lustre-scheduler")
    if found is None:
        pytest.skip("no slurm-lustre-scheduler binary (set SLS_BINARY)")
    return Path(found)


def start(tmp_path: Path, logs: list[str]) -> PlanProcess:
    plan = PlanProcess(find_binary(), no_history=True, log=logs.append, timeout=20)
    plan.hello(
        "0.1.0",
        tmp_path,
        RunId.new(),
        plan_settings(parse_settings(ExecutorSettings(calibration_runs=0))),
    )
    return plan


def task(i: int) -> PlanTask:
    return PlanTask(
        task_id=TaskId.make(i, 1),
        state="held",
        features=Features(
            rule="r",
            version_hash="v",
            version_first_seen=1.0,
            wildcards=[("i", str(i))],
            params=[],
            threads=1,
            resources=ColdStartResources(runtime_s=60.0, mem_bytes=100 << 20),
        ),
        flags=TaskFlags(blocked=False, fallback=False, own_worker=False),
    )


def test_protocol_round_trip(tmp_path: Path) -> None:
    logs: list[str] = []
    plan = start(tmp_path, logs)
    try:
        reply = plan.request(
            lambda i: AddRequest(id=i, tasks=[task(1), task(2)]), AddReply
        )
        assert [p.task_id for p in reply.predictions] == ["1-1", "2-1"]
        packed = plan.request(
            lambda i: PackRequest(
                id=i,
                now=1e10,
                running=RunningSummary(pending=0, running=0),
                inbox_quiet=True,
            ),
            PackReply,
        )
        assert {t.task_id for w in packed.workers for t in w.tasks} == {"1-1", "2-1"}
        with pytest.raises(PlanError):
            plan.ack(
                lambda i: UpdateRequest(
                    id=i,
                    task_id=TaskId("99-1"),
                    flags=TaskFlags(blocked=False, fallback=False, own_worker=False),
                )
            )
        assert plan.alive()
    finally:
        plan.close()
    assert not plan.alive()


def test_killed_coprocess_is_a_crash(tmp_path: Path) -> None:
    plan = start(tmp_path, [])
    os.killpg(plan.pid, signal.SIGKILL)
    with pytest.raises(PlanCrash):
        plan.request(lambda i: AddRequest(id=i, tasks=[task(1)]), AddReply)
    plan.kill()


def test_coprocess_runs_in_its_own_session(tmp_path: Path) -> None:
    plan = start(tmp_path, [])
    try:
        assert os.getsid(plan.pid) == plan.pid
    finally:
        plan.close()


def test_coprocess_crash_restart_no_history() -> None:
    t = [0.0]
    counter = CrashCounter(now=lambda: t[0])
    counter.record()
    t[0] = 500
    counter.record()
    assert not counter.no_history
    t[0] = 700  # the first crash left the 10 min window
    counter.record()
    assert not counter.no_history
    t[0] = 800
    counter.record()
    assert counter.no_history


def test_no_history_ends_after_a_healthy_period() -> None:
    """R4-3: --no-history is dropped after 30 min without a crash."""
    t = [0.0]
    counter = CrashCounter(now=lambda: t[0])
    for t[0] in (0.0, 10.0, 20.0):
        counter.record()
    assert counter.history_off()
    t[0] = 20.0 + 1799
    assert counter.history_off()
    t[0] = 20.0 + 1800
    assert not counter.history_off()
