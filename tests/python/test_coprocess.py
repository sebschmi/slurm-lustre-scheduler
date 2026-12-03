"""The plan --serve co-process from the plugin's side (plan §1.2, §3.5)."""

from __future__ import annotations

import os
import shutil
import signal
import sys
import time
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


def _fake_plan(tmp_path: Path, body: str) -> Path:
    """An executable that stands in for the binary: ``body`` is Python run
    as ``<it> plan --serve``."""
    script = tmp_path / "fake-plan"
    script.write_text(f"#!{sys.executable}\nimport sys, time\n{body}\n")
    script.chmod(0o755)
    return script


def test_large_reply_is_read_linearly_and_progress_restarts_the_timeout(
    tmp_path: Path,
) -> None:
    """P10: a reply of ~10^2 MB (10^5-10^6 predictions) arrives in many
    chunks, and the timeout counts from the last chunk, so a slow but
    progressing reply is no crash. (At 40 MB the quadratic reader of
    before would pass too; the reader is linear by construction: a
    bytearray grown in place, only new bytes searched.)"""
    body = (
        "out = sys.stdout.buffer\n"
        "for _ in range(40):\n"
        "    out.write(b'x' * (1 << 20)); out.flush(); time.sleep(0.05)\n"
        "out.write(b'\\n'); out.flush(); time.sleep(5)\n"
    )
    plan = PlanProcess(
        _fake_plan(tmp_path, body), no_history=True, log=lambda _: None, timeout=1.0
    )
    try:
        start = time.monotonic()
        line = plan._read_line()
        assert len(line) == 40 << 20
        assert time.monotonic() - start < 30
    finally:
        plan.kill()


def test_no_progress_is_a_crash(tmp_path: Path) -> None:
    body = "sys.stdout.buffer.write(b'partial'); sys.stdout.flush(); time.sleep(30)"
    plan = PlanProcess(
        _fake_plan(tmp_path, body), no_history=True, log=lambda _: None, timeout=0.5
    )
    try:
        with pytest.raises(PlanCrash, match=r"no reply|bytes of its reply"):
            plan._read_line()
    finally:
        plan.kill()


def test_a_trickling_reply_has_an_overall_bound(tmp_path: Path) -> None:
    """Review P10R3-4, P10R4-4: a reply that only trickles in (less than
    REPLY_MIN_BYTES per reply timeout) is a crash; stderr at EOF is not
    selected again (no busy loop)."""
    body = (
        "sys.stderr.close()\n"
        "while True:\n"
        "    sys.stdout.buffer.write(b'x'); sys.stdout.flush(); time.sleep(0.05)\n"
    )
    plan = PlanProcess(
        _fake_plan(tmp_path, body), no_history=True, log=lambda _: None, timeout=0.2
    )
    try:
        start = time.monotonic()
        cpu = time.process_time()
        with pytest.raises(PlanCrash, match="bytes of its reply"):
            plan._read_line()
        elapsed = time.monotonic() - start
        assert elapsed < 2
        # Waiting in select, not spinning on the closed stderr.
        assert time.process_time() - cpu < elapsed / 2
    finally:
        plan.kill()


def test_a_starved_reader_is_not_taken_for_a_hung_coprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review P10R4-4, P10R5-4: inside ``_read_line`` the reader is starved
    (the clock jumps by many reply timeouts between two of its steps, as
    when the GIL or a long scheduler pass keeps it off the CPU) while the
    co-process has written its reply: the reply is read, not taken for a
    hang. (A reader that checks its deadline before reading fails here.)"""
    from types import SimpleNamespace

    from snakemake_executor_plugin_slurm_lustre import coprocess

    body = (
        "out = sys.stdout.buffer\n"
        "out.write(b'y' * (1 << 22) + b'\\n'); out.flush(); time.sleep(5)\n"
    )
    plan = PlanProcess(
        _fake_plan(tmp_path, body), no_history=True, log=lambda _: None, timeout=1.0
    )
    try:
        time.sleep(0.5)  # the reply (or its first 64 KiB) is in the pipe
        calls = {"n": 0}

        def monotonic() -> float:
            calls["n"] += 1
            # Starved after the first look at the clock.
            return time.monotonic() + (0.0 if calls["n"] == 1 else 100.0)

        monkeypatch.setattr(coprocess, "time", SimpleNamespace(monotonic=monotonic))
        assert len(plan._read_line()) == 1 << 22
    finally:
        plan.kill()
