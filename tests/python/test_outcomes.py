"""Collection outcome mapping and escalation (plan §3.4, §5.4)."""

import pytest

from snakemake_executor_plugin_slurm_lustre.formats import (
    MIB,
    ManifestFinished,
    ManifestInterrupted,
    ManifestNotStarted,
    ManifestStarted,
    TaskId,
)
from snakemake_executor_plugin_slurm_lustre.outcomes import (
    Action,
    Caps,
    Decision,
    Escalation,
    EscalationError,
    TaskCounters,
    TaskLimits,
    decide,
    limit_bytes,
)

T = TaskId("1-1")
CAPS = Caps(
    time_cap_s=40995.0, mem_cap_bytes=(500 << 30) - (19 << 30), max_limit_retries=5
)
LIMITS = TaskLimits(time_limit_s=100.0, mem_limit_bytes=1024 * MIB)


def finished(outcome: str, **kw: object) -> ManifestFinished:
    fields: dict[str, object] = {
        "task_id": T,
        "at": 10.0,
        "started_at": 5.0,
        "outcome": outcome,
        "wall_s": 5.0,
        "cpu_s": 1.0,
        "peak_rss_bytes": 100 * MIB,
        "overhead_s": 0.01,
        "stdout_extents": [],
        "stderr_extents": [],
        "output_complete": True,
    }
    if outcome == "ok":
        fields["exit_code"] = 0
    fields.update(kw)
    return ManifestFinished(**fields)  # type: ignore[arg-type]


def run(
    line: object, counters: TaskCounters | None = None, esc: Escalation | None = None
) -> Decision:
    return decide(
        line,  # type: ignore[arg-type]
        LIMITS,
        counters or TaskCounters(),
        esc or Escalation(),
        CAPS,
        3,
    )


def test_collection_outcome_mapping() -> None:
    d = run(finished("ok"))
    assert d.action is Action.SUCCESS
    assert d.history == "ok"
    d = run(finished("error", exit_code=2))
    assert d.action is Action.ERROR
    assert d.history == "error"
    assert d.failed_output
    assert "exit code 2" in d.message
    assert run(finished("error_sigkill", signal=9)).action is Action.ERROR
    # Not started: re-held, unchanged, no record.
    d = run(ManifestNotStarted(task_id=T, at=1.0, reason="walltime"))
    assert d.action is Action.REHOLD
    assert d.history is None
    assert d.escalated is None


def test_outcome_from_manifest_not_sacct() -> None:
    # The decision depends on the manifest line only (sacct is diagnostics).
    assert run(finished("ok")).action is Action.SUCCESS


def test_limit_hit_rehold_with_that_limit_doubled() -> None:
    esc = Escalation()
    d = run(finished("time_limit", exit_code=None, signal=15, wall_s=100.0), esc=esc)
    assert d.action is Action.REHOLD
    assert d.history == "time_limit"
    assert d.limit_hit == "time"
    assert esc.limits.time_limit_s == 200.0
    assert esc.limits.time_exceeded_s == 100.0
    assert esc.limits.mem_limit_bytes is None
    d = run(finished("mem_limit", signal=9, peak_rss_bytes=1500 * MIB), esc=esc)
    assert d.action is Action.REHOLD
    assert esc.limits.mem_limit_bytes == 3000 * MIB
    assert esc.limits.time_limit_s == 200.0
    assert esc.retries == 2


def test_escalation_matches_rust() -> None:
    # sls_predict::limits tests: 1e9 limit, 1.5e9 peak -> 3e9 up to whole MiB.
    esc = Escalation()
    esc.on_limit_hit("mem", 1e9, 1.5e9, CAPS)
    assert esc.limits.mem_limit_bytes == 2862 << 20
    assert limit_bytes(3 * MIB + 0.4, 1 << 40) == 3 * MIB
    assert limit_bytes(0, 1 << 40) == MIB


def test_hit_at_cap_and_too_many_retries_are_errors() -> None:
    esc = Escalation()
    with pytest.raises(EscalationError, match="cap"):
        esc.on_limit_hit("time", CAPS.time_cap_s, CAPS.time_cap_s, CAPS)
    esc = Escalation()
    limit = 60.0
    for _ in range(CAPS.max_limit_retries):
        esc.on_limit_hit("time", limit, limit, CAPS)
        assert esc.limits.time_limit_s is not None
        limit = esc.limits.time_limit_s
    with pytest.raises(EscalationError, match="max_limit_retries"):
        esc.on_limit_hit("time", limit, limit, CAPS)
    d = run(
        finished("time_limit", signal=9, wall_s=CAPS.time_cap_s),
        esc=Escalation(),
    )
    assert d.action is Action.REHOLD  # 100 s limit: not at the cap
    big = TaskLimits(time_limit_s=CAPS.time_cap_s, mem_limit_bytes=MIB)
    d = decide(
        finished("time_limit", signal=9, wall_s=CAPS.time_cap_s),
        big,
        TaskCounters(),
        Escalation(),
        CAPS,
        3,
    )
    assert d.action is Action.ERROR
    assert "task time cap" in d.message


def test_oom_killed_escalates_after_two_kernel_kills() -> None:
    counters, esc = TaskCounters(), Escalation()
    # Peak below its own limit: still a record (A4; the reader takes its
    # memory as uninformative, N2), no escalation.
    d = run(finished("oom_killed", signal=9, peak_rss_bytes=10 * MIB), counters, esc)
    assert d.action is Action.REHOLD
    assert d.history == "oom_killed"
    assert d.escalated is None
    d = run(finished("oom_killed", signal=9, peak_rss_bytes=2048 * MIB), counters, esc)
    assert d.action is Action.REHOLD
    assert d.history == "oom_killed"
    assert esc.limits.mem_limit_bytes == 4096 * MIB


def test_peak_is_the_larger_of_sampled_and_maxrss() -> None:
    """A2: a task shorter than a watchdog tick has a sampled peak of 0."""
    esc = Escalation()
    line = finished("mem_limit", signal=9, peak_rss_bytes=0, maxrss_bytes=1500 * MIB)
    run(line, esc=esc)
    assert esc.limits.mem_limit_bytes == 3000 * MIB


def test_interruptions_own_worker_then_error() -> None:
    counters = TaskCounters()
    line = ManifestInterrupted(
        task_id=T,
        at=2.0,
        started_at=1.0,
        wall_s=1.0,
        cpu_s=0.5,
        peak_rss_bytes=1,
        overhead_s=0.0,
        stdout_extents=[],
        stderr_extents=[],
        output_complete=False,
    )
    d = run(line, counters)
    assert d.action is Action.REHOLD
    assert d.history == "interrupted"
    assert not d.own_worker
    d = run(line, counters)
    assert d.own_worker
    d = run(line, counters)
    assert d.action is Action.ERROR
    assert "max_interruptions" in d.message


def test_missing_and_torn_lines_count_as_interrupted() -> None:
    counters = TaskCounters()
    d = run(None, counters)
    assert d.action is Action.REHOLD
    assert d.history is None
    d = run(ManifestStarted(task_id=T, at=1.0, pid=5), counters)
    assert d.action is Action.REHOLD
    assert counters.interruptions == 2
    # A finished line with outcome interrupted (2-s window rule) too.
    d = run(finished("interrupted", exit_code=1), counters)
    assert d.action is Action.ERROR


def test_memory_hit_at_the_cap_names_the_cap_source() -> None:
    caps = Caps(
        time_cap_s=CAPS.time_cap_s,
        mem_cap_bytes=11424 * MIB,
        max_limit_retries=5,
        mem_cap_source="RealMemory 16000 MiB of the largest node with "
        "constraint 'ukko&c' in partition turso (sinfo)",
    )
    esc = Escalation()
    with pytest.raises(EscalationError) as e:
        esc.on_limit_hit("mem", 11424 * MIB, 11424 * MIB, caps)
    message = str(e.value)
    assert "11424 MiB" in message
    assert "RealMemory 16000 MiB" in message
    assert "'ukko&c'" in message
    assert "never moves to other nodes" in message
    # Below the cap: escalated up to it.
    esc = Escalation()
    esc.on_limit_hit("mem", 8000 * MIB, 8000 * MIB, caps)
    assert esc.limits.mem_limit_bytes == 11424 * MIB
