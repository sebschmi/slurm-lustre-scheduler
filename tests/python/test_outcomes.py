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
    declared_limits,
    limit_bytes,
)
from snakemake_executor_plugin_slurm_lustre.settings import ExecutorSettings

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
    assert (esc.time_retries, esc.mem_retries) == (1, 1)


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
    with pytest.raises(EscalationError, match="too many time limit retries"):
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


def test_oom_killed_doubles_memory_at_once() -> None:
    """A kernel OOM kill is a memory hit (Sebastian, 2026-12-10)."""
    counters, esc = TaskCounters(), Escalation()
    # Peak below its own limit: still a record (A4; the reader takes its
    # memory as uninformative, N2), and the limit is doubled.
    d = run(finished("oom_killed", signal=9, peak_rss_bytes=10 * MIB), counters, esc)
    assert d.action is Action.REHOLD
    assert d.history == "oom_killed"
    assert d.limit_hit == "mem"
    assert esc.limits.mem_limit_bytes == 2048 * MIB
    d = run(finished("oom_killed", signal=9, peak_rss_bytes=2048 * MIB), counters, esc)
    assert d.action is Action.REHOLD
    assert esc.limits.mem_limit_bytes == 4096 * MIB
    assert (esc.time_retries, esc.mem_retries) == (0, 2)
    assert counters.oom_kills == 2


def test_time_and_memory_hits_have_separate_budgets() -> None:
    caps = Caps(time_cap_s=CAPS.time_cap_s, mem_cap_bytes=1 << 40, max_limit_retries=2)
    esc = Escalation()
    esc.on_limit_hit("time", 1.0, 1.0, caps)
    esc.on_limit_hit("time", 2.0, 2.0, caps)
    with pytest.raises(EscalationError, match="too many time limit retries"):
        esc.on_limit_hit("time", 4.0, 4.0, caps)
    esc.on_limit_hit("mem", MIB, MIB, caps)
    esc.on_limit_hit("mem", 2 * MIB, 2 * MIB, caps)
    with pytest.raises(EscalationError, match="too many memory limit retries"):
        esc.on_limit_hit("mem", 4 * MIB, 4 * MIB, caps)
    assert esc.retries == 4


def test_pilot_s7_job_4542_succeeds_by_default() -> None:
    """Pilot S7, job 4542 (tsalign seed 629, peak 9.8 GB, declared mem_mb
    400000): memory hits 256 -> 727 -> 1804 -> 3632 -> 7309 MiB, a time hit
    at the 60 s floor, then kernel OOM kills at the worker's ~8 GB. With 5
    retries shared by time and memory and kernel kills escalated only from
    the second one, the run was an error and ended the run (no
    --keep-going). Now each kernel kill doubles memory and the time hit does
    not use up the memory budget."""
    default = ExecutorSettings()
    caps = Caps(
        time_cap_s=CAPS.time_cap_s,
        mem_cap_bytes=(default.max_worker_mem_gib << 30) - (19 << 30),
        max_limit_retries=default.max_limit_retries,
    )
    need_mem, need_s = 9.8e9, 90.0
    declared = TaskLimits(time_limit_s=3600.0, mem_limit_bytes=400000 * MIB)
    # The logged attempts 1-4 (memory hits; peaks = half the next limit)
    # and 5 (time hit at 60 s with 7309 MiB).
    scripted: list[ManifestFinished] = [
        finished("mem_limit", signal=9, wall_s=20.0, peak_rss_bytes=int(p * MIB))
        for p in (363.5, 902.0, 1816.0, 3654.5)
    ]
    scripted.append(
        finished("time_limit", signal=15, wall_s=61.0, peak_rss_bytes=6000 * MIB)
    )
    limits = TaskLimits(time_limit_s=60.0, mem_limit_bytes=256 * MIB)
    counters, esc = TaskCounters(), Escalation()
    seen = []
    for attempt in range(1, 20):
        seen.append((limits.mem_limit_bytes // MIB, limits.time_limit_s))
        if attempt <= len(scripted):
            line = scripted[attempt - 1]
        elif limits.mem_limit_bytes >= need_mem and limits.time_limit_s >= need_s:
            line = finished("ok", wall_s=need_s, peak_rss_bytes=int(need_mem))
        else:
            # The kernel kills it at the worker's --mem (limit + overhead).
            line = finished(
                "oom_killed",
                signal=9,
                wall_s=79.0,
                peak_rss_bytes=limits.mem_limit_bytes + 734 * MIB,
            )
        d = decide(line, limits, counters, esc, caps, 3, declared)
        if d.action is not Action.REHOLD:
            break
        # The retry: the escalated limits, never below this attempt's.
        esc.keep_at_least(limits)
        assert esc.limits.time_limit_s is not None
        assert esc.limits.mem_limit_bytes is not None
        limits = TaskLimits(esc.limits.time_limit_s, esc.limits.mem_limit_bytes)
    assert d.action is Action.SUCCESS, d.message
    assert seen == [
        (256, 60.0),
        (727, 60.0),
        (1804, 60.0),
        (3632, 60.0),
        (7309, 60.0),
        (7309, 122.0),
        (16086, 122.0),
    ]
    # Doubling only: far below the declared 400000 MB.
    assert (esc.time_retries, esc.mem_retries) == (1, 5)
    assert (esc.time_retries_above, esc.mem_retries_above) == (0, 0)


def test_hits_below_the_declared_value_are_not_limited() -> None:
    """Sebastian, 2026-12-10: below the declared value, retries are not
    limited, even with max_limit_retries set; each hit doubles the limit,
    so there are at most log2(declared / first) + 1 of them."""
    caps = Caps(time_cap_s=CAPS.time_cap_s, mem_cap_bytes=1 << 40, max_limit_retries=1)
    declared = 64 * 1024.0 * MIB  # 64 GiB
    esc = Escalation()
    limit = 1.0 * MIB
    while limit < declared:
        esc.on_limit_hit("mem", limit, limit, caps, declared)
        assert esc.limits.mem_limit_bytes is not None
        assert esc.limits.mem_limit_bytes >= 2 * limit
        limit = float(esc.limits.mem_limit_bytes)
    assert (esc.mem_retries, esc.mem_retries_above) == (16, 0)
    # At the declared value: the optional limit (1) applies.
    esc.on_limit_hit("mem", limit, limit, caps, declared)
    with pytest.raises(EscalationError, match="at or above the declared memory"):
        esc.on_limit_hit("mem", 2 * limit, 2 * limit, caps, declared)
    assert (esc.mem_retries, esc.mem_retries_above) == (17, 1)


def test_unlimited_by_default_doubles_past_the_declared_value_to_the_cap() -> None:
    """The default (0) does not limit hits above the declared value either:
    memory doubles past it, is clamped to the node memory cap, and a hit at
    the cap is an error (no endless loop)."""
    default = ExecutorSettings()
    assert default.max_limit_retries == 0
    caps = Caps(
        time_cap_s=CAPS.time_cap_s,
        mem_cap_bytes=11424 * MIB,
        max_limit_retries=default.max_limit_retries,
        mem_cap_source="RealMemory 16000 MiB of the largest node (sinfo)",
    )
    declared = TaskLimits(time_limit_s=60.0, mem_limit_bytes=1000 * MIB)
    limits = TaskLimits(time_limit_s=60.0, mem_limit_bytes=256 * MIB)
    counters, esc = TaskCounters(), Escalation()
    seen = []
    for _ in range(64):
        seen.append(limits.mem_limit_bytes // MIB)
        line = finished("mem_limit", signal=9, peak_rss_bytes=limits.mem_limit_bytes)
        d = decide(line, limits, counters, esc, caps, 3, declared)
        if d.action is not Action.REHOLD:
            break
        assert esc.limits.mem_limit_bytes is not None
        limits = TaskLimits(60.0, esc.limits.mem_limit_bytes)
    assert d.action is Action.ERROR
    assert "hit at the cap (11424 MiB" in d.message
    assert seen == [256, 512, 1024, 2048, 4096, 8192, 11424]
    assert esc.mem_retries_above == 4  # 1024 ... 8192: above 1000 MiB
    # Time likewise ends at the task time cap.
    esc = Escalation()
    limit = 60.0
    while limit < caps.time_cap_s:
        esc.on_limit_hit("time", limit, limit, caps, 60.0)
        assert esc.limits.time_limit_s is not None
        assert esc.limits.time_limit_s > limit
        limit = esc.limits.time_limit_s
    assert limit == caps.time_cap_s
    with pytest.raises(EscalationError, match="task time cap"):
        esc.on_limit_hit("time", limit, limit, caps, 60.0)


def test_declared_limits_fall_back_to_the_cold_start_values() -> None:
    from snakemake_executor_plugin_slurm_lustre.formats import ColdStartResources

    d = declared_limits(ColdStartResources(), 3600.0, 1000 * MIB)
    assert d == TaskLimits(3600.0, 1000 * MIB)
    d = declared_limits(
        ColdStartResources(runtime_s=120.0, mem_bytes=400000 * MIB), 3600.0, MIB
    )
    assert d == TaskLimits(120.0, 400000 * MIB)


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
