"""Unit tests of the time scaling and the Slurm time/size formats."""

from __future__ import annotations

import datetime as dt

import pytest

from fake_slurm import Clock, Config, JobRule
from fake_slurm.timefmt import (
    ParseError,
    fmt_duration,
    parse_mem_mib,
    parse_sacct_time,
    parse_signal,
    parse_time_limit,
)


def test_clock_scales_durations_not_timestamps() -> None:
    clock = Clock(60.0)
    assert clock.real(60) == 1.0
    assert clock.slurm(0.5) == 30.0
    # START is the whole second, END = START + ceil(walltime / F).
    assert clock.env_times(1000.7, 1) == (1000, 1001)
    assert clock.env_times(1000.2, 0) == (1000, None)
    assert Clock(7.0).env_times(1000.0, 1) == (1000, 1009)
    with pytest.raises(ValueError, match="positive"):
        Clock(0.0)


@pytest.mark.parametrize(
    ("text", "minutes"),
    [
        ("0", 0),
        ("1", 1),
        ("90", 90),
        ("1:01", 2),
        ("0:59", 1),
        ("02:00:00", 120),
        ("2-0", 2880),
        ("2-01", 2940),
        ("1-00:30", 1470),
        ("1-00:00:30", 1441),
        ("infinite", 0),
    ],
)
def test_parse_time_limit(text: str, minutes: int) -> None:
    assert parse_time_limit(text) == minutes


@pytest.mark.parametrize("text", ["", "a", "1:2:3:4", "1-2:3:4:5", "-5"])
def test_parse_time_limit_errors(text: str) -> None:
    with pytest.raises(ParseError):
        parse_time_limit(text)


def test_parse_mem_and_signal() -> None:
    assert parse_mem_mib("4000") == 4000
    assert parse_mem_mib("4000M") == 4000
    assert parse_mem_mib("2g") == 2048
    assert parse_mem_mib("1536K") == 2
    with pytest.raises(ParseError):
        parse_mem_mib("1.5G")
    assert parse_signal("B:USR1@300") == (10, "USR1", 300, True)
    assert parse_signal("SIGTERM") == (15, "TERM", 60, False)
    assert parse_signal("R:12@5") == (12, "USR2", 5, False)
    for bad in ("USR1@-1", "USR1@x", "FOO", "999"):
        with pytest.raises(ParseError):
            parse_signal(bad)


def test_parse_sacct_time() -> None:
    now = dt.datetime(2026, 12, 1, 17, 3, 30).timestamp()
    midnight = dt.datetime(2026, 12, 1).timestamp()
    assert parse_sacct_time("now", now) == now
    assert parse_sacct_time("now-30", now) == now - 30
    assert parse_sacct_time("now-2days", now) == now - 2 * 86400
    assert parse_sacct_time("now+1hour", now) == now + 3600
    assert parse_sacct_time("today", now) == midnight
    assert parse_sacct_time("noon", now) == midnight + 12 * 3600
    assert parse_sacct_time("teatime", now) == midnight + 16 * 3600
    t = dt.datetime(2026, 12, 1, 10, 0).timestamp()
    assert parse_sacct_time("2026-12-01T10:00", now) == t
    assert parse_sacct_time("2026-12-01T10:00:00", now) == t
    assert parse_sacct_time("10:00", now) == t
    assert parse_sacct_time("10:00AM", now) == t
    assert parse_sacct_time("1201-10:00", now) == t
    assert parse_sacct_time("12/01/26-10:00", now) == t
    assert parse_sacct_time("12.01-10:00", now) == t
    assert parse_sacct_time("2026-12-01", now) == midnight
    for bad in ("bogus", "now-3fortnights", "2026-13-01", "25:00"):
        with pytest.raises(ParseError):
            parse_sacct_time(bad, now)


def test_fmt_duration() -> None:
    assert fmt_duration(0) == "00:00:00"
    assert fmt_duration(3725) == "01:02:05"
    assert fmt_duration(90061) == "1-01:01:01"
    assert fmt_duration(65, always_hours=False) == "1:05"
    assert fmt_duration(3725, always_hours=False) == "1:02:05"


def test_rules_merge_in_order() -> None:
    cfg = Config(
        job_rules=[
            JobRule(name="sls-*", pending_time=10, pending_reason="Resources"),
            JobRule(name="sls-x-*", pending_time=20),
            JobRule(name="other", final_state="FAILED"),
        ]
    )
    rule = cfg.rule_for("sls-x-1")
    assert (rule.pending_time, rule.pending_reason, rule.final_state) == (
        20,
        "Resources",
        None,
    )
    assert cfg.rule_for("sls-y").pending_time == 10
    assert cfg.rule_for("nothing").pending_time is None
    data = cfg.to_json()
    assert Config.from_json(data) == cfg
