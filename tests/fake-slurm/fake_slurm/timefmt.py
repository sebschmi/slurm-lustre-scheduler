"""Slurm time formats: --time limits, --mem sizes, sacct -S/-E, printing."""

from __future__ import annotations

import datetime as dt
import math
import re
import signal


class ParseError(ValueError):
    pass


def parse_time_limit(text: str) -> int:
    """sbatch --time: whole minutes (seconds round up), 0 = unlimited.

    Formats: minutes, minutes:seconds, hours:minutes:seconds, days-hours,
    days-hours:minutes, days-hours:minutes:seconds, UNLIMITED/infinite.
    """
    t = text.strip()
    if t.lower() in ("unlimited", "infinite", "-1"):
        return 0
    days = 0
    m = re.fullmatch(r"(\d+)-(.*)", t)
    if m:
        days = int(m.group(1))
        rest = m.group(2)
        parts = rest.split(":")
        if not 1 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
            raise ParseError(text)
        hours = int(parts[0])
        minutes = int(parts[1]) if len(parts) > 1 else 0
        seconds = int(parts[2]) if len(parts) > 2 else 0
    else:
        parts = t.split(":")
        if not 1 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
            raise ParseError(text)
        nums = [int(p) for p in parts]
        if len(nums) == 1:
            hours, minutes, seconds = 0, nums[0], 0
        elif len(nums) == 2:
            hours, minutes, seconds = 0, nums[0], nums[1]
        else:
            hours, minutes, seconds = nums
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    return math.ceil(total / 60)


_MEM_UNITS = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}


def parse_mem_mib(text: str) -> int:
    """sbatch --mem: MiB (default unit M; K, M, G, T suffixes)."""
    m = re.fullmatch(r"(\d+)([KMGTkmgt]?)[Bb]?", text.strip())
    if not m:
        raise ParseError(text)
    unit = m.group(2).upper() or "M"
    return math.ceil(int(m.group(1)) * _MEM_UNITS[unit])


def parse_signal(text: str) -> tuple[int, str, int, bool]:
    """sbatch --signal=[{R|B}:]<sig_num>[@sig_time]."""
    batch = False
    rest = text
    m = re.fullmatch(r"([RB]+):(.*)", rest)
    if m:
        batch = "B" in m.group(1)
        rest = m.group(2)
    sig_part, _, time_part = rest.partition("@")
    offset = 60
    if time_part:
        if not time_part.isdigit() or not 0 <= int(time_part) <= 65535:
            raise ParseError(text)
        offset = int(time_part)
    if sig_part.isdigit():
        num = int(sig_part)
        try:
            name = signal.Signals(num).name.removeprefix("SIG")
        except ValueError as e:
            raise ParseError(text) from e
    else:
        name = sig_part.upper().removeprefix("SIG")
        try:
            num = int(signal.Signals["SIG" + name])
        except KeyError as e:
            raise ParseError(text) from e
    return num, name, offset, batch


_UNITS = {
    "": 1,
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "hour": 3600,
    "hours": 3600,
    "day": 86400,
    "days": 86400,
    "week": 604800,
    "weeks": 604800,
}


def parse_sacct_time(text: str, now: float) -> float:
    """sacct -S/-E: a Unix time (local time zone).

    Formats (man sacct): HH:MM[:SS][AM|PM], MMDD[YY][-HH:MM[:SS]],
    MM.DD[.YY][-HH:MM[:SS]], MM/DD[/YY][-HH:MM[:SS]], YYYY-MM-DD[THH:MM[:SS]],
    today, midnight, noon, elevenses, fika, teatime,
    now[{+|-}count[seconds|minutes|hours|days|weeks]].
    """
    t = text.strip()
    today = dt.datetime.fromtimestamp(now).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    named = {
        "today": 0,
        "midnight": 0,
        "noon": 12,
        "elevenses": 11,
        "fika": 15,
        "teatime": 16,
    }
    if t.lower() in named:
        return (today + dt.timedelta(hours=named[t.lower()])).timestamp()
    m = re.fullmatch(r"now(?:([+-])(\d+)([a-z]*))?", t.lower())
    if m:
        if not m.group(1):
            return now
        unit = m.group(3)
        if unit not in _UNITS:
            raise ParseError(text)
        delta = int(m.group(2)) * _UNITS[unit]
        return now + delta if m.group(1) == "+" else now - delta
    m = re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)(?:T(\d\d):(\d\d)(?::(\d\d))?)?", t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4) or 0)
        mm = int(m.group(5) or 0)
        ss = int(m.group(6) or 0)
        return _local(y, mo, d, hh, mm, ss, text)
    m = re.fullmatch(r"(\d\d?):(\d\d)(?::(\d\d))?\s*([AaPp][Mm])?", t)
    if m:
        hh = int(m.group(1))
        if m.group(4):
            hh = hh % 12 + (12 if m.group(4).lower() == "pm" else 0)
        mm, ss = int(m.group(2)), int(m.group(3) or 0)
        return _local(today.year, today.month, today.day, hh, mm, ss, text)
    m = re.fullmatch(
        r"(\d\d)[./]?(\d\d)(?:[./]?(\d\d))?(?:-(\d\d):(\d\d)(?::(\d\d))?)?", t
    )
    if m:
        mo, d = int(m.group(1)), int(m.group(2))
        y = 2000 + int(m.group(3)) if m.group(3) else today.year
        hh = int(m.group(4) or 0)
        mm = int(m.group(5) or 0)
        ss = int(m.group(6) or 0)
        return _local(y, mo, d, hh, mm, ss, text)
    raise ParseError(text)


def _local(y: int, mo: int, d: int, hh: int, mm: int, ss: int, text: str) -> float:
    try:
        return dt.datetime(y, mo, d, hh, mm, ss).timestamp()
    except ValueError as e:
        raise ParseError(text) from e


def fmt_timestamp(t: float | None, missing: str = "Unknown") -> str:
    if t is None:
        return missing
    return dt.datetime.fromtimestamp(int(t)).strftime("%Y-%m-%dT%H:%M:%S")


def fmt_duration(seconds: float, *, always_hours: bool = True) -> str:
    """Elapsed/Timelimit style: [D-]HH:MM:SS (squeue %M: [D-][H:]M:SS)."""
    total = max(0, int(seconds))
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"
    if always_hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
