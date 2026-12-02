"""Compaction claims (listed mode) under interleavings: review P7R8-1,
P7R8-2 (PR #27). Every link/read/list/unlink of the claim code is a
scheduling point in the randomized test (SLS_R8_SEEDS=n runs more
schedules)."""

from __future__ import annotations

import os
import random
import threading
from pathlib import Path
from typing import Any

import pytest

from snakemake_executor_plugin_slurm_lustre import recovery
from snakemake_executor_plugin_slurm_lustre.formats import RunId, to_canonical
from snakemake_executor_plugin_slurm_lustre.recovery import acquire_claim, release_claim
from test_recovery import claim_of


def _claim(i: int) -> Any:
    # pid 1 with ticks 1: never "ours"; liveness is decided by `alive` below.
    return claim_of(str(RunId.from_parts(1_800_000_000, i)), 1)


def _write(path: Path, claim: Any) -> None:
    path.write_text(to_canonical(claim) + "\n")


def test_review_r8_1_released_deleter_leaves_gap_one_holder(tmp_path: Path) -> None:
    """P7R8-1: stale claims at 1 and 2. B reads the stale claim at 1 and
    moves on (paused before trying 2). C takes 3, deletes the stale 1 and 2,
    compacts and releases. A takes the free 1; its listing sees nothing
    live above it: A holds. B links the free 2; its listing sees A's live
    claim at 1, BELOW 2, and yields (it used to hold as well)."""
    base = tmp_path / ".compacting"
    _write(Path(f"{base}.1"), _claim(1))
    _write(Path(f"{base}.2"), _claim(2))
    a, b, c = _claim(10), _claim(11), _claim(12)
    live = {str(x.claimant) for x in (a, b, c)}

    def alive(x: Any) -> bool:
        return str(x.claimant) in live

    got: dict[str, Any] = {}
    real_link = recovery._link

    def link(tmp: Path, path: Path) -> bool:
        if (
            tmp.name.endswith(str(b.claimant))
            and path.name.endswith(".2")
            and "c" not in got
        ):
            # B is about to try 2 (it has judged 1 stale): C, then A, run.
            got["c"] = acquire_claim(base, c, alive, listed=True)
            assert got["c"] == Path(f"{base}.3")
            assert not Path(f"{base}.1").exists()
            assert not Path(f"{base}.2").exists()
            release_claim(got["c"])  # C done
            got["a"] = acquire_claim(base, a, alive, listed=True)
        return real_link(tmp, path)

    mp = pytest.MonkeyPatch()
    mp.setattr(recovery, "_link", link)
    try:
        got["b"] = acquire_claim(base, b, alive, listed=True)
    finally:
        mp.undo()
    assert got["a"] == Path(f"{base}.1")
    assert got["b"] is None  # one holder of the rule
    assert not Path(f"{base}.2").exists()


# ---------------------------------------------------------------------------
# Randomized interleavings of the real code (every link/read/list/unlink is a
# scheduling point; the scheduler picks the next thread at random).


class Sched:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.cv = threading.Condition()
        self.waiting: dict[int, str] = {}
        self.granted: int | None = None
        self.running: set[int] = set()
        self.local = threading.local()

    def point(self, what: str) -> None:
        me = getattr(self.local, "id", None)
        if me is None:
            return
        with self.cv:
            self.waiting[me] = what
            self.cv.notify_all()
            self.cv.wait_for(lambda: self.granted == me)
            self.granted = None
            del self.waiting[me]

    def run(self, bodies: list[Any]) -> None:
        threads = []
        for i, body in enumerate(bodies):

            def target(i: int = i, body: Any = body) -> None:
                self.local.id = i
                try:
                    self.point("start")
                    body()
                finally:
                    with self.cv:
                        self.running.discard(i)
                        self.cv.notify_all()

            self.running.add(i)
            t = threading.Thread(target=target, daemon=True)
            threads.append(t)
            t.start()
        while True:
            with self.cv:
                self.cv.wait_for(
                    lambda: self.granted is None and set(self.waiting) == self.running,
                    timeout=10,
                )
                if not self.running:
                    break
                assert set(self.waiting) == self.running, "scheduler stuck"
                self.granted = self.rng.choice(sorted(self.waiting))
                self.cv.notify_all()
        for t in threads:
            t.join()


def _one_schedule(tmp_path: Path, seed: int) -> list[str]:  # noqa: PLR0915
    rng = random.Random(seed)
    d = tmp_path / str(seed)
    d.mkdir()
    base = d / ".compacting"
    # Stale claims at random numbers, with gaps.
    for n in range(1, 7):
        if rng.random() < 0.5:
            _write(Path(f"{base}.{n}"), _claim(100 + n))
    live: set[str] = set()
    holders: set[int] = set()
    errors: list[str] = []
    sched = Sched(rng)
    claims = [_claim(i) for i in range(3)]
    for c in claims:
        live.add(str(c.claimant))

    real_link, real_read, real_numbers = (
        recovery._link,
        recovery.read_claim,
        recovery._claim_numbers,
    )
    real_unlink = os.unlink

    def link(tmp: Path, path: Path) -> bool:
        sched.point("link")
        return real_link(tmp, path)

    def read(path: Path) -> Any:
        sched.point("read")
        return real_read(path)

    def numbers(b: Path) -> list[int]:
        sched.point("list")
        return real_numbers(b)

    def unlink(path: Any, *a: Any, **k: Any) -> None:
        me = getattr(sched.local, "id", None)
        p = Path(path)
        if me is not None and p.parent == d and not p.name.startswith("."):
            sched.point("unlink")
            cur = real_read(p)
            if (
                cur is not None
                and cur != "missing"
                and str(cur.claimant) in live
                and str(cur.claimant) != str(claims[me].claimant)
            ):
                errors.append(
                    f"claimant {me} deleted live claim {p.name} of {cur.claimant}"
                )
        real_unlink(path, *a, **k)

    def body(i: int) -> Any:
        def run() -> None:
            for _attempt in range(rng.randint(1, 3)):
                got = acquire_claim(base, claims[i], alive, listed=True)
                if got is None:
                    sched.point("retry")
                    continue
                if holders:
                    errors.append(
                        f"claimant {i} holds {got.name} while {sorted(holders)} hold"
                    )
                holders.add(i)
                for _ in range(rng.randint(0, 3)):
                    sched.point("work")
                holders.discard(i)
                if rng.random() < 0.2:
                    live.discard(str(claims[i].claimant))  # crash: stale claim
                    return
                release_claim(got)
            live.discard(str(claims[i].claimant))

        return run

    def alive(x: Any) -> bool:
        return str(x.claimant) in live

    mp = pytest.MonkeyPatch()
    mp.setattr(recovery, "_link", link)
    mp.setattr(recovery, "read_claim", read)
    mp.setattr(recovery, "_claim_numbers", numbers)
    mp.setattr(os, "unlink", unlink)
    try:
        sched.run([body(i) for i in range(len(claims))])
    finally:
        mp.undo()
    # Liveness: with nobody else live, a newcomer gets the claim.
    late = _claim(50)
    live.add(str(late.claimant))
    if acquire_claim(base, late, alive, listed=True) is None:
        errors.append("a lone newcomer cannot claim")
    return [f"seed {seed}: {e}" for e in errors]


def test_review_r8_1_random_interleavings(tmp_path: Path) -> None:
    seeds = int(os.environ.get("SLS_R8_SEEDS", "100"))
    errors: list[str] = []
    for seed in range(seeds):
        errors += _one_schedule(tmp_path, seed)
    assert not errors, f"{len(errors)} violations, e.g. {errors[:5]}"


def test_review_r8_2_old_unreadable_claim_above_a_gap_is_stale(tmp_path: Path) -> None:
    """P7R8-2: a stale claim at 1 and an old unreadable claim at 2. The
    first compactor skips both, takes 3 and deletes both. A later compactor
    alone takes 1 (it used to see the unreadable claim above it and yield
    forever, silently)."""
    base = tmp_path / ".compacting"
    _write(Path(f"{base}.1"), _claim(1))
    Path(f"{base}.2").write_text("garbage\n")
    os.utime(Path(f"{base}.2"), (0, 0))
    live: set[str] = set()

    def alive(x: Any) -> bool:
        return str(x.claimant) in live

    first = _claim(10)
    live.add(str(first.claimant))
    assert acquire_claim(base, first, alive, listed=True) == Path(f"{base}.3")
    assert not Path(f"{base}.1").exists()
    assert not Path(f"{base}.2").exists()
    release_claim(Path(f"{base}.3"))
    live.clear()
    for i in range(11, 16):
        c = _claim(i)
        live.add(str(c.claimant))
        got = acquire_claim(base, c, alive, listed=True)
        assert got == Path(f"{base}.1")
        release_claim(got)
        live.clear()


def test_review_r8_2_old_unreadable_claim_below_is_stale(tmp_path: Path) -> None:
    """An old unreadable claim below ours does not make us yield; a young
    one does (its writer may still be finishing it)."""
    base = tmp_path / ".compacting"
    Path(f"{base}.1").write_text("garbage\n")
    os.utime(Path(f"{base}.1"), (0, 0))
    c = _claim(10)
    got = acquire_claim(base, c, lambda x: x.claimant == c.claimant, listed=True)
    assert got == Path(f"{base}.2")
    assert not Path(f"{base}.1").exists()
    release_claim(got)
    # A young unreadable claim appearing below ours after we linked: yield.
    real_link = recovery._link

    def link(tmp: Path, path: Path) -> bool:
        ok = real_link(tmp, path)
        if ok and path.name.endswith(".2"):
            Path(f"{base}.1").write_text("garbage\n")
        return ok

    Path(f"{base}.1").write_text(to_canonical(_claim(1)) + "\n")  # stale
    mp = pytest.MonkeyPatch()
    mp.setattr(recovery, "_link", link)
    try:
        got = acquire_claim(base, c, lambda x: x.claimant == c.claimant, listed=True)
    finally:
        mp.undo()
    assert got is None
    assert not Path(f"{base}.2").exists()
