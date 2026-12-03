"""Compaction claims (listed mode): reviews P7R8-1, P7R8-2, P7R9-1 to
P7R9-4 (PR #27). In the randomized test every link, read, listing and
claim unlink of the claim code is a scheduling point (SLS_R8_SEEDS=n runs
more schedules)."""

from __future__ import annotations

import os
import random
import threading
from pathlib import Path
from typing import Any

import pytest

from snakemake_executor_plugin_slurm_lustre import recovery
from snakemake_executor_plugin_slurm_lustre.formats import RunId, to_canonical
from snakemake_executor_plugin_slurm_lustre.recovery import (
    ClaimFile,
    acquire_claim,
    release_claim,
)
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

    def released(x: Any) -> bool:
        return not alive(x)

    got: dict[str, Any] = {}
    real_link = recovery._link

    def link(tmp: Path, path: Path) -> bool:
        if (
            tmp.name.endswith(str(b.claimant))
            and path.name.endswith(".2")
            and "c" not in got
        ):
            # B is about to try 2 (it has judged 1 stale): C, then A, run.
            got["c"] = acquire_claim(base, c, alive, listed=True, released=released)
            assert got["c"] == Path(f"{base}.3")
            assert not Path(f"{base}.1").exists()
            assert not Path(f"{base}.2").exists()
            release_claim(got["c"])  # C done
            got["a"] = acquire_claim(base, a, alive, listed=True, released=released)
        return real_link(tmp, path)

    mp = pytest.MonkeyPatch()
    mp.setattr(recovery, "_link", link)
    try:
        got["b"] = acquire_claim(base, b, alive, listed=True, released=released)
    finally:
        mp.undo()
    assert got["a"] == Path(f"{base}.1")
    assert got["b"] is None  # one holder of the rule
    assert not Path(f"{base}.2").exists()


# ---------------------------------------------------------------------------
# Randomized interleavings of the real code: every link, read, listing and
# claim unlink is a scheduling point; the scheduler picks the next thread at
# random. A claim is live while the process it names lives; its run may
# outlive it (the compaction child exited, the parent has not released the
# claim yet) and may still release it by name (review P7R9-1).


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
    # Stale claims of dead runs at random numbers, with gaps.
    for n in range(1, 7):
        if rng.random() < 0.4:
            _write(Path(f"{base}.{n}"), _claim(100 + n))
    claims = [_claim(i) for i in range(4)]
    live = {str(c.claimant) for c in claims}  # the process the claim names
    runs = set(live)  # runs that may still release their claim by name
    holders: set[int] = set()
    errors: list[str] = []
    sched = Sched(rng)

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
        if me is not None and p.parent == d and ".tmp." not in p.name:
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

    def alive(x: Any) -> bool:
        return str(x.claimant) in live

    def released(x: Any) -> bool:
        return str(x.claimant) not in runs

    def body(i: int) -> Any:
        me = str(claims[i].claimant)

        def run() -> None:
            for _ in range(rng.randint(0, 6)):
                sched.point("delay")
            for _attempt in range(rng.randint(1, 3)):
                got = acquire_claim(
                    base, claims[i], alive, listed=True, released=released
                )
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
                fate = rng.random()
                if fate < 0.15:
                    live.discard(me)  # crash: a stale claim of a dead run
                    runs.discard(me)
                    return
                if fate < 0.6:
                    live.discard(me)  # the child exited; the parent stalls
                    for _ in range(rng.randint(0, 12)):
                        sched.point("parent stalled")
                release_claim(got)
                live.add(me)  # the next attempt names a live process
            live.discard(me)
            runs.discard(me)

        return run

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
    if acquire_claim(base, late, alive, listed=True, released=released) is None:
        errors.append("a lone newcomer cannot claim")
    return [f"seed {seed}: {e}" for e in errors]


def test_review_r8_1_r9_1_random_interleavings(tmp_path: Path) -> None:
    """No two holders, no live claim deleted (also by a late release), and
    a lone newcomer can claim."""
    seeds = int(os.environ.get("SLS_R8_SEEDS", "100"))
    errors: list[str] = []
    for seed in range(seeds):
        errors += _one_schedule(tmp_path, seed)
    assert not errors, f"{len(errors)} violations, e.g. {errors[:5]}"


def test_review_r8_2_old_unreadable_claim_above_a_gap_is_skipped(
    tmp_path: Path,
) -> None:
    """P7R8-2: a stale claim at 1 and an old unreadable claim at 2. The
    first compactor skips both, takes 3 and deletes the stale 1 (the
    unreadable 2 stays: review P7R9-3). A later compactor alone takes 1 (it
    used to see the unreadable claim above it and yield forever,
    silently)."""
    base = tmp_path / ".compacting"
    _write(Path(f"{base}.1"), _claim(1))
    Path(f"{base}.2").write_text("garbage\n")
    os.utime(Path(f"{base}.2"), (0, 0))
    live: set[str] = set()

    def alive(x: Any) -> bool:
        return str(x.claimant) in live

    def released(x: Any) -> bool:
        return not alive(x)

    first = _claim(10)
    live.add(str(first.claimant))
    got = acquire_claim(base, first, alive, listed=True, released=released)
    assert got == Path(f"{base}.3")
    assert not Path(f"{base}.1").exists()
    assert Path(f"{base}.2").exists()
    release_claim(got)
    live.clear()
    for i in range(11, 16):
        c = _claim(i)
        live.add(str(c.claimant))
        got = acquire_claim(base, c, alive, listed=True, released=released)
        assert got == Path(f"{base}.1")
        release_claim(got)
        live.clear()


def test_review_r8_2_unreadable_claim_below(tmp_path: Path) -> None:
    """An old unreadable claim below ours does not make us yield (and is
    not deleted); a young one does (its writer may still be finishing it)."""
    base = tmp_path / ".compacting"
    Path(f"{base}.1").write_text("garbage\n")
    os.utime(Path(f"{base}.1"), (0, 0))
    c = _claim(10)

    def alive(x: Any) -> bool:
        return bool(x.claimant == c.claimant)

    got = acquire_claim(base, c, alive, listed=True, released=lambda x: True)
    assert got == Path(f"{base}.2")
    assert Path(f"{base}.1").exists()
    release_claim(got)
    # A young unreadable claim appearing below ours after we linked: yield.
    real_link = recovery._link

    def link(tmp: Path, path: Path) -> bool:
        ok = real_link(tmp, path)
        if ok and path.name.endswith(".2"):
            Path(f"{base}.1").write_text("garbage\n")
        return ok

    _write(Path(f"{base}.1"), _claim(1))  # stale
    mp = pytest.MonkeyPatch()
    mp.setattr(recovery, "_link", link)
    try:
        got = acquire_claim(base, c, alive, listed=True, released=lambda x: True)
    finally:
        mp.undo()
    assert got is None
    assert not Path(f"{base}.2").exists()


def test_review_r9_1_late_release_keeps_a_reused_number(tmp_path: Path) -> None:
    """P7R9-1. P holds .1; its child (named by the claim) exits, so the
    claim is stale while P (stopped, or between ticks) has not released it
    yet. N1 does not delete it (P's run lives and may release it by name),
    takes .2, compacts and releases. N2 takes .2 and holds. P's late release
    removes only its own .1; N3 then yields to N2."""
    base = tmp_path / ".compacting"
    p, n1, n2, n3 = (_claim(i) for i in (10, 11, 12, 13))
    live = {str(x.claimant) for x in (p, n1, n2, n3)}
    runs = set(live)

    def alive(x: Any) -> bool:
        return str(x.claimant) in live

    def released(x: Any) -> bool:
        return str(x.claimant) not in runs

    held_p = acquire_claim(base, p, alive, listed=True, released=released)
    assert held_p == Path(f"{base}.1")
    live.discard(str(p.claimant))  # the child named by P's claim exited
    got1 = acquire_claim(base, n1, alive, listed=True, released=released)
    assert got1 == Path(f"{base}.2")
    assert held_p.exists()  # kept: P's run may still release it
    release_claim(got1)
    got2 = acquire_claim(base, n2, alive, listed=True, released=released)
    assert got2 == Path(f"{base}.2")
    release_claim(held_p)  # P's late release
    assert not held_p.exists()
    assert got2.exists()
    assert acquire_claim(base, n3, alive, listed=True, released=released) is None
    # Once P's run has ended, its stale claims may go.
    _write(Path(f"{base}.1"), p)
    runs.discard(str(p.claimant))
    release_claim(got2)
    got3 = acquire_claim(base, n3, alive, listed=True, released=released)
    assert got3 == Path(f"{base}.2")
    assert not Path(f"{base}.1").exists()


def test_review_r9_1_release_only_our_inode(tmp_path: Path) -> None:
    """Defence in depth (P7R9-1): a claim number taken by another claimant
    after ours was deleted is not unlinked by our late release."""
    base = tmp_path / ".compacting"
    c = _claim(10)
    got = acquire_claim(base, c, lambda x: True, listed=True)
    assert isinstance(got, ClaimFile)
    assert got.ino is not None
    # Keep our inode allocated, so the new file cannot get its number (a
    # file system may reuse a freed inode number at once).
    os.link(got, tmp_path / "keep")
    os.unlink(got)
    _write(Path(f"{base}.1"), _claim(11))  # another claimant's link
    release_claim(got)
    assert Path(f"{base}.1").exists()
    release_claim(Path(f"{base}.1"))  # a plain path: by name
    assert not Path(f"{base}.1").exists()


def test_review_r9_3_old_unreadable_claim_is_not_deleted(tmp_path: Path) -> None:
    """P7R9-3. A claim that is unreadable to us (transient I/O error, or a
    claim of another plugin version) and looks old only because the
    writer's clock is behind ours is skipped, never deleted."""
    base = tmp_path / ".compacting"
    other = Path(f"{base}.1")
    other.write_text('{"format":"sls-claim","version":2}\n')  # unreadable to us
    t = 1_900_000_000.0
    os.utime(other, (t - 61 - 10, t - 61 - 10))  # writer's clock: 61 s behind
    c = _claim(10)
    got = acquire_claim(
        base,
        c,
        lambda x: x.claimant == c.claimant,
        now=lambda: t,
        listed=True,
        released=lambda x: True,
    )
    assert got == Path(f"{base}.2")
    assert other.exists()


def test_review_r9_4_error_in_the_check_releases_our_claim(tmp_path: Path) -> None:
    """P7R9-4. An OSError inside the check (here the listing) after we
    linked our number releases our claim before it propagates: other runs
    do not yield to a claim we do not hold."""
    base = tmp_path / ".compacting"
    c = _claim(10)
    real = recovery._claim_numbers
    calls = {"n": 0}

    def numbers(b: Path) -> list[int]:
        calls["n"] += 1
        if calls["n"] == 2:  # the listing inside _verified
            raise OSError(5, "EIO")
        return real(b)

    mp = pytest.MonkeyPatch()
    mp.setattr(recovery, "_claim_numbers", numbers)
    try:
        with pytest.raises(OSError, match="EIO"):
            acquire_claim(base, c, lambda x: True, listed=True)
    finally:
        mp.undo()
    assert not Path(f"{base}.1").exists()
    other = _claim(11)
    assert acquire_claim(base, other, lambda x: True, listed=True) == Path(f"{base}.1")


def test_review_r10_1_stale_deletion_checks_the_inode(tmp_path: Path) -> None:
    """P7R10-1 (seed 470 of the random model, made deterministic): we read
    a stale claim at 1; before we delete it, another holder deletes it and
    a newcomer links 1 again. We do not delete the newcomer's claim (it
    would have to yield to ours anyway: defence in depth)."""
    base = tmp_path / ".compacting"
    _write(Path(f"{base}.1"), _claim(1))  # stale, its run is gone
    me, newcomer = _claim(10), _claim(11)
    live = {str(me.claimant), str(newcomer.claimant)}

    def alive(x: Any) -> bool:
        return str(x.claimant) in live

    def released(x: Any) -> bool:
        return not alive(x)

    real_read = recovery.read_claim
    swapped = {"done": False}

    def read(path: Path) -> Any:
        got = real_read(path)
        if path.name == ".compacting.1" and not swapped["done"] and got != "missing":
            swapped["done"] = True
            # Keep the old inode allocated so the new link cannot reuse it.
            os.link(path, tmp_path / "keep")
            os.unlink(path)
            _write(path, newcomer)
        return got

    mp = pytest.MonkeyPatch()
    # The first read of 1 is in the acquire loop (stale, skipped); swap at
    # the read inside the check.
    calls = {"n": 0}

    def read_second(path: Path) -> Any:
        if path.name == ".compacting.1":
            calls["n"] += 1
            if calls["n"] == 2:
                return read(path)
        return real_read(path)

    mp.setattr(recovery, "read_claim", read_second)
    try:
        got = acquire_claim(base, me, alive, listed=True, released=released)
    finally:
        mp.undo()
    assert swapped["done"]
    assert got == Path(f"{base}.2")
    other = recovery.read_claim(Path(f"{base}.1"))
    assert other != "missing"
    assert other is not None
    assert other.claimant == newcomer.claimant


def test_review_r10_2_own_claim_reuse_takes_the_inode_first(tmp_path: Path) -> None:
    """P7R10-2: our own leftover claim at 1 is replaced by another
    claimant's between our read and our stat: we do not take it for ours
    (and so never release theirs); their live claim makes us yield."""
    base = tmp_path / ".compacting"
    me, other = _claim(10), _claim(11)
    _write(Path(f"{base}.1"), me)  # left by an earlier attempt of our run
    real_read = recovery.read_claim
    done = {"swap": False}

    def read(path: Path) -> Any:
        got = real_read(path)
        if path.name == ".compacting.1" and not done["swap"]:
            done["swap"] = True
            os.link(path, tmp_path / "keep")
            os.unlink(path)
            _write(path, other)
        return got

    mp = pytest.MonkeyPatch()
    mp.setattr(recovery, "read_claim", read)
    try:
        held = acquire_claim(base, me, lambda x: True, listed=True)
    finally:
        mp.undo()
    assert held is None
    theirs = recovery.read_claim(Path(f"{base}.1"))
    assert theirs != "missing"
    assert theirs is not None
    assert theirs.claimant == other.claimant
    assert not Path(f"{base}.2").exists()
