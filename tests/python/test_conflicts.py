"""Directory conflicts (plan §4.3)."""

import random

from snakemake_executor_plugin_slurm_lustre.conflicts import (
    FORBIDDEN_LAYOUT_HINT,
    ConflictMap,
    JobDirs,
    local_conflicts,
    normalize,
)


def dirs(
    out: list[str] = (),  # type: ignore[assignment]
    outdirs: list[str] = (),  # type: ignore[assignment]
    logs: list[str] = (),  # type: ignore[assignment]
    inp: list[str] = (),  # type: ignore[assignment]
    indirs: list[str] = (),  # type: ignore[assignment]
) -> JobDirs:
    return JobDirs.of(
        [(p, False) for p in out] + [(p, True) for p in outdirs],
        logs,
        [(p, False) for p in inp] + [(p, True) for p in indirs],
    )


def test_conflict_dirs_of_a_job() -> None:
    d = dirs(out=["/w/r/a/x"], outdirs=["/w/r/b"], logs=["/w/l/a.log"], inp=["/w/i/1"])
    assert d.write_dirs == {"/w/r/a", "/w/r", "/w/l"}
    assert d.write_trees == {"/w/r/b"}
    assert d.read_dirs == {"/w/i"}
    # Lexical normalization, no realpath.
    assert normalize("a/../b//c", "/w") == "/w/b/c"
    assert normalize("/abs/./x", "/w") == "/abs/x"


def test_conflict_write_write() -> None:
    m = ConflictMap()
    assert m.add("a", dirs(out=["/w/r/1.x"])) == []
    conflicts = m.add("b", dirs(out=["/w/r/2.x"]))
    assert [c.kind for c in conflicts] == ["write-write"]
    assert m.is_blocked("b")
    # Into another job's directory() output subtree.
    m2 = ConflictMap()
    m2.add("a", dirs(outdirs=["/w/r/tree"]))
    assert m2.add("b", dirs(out=["/w/r/tree/sub/f"]))
    m3 = ConflictMap()
    m3.add("a", dirs(out=["/w/r/tree/sub/f"]))
    assert m3.add("b", dirs(outdirs=["/w/r/tree"]))


def test_conflict_read_write() -> None:
    m = ConflictMap()
    m.add("writer", dirs(out=["/w/d/x"]))
    assert [c.kind for c in m.add("reader", dirs(inp=["/w/d/y"]))] == ["read-write"]
    m = ConflictMap()
    m.add("reader", dirs(indirs=["/w/d"]))
    assert m.add("writer", dirs(out=["/w/d/sub/x"]))
    # Reading the same dir is fine.
    m = ConflictMap()
    m.add("a", dirs(inp=["/w/d/x"], out=["/w/o1/x"]))
    assert m.add("b", dirs(inp=["/w/d/y"], out=["/w/o2/x"])) == []


def test_mkdir_of_parents_is_not_a_conflict() -> None:
    # Different leaf dirs under a common parent do not conflict.
    m = ConflictMap()
    m.add("a", dirs(out=["/w/r/s1/x"], logs=["/w/l/s1/a.log"]))
    assert m.add("b", dirs(out=["/w/r/s2/x"], logs=["/w/l/s2/a.log"])) == []


def test_job_does_not_conflict_with_itself() -> None:
    m = ConflictMap()
    assert m.add("a", dirs(out=["/w/r/x", "/w/r/y"], inp=["/w/r/z"])) == []
    assert not m.is_blocked("a")


def test_blocked_job_released_after_collection() -> None:
    m = ConflictMap()
    m.add("a", dirs(out=["/w/r/1"]))
    m.add("b", dirs(out=["/w/r/2"]))
    m.add("c", dirs(out=["/w/r/3"]))
    assert m.is_blocked("b")
    assert m.is_blocked("c")
    assert m.remove("a") == ["b"]  # c is still blocked by b
    assert m.is_blocked("c")
    assert m.remove("b") == ["c"]
    assert not m.is_blocked("c")


def test_conflict_check_never_deadlocks() -> None:
    """Property: removing the oldest unblocked job always makes progress,
    and only older jobs block younger ones."""
    rng = random.Random(7)
    for _ in range(50):
        m = ConflictMap()
        keys = []
        for k in range(40):
            outs = [f"/w/d{rng.randrange(6)}/f{k}"]
            ins = [f"/w/d{rng.randrange(6)}/g{k}"]
            m.add(k, dirs(out=outs, inp=ins))
            keys.append(k)
        while keys:
            unblocked = [k for k in keys if not m.is_blocked(k)]
            assert unblocked, "deadlock"
            assert unblocked[0] == keys[0]  # the oldest is never blocked
            k = rng.choice(unblocked)
            m.remove(k)
            keys.remove(k)


def test_conflict_warning_names_forbidden_layouts() -> None:
    assert "logs/{rule}/{sample}.log" in FORBIDDEN_LAYOUT_HINT
    assert "results/{sample}.x" in FORBIDDEN_LAYOUT_HINT


def test_summary_lists_possible_local_conflicts() -> None:
    remote = [
        ("r1", dirs(out=["/w/r/a/x"])),
        ("r2", dirs(out=["/w/r/b/x"])),
        ("r3", dirs(out=["/w/r/c/x"])),
    ]
    local = [
        ("merge", dirs(out=["/w/r/a/summary"]), frozenset()),
        ("other", dirs(out=["/w/z/y"]), frozenset()),
        # Reads r3's output after r3 ran (its ancestor): not a conflict.
        ("all", dirs(inp=["/w/r/c/x"]), frozenset({"r3"})),
    ]
    found = local_conflicts(local, remote)
    assert found == {("/w/r/a", "merge"): 1}


def test_local_conflicts_scale_linearly() -> None:
    """R2-7: no local job, no work; many remote jobs, one lookup each."""
    import time

    remote = [(i, dirs(out=[f"/w/r/{i}/x"], inp=[f"/w/in/{i}"])) for i in range(50_000)]
    assert local_conflicts([], remote) == {}
    start = time.monotonic()
    found = local_conflicts([("merge", dirs(inp=["/w/r/7/x"]), frozenset())], remote)
    assert time.monotonic() - start < 5
    assert found == {("/w/r/7", "merge"): 1}
