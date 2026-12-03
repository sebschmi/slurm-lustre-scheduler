"""Directory conflicts (plan §4.3)."""

import random
from collections import Counter

from conflicts_reference import ConflictMap as ReferenceMap
from conflicts_reference import _SortedIndex as ReferenceIndex
from conflicts_reference import local_conflicts as reference_local_conflicts
from snakemake_executor_plugin_slurm_lustre.conflicts import (
    FORBIDDEN_LAYOUT_HINT,
    Conflict,
    ConflictMap,
    JobDirs,
    _PathIndex,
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


# ---------------------------------------------------------------------------
# P9: the per-directory queues and the trie index against the P8 map
# (tests/python/conflicts_reference.py) and a brute-force pairwise model.

_DIRS = [
    "/w",
    "/w/a",
    "/w/a/b",
    "/w/a/b/c",
    "/w/a/c",
    "/w/ab",
    "/w/b",
    "/w/b/x",
    "/v",
    "/v/a",
]


def _below(p: str, root: str) -> bool:
    """``p`` is ``root`` or inside it."""
    return p == root or p.startswith(root.rstrip("/") + "/")


def _reasons(new: JobDirs, old: JobDirs) -> set[Conflict]:
    """Every (dir, kind) in which the job ``new`` conflicts with ``old``
    (the rule of the module docstring, pair by pair)."""
    found: set[Conflict] = set()
    if not new.all_dirs() and "/" in old.write_trees:
        # P7: a job without paths waits for a writer of the whole tree.
        found.add(Conflict("/", "write-write"))
    for d in new.write_dirs:
        found |= {Conflict(d, "write-write") for p in old.write_dirs if p == d}
        found |= {Conflict(d, "read-write") for p in old.read_dirs if p == d}
        found |= {Conflict(p, "write-write") for p in old.write_trees if _below(d, p)}
        found |= {Conflict(p, "read-write") for p in old.read_trees if _below(d, p)}
    for t in new.write_trees:
        found |= {Conflict(p, "write-write") for p in old.write_dirs if _below(p, t)}
        found |= {Conflict(p, "read-write") for p in old.read_dirs if _below(p, t)}
        found |= {
            Conflict(p, "write-write")
            for p in old.write_trees
            if _below(p, t) or _below(t, p)
        }
        found |= {
            Conflict(p, "read-write")
            for p in old.read_trees
            if _below(p, t) or _below(t, p)
        }
    for d in new.read_dirs:
        found |= {Conflict(d, "read-write") for p in old.write_dirs if p == d}
        found |= {Conflict(p, "read-write") for p in old.write_trees if _below(d, p)}
    for t in new.read_trees:
        found |= {Conflict(p, "read-write") for p in old.write_dirs if _below(p, t)}
        found |= {
            Conflict(p, "read-write")
            for p in old.write_trees
            if _below(p, t) or _below(t, p)
        }
    return found


def _plain(d: JobDirs) -> JobDirs:
    return JobDirs(d.write_dirs, frozenset(), d.read_dirs, frozenset())


def _random_job(rng: random.Random, k: int, trees: bool) -> JobDirs:
    if rng.random() < 0.05:
        return JobDirs()  # no declared paths
    if trees and rng.random() < 0.03:
        return JobDirs(write_trees=frozenset({"/"}))  # P7: unknown orphan

    def some(n: int) -> list[str]:
        return [f"{rng.choice(_DIRS)}/f{k}_{i}" for i in range(rng.randrange(n))]

    out = some(3)
    logs = some(2)
    inp = some(4)
    outdirs = indirs = []
    if trees and rng.random() < 0.15:
        outdirs = [f"{rng.choice(_DIRS)}/t{k}"]
    if trees and rng.random() < 0.15:
        indirs = [rng.choice(_DIRS)]
    if trees and rng.random() < 0.1:
        outdirs = [*outdirs, rng.choice(_DIRS)]
    return dirs(out=out, outdirs=outdirs, logs=logs, inp=inp, indirs=indirs)


def _check_against_reference(  # noqa: PLR0915
    seed: int,
    *,
    trees: bool,
    steps: int,
    brute: bool = True,
    p_add: float = 0.5,
    p_quiet: float = 0.0,
) -> None:
    rng = random.Random(seed)
    new = ConflictMap()
    ref = ReferenceMap()
    jobs: dict[int, JobDirs] = {}  # in the map, in age order
    quiet: set[int] = set()
    k = 0
    for _ in range(steps):
        op = rng.random()
        if op < p_add or not jobs:
            d = _random_job(rng, k, trees)
            older = dict(jobs)
            q = rng.random() < p_quiet
            pairs_before = sum(new.pairs.values())
            got = new.add(k, d, quiet=q)
            want = ref.add(k, d, quiet=q)
            if q:
                quiet.add(k)
                assert all(c.quiet for c in got)
                assert sum(new.pairs.values()) == pairs_before
            assert bool(got) == bool(want)
            tagged = [(c.dir, c.kind, c.quiet) for c in got]
            assert len(set(tagged)) == len(tagged)
            # Quiet exactly when a conflicting older job or this one is quiet.
            assert any(c.quiet for c in got) == any(c.quiet for c in want)
            if not brute:
                jobs[k] = d
                k += 1
                continue
            every = {o: _reasons(d, od) for o, od in older.items()}
            every = {o: r for o, r in every.items() if r}
            assert bool(every) == bool(got)
            union = set().union(*every.values()) if every else set()
            assert set(got) <= union
            assert {c for c in want} <= union
            # Every plain dir with a conflict is reported (a job that reads
            # and writes a dir counts as its writer there; subtree reasons:
            # one per blocker, as before).
            plain = {
                c.dir
                for o, od in older.items()
                if not q and o not in quiet
                for c in _reasons(_plain(d), _plain(od))
            }
            assert plain <= {c.dir for c in got}
            # Each conflicting older job is covered by a reported reason.
            assert all(r & set(got) for r in every.values())
            jobs[k] = d
            k += 1
        else:
            if op < p_add + (1 - p_add) * 0.6:
                # A job finishes: it was running, so it is not blocked.
                candidates = [j for j in jobs if not ref.is_blocked(j)]
            else:
                # An error or a cancel: any job, blocked or not.
                candidates = list(jobs)
            if not candidates:
                continue
            j = rng.choice(candidates)
            got_r = new.remove(j)
            want_r = ref.remove(j)
            assert set(got_r) == set(want_r)
            ages = [int(str(x)) for x in got_r]
            assert ages == sorted(ages)  # oldest first
            assert len(got_r) == len(set(got_r))
            del jobs[j]
            assert new.remove(j) == []
        assert len(new) == len(ref) == len(jobs)
        for j, jd in jobs.items():
            blocked = new.is_blocked(j)
            assert blocked == ref.is_blocked(j)
            # Blocked exactly while an older job it conflicts with is in the
            # map (the brute-force definition).
            assert not brute or blocked == any(
                _reasons(jd, od) for o, od in jobs.items() if o < j
            ), (
                seed,
                j,
            )
    # Draining the map (oldest unblocked first) leaves no state behind.
    while jobs:
        j = next(j for j in jobs if not new.is_blocked(j))
        assert set(new.remove(j)) == set(ref.remove(j))
        del jobs[j]
    assert not new._dirs
    assert not new._index.wd.members
    assert not new._index.rd.members
    for index in (new._index, new._quiet):
        for p in (index.wd, index.wt, index.rd, index.rt):
            assert not p.members


def test_conflict_map_matches_reference_plain_dirs() -> None:
    for seed in range(150):
        _check_against_reference(seed, trees=False, steps=120)


def test_conflict_map_matches_reference_with_subtrees() -> None:
    for seed in range(150):
        _check_against_reference(1000 + seed, trees=True, steps=120)


def test_conflict_map_matches_reference_with_quiet_entries() -> None:
    """P7's quiet entries (adopted orphans), "/" writers and jobs without
    paths, against P7's map and the brute-force model."""
    for seed in range(150):
        _check_against_reference(3000 + seed, trees=True, steps=120, p_quiet=0.15)


def test_conflict_map_matches_reference_long_runs() -> None:
    """Long runs with many jobs per dir (the queues compact their fronts)."""
    for seed in range(4):
        _check_against_reference(
            2000 + seed,
            trees=seed % 2 == 1,
            steps=3000,
            brute=False,
            p_add=0.55,
            p_quiet=0.02 * (seed % 2),
        )


def test_conflict_map_released_oldest_first() -> None:
    m = ConflictMap()
    m.add("w", dirs(out=["/w/d/x"]))
    for i in range(5):
        m.add(f"r{i}", dirs(inp=[f"/w/d/y{i}"]))
    m.add("w2", dirs(out=["/w/d/z"]))
    # The writer left: every reader runs, the next writer still waits.
    assert m.remove("w") == [f"r{i}" for i in range(5)]
    assert m.is_blocked("w2")
    for i in range(4):
        assert m.remove(f"r{i}") == []
    assert m.remove("r4") == ["w2"]


def test_conflict_map_shared_dir_is_linear() -> None:
    """G3: n jobs writing into one dir (a forbidden layout) cost O(n) in
    total, not O(n^2): no blocker edges, each removal releases one job."""
    n = 20000
    m = ConflictMap()
    for i in range(n):
        m.add(i, dirs(out=[f"/w/logs/{i}.log"], inp=[f"/w/in/{i}"]))
    assert sum(len(e.blockers) + len(e.blocking) for e in m._entries.values()) == 0
    assert m.pairs[Conflict("/w/logs", "write-write")] == n * (n - 1) // 2
    for i in range(n - 1):
        assert m.remove(i) == [i + 1]
    assert m.remove(n - 1) == []


def test_path_index_matches_sorted_list() -> None:
    rng = random.Random(3)
    paths = [*_DIRS, "/", "/w/a/b/c/d", "/wa", "/w/a b", "/v/a/b"]
    for _ in range(100):
        new = _PathIndex()
        ref = ReferenceIndex()
        for step in range(60):
            p = rng.choice(paths)
            j = rng.randrange(4)
            if rng.random() < 0.6:
                new.add(p, j)
                ref.add(p, j)
            else:
                new.remove(p, j)
                ref.remove(p, j)
            if step % 7 == 0 or rng.random() < 0.3:
                q = rng.choice(paths)
                # (The sorted list yields the entries of "/" twice for "/".)
                below = list(new.at_or_below(q))
                assert len(below) == len(set(below))
                assert set(below) == set(ref.at_or_below(q))
                assert sorted(new.at_or_above(q)) == sorted(ref.at_or_above(q))
                assert set(new.at(q)) == ref.at(q)
        assert set(new.members) == set(ref.keys)


def test_local_conflicts_match_reference() -> None:
    rng = random.Random(11)
    for _ in range(100):
        trees = rng.random() < 0.5
        remote = [(k, _random_job(rng, k, trees)) for k in range(30)]
        local = []
        for i in range(5):
            d = dirs(
                out=[f"{rng.choice(_DIRS)}/l{i}"], inp=[f"{rng.choice(_DIRS)}/m{i}"]
            )
            related = frozenset(rng.sample(range(30), rng.randrange(10)))
            local.append((f"rule{i}", d, related))
        got = local_conflicts(local, remote)
        want = reference_local_conflicts(local, remote)
        by_rule: Counter[str] = Counter()
        for (_, r), n in want.items():
            by_rule[r] += n
        got_by_rule: Counter[str] = Counter()
        for (_, r), n in got.items():
            got_by_rule[r] += n
        assert got_by_rule == by_rule
        for (d_, r), _n in got.items():
            rule_dirs = next(ld for name, ld, _ in local if name == r)
            assert any(c.dir == d_ for _, rd in remote for c in _reasons(rule_dirs, rd))


def test_local_conflicts_scale_linearly() -> None:
    """R2-7: no local job, no work; many remote jobs, one lookup each."""
    import time

    remote = [(i, dirs(out=[f"/w/r/{i}/x"], inp=[f"/w/in/{i}"])) for i in range(50_000)]
    assert local_conflicts([], remote) == {}
    start = time.monotonic()
    found = local_conflicts([("merge", dirs(inp=["/w/r/7/x"]), frozenset())], remote)
    assert time.monotonic() - start < 5
    assert found == {("/w/r/7", "merge"): 1}
