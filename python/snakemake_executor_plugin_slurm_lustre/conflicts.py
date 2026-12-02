"""Directory conflicts between jobs (plan §4.3, design "Conflicts").

Two jobs conflict when one writes into a directory the other writes into
or reads from:

- write dirs of a job: the parents of its outputs and logs, plus its
  ``directory()`` outputs as subtrees;
- read dirs: the parents of its inputs, plus ``directory()`` inputs as
  subtrees.

Paths are absolute and normalized lexically (never ``realpath``). A job
never conflicts with itself, and there is no per-rule opt-out (Q2,
answered): layouts such as ``logs/{rule}/{sample}.log`` or a flat
``results/{sample}.x`` serialize their jobs and must not be used on Lustre.

A job enters the map when it is drained and leaves when it is collected or
reported as an error. A new job is blocked by every *older* job in the map
it conflicts with, and is released once all of them have left: it never
waits for a younger job, so there is no deadlock. Lookups use sorted sets
of dirs and subtree roots with range queries.
"""

from __future__ import annotations

import bisect
import os
from collections import Counter
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import Literal

Kind = Literal["write-write", "read-write"]

FORBIDDEN_LAYOUT_HINT = (
    "Jobs that write into the same directory (or write where another job "
    "reads) never run at the same time on Lustre. Layouts such as "
    "logs/{rule}/{sample}.log or a flat results/{sample}.x serialize their "
    "jobs: give every job its own directory."
)


def normalize(path: str, workdir: str) -> str:
    """Absolute and lexically normalized (no symlink resolution)."""
    return os.path.normpath(os.path.join(workdir, path))


@dataclass(frozen=True)
class JobDirs:
    write_dirs: frozenset[str] = frozenset()
    write_trees: frozenset[str] = frozenset()
    read_dirs: frozenset[str] = frozenset()
    read_trees: frozenset[str] = frozenset()

    @classmethod
    def of(
        cls,
        outputs: Iterable[tuple[str, bool]],
        logs: Iterable[str],
        inputs: Iterable[tuple[str, bool]],
    ) -> JobDirs:
        """From absolute normalized paths with their ``directory()`` flags."""
        write_dirs: set[str] = set()
        write_trees: set[str] = set()
        read_dirs: set[str] = set()
        read_trees: set[str] = set()
        for path, is_dir in outputs:
            write_dirs.add(os.path.dirname(path))
            if is_dir:
                write_trees.add(path)
        for path in logs:
            write_dirs.add(os.path.dirname(path))
        for path, is_dir in inputs:
            read_dirs.add(os.path.dirname(path))
            if is_dir:
                read_trees.add(path)
        return cls(
            frozenset(write_dirs),
            frozenset(write_trees),
            frozenset(read_dirs),
            frozenset(read_trees),
        )

    def all_dirs(self) -> frozenset[str]:
        return self.write_dirs | self.write_trees | self.read_dirs | self.read_trees


def _ancestors(path: str) -> Iterable[str]:
    """``path`` and every ancestor directory of it."""
    while True:
        yield path
        parent = os.path.dirname(path)
        if parent == path:
            return
        path = parent


class _SortedIndex:
    """dir -> set of job keys, with the dirs in a sorted list."""

    def __init__(self) -> None:
        self.members: dict[str, set[int]] = {}
        self.keys: list[str] = []

    def add(self, path: str, job: int) -> None:
        members = self.members.get(path)
        if members is None:
            members = self.members[path] = set()
            bisect.insort(self.keys, path)
        members.add(job)

    def remove(self, path: str, job: int) -> None:
        members = self.members.get(path)
        if members is None:
            return
        members.discard(job)
        if not members:
            del self.members[path]
            i = bisect.bisect_left(self.keys, path)
            if i < len(self.keys) and self.keys[i] == path:
                del self.keys[i]

    def at(self, path: str) -> set[int]:
        return self.members.get(path, set())

    def at_or_above(self, path: str) -> Iterable[tuple[str, int]]:
        """Entries at ``path`` or an ancestor of it."""
        for p in _ancestors(path):
            for job in self.members.get(p, ()):
                yield p, job

    def at_or_below(self, root: str) -> Iterable[tuple[str, int]]:
        """Entries at ``root`` or inside it (range query on the sorted keys)."""
        yield from ((root, j) for j in self.members.get(root, ()))
        prefix = root.rstrip("/") + "/"
        i = bisect.bisect_left(self.keys, prefix)
        while i < len(self.keys) and self.keys[i].startswith(prefix):
            p = self.keys[i]
            yield from ((p, j) for j in self.members[p])
            i += 1


@dataclass
class _Entry:
    key: Hashable
    order: int
    dirs: JobDirs
    blockers: set[int] = field(default_factory=set)
    blocking: set[int] = field(default_factory=set)
    quiet: bool = False


@dataclass(frozen=True)
class Conflict:
    dir: str
    kind: Kind
    #: With a quiet entry (P7: an adopted orphan of a dead run): it blocks,
    #: but is no layout problem of the user, so it is neither warned about
    #: nor counted in :attr:`ConflictMap.pairs`.
    quiet: bool = field(default=False, compare=False)


class ConflictMap:
    """The jobs in flight (held, submitting, submitted, running), keyed by
    any hashable; owned by the status thread."""

    def __init__(self) -> None:
        self._entries: dict[int, _Entry] = {}
        self._by_key: dict[Hashable, int] = {}
        self._next = 0
        self._wd = _SortedIndex()
        self._wt = _SortedIndex()
        self._rd = _SortedIndex()
        self._rt = _SortedIndex()
        #: (dir, kind) -> number of conflicting pairs seen.
        self.pairs: Counter[Conflict] = Counter()

    def __contains__(self, key: Hashable) -> bool:
        return key in self._by_key

    def __len__(self) -> int:
        return len(self._entries)

    def _conflicts_with(self, dirs: JobDirs) -> dict[int, Conflict]:  # noqa: PLR0912
        """Existing entries that conflict with ``dirs`` (one reason each)."""
        found: dict[int, Conflict] = {}

        def hit(job: int, path: str, kind: Kind) -> None:
            found.setdefault(job, Conflict(path, kind))

        if not dirs.all_dirs():
            # A job without outputs, logs or inputs: only a writer of the
            # whole tree (an orphan whose jobs are unknown, P7) blocks it.
            for j in self._wt.at("/"):
                hit(j, "/", "write-write")

        for d in dirs.write_dirs:
            for j in self._wd.at(d):
                hit(j, d, "write-write")
            for j in self._rd.at(d):
                hit(j, d, "read-write")
            for p, j in self._wt.at_or_above(d):
                hit(j, p, "write-write")
            for p, j in self._rt.at_or_above(d):
                hit(j, p, "read-write")
        for t in dirs.write_trees:
            for p, j in self._wd.at_or_below(t):
                hit(j, p, "write-write")
            for p, j in self._rd.at_or_below(t):
                hit(j, p, "read-write")
            for p, j in self._wt.at_or_below(t):
                hit(j, p, "write-write")
            for p, j in self._wt.at_or_above(t):
                hit(j, p, "write-write")
            for p, j in self._rt.at_or_below(t):
                hit(j, p, "read-write")
            for p, j in self._rt.at_or_above(t):
                hit(j, p, "read-write")
        for d in dirs.read_dirs:
            for j in self._wd.at(d):
                hit(j, d, "read-write")
            for p, j in self._wt.at_or_above(d):
                hit(j, p, "read-write")
        for t in dirs.read_trees:
            for p, j in self._wd.at_or_below(t):
                hit(j, p, "read-write")
            for p, j in self._wt.at_or_below(t):
                hit(j, p, "read-write")
            for p, j in self._wt.at_or_above(t):
                hit(j, p, "read-write")
        return found

    def add(self, key: Hashable, dirs: JobDirs, quiet: bool = False) -> list[Conflict]:
        """Enters a job (the youngest). Returns the conflicts with older
        jobs; the job is blocked while any of them is in the map. Conflicts
        with ``quiet`` entries are marked and not counted."""
        if key in self._by_key:
            raise ValueError(f"{key!r} is already in the conflict map")
        found = self._conflicts_with(dirs)
        order = self._next
        self._next += 1
        entry = _Entry(key, order, dirs, blockers=set(found), quiet=quiet)
        for other in found:
            self._entries[other].blocking.add(order)
        self._entries[order] = entry
        self._by_key[key] = order
        for d in dirs.write_dirs:
            self._wd.add(d, order)
        for d in dirs.write_trees:
            self._wt.add(d, order)
        for d in dirs.read_dirs:
            self._rd.add(d, order)
        for d in dirs.read_trees:
            self._rt.add(d, order)
        conflicts = []
        for other, found_conflict in found.items():
            if quiet or self._entries[other].quiet:
                conflicts.append(
                    Conflict(found_conflict.dir, found_conflict.kind, True)
                )
            else:
                self.pairs[found_conflict] += 1
                conflicts.append(found_conflict)
        return conflicts

    def is_blocked(self, key: Hashable) -> bool:
        return bool(self._entries[self._by_key[key]].blockers)

    def remove(self, key: Hashable) -> list[Hashable]:
        """A job leaves the map. Returns the keys of jobs that are no
        longer blocked because of it."""
        order = self._by_key.pop(key, None)
        if order is None:
            return []
        entry = self._entries.pop(order)
        d = entry.dirs
        for p in d.write_dirs:
            self._wd.remove(p, order)
        for p in d.write_trees:
            self._wt.remove(p, order)
        for p in d.read_dirs:
            self._rd.remove(p, order)
        for p in d.read_trees:
            self._rt.remove(p, order)
        released = []
        for other in entry.blocking:
            o = self._entries.get(other)
            if o is None:
                continue
            o.blockers.discard(order)
            if not o.blockers:
                released.append(o.key)
        for other in entry.blockers:
            o = self._entries.get(other)
            if o is not None:
                o.blocking.discard(order)
        return released


def local_conflicts(
    local_jobs: Iterable[tuple[str, JobDirs, frozenset[Hashable]]],
    remote_jobs: Iterable[tuple[Hashable, JobDirs]],
) -> Counter[tuple[str, str]]:
    """Possible conflicts between the local jobs that ran and the remote jobs
    the plugin saw (D6, R20): (dir, local rule) -> count. Not preventable.

    Each local job comes with the remote jobs it is ordered with in the DAG
    (its ancestors and descendants): they never ran at the same time, so
    they are not counted. Only the (few) local jobs are indexed; every
    remote job is one lookup, so this is linear in the remote jobs (R2-7)."""
    local = list(local_jobs)
    result: Counter[tuple[str, str]] = Counter()
    if not local:
        return result
    index = ConflictMap()
    for order, (_, dirs, _) in enumerate(local):
        index._entries[order] = _Entry(order, order, dirs)
        for d in dirs.write_dirs:
            index._wd.add(d, order)
        for d in dirs.write_trees:
            index._wt.add(d, order)
        for d in dirs.read_dirs:
            index._rd.add(d, order)
        for d in dirs.read_trees:
            index._rt.add(d, order)
    for key, dirs in remote_jobs:
        for order, c in index._conflicts_with(dirs).items():
            rule, _, related = local[order]
            if key not in related:
                result[(c.dir, rule)] += 1
    return result
