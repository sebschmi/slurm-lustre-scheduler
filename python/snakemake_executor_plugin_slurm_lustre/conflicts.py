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
reported as an error. A new job is blocked while any *older* job it
conflicts with is in the map, and is released once all of them have left:
it never waits for a younger job, so there is no deadlock.

Representation (P9; the P8 map recorded every older conflicting job as a
blocker, quadratic in the number of jobs sharing a directory):

- Conflicts between plain dirs (parents of files) are kept per directory in
  a :class:`_DirQueue`: the writers in age order, the readers that still
  wait for an older writer, and the readers that do not. Per directory, a
  writer is blocked while any older job uses the directory, a reader while
  an older writer does. Only the oldest writer and the oldest readers can
  stop being blocked there, so a removal touches only the jobs it actually
  releases. A job counts the directories it is blocked in.
- Conflicts that involve a ``directory()`` subtree (rare) are recorded as
  explicit blocker edges, as before.

A job is blocked while it waits in any directory or has any blocker edge.
Lookups by subtree use a trie of path components (O(depth) inserts).
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator, Set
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


_NO_DIRS: frozenset[str] = frozenset()


def _frozen(dirs: set[str]) -> frozenset[str]:
    return frozenset(dirs) if dirs else _NO_DIRS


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
        """From absolute normalized paths with their ``directory()`` flags.

        The dir strings are interned (``sys.intern``): the engine keeps the
        dirs of every remote job it saw until shutdown (G5), and most jobs
        share some dirs (inputs, a job's own dir as both a write and a read
        dir); empty sets are one shared object."""
        write_dirs: set[str] = set()
        write_trees: set[str] = set()
        read_dirs: set[str] = set()
        read_trees: set[str] = set()
        dirname = os.path.dirname
        intern = sys.intern
        for path, is_dir in outputs:
            write_dirs.add(intern(dirname(path)))
            if is_dir:
                write_trees.add(intern(path))
        for path in logs:
            write_dirs.add(intern(dirname(path)))
        for path, is_dir in inputs:
            read_dirs.add(intern(dirname(path)))
            if is_dir:
                read_trees.add(intern(path))
        return cls(
            _frozen(write_dirs),
            _frozen(write_trees),
            _frozen(read_dirs),
            _frozen(read_trees),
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


def _components(path: str) -> list[str]:
    """The trie path of ``path``: ``/a/b`` -> ``["", "a", "b"]``, ``/`` ->
    ``[""]``. Every path below ``p`` (``startswith(p.rstrip("/") + "/")``)
    has the components of ``p`` as a proper prefix."""
    return path.rstrip("/").split("/")


class _Node:
    __slots__ = ("children", "paths")

    def __init__(self) -> None:
        self.children: dict[str, _Node] = {}
        #: The keys that end at this node (normally one; non-normalized
        #: spellings such as a trailing slash would share it).
        self.paths: set[str] = set()


class _PathIndex:
    """dir -> set of job keys. Subtree queries use a trie of the dirs, built
    on the first such query and kept up to date from then on (O(depth)
    inserts and removals), so a map without ``directory()`` paths never
    pays for it."""

    def __init__(self) -> None:
        self.members: dict[str, set[int]] = {}
        self._root: _Node | None = None

    def __bool__(self) -> bool:
        return bool(self.members)

    def add(self, path: str, job: int) -> None:
        members = self.members.get(path)
        if members is None:
            members = self.members[path] = set()
            if self._root is not None:
                self._insert(self._root, path)
        members.add(job)

    @staticmethod
    def _insert(root: _Node, path: str) -> None:
        node = root
        for c in _components(path):
            child = node.children.get(c)
            if child is None:
                child = node.children[c] = _Node()
            node = child
        node.paths.add(path)

    def remove(self, path: str, job: int) -> None:
        members = self.members.get(path)
        if members is None:
            return
        members.discard(job)
        if members:
            return
        del self.members[path]
        if self._root is None:
            return
        trail = [self._root]
        comps = _components(path)
        for c in comps:
            trail.append(trail[-1].children[c])
        trail[-1].paths.discard(path)
        # Prune the nodes that hold nothing any more.
        for i in range(len(comps), 0, -1):
            node = trail[i]
            if node.paths or node.children:
                break
            del trail[i - 1].children[comps[i - 1]]

    def at(self, path: str) -> Set[int]:
        return self.members.get(path, _EMPTY)

    def at_or_above(self, path: str) -> Iterator[tuple[str, int]]:
        """Entries at ``path`` or an ancestor of it."""
        if not self.members:
            return
        for p in _ancestors(path):
            for job in self.members.get(p, ()):
                yield p, job

    def at_or_below(self, root: str) -> Iterator[tuple[str, int]]:
        """Entries at ``root`` or inside it."""
        if not self.members:
            return
        yield from ((root, j) for j in self.members.get(root, ()))
        if self._root is None:
            self._root = _Node()
            for p in self.members:
                self._insert(self._root, p)
        node: _Node | None = self._root
        for c in _components(root):
            node = node.children.get(c) if node is not None else None
        if node is None:
            return
        prefix = root.rstrip("/") + "/"
        for p in node.paths:
            if p != root and p.startswith(prefix):
                yield from ((p, j) for j in self.members[p])
        stack = list(node.children.values())
        while stack:
            n = stack.pop()
            for p in n.paths:
                yield from ((p, j) for j in self.members[p])
            stack.extend(n.children.values())


_EMPTY: frozenset[int] = frozenset()


class _Fifo:
    """Job orders in age order with lazy removal: entries that left the map
    are skipped when they reach the front."""

    __slots__ = ("head", "items")

    def __init__(self) -> None:
        self.items: list[int] = []
        self.head = 0

    def append(self, order: int) -> None:
        self.items.append(order)

    def first(self, alive: dict[int, _Entry]) -> int | None:
        """The oldest live entry (dropping the dead ones in front)."""
        items = self.items
        i = self.head
        while i < len(items) and items[i] not in alive:
            i += 1
        found = items[i] if i < len(items) else None
        self._advance(i)
        return found

    def pop_older_than(self, limit: int | None, alive: dict[int, _Entry]) -> list[int]:
        """Removes and returns the live entries older than ``limit`` (all of
        them if None)."""
        items = self.items
        i = self.head
        out = []
        while i < len(items) and (limit is None or items[i] < limit):
            if items[i] in alive:
                out.append(items[i])
            i += 1
        self._advance(i)
        return out

    def _advance(self, i: int) -> None:
        if i >= len(self.items):
            self.items.clear()
            self.head = 0
        elif i > 32 and 2 * i > len(self.items):
            del self.items[:i]
            self.head = 0
        else:
            self.head = i


class _DirQueue:
    """The jobs in the map that use one plain dir.

    Invariants: ``free`` readers are older than every writer in the map,
    ``waiting`` readers are younger than the oldest writer. A writer waits
    here unless it is the oldest writer and ``free`` is empty; a reader
    waits here while it is in ``waiting``."""

    __slots__ = ("free", "readers", "waiting", "writers")

    def __init__(self) -> None:
        self.writers = _Fifo()
        self.waiting = _Fifo()
        self.free: set[int] = set()
        #: Live readers (free or waiting) that do not write the dir.
        self.readers = 0


@dataclass(eq=False)
class _Entry:
    key: Hashable
    order: int
    dirs: JobDirs
    #: The plain dirs of the job that do not count as reads (it writes them).
    reads: frozenset[str] = frozenset()
    #: Number of plain dirs the job waits in.
    waits: int = 0
    #: Explicit blockers (conflicts that involve a ``directory()`` subtree).
    blockers: set[int] = field(default_factory=set)
    blocking: set[int] = field(default_factory=set)
    #: P7: an adopted orphan of a dead run. It blocks like any job, but its
    #: conflicts are no layout problem of the user (not warned about, not
    #: counted). Quiet entries are few: they stay out of the dir queues and
    #: all their conflicts are explicit edges.
    quiet: bool = False

    def blocked(self) -> bool:
        return self.waits > 0 or bool(self.blockers)


@dataclass(frozen=True)
class Conflict:
    dir: str
    kind: Kind
    #: With a quiet entry (P7: an adopted orphan of a dead run): it blocks,
    #: but is no layout problem of the user, so it is neither warned about
    #: nor counted in :attr:`ConflictMap.pairs`.
    quiet: bool = field(default=False, compare=False)


_Hit = Callable[[int, str, Kind], None]


class _Indexes:
    """The dirs of a set of jobs by role: plain write and read dirs, write
    and read subtrees."""

    def __init__(self) -> None:
        self.wd = _PathIndex()
        self.wt = _PathIndex()
        self.rd = _PathIndex()
        self.rt = _PathIndex()

    def add(self, order: int, dirs: JobDirs) -> None:
        for d in dirs.write_dirs:
            self.wd.add(d, order)
        for d in dirs.write_trees:
            self.wt.add(d, order)
        for d in dirs.read_dirs:
            self.rd.add(d, order)
        for d in dirs.read_trees:
            self.rt.add(d, order)

    def remove(self, order: int, dirs: JobDirs) -> None:
        for d in dirs.write_dirs:
            self.wd.remove(d, order)
        for d in dirs.write_trees:
            self.wt.remove(d, order)
        for d in dirs.read_dirs:
            self.rd.remove(d, order)
        for d in dirs.read_trees:
            self.rt.remove(d, order)

    def plain_conflicts(self, dirs: JobDirs, hit: _Hit) -> None:
        """Conflicts of ``dirs`` with the entries in the same plain dirs."""
        wd, rd = self.wd, self.rd
        for d in dirs.write_dirs:
            for j in wd.at(d):
                hit(j, d, "write-write")
            for j in rd.at(d):
                hit(j, d, "read-write")
        for d in dirs.read_dirs:
            for j in wd.at(d):
                hit(j, d, "read-write")

    def all_conflicts(self, dirs: JobDirs, hit: _Hit) -> None:
        self.plain_conflicts(dirs, hit)
        self.tree_conflicts(dirs, hit)

    def tree_conflicts(self, dirs: JobDirs, hit: _Hit) -> None:  # noqa: PLR0912
        """Conflicts of ``dirs`` that involve a ``directory()`` subtree on
        either side."""
        wd, rd, wt, rt = self.wd, self.rd, self.wt, self.rt
        if not dirs.all_dirs():
            # A job without outputs, logs or inputs: only a writer of the
            # whole tree (an orphan whose jobs are unknown, P7) blocks it.
            for j in wt.at("/"):
                hit(j, "/", "write-write")
        if wt or rt:
            for d in dirs.write_dirs:
                for p, j in wt.at_or_above(d):
                    hit(j, p, "write-write")
                for p, j in rt.at_or_above(d):
                    hit(j, p, "read-write")
        for t in dirs.write_trees:
            for p, j in wd.at_or_below(t):
                hit(j, p, "write-write")
            for p, j in rd.at_or_below(t):
                hit(j, p, "read-write")
            for p, j in wt.at_or_below(t):
                hit(j, p, "write-write")
            for p, j in wt.at_or_above(t):
                hit(j, p, "write-write")
            for p, j in rt.at_or_below(t):
                hit(j, p, "read-write")
            for p, j in rt.at_or_above(t):
                hit(j, p, "read-write")
        if wt:
            for d in dirs.read_dirs:
                for p, j in wt.at_or_above(d):
                    hit(j, p, "read-write")
        for t in dirs.read_trees:
            for p, j in wd.at_or_below(t):
                hit(j, p, "read-write")
            for p, j in wt.at_or_below(t):
                hit(j, p, "read-write")
            for p, j in wt.at_or_above(t):
                hit(j, p, "read-write")


class ConflictMap:
    """The jobs in flight (held, submitting, submitted, running), keyed by
    any hashable; owned by the status thread."""

    def __init__(self) -> None:
        self._entries: dict[int, _Entry] = {}
        self._by_key: dict[Hashable, int] = {}
        self._next = 0
        self._dirs: dict[str, _DirQueue] = {}
        self._index = _Indexes()
        #: The dirs of the quiet entries (not in the dir queues).
        self._quiet = _Indexes()
        #: (dir, kind) -> number of conflicting pairs seen: per new job, the
        #: older jobs in the map it conflicts with in that dir.
        self.pairs: Counter[Conflict] = Counter()

    def __contains__(self, key: Hashable) -> bool:
        return key in self._by_key

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, key: Hashable, dirs: JobDirs, quiet: bool = False) -> list[Conflict]:
        """Enters a job (the youngest). Returns the distinct (dir, kind)
        conflicts with older jobs in the map; the job is blocked while any
        of those jobs is in the map. Conflicts with ``quiet`` entries (on
        either side) are marked quiet and not counted in :attr:`pairs`."""
        if key in self._by_key:
            raise ValueError(f"{key!r} is already in the conflict map")
        order = self._next
        self._next += 1
        entry = _Entry(
            key, order, dirs, reads=dirs.read_dirs - dirs.write_dirs, quiet=quiet
        )
        reasons: Counter[Conflict] = Counter()
        # Explicit blocker edges, one reason per blocker.
        found: dict[int, Conflict] = {}
        quiet_found: dict[int, Conflict] = {}

        def hit(job: int, path: str, kind: Kind) -> None:
            if job not in found:
                found[job] = Conflict(path, kind)

        def quiet_hit(job: int, path: str, kind: Kind) -> None:
            if job not in quiet_found:
                quiet_found[job] = Conflict(path, kind, True)

        if quiet:
            self._index.all_conflicts(dirs, quiet_hit)
        else:
            # Plain dirs: wait in each dir where an older job conflicts.
            self._enter_dirs(entry, reasons)
            self._index.tree_conflicts(dirs, hit)
        self._quiet.all_conflicts(dirs, quiet_hit)
        for c in found.values():
            reasons[c] += 1
        entry.blockers = set(found) | set(quiet_found)
        for other in entry.blockers:
            self._entries[other].blocking.add(order)
        self._entries[order] = entry
        self._by_key[key] = order
        (self._quiet if quiet else self._index).add(order, dirs)
        self.pairs.update(reasons)
        return list(reasons) + list(dict.fromkeys(quiet_found.values()))

    def _enter_dirs(self, entry: _Entry, reasons: Counter[Conflict]) -> None:
        """Queues the new job in its plain dirs; it waits in each dir where
        an older job in the map conflicts with it."""
        order = entry.order
        writers_at = self._index.wd.at
        for d in entry.dirs.write_dirs:
            q = self._dirs.get(d)
            if q is None:
                q = self._dirs[d] = _DirQueue()
            writers = len(writers_at(d))
            if writers:
                reasons[Conflict(d, "write-write")] += writers
            if q.readers:
                reasons[Conflict(d, "read-write")] += q.readers
            if writers or q.free:
                entry.waits += 1
            q.writers.append(order)
        for d in entry.reads:
            q = self._dirs.get(d)
            if q is None:
                q = self._dirs[d] = _DirQueue()
            writers = len(writers_at(d))
            q.readers += 1
            if writers:
                reasons[Conflict(d, "read-write")] += writers
                entry.waits += 1
                q.waiting.append(order)
            else:
                q.free.add(order)

    def is_blocked(self, key: Hashable) -> bool:
        return self._entries[self._by_key[key]].blocked()

    def remove(self, key: Hashable) -> list[Hashable]:
        """A job leaves the map. Returns the keys of jobs that are no
        longer blocked because of it, oldest first."""
        order = self._by_key.pop(key, None)
        if order is None:
            return []
        entry = self._entries.pop(order)
        if entry.quiet:
            self._quiet.remove(order, entry.dirs)
            touched: list[_Entry] = []
        else:
            self._index.remove(order, entry.dirs)
            touched = self._leave_dirs(entry)
        for other in entry.blocking:
            o = self._entries.get(other)
            if o is not None:
                o.blockers.discard(order)
                touched.append(o)
        for other in entry.blockers:
            o = self._entries.get(other)
            if o is not None:
                o.blocking.discard(order)
        released = {e.order: e for e in touched if not e.blocked()}
        return [released[o].key for o in sorted(released)]

    def _leave_dirs(self, entry: _Entry) -> list[_Entry]:
        """Takes the job (already out of ``_entries``) out of its dir
        queues. Returns the jobs that stopped waiting in a dir."""
        alive = self._entries
        order = entry.order
        touched: list[_Entry] = []

        def unwait(o: int) -> None:
            e = alive[o]
            e.waits -= 1
            touched.append(e)

        for p in entry.dirs.write_dirs:
            q = self._dirs[p]
            if q.writers.items[q.writers.head] == order:
                # The oldest writer left: the readers older than the next
                # writer stop waiting, and that writer does if no reader
                # older than it is left.
                head = q.writers.first(alive)
                for r in q.waiting.pop_older_than(head, alive):
                    q.free.add(r)
                    unwait(r)
                if head is not None and not q.free:
                    unwait(head)
            self._drop_if_empty(p, q)
        for p in entry.reads:
            q = self._dirs[p]
            q.readers -= 1
            if order in q.free:
                q.free.discard(order)
                if not q.free:
                    head = q.writers.first(alive)
                    if head is not None:
                        unwait(head)
            self._drop_if_empty(p, q)
        return touched

    def _drop_if_empty(self, path: str, q: _DirQueue) -> None:
        if not q.free and q.writers.first(self._entries) is None:
            # No writer left, so no reader waits either.
            del self._dirs[path]


def local_conflicts(
    local_jobs: Iterable[tuple[str, JobDirs, frozenset[Hashable]]],
    remote_jobs: Iterable[tuple[Hashable, JobDirs]],
) -> Counter[tuple[str, str]]:
    """Possible conflicts between the local jobs that ran and the remote jobs
    the plugin saw (D6, R20): (dir, local rule) -> count of (remote job,
    local job) pairs, each counted once, in one of the dirs it conflicts in.
    Not preventable.

    Each local job comes with the remote jobs it is ordered with in the DAG
    (its ancestors and descendants): they never ran at the same time, so
    they are not counted. Only the local jobs are indexed (dicts, a trie
    only for subtree queries); every remote job is one lookup, so this is
    linear in the remote jobs (P7 R2-7, P9)."""
    local = list(local_jobs)
    result: Counter[tuple[str, str]] = Counter()
    if not local:
        return result
    index = _Indexes()
    for order, (_, dirs, _) in enumerate(local):
        index.add(order, dirs)
    for key, dirs in remote_jobs:
        found: dict[int, str] = {}

        def hit(job: int, path: str, kind: Kind, found: dict[int, str] = found) -> None:
            if job not in found:
                found[job] = path

        index.all_conflicts(dirs, hit)
        for order, path in found.items():
            rule, _, related = local[order]
            if key not in related:
                result[(path, rule)] += 1
    return result
