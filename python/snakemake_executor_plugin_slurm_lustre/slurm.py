"""The Slurm command line, as the plugin uses it (plan §1.1, §1.3).

Every call runs in its own session (``start_new_session``: a Ctrl-C of the
user's terminal does not kill it midway, R2) and has a timeout
(``slurm_cmd_timeout``, S2); a timeout counts as a failure of that call.

The plugin uses:

- ``sbatch --parsable`` with the job script on stdin;
- one ``squeue --me --noheader -o '%i|%T|%r|%j'`` per poll, filtered in the
  plugin by name (R1);
- ``squeue --me -t all`` and ``sacct --name ... -P`` for the existence check
  (V1); ``sacct --jobs ... -P`` for diagnostics. sacct's fixed-width output
  truncates states (``OUT_OF_ME+``), so it is always ``--parsable2``;
- ``scancel`` by id or by ``--me --name``;
- one ``sinfo --noheader -N -o '%N|%P|%m|%f'`` per run, for the memory of
  the nodes a worker can get (:func:`node_mem_cap`).

The **worker state rule** (W1): a worker has ended when its state is
terminal or it is absent from the default squeue listing; every other
listed state (CONFIGURING, COMPLETING, SUSPENDED, ...) means not ended.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import re
import signal
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

#: Slurm's terminal job states (squeue %T long names).
TERMINAL_STATES = frozenset(
    {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "NODE_FAIL",
        "PREEMPTED",
        "OUT_OF_MEMORY",
        "BOOT_FAIL",
        "DEADLINE",
    }
)


def is_terminal(state: str) -> bool:
    """Whether a squeue/sacct state is terminal. sacct writes
    ``CANCELLED by <uid>``; only the first word counts."""
    words = state.split()
    return bool(words) and words[0].rstrip("+") in TERMINAL_STATES


@dataclass(frozen=True)
class CmdResult:
    """The result of one Slurm command."""

    argv: tuple[str, ...]
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and self.error is None

    def describe(self) -> str:
        """One line for the log."""
        if self.timed_out:
            what = "timed out"
        elif self.error is not None:
            what = self.error
        else:
            what = f"exit status {self.returncode}"
        detail = self.stderr.strip().replace("\n", " | ")
        return f"{self.argv[0]} {what}" + (f": {detail}" if detail else "")


Runner = Callable[[Sequence[str], str | None, float], CmdResult]


#: Environment variables of the user's shell that change what the Slurm
#: commands do (input variables of sbatch/squeue/sacct/salloc/srun, the
#: cluster selection, the time format). They are removed from the
#: environment of every Slurm command, so that a poll can never be
#: filtered or reformatted behind the plugin's back (#17 B3).
BLOCKED_ENV_PREFIXES = ("SQUEUE_", "SACCT_", "SBATCH_", "SALLOC_", "SRUN_", "SCANCEL_")
BLOCKED_ENV = frozenset({"SLURM_CLUSTERS", "SLURM_TIME_FORMAT"})


def slurm_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for the Slurm commands: the plugin's own minus the
    variables that would change their options or output."""
    env = dict(os.environ if base is None else base)
    for name in list(env):
        if name in BLOCKED_ENV or name.startswith(BLOCKED_ENV_PREFIXES):
            del env[name]
    return env


def run_command(argv: Sequence[str], stdin: str | None, timeout: float) -> CmdResult:
    """Runs one command in a new session, with :func:`slurm_env`; kills its
    process group on timeout."""
    try:
        proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # Other jobs' names need not be UTF-8 (R2-6).
            errors="replace",
            start_new_session=True,
            close_fds=True,
            env=slurm_env(),
        )
    except OSError as e:
        return CmdResult(tuple(argv), None, "", "", error=f"cannot start: {e}")
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError, ValueError):
            proc.communicate(timeout=5)
        return CmdResult(tuple(argv), None, "", "", timed_out=True)
    return CmdResult(tuple(argv), proc.returncode, out, err)


@dataclass(frozen=True)
class QueueRow:
    """One line of squeue."""

    job_id: str
    name: str
    state: str
    reason: str = ""


@dataclass(frozen=True)
class AcctRow:
    """One line of sacct (-X, one row per job)."""

    job_id: str
    name: str
    state: str
    exit_code: str = ""
    reason: str = ""


class ParseError(ValueError):
    """Output of a Slurm command that the plugin cannot read."""


_STATE = re.compile(r"^[A-Z_]+$")


#: Every worker name starts with this (``sls-<run-id>-<seq>``).
WORKER_PREFIX = "sls-"
#: A squeue job id: plain, an array task (``123_4``, ``123_[1-5]``) or a
#: heterogeneous job component (``555+0``) (R3-1).
_JOB_ID = re.compile(r"^\d+(\+\d+)?(_\S+)?$")


def parse_squeue(
    text: str, with_reason: bool, ours: str | Iterable[str] = WORKER_PREFIX
) -> list[QueueRow]:
    """Parses ``%i|%T|%r|%j`` (or ``%i|%T|%j``) lines: the job name last,
    so a name containing ``|`` stays in one field.

    Fails closed (#17 B3, R2-6, R3-1): a line that does not parse (a job
    id, a state word) and contains ``ours`` (the run's worker prefix) raises
    :class:`ParseError`, so a garbled line of a worker is a failed poll and
    never "the worker is not listed". Other lines that do not parse belong
    to other jobs of the user and are skipped; they can never stand for one
    of the run's workers."""
    prefixes = (ours,) if isinstance(ours, str) else tuple(ours)
    rows = []
    head = 3 if with_reason else 2
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.strip().split("|", head)
        if (
            len(parts) <= head
            or not _JOB_ID.match(parts[0])
            or not _STATE.match(parts[1])
        ):
            if any(p in line for p in prefixes):
                raise ParseError(f"unexpected squeue line {line!r}")
            continue
        reason = parts[2] if with_reason else ""
        rows.append(QueueRow(parts[0], parts[head], parts[1], reason))
    return rows


def parse_sacct(text: str) -> list[AcctRow]:
    """Parses ``sacct -X -n -P -o JobID,JobName,State,ExitCode`` output.
    Steps (``123.batch``) are skipped in case ``-X`` was ignored."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) < 3:
            continue
        job_id = parts[0]
        if "." in job_id:
            continue
        exit_code = parts[3] if len(parts) > 3 else ""
        reason = parts[4] if len(parts) > 4 else ""
        rows.append(AcctRow(job_id, parts[1], parts[2], exit_code, reason))
    return rows


def parse_sbatch_parsable(text: str) -> str | None:
    """``sbatch --parsable`` prints ``<id>`` or ``<id>;<cluster>``."""
    for line in text.splitlines():
        first = line.strip().split(";")[0]
        if first.isdigit():
            return first
    return None


@dataclass(frozen=True)
class NodeRow:
    """One line of ``sinfo -N -o '%N|%P|%m|%f'``: a node in one partition."""

    name: str
    partition: str
    #: The partition is the default one (sinfo marks it with ``*``).
    default: bool
    #: RealMemory (MiB).
    mem_mib: int
    features: frozenset[str]


def parse_sinfo_nodes(text: str) -> list[NodeRow]:
    """Parses ``%N|%P|%m|%f`` lines; lines that do not parse are skipped."""
    rows = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) != 4:
            continue
        name, partition, mem, features = parts
        digits = re.match(r"\d+", mem.strip())
        if not name or not partition or digits is None:
            continue
        rows.append(
            NodeRow(
                name=name,
                partition=partition.rstrip("*"),
                default=partition.endswith("*"),
                mem_mib=int(digits.group()),
                features=frozenset(f for f in features.split(",") if f),
            )
        )
    return rows


class ConstraintSyntax(ValueError):
    """A ``--constraint`` the plugin cannot evaluate."""


_CONSTRAINT_TOKEN = re.compile(r"\s*(?:([A-Za-z0-9_.:+-]+)|([&|()\[\]]))")


def constraint_matcher(expr: str) -> Callable[[frozenset[str]], bool]:
    """A predicate on a node's features for a Slurm ``--constraint``.

    Supported: feature names, ``&`` (and), ``|`` (or) and grouping with
    ``(...)`` or ``[...]``; ``&`` binds tighter than ``|``. A bracket's
    "all nodes the same" meaning does not matter for one node. Anything
    else (counts ``feature*N``, ``,``, ``!``, …) raises
    :class:`ConstraintSyntax`. An empty expression matches every node."""
    tokens: list[str] = []
    pos = 0
    text = expr.strip()
    while pos < len(text):
        m = _CONSTRAINT_TOKEN.match(text, pos)
        if m is None or m.end() == pos:
            raise ConstraintSyntax(f"unsupported constraint {expr!r} at {text[pos:]!r}")
        tokens.append(m.group(1) or m.group(2))
        pos = m.end()
    if not tokens:
        return lambda features: True
    index = 0
    closing = {"(": ")", "[": "]"}

    def peek() -> str | None:
        return tokens[index] if index < len(tokens) else None

    def take() -> str:
        nonlocal index
        if index >= len(tokens):
            raise ConstraintSyntax(f"unexpected end of constraint {expr!r}")
        index += 1
        return tokens[index - 1]

    Pred = Callable[[frozenset[str]], bool]

    def alternatives() -> Pred:
        parts = [conjunction()]
        while peek() == "|":
            take()
            parts.append(conjunction())
        return lambda f: any(p(f) for p in parts)

    def conjunction() -> Pred:
        parts = [atom()]
        while peek() == "&":
            take()
            parts.append(atom())
        return lambda f: all(p(f) for p in parts)

    def atom() -> Pred:
        token = take()
        if token in closing:
            inner = alternatives()
            if take() != closing[token]:
                raise ConstraintSyntax(f"unbalanced brackets in constraint {expr!r}")
            return inner
        if token in "&|)]":
            raise ConstraintSyntax(f"unexpected {token!r} in constraint {expr!r}")
        return lambda f: token in f

    pred = alternatives()
    if index != len(tokens):
        raise ConstraintSyntax(f"unexpected {tokens[index]!r} in constraint {expr!r}")
    return pred


@dataclass(frozen=True)
class NodeMemCap:
    """The largest RealMemory of the nodes a worker can get."""

    mem_mib: int
    nodes: int
    partition: str


def node_mem_cap(rows: Sequence[NodeRow], constraint: str) -> NodeMemCap:
    """The largest RealMemory among the nodes of the default partition (all
    partitions if none is marked) whose features satisfy ``constraint``.
    Raises :class:`ConstraintSyntax` for a constraint it cannot evaluate and
    ``ValueError`` when no node matches."""
    match = constraint_matcher(constraint)
    default = [r for r in rows if r.default] or list(rows)
    nodes = [r for r in default if match(r.features)]
    if not nodes:
        raise ValueError(
            f"no node{' of partition ' + default[0].partition if default else ''} "
            f"matches the constraint {constraint!r}"
        )
    partitions = sorted({r.partition for r in nodes})
    return NodeMemCap(
        mem_mib=max(r.mem_mib for r in nodes),
        nodes=len({r.name for r in nodes}),
        partition=",".join(partitions),
    )


def sacct_time(unix: float) -> str:
    """A time for ``sacct -S`` (local time, whole seconds, rounded down)."""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(int(unix)))


class SlurmCli:
    """The Slurm commands the plugin runs; ``runner`` is replaceable in tests."""

    def __init__(self, timeout: float, runner: Runner = run_command) -> None:
        self.timeout = timeout
        self.runner = runner
        #: Every call made (tests count them).
        self.calls: list[tuple[str, ...]] = []
        #: The name prefix of the run's workers (fail-closed parsing).
        self.worker_prefix = WORKER_PREFIX
        #: The prefixes of dead runs whose workers this run recovers or
        #: adopted (P7): their garbled lines fail closed too.
        self.adopted_prefixes: set[str] = set()

    def prefixes(self) -> tuple[str, ...]:
        """The worker name prefixes whose garbled squeue lines fail a poll."""
        return (self.worker_prefix, *sorted(self.adopted_prefixes))

    def _run(self, argv: Sequence[str], stdin: str | None = None) -> CmdResult:
        self.calls.append(tuple(argv))
        return self.runner(argv, stdin, self.timeout)

    def sbatch(
        self, script: str, options: Sequence[str] = ()
    ) -> tuple[str | None, CmdResult]:
        """Submits a job script given on stdin; returns the job id (None if
        sbatch failed or printed no id). ``options`` repeat the script's
        critical ``#SBATCH`` lines on the command line, which wins over
        both the script and any environment variable (#17 B3)."""
        result = self._run(["sbatch", "--parsable", *options], script)
        if not result.ok:
            return None, result
        return parse_sbatch_parsable(result.stdout), result

    def squeue_me(self) -> tuple[list[QueueRow] | None, CmdResult]:
        """All of the user's jobs in the default listing (not ended)."""
        result = self._run(["squeue", "--me", "--noheader", "-o", "%i|%T|%r|%j"])
        if not result.ok:
            return None, result
        try:
            return (
                parse_squeue(result.stdout, True, self.prefixes()),
                result,
            )
        except ParseError as e:
            return None, dataclasses.replace(result, error=str(e))

    def squeue_all_names(
        self, names: Sequence[str]
    ) -> tuple[list[QueueRow] | None, CmdResult]:
        """The user's jobs with these exact names, ended ones included
        (``-t all``, within MinJobAge)."""
        result = self._run(
            [
                "squeue",
                "--me",
                "-t",
                "all",
                "--noheader",
                "-o",
                "%i|%T|%j",
                f"--name={','.join(names)}",
            ]
        )
        if not result.ok:
            return None, result
        wanted = set(names)
        try:
            parsed = parse_squeue(result.stdout, False, self.prefixes())
        except ParseError as e:
            return None, dataclasses.replace(result, error=str(e))
        return [r for r in parsed if r.name in wanted], result

    def sacct_names(
        self, names: Sequence[str], start: float
    ) -> tuple[list[AcctRow] | None, CmdResult]:
        """Accounting records of jobs with these exact names since ``start``."""
        result = self._run(
            [
                "sacct",
                f"--name={','.join(names)}",
                "-S",
                sacct_time(start),
                "-X",
                "-n",
                "-P",
                "-o",
                "JobID,JobName,State,ExitCode",
            ]
        )
        if not result.ok:
            return None, result
        wanted = set(names)
        return [r for r in parse_sacct(result.stdout) if r.name in wanted], result

    def sacct_ids(self, ids: Sequence[str]) -> tuple[list[AcctRow] | None, CmdResult]:
        """Accounting records of these job ids (diagnostics only), with the
        pending reason."""
        result = self._run(
            [
                "sacct",
                f"--jobs={','.join(ids)}",
                "-X",
                "-n",
                "-P",
                "-o",
                "JobID,JobName,State,ExitCode,Reason",
            ]
        )
        if not result.ok:
            return None, result
        return parse_sacct(result.stdout), result

    def scancel_ids(self, ids: Iterable[str]) -> CmdResult | None:
        ids = sorted(set(ids), key=int)
        if not ids:
            return None
        return self._run(["scancel", *ids])

    def scancel_name(self, name: str) -> CmdResult:
        return self._run(["scancel", "--me", f"--name={name}"])

    def sinfo_nodes(self) -> tuple[list[NodeRow] | None, CmdResult]:
        """Every node with its partition, RealMemory and features."""
        result = self._run(["sinfo", "--noheader", "-N", "-o", "%N|%P|%m|%f"])
        if not result.ok:
            return None, result
        return parse_sinfo_nodes(result.stdout), result


# ---------------------------------------------------------------------------
# The existence check (plan §1.1, V1, W1, W2, W3, W6, #14 F1).


class Existence(Enum):
    RUNNING = "found, not ended"
    ENDED = "found, ended"
    NOT_FOUND = "not found"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class ExistenceVerdict:
    kind: Existence
    job_id: str | None = None
    detail: str = ""


def existence_verdict(
    queue_rows: list[QueueRow] | None,
    acct_rows: list[AcctRow] | None,
    manifest_exists: bool,
) -> ExistenceVerdict:
    """Combines the answers of the existence check for one worker name.

    ``queue_rows``/``acct_rows`` are None when the call failed. A positive
    answer from any source means found; *ended* additionally needs an
    answering squeue (a sacct hit alone never means ended, #14 F1).
    """
    if queue_rows:
        live = [r for r in queue_rows if not is_terminal(r.state)]
        if live:
            return ExistenceVerdict(Existence.RUNNING, live[0].job_id, live[0].state)
        row = queue_rows[0]
        return ExistenceVerdict(Existence.ENDED, row.job_id, row.state)
    acct_hit = acct_rows[0] if acct_rows else None
    if acct_hit is not None or manifest_exists:
        job_id = acct_hit.job_id if acct_hit is not None else None
        detail = acct_hit.state if acct_hit is not None else "manifest exists"
        if queue_rows is not None:
            # squeue answered and does not list it: ended long ago.
            return ExistenceVerdict(Existence.ENDED, job_id, detail)
        return ExistenceVerdict(Existence.RUNNING, job_id, detail)
    if queue_rows is not None and acct_rows is not None:
        return ExistenceVerdict(Existence.NOT_FOUND)
    return ExistenceVerdict(Existence.INCONCLUSIVE)


@dataclass
class ExistenceQuery:
    """One batched existence check for several worker names (W8)."""

    names: list[str]
    start: float
    #: Whether a worker's manifest exists; asked only for names that
    #: ``squeue -t all`` answered and did not list (go-dark, #17 B5).
    manifest_exists: Callable[[str], bool] = lambda name: False

    def run(self, cli: SlurmCli) -> dict[str, ExistenceVerdict]:
        queue, _ = cli.squeue_all_names(self.names)
        acct, _ = cli.sacct_names(self.names, self.start)
        result = {}
        for name in self.names:
            q = None if queue is None else [r for r in queue if r.name == name]
            a = None if acct is None else [r for r in acct if r.name == name]
            manifest = q == [] and self.manifest_exists(name)
            result[name] = existence_verdict(q, a, manifest)
        return result
