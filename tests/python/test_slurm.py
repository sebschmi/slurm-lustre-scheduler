"""Slurm command line: parsing, timeouts, the existence check (plan §1.1)."""

import os
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from snakemake_executor_plugin_slurm_lustre.slurm import (
    AcctRow,
    CmdResult,
    ConstraintSyntax,
    Existence,
    ExistenceQuery,
    ParseError,
    QueueRow,
    SlurmCli,
    constraint_matcher,
    existence_verdict,
    is_terminal,
    node_mem_cap,
    parse_sacct,
    parse_sbatch_parsable,
    parse_sinfo_nodes,
    parse_squeue,
    run_command,
    slurm_env,
)


def test_squeue_parsing_keeps_all_states() -> None:
    text = (
        "101|PENDING|BadConstraints|sls-a-1\n"
        "102|CONFIGURING|None|sls-a-2\n"
        "103|SUSPENDED|None|sls-a-3\n"
        "104|RUNNING|None|odd|name\n"  # a name with | (another job of the user)
        "\n"
    )
    rows = parse_squeue(text, with_reason=True)
    assert rows == [
        QueueRow("101", "sls-a-1", "PENDING", "BadConstraints"),
        QueueRow("102", "sls-a-2", "CONFIGURING", "None"),
        QueueRow("103", "sls-a-3", "SUSPENDED", "None"),
        QueueRow("104", "odd|name", "RUNNING", "None"),
    ]
    assert parse_squeue("5|COMPLETED|x\n", with_reason=False) == [
        QueueRow("5", "x", "COMPLETED")
    ]


@pytest.mark.parametrize(
    "line",
    ["100 sls-x PENDING", "x|PENDING|r|sls-a", "100|pending|r|sls-a", "100|R|sls-a"],
)
def test_unparseable_squeue_lines_fail_the_poll(line: str) -> None:
    """B3: a line that could be one of the plugin's workers and does not
    have the requested shape fails the whole poll (fail closed)."""
    with pytest.raises(ParseError):
        parse_squeue(f"101|RUNNING|None|sls-a-1\n{line}\n", with_reason=True)

    def runner(argv: Sequence[str], stdin: str | None, timeout: float) -> CmdResult:
        return _ok(argv, line + "\n")

    rows, result = SlurmCli(5, runner).squeue_me()
    assert rows is None
    assert not result.ok


def test_foreign_odd_lines_do_not_fail_the_poll() -> None:
    """R2-6, R3-1: another job's odd line (a newline in its name) is
    skipped, also when it is the only line; het and array ids are read."""
    text = "100|RUNNING|None|sls-x-1\n101|PENDING|Priority|two\nlines\n"
    assert [r.job_id for r in parse_squeue(text, with_reason=True)] == ["100", "101"]
    assert parse_squeue("garbage\n", with_reason=True) == []
    text = "555+0|RUNNING|None|het\n555+1|RUNNING|None|het\n123_[1-5]|PENDING|x|a\n"
    assert [r.job_id for r in parse_squeue(text, True)] == [
        "555+0",
        "555+1",
        "123_[1-5]",
    ]
    # Fail closed only on lines of the given run's workers.
    with pytest.raises(ParseError):
        parse_squeue("100 sls-run-1 RUNNING\n", True, "sls-run-")
    assert parse_squeue("100 sls-other-1 RUNNING\n", True, "sls-run-") == []


def test_non_utf8_squeue_output_is_read(tmp_path: Path) -> None:
    """R2-6: the commands' output is decoded leniently."""
    squeue = tmp_path / "squeue"
    squeue.write_bytes(
        b"#!/bin/sh\n"
        b"printf '100|RUNNING|None|sls-x\\n101|PENDING|Priority|caf\\351\\n'\n"
    )
    squeue.chmod(0o755)
    result = run_command([str(squeue)], None, 10)
    assert result.ok
    rows = parse_squeue(result.stdout, with_reason=True)
    assert [r.job_id for r in rows] == ["100", "101"]


def test_slurm_env_drops_overrides() -> None:
    """B3: the user's SQUEUE_*/SACCT_*/SBATCH_*/... variables and the
    cluster and time-format selections never reach the Slurm commands."""
    env = slurm_env(
        {
            "PATH": "/bin",
            "SQUEUE_STATES": "R",
            "SQUEUE_FORMAT": "%i",
            "SACCT_FORMAT": "x",
            "SBATCH_REQUEUE": "1",
            "SALLOC_PARTITION": "p",
            "SRUN_CPUS_PER_TASK": "4",
            "SLURM_CLUSTERS": "other",
            "SLURM_TIME_FORMAT": "relative",
            "SLURM_CONF": "/etc/slurm/slurm.conf",
            "FAKE_SLURM_STATE": "/s",
        }
    )
    assert env == {
        "PATH": "/bin",
        "SLURM_CONF": "/etc/slurm/slurm.conf",
        "FAKE_SLURM_STATE": "/s",
    }


def test_commands_run_with_the_clean_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SQUEUE_STATES", "R")
    result = run_command(["env"], None, 10)
    assert "SQUEUE_STATES" not in result.stdout


def test_sacct_parsable2() -> None:
    # --parsable2: no truncation (OUT_OF_MEMORY), "CANCELLED by <uid>".
    text = (
        "7|sls-a-1|OUT_OF_MEMORY|0:125\n"
        "8|sls-a-2|CANCELLED by 1000|0:15\n"
        "8.batch|batch|CANCELLED|0:15\n"
    )
    assert parse_sacct(text) == [
        AcctRow("7", "sls-a-1", "OUT_OF_MEMORY", "0:125"),
        AcctRow("8", "sls-a-2", "CANCELLED by 1000", "0:15"),
    ]


def test_worker_state_rule() -> None:
    for state in ("COMPLETED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED by 12"):
        assert is_terminal(state)
    # W1: CG, SUSPENDED, CONFIGURING and the rest are not ended.
    for state in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", ""):
        assert not is_terminal(state)


def test_sbatch_parsable_output() -> None:
    assert parse_sbatch_parsable("1234\n") == "1234"
    assert parse_sbatch_parsable("1234;turso\n") == "1234"
    assert parse_sbatch_parsable("garbage\n") is None


def last(cli: SlurmCli) -> tuple[str, ...]:
    return cli.calls[-1]


def _ok(argv: Sequence[str], stdout: str = "") -> CmdResult:
    return CmdResult(tuple(argv), 0, stdout, "")


def test_commands_and_options() -> None:
    calls: list[tuple[tuple[str, ...], str | None]] = []

    def runner(argv: Sequence[str], stdin: str | None, timeout: float) -> CmdResult:
        calls.append((tuple(argv), stdin))
        if argv[0] == "sbatch":
            return _ok(argv, "77\n")
        if argv[0] == "squeue" and "-t" in argv:
            return _ok(argv, "77|COMPLETED|sls-x-1\n78|RUNNING|other\n")
        return _ok(argv)

    cli = SlurmCli(5, runner)
    job_id, _ = cli.sbatch("#!/bin/bash\n")
    assert job_id == "77"
    assert calls[-1] == (("sbatch", "--parsable"), "#!/bin/bash\n")
    cli.squeue_me()
    assert last(cli) == ("squeue", "--me", "--noheader", "-o", "%i|%T|%r|%j")
    rows, _ = cli.squeue_all_names(["sls-x-1"])
    assert rows == [QueueRow("77", "sls-x-1", "COMPLETED")]
    assert "--name=sls-x-1" in last(cli)
    cli.sacct_names(["a", "b"], 0)
    argv = last(cli)
    assert "--name=a,b" in argv
    assert "-P" in argv
    assert "-X" in argv
    cli.scancel_ids(["10", "9", "10"])
    assert last(cli) == ("scancel", "9", "10")
    cli.scancel_name("sls-x-2")
    assert last(cli) == ("scancel", "--me", "--name=sls-x-2")


def test_slurm_call_timeout(tmp_path: os.PathLike[str]) -> None:
    start = time.monotonic()
    result = run_command(["sh", "-c", "sleep 30 & sleep 30"], None, 0.5)
    assert result.timed_out
    assert not result.ok
    assert time.monotonic() - start < 10
    assert "timed out" in result.describe()


def test_command_runs_in_its_own_session() -> None:
    result = run_command(
        ["python3", "-c", "import os; print(os.getsid(0) == os.getpid())"], None, 10
    )
    assert result.ok
    assert result.stdout.strip() == "True"


def test_missing_command_is_a_failure() -> None:
    result = run_command(["/nonexistent/sbatch"], None, 1)
    assert not result.ok
    assert result.error is not None


Q = QueueRow
A = AcctRow


@pytest.mark.parametrize(
    ("queue", "acct", "manifest", "kind"),
    [
        # squeue lists it running: found, not ended (CG and S included).
        (
            [Q("1", "n", "COMPLETING")],
            [A("1", "n", "COMPLETED")],
            False,
            Existence.RUNNING,
        ),
        ([Q("1", "n", "SUSPENDED")], None, False, Existence.RUNNING),
        # squeue lists a terminal state: ended.
        ([Q("1", "n", "COMPLETED")], [], False, Existence.ENDED),
        # squeue answered without it, sacct has it: ended long ago.
        ([], [A("1", "n", "COMPLETED")], False, Existence.ENDED),
        ([], [], True, Existence.ENDED),
        # #14 F1: a sacct hit alone (squeue failed) never means ended.
        (None, [A("1", "n", "COMPLETED")], False, Existence.RUNNING),
        (None, [], True, Existence.RUNNING),
        # All answered, nothing: not found.
        ([], [], False, Existence.NOT_FOUND),
        # Something failed and nothing was found: inconclusive.
        (None, [], False, Existence.INCONCLUSIVE),
        ([], None, False, Existence.INCONCLUSIVE),
        (None, None, False, Existence.INCONCLUSIVE),
    ],
)
def test_existence_check_outcomes(
    queue: list[QueueRow] | None,
    acct: list[AcctRow] | None,
    manifest: bool,
    kind: Existence,
) -> None:
    assert existence_verdict(queue, acct, manifest).kind is kind


def test_existence_checks_are_batched() -> None:
    calls: list[tuple[str, ...]] = []

    def runner(argv: Sequence[str], stdin: str | None, timeout: float) -> CmdResult:
        calls.append(tuple(argv))
        if argv[0] == "squeue":
            return _ok(argv, "5|PENDING|sls-w-2\n")
        return _ok(argv, "6|sls-w-3|COMPLETED|0:0\n")

    asked: list[str] = []

    def manifest(name: str) -> bool:
        asked.append(name)
        return False

    query = ExistenceQuery(["sls-w-1", "sls-w-2", "sls-w-3"], 0.0, manifest)
    verdicts = query.run(SlurmCli(5, runner))
    # One squeue -t all and one sacct --name=a,b,c for all workers (W8).
    assert [c[0] for c in calls] == ["squeue", "sacct"]
    assert "--name=sls-w-1,sls-w-2,sls-w-3" in calls[0]
    assert verdicts["sls-w-1"].kind is Existence.NOT_FOUND
    assert verdicts["sls-w-2"].kind is Existence.RUNNING
    assert verdicts["sls-w-2"].job_id == "5"
    assert verdicts["sls-w-3"].kind is Existence.ENDED
    assert verdicts["sls-w-3"].job_id == "6"
    # B5: the manifest is looked at only for names squeue answered without.
    assert asked == ["sls-w-1", "sls-w-3"]


def test_parse_squeue_fails_closed_for_every_given_prefix() -> None:
    """P7: the prefixes of adopted runs' workers fail closed as well."""
    from snakemake_executor_plugin_slurm_lustre.slurm import ParseError, parse_squeue

    text = "garbled|sls-B-1\n"
    assert parse_squeue(text, False, "sls-A-") == []
    with pytest.raises(ParseError):
        parse_squeue(text, False, ("sls-A-", "sls-B-"))


# ---------------------------------------------------------------------------
# The node memory cap (sinfo).

#: As turso shows it (tasks/tse-turso-facts): ukko3 nodes are the only ones
#: with ``ukko&c``; ukko2-pekka has more memory but no ``ukko`` feature.
TURSO_SINFO = (
    "ukko3-801|turso*|514000|c,amd,zen2,u8,ukko\n"
    "ukko3-802|turso*|514000|c,amd,zen2,u8,ukko\n"
    "kale-601|turso*|384000|c,intel,skylake,k6,kale\n"
    "ukko2-pekka|turso*|3095000|c,intel,broadwell\n"
    "dgx1-01|gpu|513000|g,dgx1\n"
    "garbled line\n"
    "nomem|turso*|N/A|c\n"
)


def test_sinfo_parsing() -> None:
    rows = parse_sinfo_nodes(TURSO_SINFO)
    assert [r.name for r in rows] == [
        "ukko3-801",
        "ukko3-802",
        "kale-601",
        "ukko2-pekka",
        "dgx1-01",
    ]
    assert rows[0].partition == "turso"
    assert rows[0].default
    assert not rows[4].default
    assert rows[0].mem_mib == 514000
    assert rows[0].features == frozenset({"c", "amd", "zen2", "u8", "ukko"})


@pytest.mark.parametrize(
    ("expr", "features", "expected"),
    [
        ("ukko&c", {"c", "ukko"}, True),
        ("ukko&c", {"c"}, False),
        ("ukko & c", {"c", "ukko", "amd"}, True),
        ("kale|ukko", {"kale"}, True),
        ("kale|ukko", {"c"}, False),
        ("c&(kale|ukko)", {"c", "ukko"}, True),
        ("c&[kale|ukko]", {"c", "kale"}, True),
        ("c&[kale|ukko]", {"kale"}, False),
        # & binds tighter than |.
        ("a|b&c", {"a"}, True),
        ("a|b&c", {"b"}, False),
        ("", {"x"}, True),
    ],
)
def test_constraint_matcher(expr: str, features: set[str], expected: bool) -> None:
    assert constraint_matcher(expr)(frozenset(features)) is expected


@pytest.mark.parametrize(
    "expr", ["ukko*2", "a,b", "!gpu", "(a|b", "a|", "a)", "a&&b", "[a]]"]
)
def test_constraint_matcher_refuses_unknown_syntax(expr: str) -> None:
    with pytest.raises(ConstraintSyntax):
        constraint_matcher(expr)


def test_node_mem_cap_of_the_matching_nodes() -> None:
    rows = parse_sinfo_nodes(TURSO_SINFO)
    cap = node_mem_cap(rows, "ukko&c")
    assert (cap.mem_mib, cap.nodes, cap.partition) == (514000, 2, "turso")
    # Without the ukko feature the broadwell nodes qualify; GPU nodes are in
    # another partition (workers get the default one).
    assert node_mem_cap(rows, "c").mem_mib == 3095000
    assert node_mem_cap(rows, "kale").mem_mib == 384000
    assert node_mem_cap(rows, "").mem_mib == 3095000
    with pytest.raises(ValueError, match="matches the constraint"):
        node_mem_cap(rows, "dgx1")
    # No default partition marked: every partition counts.
    plain = parse_sinfo_nodes(TURSO_SINFO.replace("*", ""))
    assert node_mem_cap(plain, "dgx1").mem_mib == 513000


def test_sinfo_call() -> None:
    calls: list[tuple[str, ...]] = []

    def runner(argv: Sequence[str], stdin: str | None, timeout: float) -> CmdResult:
        calls.append(tuple(argv))
        return CmdResult(tuple(argv), 0, TURSO_SINFO, "")

    rows, result = SlurmCli(5, runner).sinfo_nodes()
    assert result.ok
    assert rows is not None
    assert len(rows) == 5
    assert calls == [("sinfo", "--noheader", "-N", "-o", "%N|%P|%m|%f")]

    def failing(argv: Sequence[str], stdin: str | None, timeout: float) -> CmdResult:
        return CmdResult(tuple(argv), 1, "", "sinfo: error")

    rows, result = SlurmCli(5, failing).sinfo_nodes()
    assert rows is None
    assert not result.ok
