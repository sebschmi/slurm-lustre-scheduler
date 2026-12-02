"""Slurm command line: parsing, timeouts, the existence check (plan §1.1)."""

import os
import time
from collections.abc import Sequence

import pytest

from snakemake_executor_plugin_slurm_lustre.slurm import (
    AcctRow,
    CmdResult,
    Existence,
    ExistenceQuery,
    ParseError,
    QueueRow,
    SlurmCli,
    existence_verdict,
    is_terminal,
    parse_sacct,
    parse_sbatch_parsable,
    parse_squeue,
    run_command,
    slurm_env,
)


def test_squeue_parsing_keeps_all_states() -> None:
    text = (
        "101|sls-a-1|PENDING|BadConstraints\n"
        "102|sls-a-2|CONFIGURING|None\n"
        "103|sls-a-3|SUSPENDED|None\n"
        "104|odd|name|RUNNING|None\n"  # a name with | (another job of the user)
        "\n"
    )
    rows = parse_squeue(text, with_reason=True)
    assert rows == [
        QueueRow("101", "sls-a-1", "PENDING", "BadConstraints"),
        QueueRow("102", "sls-a-2", "CONFIGURING", "None"),
        QueueRow("103", "sls-a-3", "SUSPENDED", "None"),
        QueueRow("104", "odd|name", "RUNNING", "None"),
    ]
    assert parse_squeue("5|x|COMPLETED\n", with_reason=False) == [
        QueueRow("5", "x", "COMPLETED")
    ]


@pytest.mark.parametrize(
    "line",
    ["100 sls-x PENDING", "x|sls-a|PENDING|r", "100|sls-a|pending|r", "100|R"],
)
def test_unparseable_squeue_lines_fail_the_poll(line: str) -> None:
    """B3: a line that does not have the requested shape fails the whole
    poll (fail closed); it is never skipped."""
    with pytest.raises(ParseError):
        parse_squeue(f"101|sls-a-1|RUNNING|None\n{line}\n", with_reason=True)

    def runner(argv: Sequence[str], stdin: str | None, timeout: float) -> CmdResult:
        return _ok(argv, line + "\n")

    rows, result = SlurmCli(5, runner).squeue_me()
    assert rows is None
    assert not result.ok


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
            return _ok(argv, "77|sls-x-1|COMPLETED\n78|other|RUNNING\n")
        return _ok(argv)

    cli = SlurmCli(5, runner)
    job_id, _ = cli.sbatch("#!/bin/bash\n")
    assert job_id == "77"
    assert calls[-1] == (("sbatch", "--parsable"), "#!/bin/bash\n")
    cli.squeue_me()
    assert last(cli) == ("squeue", "--me", "--noheader", "-o", "%i|%j|%T|%r")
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
            return _ok(argv, "5|w-2|PENDING\n")
        return _ok(argv, "6|w-3|COMPLETED|0:0\n")

    asked: list[str] = []

    def manifest(name: str) -> bool:
        asked.append(name)
        return False

    query = ExistenceQuery(["w-1", "w-2", "w-3"], 0.0, manifest)
    verdicts = query.run(SlurmCli(5, runner))
    # One squeue -t all and one sacct --name=a,b,c for all workers (W8).
    assert [c[0] for c in calls] == ["squeue", "sacct"]
    assert "--name=w-1,w-2,w-3" in calls[0]
    assert verdicts["w-1"].kind is Existence.NOT_FOUND
    assert verdicts["w-2"].kind is Existence.RUNNING
    assert verdicts["w-2"].job_id == "5"
    assert verdicts["w-3"].kind is Existence.ENDED
    assert verdicts["w-3"].job_id == "6"
    # B5: the manifest is looked at only for names squeue answered without.
    assert asked == ["w-1", "w-3"]
