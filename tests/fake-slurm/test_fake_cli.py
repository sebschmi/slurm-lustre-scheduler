"""CLI surface: options and output formats of sbatch, squeue, sacct, scancel."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm
from fake_slurm.testing import wait_file, write_script


def test_fake_slurm_cli_surface(fake: FakeSlurm, workdir: Path) -> None:
    """The calls of plan §1.1/§1.3 work end to end on the fake (X1)."""
    script = write_script(
        workdir / "w.sh",
        "echo hello from $SLURM_JOB_ID\nsleep 1\n",
        "#SBATCH --cpus-per-task=2\n#SBATCH --mem=100\n#SBATCH --time=5\n"
        "#SBATCH --constraint=ukko&c\n#SBATCH --no-requeue\n"
        "#SBATCH --signal=B:USR1@30\n"
        f"#SBATCH --output={workdir}/slurm-%j.out\n"
        "#SBATCH --job-name=sls-run1-0\n",
    )
    res = fake.run("sbatch", "--parsable", str(script), cwd=workdir)
    assert res.returncode == 0, res.stderr
    assert re.fullmatch(r"\d+\n", res.stdout)
    job_id = int(res.stdout)

    res = fake.run("squeue", "--me", "--noheader", "-o", "%i|%j|%T|%r")
    assert res.returncode == 0
    assert res.stdout.startswith(f"{job_id}|sls-run1-0|")

    job = fake.wait(job_id)
    assert job.state == "COMPLETED"
    assert (workdir / f"slurm-{job_id}.out").read_text() == f"hello from {job_id}\n"
    assert job.cpus_per_task == 2
    assert job.mem_mib == 100
    assert job.time_limit_min == 5
    assert job.constraint == "ukko&c"
    assert job.requeue is False
    assert job.signal == (10, "USR1", 30, True)

    # Ended: gone from the default listing, still in -t all and in sacct.
    assert fake.run("squeue", "--me", "--noheader", "-o", "%i|%j|%T|%r").stdout == ""
    res = fake.run("squeue", "--me", "-t", "all", "--noheader", "-o", "%i|%j|%T")
    assert res.stdout == f"{job_id}|sls-run1-0|COMPLETED\n"
    res = fake.run(
        "sacct", f"--jobs={job_id}", "-X", "-n", "-o", "JobID,State", "--parsable2"
    )
    assert res.stdout == f"{job_id}|COMPLETED\n"
    res = fake.run(
        "sacct",
        "--name=sls-run1-0",
        "-S",
        "now-1hours",
        "-X",
        "-n",
        "-o",
        "JobID,State",
    )
    assert res.stdout == f"{job_id:<12d}  COMPLETED \n"

    # scancel of an ended job is silently ignored (rc 0), like real scancel.
    assert fake.run("scancel", str(job_id)).returncode == 0
    res = fake.run("scancel", "--me", "--name=sls-run1-0")
    assert res.returncode == 0


def test_prefix_name_returns_nothing(fake: FakeSlurm, workdir: Path) -> None:
    """--name matches exact names only, in squeue, sacct and scancel (R1)."""
    script = write_script(workdir / "s.sh", "sleep 30\n")
    job_id = fake.sbatch(script, "-J", "sls-abc-12", cwd=workdir)
    fake.wait(job_id, {"RUNNING"})
    for name in ("sls-abc-1", "sls-abc-", "sls", "sls-abc-12x", "*"):
        res = fake.run("squeue", "--me", "--noheader", "--name", name, "-o", "%i")
        assert (res.returncode, res.stdout) == (0, ""), name
        res = fake.run("squeue", "--me", "-t", "all", "-h", f"--name={name}")
        assert (res.returncode, res.stdout) == (0, ""), name
        res = fake.run("sacct", f"--name={name}", "-X", "-n", "-o", "JobID,State")
        assert (res.returncode, res.stdout) == (0, ""), name
        res = fake.run("scancel", "--me", f"--name={name}")
        assert res.returncode == 0
    assert fake.job(job_id).state == "RUNNING"
    res = fake.run("squeue", "--me", "-h", "--name=other,sls-abc-12", "-o", "%i")
    assert res.stdout == f"{job_id}\n"
    res = fake.run("scancel", "--me", "--name=sls-abc-12")
    assert res.returncode == 0
    assert fake.wait(job_id).state == "CANCELLED"


def test_squeue_default_format_and_header(fake: FakeSlurm, workdir: Path) -> None:
    script = write_script(workdir / "s.sh", "sleep 30\n")
    job_id = fake.sbatch(script, "-J", "averyverylongname", cwd=workdir)
    fake.wait(job_id, {"RUNNING"})
    lines = fake.run("squeue").stdout.splitlines()
    assert lines[0] == (
        "             JOBID PARTITION     NAME     USER ST       TIME  NODES "
        "NODELIST(REASON)"
    )
    assert re.fullmatch(
        rf" +{job_id}     turso averyver .{{8}}  R +\d:\d\d +1 fakenode01", lines[1]
    ), lines[1]
    res = fake.run("squeue", "-o", "%i|%j|%T|%r")
    assert res.stdout.splitlines()[0] == "JOBID|NAME|STATE|REASON"
    res = fake.run("squeue", "-h", "-o", "%.5i|%3j|%t")
    assert res.stdout == f"{job_id:>5d}|ave|R\n"
    assert fake.run("squeue", "-o", "%Q").returncode == 1


def test_squeue_single_unknown_job_id_exits_1(fake: FakeSlurm, workdir: Path) -> None:
    """One unknown (or purged) id: exit 1 and the error of real squeue;
    several ids: the unknown ones are ignored (checked on turso)."""
    res = fake.run("squeue", "-j", "999999")
    assert res.returncode == 1
    assert res.stderr == "slurm_load_jobs error: Invalid job id specified\n"
    res = fake.run("squeue", "--jobs=999999", "-t", "all", "-h")
    assert res.returncode == 1
    res = fake.run("squeue", "-j", "999998,999999", "-h")
    assert (res.returncode, res.stdout) == (0, "")
    job_id = fake.sbatch(write_script(workdir / "s.sh", "sleep 30\n"), cwd=workdir)
    fake.wait(job_id, {"RUNNING"})
    res = fake.run("squeue", f"-j{job_id},999999", "-h", "-o", "%i")
    assert (res.returncode, res.stdout) == (0, f"{job_id}\n")
    res = fake.run("squeue", "-j", str(job_id), "-h", "-o", "%i")
    assert (res.returncode, res.stdout) == (0, f"{job_id}\n")


def test_squeue_state_filter(fake: FakeSlurm, workdir: Path) -> None:
    fake.add_rule(name="held", pending_forever=True, pending_reason="Priority")
    script = write_script(workdir / "s.sh", "sleep 30\n")
    running = fake.sbatch(script, "-J", "run", cwd=workdir)
    held = fake.sbatch(script, "-J", "held", cwd=workdir)
    fake.wait(running, {"RUNNING"})
    out = fake.run("squeue", "-h", "-t", "pd", "-o", "%i").stdout
    assert out == f"{held}\n"
    out = fake.run("squeue", "-h", "--states=RUNNING", "-o", "%i").stdout
    assert out == f"{running}\n"
    out = fake.run("squeue", "-h", "-t", "PD,r", "-o", "%i").stdout
    assert out == f"{running}\n{held}\n"
    assert fake.run("squeue", "-t", "bogus").returncode == 1
    assert fake.run("squeue", "-u", "nobody-else", "-h").stdout == ""


def test_sbatch_options_and_directives(fake: FakeSlurm, workdir: Path) -> None:
    """Command-line options override #SBATCH lines; directives stop at the
    first command; units and time formats as in man sbatch."""
    script = write_script(
        workdir / "d.sh",
        ":\n#SBATCH --time=99\n",
        "#SBATCH --time=2:30\n#SBATCH -c 3\n\n# comment\n#SBATCH --mem=2G\n",
    )
    job_id = fake.sbatch(script, "-c", "5", cwd=workdir)
    job = fake.job(job_id)
    assert (job.time_limit_min, job.cpus_per_task, job.mem_mib) == (3, 5, 2048)
    assert job.name == "d.sh"
    for value, minutes in [
        ("10", 10),
        ("0:61", 2),
        ("1:00:00", 60),
        ("1-0", 1440),
        ("1-1:1", 1501),
        ("1-0:0:1", 1441),
        ("UNLIMITED", 0),
    ]:
        jid = fake.sbatch(script, f"--time={value}", cwd=workdir)
        assert fake.job(jid).time_limit_min == minutes, value
    for value, mib in [("100", 100), ("1024K", 1), ("1G", 1024), ("1T", 1048576)]:
        jid = fake.sbatch(script, "--mem", value, cwd=workdir)
        assert fake.job(jid).mem_mib == mib, value
    jid = fake.sbatch(script, "--signal=USR1", cwd=workdir)
    assert fake.job(jid).signal == (10, "USR1", 60, False)
    jid = fake.sbatch(script, "--signal=B:10@300", cwd=workdir)
    assert fake.job(jid).signal == (10, "USR1", 300, True)
    # Default time limit: the partition default (10 min on turso).
    jid = fake.sbatch(write_script(workdir / "n.sh", ":\n"), cwd=workdir)
    assert fake.job(jid).time_limit_min == 10


def test_sbatch_rejects_bad_input(fake: FakeSlurm, workdir: Path) -> None:
    script = write_script(workdir / "s.sh", ":\n")
    for args in (
        ["--bogus-option"],
        ["--time=abc"],
        ["--mem=lots"],
        ["--signal=B:USR1@70000"],
        ["--signal=NOSUCHSIG"],
        ["-c", "0"],
    ):
        res = fake.run("sbatch", *args, str(script), cwd=workdir)
        assert res.returncode == 1, args
        assert res.stderr.startswith("sbatch: error:"), args
    (workdir / "noshebang.sh").write_text("echo hi\n")
    res = fake.run("sbatch", str(workdir / "noshebang.sh"), cwd=workdir)
    assert res.returncode == 1
    assert "does not look like a batch script" in res.stderr
    bad = write_script(workdir / "bad.sh", ":\n", "#SBATCH --no-such-directive\n")
    assert fake.run("sbatch", str(bad), cwd=workdir).returncode == 1
    assert fake.jobs() == []


def test_sbatch_output_forms(fake: FakeSlurm, workdir: Path) -> None:
    res = fake.run("sbatch", "--wrap", "echo wrapped", cwd=workdir)
    assert res.returncode == 0
    m = re.fullmatch(r"Submitted batch job (\d+)\n", res.stdout)
    assert m
    job = fake.wait(int(m.group(1)))
    assert job.name == "wrap"
    assert (workdir / f"slurm-{job.id}.out").read_text() == "wrapped\n"

    (workdir / "out").mkdir()
    res = fake.run(
        "sbatch",
        "--parsable",
        "-o",
        "out/%x-%j.log",
        "-e",
        "out/%x-%j.err",
        input="#!/bin/sh\necho out; echo err >&2\n",
        cwd=workdir,
    )
    job_id = int(res.stdout)
    job = fake.wait(job_id)
    assert job.name == "sbatch"
    assert job.state == "COMPLETED"
    assert (workdir / f"out/sbatch-{job_id}.log").read_text() == "out\n"
    assert (workdir / f"out/sbatch-{job_id}.err").read_text() == "err\n"


def test_output_dir_missing_fails_job(fake: FakeSlurm, workdir: Path) -> None:
    script = write_script(workdir / "s.sh", "echo hi\n")
    job_id = fake.sbatch(script, "-o", "missing/dir/x.out", cwd=workdir)
    job = fake.wait(job_id)
    assert job.state == "FAILED"


def test_job_environment(fake: FakeSlurm, workdir: Path) -> None:
    script = write_script(workdir / "e.sh", "env > env.txt\n")
    job_id = fake.sbatch(
        script, "-c", "4", "--mem=3G", "--time=5", "-J", "envjob", cwd=workdir
    )
    job = fake.wait(job_id)
    env = dict(
        line.split("=", 1)
        for line in (workdir / "env.txt").read_text().splitlines()
        if "=" in line
    )
    assert env["SLURM_JOB_ID"] == str(job_id)
    assert env["SLURM_JOB_NAME"] == "envjob"
    assert env["SLURM_CPUS_PER_TASK"] == "4"
    assert env["SLURM_MEM_PER_NODE"] == "3072"
    assert env["SLURM_SUBMIT_DIR"] == str(workdir)
    start, end = int(env["SLURM_JOB_START_TIME"]), int(env["SLURM_JOB_END_TIME"])
    assert job.start_time is not None
    assert start == int(job.start_time)
    # 5 min at time factor 60 = 5 real seconds.
    assert end - start == 5
    assert env["FAKE_SLURM_JOB_KEY"].endswith(f":{job_id}")
    # Without -c and --mem these are unset, as in real Slurm.
    script2 = write_script(workdir / "e2.sh", "env > env2.txt\n")
    fake.wait(fake.sbatch(script2, cwd=workdir))
    text = (workdir / "env2.txt").read_text()
    assert "SLURM_CPUS_PER_TASK=" not in text
    assert "SLURM_MEM_PER_NODE=" not in text
    # The submitting environment is passed on (--export=ALL).
    res = fake.run(
        "sbatch",
        "--parsable",
        "--wrap",
        "echo $MY_VAR > var.txt",
        cwd=workdir,
        env={**os.environ, "MY_VAR": "abc"},
    )
    fake.wait(int(res.stdout))
    assert (workdir / "var.txt").read_text() == "abc\n"


def test_sacct_formats(fake: FakeSlurm, workdir: Path) -> None:
    """Fixed-width output as on turso: JobID left-justified, other columns
    right-justified, one trailing blank, '+' marks truncation."""
    fake.add_rule(name="oom", final_state="OUT_OF_MEMORY")
    ok = fake.sbatch(write_script(workdir / "ok.sh", ":\n"), "-J", "ok", cwd=workdir)
    oom = fake.sbatch(write_script(workdir / "o.sh", ":\n"), "-J", "oom", cwd=workdir)
    fake.wait(ok)
    fake.wait(oom)
    res = fake.run("sacct", "-X", "-o", "JobID,State", "-j", f"{ok},{oom}")
    assert res.stdout == (
        "JobID             State \n"
        "------------ ---------- \n"
        f"{ok:<12d}  COMPLETED \n"
        f"{oom:<12d} OUT_OF_ME+ \n"
    )
    res = fake.run(
        "sacct", "-X", "-n", "-P", "-o", "JobID,State,ExitCode", "-j", str(oom)
    )
    assert res.stdout == f"{oom}|OUT_OF_MEMORY|0:125\n"
    res = fake.run("sacct", "-X", "-n", "-p", "-o", "JobID,JobName%20", "-j", str(ok))
    assert res.stdout == f"{ok}|ok|\n"
    res = fake.run("sacct", "-n", "-o", "JobID%15,JobName%20", "-j", str(ok))
    assert res.stdout == (
        f"{ok!s:<15}                   ok \n"
        f"{f'{ok}.batch':<15}                batch \n"
        f"{f'{ok}.extern':<15}               extern \n"
    )
    res = fake.run("sacct", "-j", str(ok), "-n", "-X")
    assert res.stdout.split() == [
        str(ok),
        "ok",
        "turso",
        "fake",
        "1",
        "COMPLETED",
        "0:0",
    ]
    res = fake.run("sacct", "-o", "NoSuchField")
    assert res.returncode == 1


def test_sacct_time_window(fake: FakeSlurm, workdir: Path) -> None:
    """-S selects jobs that had not ended before it; formats of man sacct;
    a start after the end is an error (as on turso)."""
    job_id = fake.sbatch(write_script(workdir / "s.sh", ":\n"), "-J", "w", cwd=workdir)
    job = fake.wait(job_id)
    assert job.end_time is not None
    time.sleep(1.1)
    q = ["sacct", "--name=w", "-X", "-n", "-P", "-o", "JobID"]
    assert fake.run(*q, "-S", "now-1hour").stdout == f"{job_id}\n"
    assert fake.run(*q, "-S", "now-1").stdout == ""
    today = time.strftime("%Y-%m-%d")
    assert fake.run(*q, "-S", today).stdout == f"{job_id}\n"
    assert fake.run(*q, "-S", f"{today}T00:00").stdout == f"{job_id}\n"
    assert fake.run(*q, "-S", "midnight").stdout == f"{job_id}\n"
    # Default: midnight today (without -j).
    assert fake.run(*q).stdout == f"{job_id}\n"
    res = fake.run(*q, "-S", "now+1hour")
    assert res.returncode == 1
    assert "requested is after end time" in res.stderr
    res = fake.run(*q, "-S", "bogus")
    assert res.returncode == 1
    assert res.stderr == "Invalid time specification (pos=0): bogus\n"
    # -E before the submission excludes the job.
    assert fake.run(*q, "-S", "now-1hour", "-E", "now-1hour").stdout == ""


def test_scancel_semantics(fake: FakeSlurm, workdir: Path) -> None:
    res = fake.run("scancel")
    assert res.returncode == 1
    assert "No job identification provided" in res.stderr
    res = fake.run("scancel", "999999")
    assert res.returncode == 1
    assert res.stderr == (
        "scancel: error: Kill job error on job id 999999: Invalid job id specified\n"
    )
    script = write_script(workdir / "s.sh", "sleep 30\n")
    a = fake.sbatch(script, "-J", "a", cwd=workdir)
    b = fake.sbatch(script, "-J", "b", cwd=workdir)
    fake.wait(a, {"RUNNING"})
    fake.wait(b, {"RUNNING"})
    assert fake.run("scancel", str(a)).returncode == 0
    assert fake.wait(a).state == "CANCELLED"
    assert fake.job(b).state == "RUNNING"
    # Cancelling an ended job is silent.
    assert fake.run("scancel", str(a)).returncode == 0
    assert fake.run("scancel", "--me").returncode == 0
    assert fake.wait(b).state == "CANCELLED"
    res = fake.run("sacct", "-X", "-n", "-P", "-o", "State", "-j", str(a))
    assert res.stdout == f"CANCELLED by {os.getuid()}\n"
    res = fake.run("sacct", "-X", "-n", "-o", "State", "-j", str(a))
    assert res.stdout == "CANCELLED+ \n"


def test_scancel_signal_option(fake: FakeSlurm, workdir: Path) -> None:
    log = workdir / "sig.log"
    script = write_script(
        workdir / "s.sh",
        f"trap 'echo HUP >> {log}' HUP\necho ready >> {log}\n"
        "while :; do sleep 0.05; done\n",
    )
    job_id = fake.sbatch(script, cwd=workdir)
    wait_file(log)
    assert fake.run("scancel", "-b", "-s", "HUP", str(job_id)).returncode == 0
    assert wait_file(log, lines=2)[1] == "HUP"
    assert fake.job(job_id).state == "RUNNING"
    fake.run("scancel", str(job_id))
    assert fake.wait(job_id).state == "CANCELLED"


@pytest.mark.parametrize("command", ["squeue", "sacct", "scancel", "sbatch"])
def test_unknown_option_is_an_error(fake: FakeSlurm, command: str) -> None:
    res = fake.run(command, "--definitely-not-an-option")
    assert res.returncode == 1
    assert res.stderr.startswith(f"{command}: error:")


def test_state_env_required(fake: FakeSlurm) -> None:
    env = {k: v for k, v in os.environ.items() if k != "FAKE_SLURM_STATE"}
    res = subprocess.run(
        [str(fake.bin_dir / "squeue")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 2
    assert "FAKE_SLURM_STATE is not set" in res.stderr


def test_sbatch_input_environment(fake: FakeSlurm, workdir: Path) -> None:
    """SBATCH_* input variables override #SBATCH lines; the command line
    overrides them; unsupported ones are rejected (#14 F12)."""
    script = write_script(
        workdir / "s.sh", ":\n", "#SBATCH --time=5\n#SBATCH -J dname\n#SBATCH -C a\n"
    )
    env = {
        **os.environ,
        "SBATCH_TIMELIMIT": "7",
        "SBATCH_JOB_NAME": "ename",
        "SBATCH_CONSTRAINT": "b",
    }
    res = fake.run("sbatch", "--parsable", str(script), cwd=workdir, env=env)
    job = fake.job(int(res.stdout))
    assert (job.time_limit_min, job.name, job.constraint) == (7, "ename", "b")
    res = fake.run("sbatch", "--parsable", "-t", "9", str(script), cwd=workdir, env=env)
    assert fake.job(int(res.stdout)).time_limit_min == 9
    res = fake.run(
        "sbatch", str(script), cwd=workdir, env={**os.environ, "SBATCH_GRES": "gpu:1"}
    )
    assert res.returncode == 1
    assert "SBATCH_GRES" in res.stderr


def test_memory_and_passed_on_environment(fake: FakeSlurm, workdir: Path) -> None:
    """Without --mem: SLURM_MEM_PER_CPU = DefMemPerCPU (512); submitter
    SLURM_* variables the job does not set are passed on."""
    script = write_script(workdir / "e.sh", "env > env.txt\n")
    res = fake.run(
        "sbatch",
        "--parsable",
        str(script),
        cwd=workdir,
        env={**os.environ, "SLURM_FOO": "bar", "SLURM_JOB_ID": "1"},
    )
    job = fake.wait(int(res.stdout))
    text = (workdir / "env.txt").read_text().splitlines()
    assert "SLURM_MEM_PER_CPU=512" in text
    assert "SLURM_FOO=bar" in text
    assert f"SLURM_JOB_ID={job.id}" in text
    res = fake.run("sbatch", "--parsable", "--mem-per-cpu=1G", str(script), cwd=workdir)
    fake.wait(int(res.stdout))
    assert "SLURM_MEM_PER_CPU=1024" in (workdir / "env.txt").read_text().splitlines()


def test_sinfo_node_list(fake: FakeSlurm) -> None:
    """sinfo -N -o '%N|%P|%m|%f': the job node (an ukko node of turso) plus
    configured extra nodes; the default partition carries ``*``."""
    argv = ("sinfo", "--noheader", "-N", "-o", "%N|%P|%m|%f")
    res = fake.run(*argv)
    assert res.returncode == 0, res.stderr
    assert res.stdout == "fakenode01|turso*|514000|c,amd,zen2,u8,ukko\n"
    fake.configure(
        node_mem_mib=16000,
        extra_nodes=[
            {"name": "big", "partition": "turso", "mem_mib": 3095000, "features": "c"},
            {"name": "g1", "partition": "gpu", "mem_mib": 900000, "features": "g"},
        ],
    )
    assert fake.run(*argv).stdout == (
        "fakenode01|turso*|16000|c,amd,zen2,u8,ukko\n"
        "big|turso*|3095000|c\n"
        "g1|gpu|900000|g\n"
    )
    assert fake.run(*argv, "-p", "gpu").stdout == "g1|gpu|900000|g\n"
    assert fake.run("sinfo", "-N", "-o", "%N").stdout.splitlines()[0] == "NODELIST"
    fake.add_fault("sinfo")
    res = fake.run(*argv)
    assert res.returncode == 1
    assert "slurm_load_partitions" in res.stderr
