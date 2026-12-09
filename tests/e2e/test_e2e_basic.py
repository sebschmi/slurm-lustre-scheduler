"""e2e: the ordinary paths (plan §6 P6)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from e2e_harness import Workflow
from snakemake_executor_plugin_slurm_lustre.formats import (
    ActiveLine,
    HistoryRecord,
    RunIndexHeader,
    RunIndexLine,
    read_self_describing,
    read_with_header,
)

SHELL_RULES = """
rule all:
    input: expand("res/{i}/a.txt", i=range(6))

rule a:
    output: "res/{i}/a.txt"
    log: "logs/{i}/a.log"
    params: size_mb=lambda wc: 10 * int(wc.i)
    resources: runtime=1, mem_mb=100
    shell: "echo {wildcards.i} {params.size_mb} $OMP_NUM_THREADS > {output}; echo log > {log}"
"""


def run_ids(wf: Workflow) -> list[str]:
    lines = read_self_describing(
        ActiveLine, (wf.state / "runs" / "active.jsonl").read_bytes()
    ).strict()
    return [line.run_id for line in lines.lines if line.event == "start"]


def index_events(wf: Workflow, run_id: str) -> list[str]:
    data = (wf.state / "runs" / f"{run_id}.jsonl").read_bytes()
    read = read_with_header(RunIndexHeader, RunIndexLine, data).strict()
    return [type(line).__name__ for line in read.lines]


def test_e2e_shell_rules_are_batched(wf: Workflow) -> None:
    wf.write(SHELL_RULES)
    result = wf.run()
    assert result.returncode == 0, result
    for i in range(6):
        assert (wf.dir / f"res/{i}/a.txt").read_text().split() == [
            str(i),
            str(10 * i),
            "1",
        ]
        assert (wf.dir / f"logs/{i}/a.log").read_text() == "log\n"
    # Fewer sbatch calls than jobs: one worker for the six runs.
    assert len(wf.jobs()) == 1
    assert "submitted worker" in result.output
    # The run is ended in active.jsonl, its index has the whole sequence,
    # and the worker dirs are gone (retention).
    (run_id,) = run_ids(wf)
    active = (wf.state / "runs" / "active.jsonl").read_text()
    assert '"event":"end"' in active
    assert index_events(wf, run_id) == [
        "RunIndexSubmitting",
        "RunIndexSubmitted",
        "RunIndexCollected",
        "RunIndexEnded",
    ]
    assert not (wf.state / "workers" / run_id).exists()
    assert not (wf.state / "runs" / run_id).exists()
    # History: one ok record per job, with the size_mb param.
    data = (wf.state / "history" / "a" / f"{run_id}.jsonl").read_bytes()
    records = read_self_describing(HistoryRecord, data).strict().lines
    assert sorted(r.outcome for r in records) == ["ok"] * 6
    assert {dict(r.params)["size_mb"] for r in records} == {
        "0",
        "10",
        "20",
        "30",
        "40",
        "50",
    }


def test_e2e_job_script_options(wf: Workflow) -> None:
    wf.write(SHELL_RULES)
    result = wf.run(settings={"keep-worker-dirs": "always"})
    assert result.returncode == 0, result
    (job,) = wf.jobs()
    script = Path(job.script).read_text()
    # No constraint resource: no --constraint (the cluster's default).
    assert job.constraint is None
    assert job.time_limit_min == 2
    assert job.signal is not None
    assert job.signal[2:] == (2, True)
    lines = script.splitlines()
    assert lines[0] == "#!/bin/bash"
    assert "#SBATCH --no-requeue" in lines
    assert not any(line.startswith("#SBATCH --constraint") for line in lines)
    assert "#SBATCH --signal=B:USR1@2" in lines
    assert any(
        line.startswith("#SBATCH --mem=") and line.endswith("M") for line in lines
    )
    assert "#SBATCH --time=2" in lines
    assert lines[-1].startswith("exec ")
    assert " run " in lines[-1]
    assert "srun" not in script
    assert job.requeue is False
    assert job.name.startswith("sls-")


def test_e2e_shell_prefix(wf: Workflow) -> None:
    wf.write(
        """
shell.prefix("set -o pipefail; echo prefixed; ")

rule all:
    input: "p/a.txt", "p/b.txt"

rule a:
    output: "p/a.txt"
    shell: "touch {output}; false | true"

rule b:
    output: "p/b.txt"
    shell: "false; touch {output}"
"""
    )
    result = wf.run("--keep-going")
    # The user prefix replaces Snakemake's "set -euo pipefail; ": the
    # pipeline fails only through the prefix's pipefail, and "false" alone
    # does not stop the command (no -e).
    assert result.returncode != 0, result
    assert not (wf.dir / "p/a.txt").exists()
    assert (wf.dir / "p/b.txt").exists()


def test_e2e_shell_exec(wf: Workflow) -> None:
    shell = wf.dir / "myshell"
    shell.write_text('#!/bin/sh\necho "argv0=$0" > e/shell.txt\nexec /bin/sh "$@"\n')
    shell.chmod(0o755)
    wf.write(
        f"""
rule b:
    output: "e/b.txt"
    resources: shell_exec="{shell}"
    shell: "echo hi > {{output}}"
"""
    )
    (wf.dir / "e").mkdir()
    result = wf.run()
    assert result.returncode == 0, result
    assert (wf.dir / "e/b.txt").read_text() == "hi\n"
    # The shell_exec resource is the executable (a script, so the kernel
    # sets its $0 to its own path).
    assert (wf.dir / "e/shell.txt").read_text() == f"argv0={shell}\n"


def test_e2e_run_rule_fallback(wf: Workflow) -> None:
    wf.write(
        """
rule all:
    input: "f/out.txt"

rule f:
    output: "f/out.txt"
    threads: 2
    run:
        with open(output[0], "w") as fh:
            fh.write(f"run {threads}\\n")
"""
    )
    result = wf.run()
    assert result.returncode == 0, result
    assert (wf.dir / "f/out.txt").read_text() == "run 2\n"
    assert "fallback" in result.output


def test_e2e_directory_touch_temp_and_failure_cleanup(wf: Workflow) -> None:
    wf.write(
        """
rule all:
    input: "d/marker", "d/final.txt"

rule mkdir:
    output: directory("d/tree")
    shell: "mkdir -p {output}/sub && echo x > {output}/sub/f"

rule mark:
    input: "d/tree"
    output: touch("d/marker")
    shell: "test -f {input}/sub/f"

rule tmp:
    output: temp("t/tmp.txt")
    shell: "echo t > {output}"

rule final:
    input: "t/tmp.txt"
    output: "d/final.txt"
    shell: "cat {input} > {output}"
"""
    )
    result = wf.run()
    assert result.returncode == 0, result
    assert (wf.dir / "d/tree/sub/f").exists()
    assert (wf.dir / "d/marker").exists()
    assert (wf.dir / "d/final.txt").read_text() == "t\n"
    assert not (wf.dir / "t/tmp.txt").exists()  # temp() removed by Snakemake


def test_e2e_failures_and_keep_going(wf: Workflow) -> None:
    wf.write(
        """
rule all:
    input: expand("k/{i}.txt", i=range(4))

rule k:
    output: "k/{i}.txt"
    shell: "if [ {wildcards.i} = 1 ]; then echo boom >&2; exit 3; fi; echo ok > {output}"
"""
    )
    result = wf.run("--keep-going")
    assert result.returncode != 0
    assert "exit code 3" in result.output, result
    assert not (wf.dir / "k/1.txt").exists()
    for i in (0, 2, 3):
        assert (wf.dir / f"k/{i}.txt").exists()
    # The failed task's own stderr file is an aux log, and the worker dir is
    # kept for it (keep_worker_dirs=failed).
    (run_id,) = run_ids(wf)
    errs = list((wf.state / "workers" / run_id).glob("*/tasks/*.err"))
    assert errs, result
    assert "boom" in errs[0].read_text()
    assert str(errs[0].name) in result.output
    # A failed run never ends the run in active.jsonl? It does: everything
    # was collected.
    assert '"event":"end"' in (wf.state / "runs" / "active.jsonl").read_text()


def test_e2e_single_rerun(wf: Workflow) -> None:
    wf.write(SHELL_RULES)
    assert wf.run().returncode == 0
    before = (wf.dir / "res/2/a.txt").stat().st_mtime_ns
    other = (wf.dir / "res/3/a.txt").stat().st_mtime_ns
    result = wf.run("res/2/a.txt", "--forcerun", "a")
    assert result.returncode == 0, result
    assert (wf.dir / "res/2/a.txt").stat().st_mtime_ns != before
    assert (wf.dir / "res/3/a.txt").stat().st_mtime_ns == other
    assert len(run_ids(wf)) == 2


def test_e2e_tbd_tmpdir(wf: Workflow) -> None:
    wf.write(
        """
rule t:
    output: "tbd/out.txt"
    shell: "echo {resources.tmpdir} > {output}; test -d {resources.tmpdir}; echo $TMPDIR >> {output}"
"""
    )
    result = wf.run(settings={"keep-worker-dirs": "always"})
    assert result.returncode == 0, result
    rendered, env_tmp = (wf.dir / "tbd/out.txt").read_text().split()
    assert rendered == env_tmp
    assert "/workers/" in rendered
    assert rendered.endswith("/tmp")


def test_e2e_outputs_at_rule_paths_and_task_files(wf: Workflow) -> None:
    wf.write(
        """
rule o:
    output: "o/x.txt"
    log: "o/log/x.log"
    shell: "echo out; echo err >&2; echo x > {output}; echo l > {log}"
"""
    )
    result = wf.run(settings={"keep-worker-dirs": "always"})
    assert result.returncode == 0, result
    assert (wf.dir / "o/x.txt").read_text() == "x\n"
    assert (wf.dir / "o/log/x.log").read_text() == "l\n"
    (run_id,) = run_ids(wf)
    (batch,) = (wf.state / "workers" / run_id).glob("*/batch.json")
    data = json.loads(batch.read_text())
    (task,) = data["tasks"]
    assert task["argv0"] == "/bin/sh"
    assert task["args"][0] == "-c"
    assert task["args"][1].startswith("set -euo pipefail; ")
    assert Path(task["outputs"][0]["path"]).is_absolute()


def test_e2e_nothing_runs_after_exit(wf: Workflow) -> None:
    wf.write(SHELL_RULES)
    assert wf.run().returncode == 0
    # The fixture checks that no process with the test's mark is left
    # (plan --serve, workers, Slurm calls).
    assert all(job.state == "COMPLETED" for job in wf.jobs())


def test_e2e_fallback_tasks_share_a_worker(wf: Workflow) -> None:
    """Q6: with fallback_tasks_per_worker = 2, one worker runs two fallback
    jobs, each a separate inner Snakemake, one after another."""
    wf.write(
        """
rule all:
    input: expand("fb/{i}/out.txt", i=range(2))

rule f:
    output: "fb/{i}/out.txt"
    run:
        import time
        with open(output[0], "w") as fh:
            fh.write(f"{time.time()}\\n")
        time.sleep(1)
        with open(output[0], "a") as fh:
            fh.write(f"{time.time()}\\n")
"""
    )
    result = wf.run(settings={"fallback-tasks-per-worker": 2})
    assert result.returncode == 0, result
    assert len(wf.jobs()) == 1
    spans = sorted(
        [float(v) for v in (wf.dir / f"fb/{i}/out.txt").read_text().split()]
        for i in range(2)
    )
    assert spans[1][0] >= spans[0][1]  # one after another


INTERLEAVED = """
rule all:
    input: expand("q/{i}/done.txt", i=range(3))

rule q:
    output: "q/{i}/done.txt"
    shell: "for n in 1 2 3; do echo {wildcards.i} out $n; echo {wildcards.i} err $n >&2; sleep 0.3; done; [ {wildcards.i} != 1 ] || exit 3; touch {output}"
"""


def test_e2e_failed_task_output_files(wf: Workflow) -> None:
    """Q8: the tasks share output.out/err; a failed task's aux logs hold
    exactly its own output although the others' output interleaves."""
    wf.write(INTERLEAVED)
    result = wf.run("--keep-going")
    assert result.returncode != 0
    (run_id,) = run_ids(wf)
    (worker,) = (wf.state / "workers" / run_id).iterdir()
    stream = (worker / "output.out").read_text().splitlines()
    first, last = stream.index("1 out 1"), stream.index("1 out 3")
    assert any(not line.startswith("1 ") for line in stream[first:last])
    outs = list((worker / "tasks").glob("*.out"))
    assert len(outs) == 1  # task_output_files = failed
    assert outs[0].read_text() == "1 out 1\n1 out 2\n1 out 3\n"
    assert outs[0].with_suffix(".err").read_text() == "1 err 1\n1 err 2\n1 err 3\n"
    assert str(outs[0]) in result.output  # an aux log of the error


def test_e2e_task_output_files_all(wf: Workflow) -> None:
    wf.write(INTERLEAVED.replace("[ {wildcards.i} != 1 ] || exit 3; ", ""))
    result = wf.run(settings={"task-output-files": "all", "keep-worker-dirs": "always"})
    assert result.returncode == 0, result
    (run_id,) = run_ids(wf)
    (worker,) = (wf.state / "workers" / run_id).iterdir()
    texts = sorted(p.read_text() for p in (worker / "tasks").glob("*.out"))
    assert texts == [f"{i} out 1\n{i} out 2\n{i} out 3\n" for i in range(3)]


def test_e2e_unwritable_output_parent_fails_only_its_job(wf: Workflow) -> None:
    """#17 A1: a job whose output directory cannot be created is an error;
    the other job runs, and nothing hangs."""
    wf.write(
        """
rule all:
    input: "ro/sub/x.txt", "good/y.txt"

rule b:
    output: "ro/sub/x.txt"
    shell: "echo x > {output}"

rule g:
    output: "good/y.txt"
    shell: "echo y > {output}"
"""
    )
    (wf.dir / "ro").mkdir()
    (wf.dir / "ro").chmod(0o555)
    try:
        result = wf.run("--keep-going", timeout=120)
    finally:
        (wf.dir / "ro").chmod(0o755)
    assert result.returncode != 0
    assert "cannot create its output or log directory" in result.output
    assert (wf.dir / "good/y.txt").read_text() == "y\n"


def test_e2e_per_task_tmpdir(wf: Workflow) -> None:
    wf.write(
        """
rule t:
    output: "tbd/out.txt"
    shell: "echo {resources.tmpdir} > {output}; echo $TMPDIR >> {output}"
"""
    )
    result = wf.run(
        "--slurm-lustre-per-task-tmpdir", settings={"keep-worker-dirs": "always"}
    )
    assert result.returncode == 0, result
    rendered, env_tmp = (wf.dir / "tbd/out.txt").read_text().split()
    assert rendered == env_tmp
    assert re.search(r"/tmp/[0-9]+-1$", rendered), rendered


BAD_THREADS_RULES = """
rule all:
    input: "a/ok.txt", "b/bad.txt"

rule ok:
    output: "a/ok.txt"
    resources: runtime=1, mem_mb=100
    shell: "echo ok > {output}"

rule bad:
    output: "b/bad.txt"
    threads: THREADS
    resources: runtime=1, MEM
    shell: "echo bad > {output}"
"""


@pytest.mark.parametrize("validate", ["0", "1"])
@pytest.mark.parametrize("threads", [-1, 0])
def test_e2e_bad_threads_refused(wf: Workflow, threads: int, validate: str) -> None:
    """P9 review R2-1: Snakemake accepts ``threads: -1`` and ``threads: 0``.
    The plugin refuses such a job at evaluation (reported as an error); the
    other job runs and the run ends instead of hanging in the status cycle
    or in ``plan --serve`` restarts."""
    wf.write(
        BAD_THREADS_RULES.replace("THREADS", str(threads)).replace("MEM", "mem_mb=100")
    )
    result = wf.run("--keep-going", timeout=150, env={"SLS_VALIDATE_WRITES": validate})
    assert result.returncode != 0
    assert "slurm-lustre refuses the job" in result.output, result
    assert "threads" in result.output
    assert (wf.dir / "a/ok.txt").read_text() == "ok\n"
    assert not (wf.dir / "b/bad.txt").exists()
    assert "plan --serve refused" not in result.output


def test_e2e_memory_just_below_the_refusal_runs(wf: Workflow) -> None:
    """P9 review R2-2: the refusal starts at ``mem_mib`` = 2^44 (Snakemake
    derives ``mem_mib`` from ``mem_mb``); just below it the job runs (its
    memory capped to the largest worker)."""
    wf.write(
        BAD_THREADS_RULES.replace("THREADS", "1").replace("MEM", "mem_mib=2**44-1")
    )
    result = wf.run("--keep-going", timeout=150)
    assert result.returncode == 0, result
    assert (wf.dir / "b/bad.txt").read_text() == "bad\n"
