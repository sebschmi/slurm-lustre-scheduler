"""e2e: the worker cap (P10, setting max_workers) with Snakemake's jobs
very high."""

from __future__ import annotations

from typing import Any

from e2e_harness import Workflow

TERMINAL = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
}

CAPPED = """
rule all:
    input: expand("res/{i}/a.txt", i=range(12)), expand("fb/{i}/x.txt", i=range(2))

rule a:
    output: "res/{i}/a.txt"
    resources: runtime=1, mem_mb=100
    # Long enough that a worker is still queued or running at the next
    # status cycle (1 s), so the cap holds jobs back and logs it.
    shell: "sleep 4; echo {wildcards.i} > {output}"

rule fb:
    output: "fb/{i}/x.txt"
    resources: runtime=1, mem_mb=100
    run:
        with open(output[0], "w") as f:
            f.write("x")
"""


def peak_in_queue(jobs: list[Any]) -> int:
    """The most fake Slurm jobs listed at once (submitted, not yet in a
    terminal state)."""
    spans = []
    for job in jobs:
        left = next((t for t, state in job.history if state in TERMINAL), None)
        assert left is not None, f"job {job.id} did not end"
        spans.append((job.submit_time, left))
    return max(sum(1 for s, e in spans if s <= t < e) for t, _ in spans)


def test_e2e_cap_honoured_and_everything_runs(wf: Workflow) -> None:
    wf.write(CAPPED)
    result = wf.run(
        "--jobs",
        "100000",
        settings={"max-workers": 2, "max-tasks-per-worker": 3},
        timeout=400,
    )
    assert result.returncode == 0, result
    for i in range(12):
        assert (wf.dir / f"res/{i}/a.txt").read_text() == f"{i}\n"
    # At least 4 shell workers of up to 3 runs, and the 2 fallback jobs
    # (one Slurm job each, counted against the cap).
    jobs = wf.jobs()
    assert len(jobs) >= 6
    assert all(j.state == "COMPLETED" for j in jobs)
    assert peak_in_queue(jobs) <= 2
    assert "(max_workers 2): holding" in result.output


def test_e2e_cap_stop_reports_held_jobs(wf: Workflow) -> None:
    """Without --keep-going a failed job stops the plugin: the jobs held at
    the cap are reported as not run, the submitted worker is collected."""
    wf.write(
        """
rule all:
    input: expand("res/{i}/a.txt", i=range(8))

rule a:
    output: "res/{i}/a.txt"
    resources: runtime=1, mem_mb=100
    shell: "sleep 1; test {wildcards.i} != 0 -a {wildcards.i} != 1 && echo > {output}"
"""
    )
    result = wf.run(
        "--jobs",
        "100000",
        settings={"max-workers": 1, "max-tasks-per-worker": 2},
        timeout=300,
    )
    assert result.returncode != 0
    assert "Not run: a job failed and --keep-going is not set" in result.output
    assert peak_in_queue(wf.jobs()) <= 1


def test_e2e_cap_keep_going(wf: Workflow) -> None:
    wf.write(
        """
rule all:
    input: expand("res/{i}/a.txt", i=range(8))

rule a:
    output: "res/{i}/a.txt"
    resources: runtime=1, mem_mb=100
    shell: "sleep 1; test {wildcards.i} != 3 && echo > {output}"
"""
    )
    result = wf.run(
        "--jobs",
        "100000",
        "--keep-going",
        settings={"max-workers": 1, "max-tasks-per-worker": 2},
        timeout=300,
    )
    assert result.returncode != 0
    done = [i for i in range(8) if (wf.dir / f"res/{i}/a.txt").exists()]
    assert done == [0, 1, 2, 4, 5, 6, 7]
    assert peak_in_queue(wf.jobs()) <= 1


def test_e2e_cap_stop_many_held_quietly(wf: Workflow) -> None:
    """A stop with more than NOT_RUN_REPORTED (20) held jobs goes through
    the quiet report path of the real executor host (review P10R1-4)."""
    wf.write(
        """
rule all:
    input: expand("res/{i}/a.txt", i=range(60))

rule a:
    output: "res/{i}/a.txt"
    resources: runtime=1, mem_mb=100
    shell: "sleep 2; test $(({wildcards.i} % 2)) = 1 && echo > {output}"
"""
    )
    result = wf.run(
        "--jobs",
        "100000",
        settings={"max-workers": 1, "max-tasks-per-worker": 2, "hold-time": 1},
        timeout=300,
    )
    assert result.returncode != 0
    assert "Not run: a job failed and --keep-going is not set" in result.output
    assert "more held jobs were not run" in result.output
