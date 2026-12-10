"""e2e: limits, retries, conflicts, walltime (plan §3.4, §4.3, §5.4)."""

from __future__ import annotations

import json

from e2e_harness import Workflow

HOG = "python3 -c 'import time; x = bytearray({mb} << 20); time.sleep(3)'"


def test_e2e_limit_hit_is_retried_with_larger_limit(wf: Workflow) -> None:
    """A memory limit hit (the worker kills the task) re-holds the job with
    2 x max(limit, peak); the retry succeeds. Snakemake sees one success."""
    wf.write(
        f"""
rule m:
    output: "m/out.txt"
    resources: mem_mb=300
    shell: "echo try >> m.count; {HOG.format(mb=450)}; echo ok > {{output}}"
"""
    )
    result = wf.run(settings={"keep-worker-dirs": "always"})
    assert result.returncode == 0, result
    assert (wf.dir / "m.count").read_text().count("try") == 2
    assert "hit its memory limit" in result.output
    assert "retrying with a larger memory limit" in result.output
    history = "".join(p.read_text() for p in (wf.state / "history" / "m").glob("*Z-*"))
    assert '"outcome":"mem_limit"' in history
    assert '"outcome":"ok"' in history
    assert len(wf.jobs()) == 2
    # Pilot S4: the log, the retry's batch.json (what the worker enforces)
    # and its history record name the same limits; the retry's time limit
    # is not below the first attempt's.
    records = {r["outcome"]: r for r in map(json.loads, history.splitlines())}
    first, retry = records["mem_limit"], records["ok"]
    (batch,) = [
        b
        for p in (wf.state / "workers").rglob("batch.json")
        if (b := json.loads(p.read_text()))["worker"]["name"] == retry["worker"]
    ]
    (task,) = batch["tasks"]
    assert task["mem_limit_bytes"] == retry["mem_limit_bytes"]
    assert task["time_limit_s"] == retry["time_limit_s"]
    assert retry["time_limit_s"] >= first["time_limit_s"]
    assert retry["mem_limit_bytes"] >= 2 * first["mem_limit_bytes"]
    mib = retry["mem_limit_bytes"] >> 20
    assert (
        f"with memory limit {mib} MiB, time limit {retry['time_limit_s']:.0f} s"
        in result.output
    ), result


def test_e2e_limit_hit_is_retried_in_the_worker(wf: Workflow) -> None:
    """Q9: a memory limit hit whose doubled limit fits the worker's
    admission memory (4 x 300 MiB, the others done by then) is retried in
    the same worker; one worker, one success per job, a history record per
    attempt. (The test above is the case that does not fit: one job per
    worker, so the retry goes back to the main process.)"""
    wf.write(
        f"""
rule all:
    input: expand("m/{{i}}/out.txt", i=range(4))

rule m:
    output: "m/{{i}}/out.txt"
    resources: mem_mb=300, runtime=1
    shell: "echo try >> m{{wildcards.i}}.count; if [ {{wildcards.i}} = 0 ]; then {HOG.format(mb=450)}; else sleep 1; fi; echo ok > {{output}}"
"""
    )
    result = wf.run(settings={"keep-worker-dirs": "always"})
    assert result.returncode == 0, result
    assert (wf.dir / "m0.count").read_text().count("try") == 2
    assert len(wf.jobs()) == 1, result.output
    assert "was retried in that worker" in result.output, result
    history = [
        json.loads(line)
        for p in (wf.state / "history" / "m").glob("*Z-*")
        for line in p.read_text().splitlines()
    ]
    first = [r for r in history if r["outcome"] == "mem_limit"]
    assert len(first) == 1
    (retry,) = [r for r in history if r.get("worker_attempt") == 2]
    assert retry["outcome"] == "ok"
    assert retry["worker"] == first[0]["worker"]
    assert retry["mem_limit_bytes"] >= 2 * first[0]["mem_limit_bytes"]
    manifest = next((wf.state / "workers").rglob("manifest.jsonl")).read_text()
    assert '"event":"retried"' in manifest


def test_e2e_retries_with_resources_rendering_rule(wf: Workflow) -> None:
    """D8: a rule that renders {resources} into its command: the limit hit
    goes to Snakemake, which retries with attempt 2; the escalated limit is
    kept per (rule, outputs), so the retry succeeds."""
    wf.write(
        f"""
rule r:
    output: "r/out.txt"
    resources: mem_mb=300
    shell: "echo {{resources.mem_mb}} >> r.count; {HOG.format(mb=450)}; echo ok > {{output}}"
"""
    )
    result = wf.run("--retries", "1")
    assert result.returncode == 0, result
    assert (wf.dir / "r.count").read_text().split() == ["300", "300"]
    assert "renders {resources}" in result.output
    assert "Snakemake decides about the retry" in result.output
    assert "Trying to restart job" in result.output


def test_e2e_limit_hit_without_retries_fails_for_resources_rule(wf: Workflow) -> None:
    wf.write(
        f"""
rule r:
    output: "r/out.txt"
    resources: mem_mb=300
    shell: "echo {{resources.mem_mb}}; {HOG.format(mb=450)}; echo ok > {{output}}"
"""
    )
    result = wf.run()
    assert result.returncode != 0
    assert "--retries is 0" in result.output


def test_e2e_conflict_blocking(wf: Workflow) -> None:
    """C1: jobs writing into the same directory never run at the same time;
    the later one waits until the earlier one is collected."""
    wf.write(
        """
rule all:
    input: "flat/a.txt", "flat/b.txt"

rule x:
    output: "flat/{n}.txt"
    shell: "date +%s.%N > {output}; sleep 2; date +%s.%N >> {output}"
"""
    )
    result = wf.run()
    assert result.returncode == 0, result
    a = [float(v) for v in (wf.dir / "flat/a.txt").read_text().split()]
    b = [float(v) for v in (wf.dir / "flat/b.txt").read_text().split()]
    first, second = sorted([a, b])
    assert second[0] >= first[1]
    assert len(wf.jobs()) == 2
    assert "write-write conflict" in result.output
    assert "logs/{rule}/{sample}.log" in result.output
    assert "serialized because of directory conflicts" in result.output


def test_e2e_walltime_interruption(wf: Workflow) -> None:
    """A task that runs into its worker's walltime is interrupted at
    walltime - term_lead, held again, and finishes in a new worker. (The
    worker's real-time margins need real Slurm minutes: this test takes
    about two minutes.)"""
    wf.write(
        """
rule w:
    output: "w/out.txt"
    resources: runtime=2
    shell: "echo try >> w.count; if [ $(wc -l < w.count) -le 1 ]; then sleep 300; fi; echo ok > {output}"
"""
    )
    result = wf.run(timeout=400)
    assert result.returncode == 0, result
    assert (wf.dir / "w.count").read_text().count("try") == 2
    history = "".join(p.read_text() for p in (wf.state / "history" / "w").glob("*Z-*"))
    assert '"outcome":"interrupted"' in history
    assert len(wf.jobs()) == 2


def test_e2e_short_task_peak_in_history(wf: Workflow) -> None:
    """#17 A2: a task shorter than a watchdog tick still records its peak
    (max of the sampled peak and maxrss)."""
    wf.write(
        """
rule all:
    input: expand("s/{i}/a.txt", i=range(2))

rule a:
    output: "s/{i}/a.txt"
    shell: "python3 -c 'x = bytearray(200 << 20)'; echo > {output}"
"""
    )
    result = wf.run()
    assert result.returncode == 0, result
    import json

    peaks = [
        json.loads(line)["peak_rss_bytes"]
        for p in (wf.state / "history" / "a").glob("*Z-*.jsonl")
        for line in p.read_text().splitlines()
    ]
    assert len(peaks) == 2
    assert all(peak >= 200 << 20 for peak in peaks), peaks
