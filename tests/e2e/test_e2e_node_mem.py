"""e2e: the worker memory is capped by the largest node that satisfies the
workers' constraint (the jobs' resource ``constraint``) (pilot S6: a calibration worker requested 501,503 MiB,
11 runs x 50 GB). The fake's sinfo shows the job node with 16000 MiB plus a
bigger node without the ``ukko`` feature, which must not count."""

from __future__ import annotations

from e2e_harness import Workflow
from test_e2e_calibration import worker_tasks

N = 6

BIG = f"""
rule all:
    input: expand("c/{{i}}/out.txt", i=range({N}))

rule c:
    output: "c/{{i}}/out.txt"
    resources: runtime=1, mem_mb=3000, constraint="ukko&c"
    shell: "echo done > {{output}}"
"""


def test_e2e_workers_fit_the_largest_matching_node(wf: Workflow) -> None:
    wf.write(BIG)
    wf.fake.configure(
        node_mem_mib=16000,
        extra_nodes=[
            {"name": "big", "partition": "turso", "mem_mib": 3095000, "features": "c"}
        ],
    )
    result = wf.run(settings={"calibration-runs": 4, "hold-time": 1})
    assert result.returncode == 0, result
    assert "workers with constraint 'ukko&c' request at most 16000 MiB" in result.output
    jobs = wf.jobs()
    assert jobs
    assert all(j.constraint == "ukko&c" for j in jobs)
    assert all(j.mem_mib is not None and j.mem_mib <= 16000 for j in jobs), [
        j.mem_mib for j in jobs
    ]
    # The one-wave sample (4 x 3000 MiB + overhead) does not fit one node:
    # it is split into more workers.
    workers = worker_tasks(result.output)
    sample = [runs for runs, trigger in workers if trigger == "calibration"]
    assert len(sample) >= 2, workers
    assert sum(sample) == 4, workers
    assert sum(runs for runs, _ in workers) == N


def test_e2e_sinfo_failure_falls_back_to_the_setting(wf: Workflow) -> None:
    wf.write(BIG)
    wf.fake.add_fault("sinfo")
    result = wf.run()
    assert result.returncode == 0, result
    assert "cannot read the node memory" in result.output
    assert "using max_worker_mem_gib (500 GiB)" in result.output
    assert all(j.mem_mib is not None and j.mem_mib <= 500 << 10 for j in wf.jobs())
