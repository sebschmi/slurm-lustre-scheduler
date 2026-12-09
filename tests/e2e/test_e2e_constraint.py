"""e2e: the Slurm constraint is the jobs' resource ``constraint``: a
profile's ``default-resources`` sets the default, a rule overrides it in its
own ``resources:``, and ``set-resources`` (quoted in YAML) works too. Jobs
with different constraints never share a worker; each worker gets its jobs'
constraint, and the history records it."""

from __future__ import annotations

from pathlib import Path

from e2e_harness import Workflow
from snakemake_executor_plugin_slurm_lustre.formats import (
    HistoryRecord,
    read_self_describing,
)

RULES = """
rule all:
    input:
        expand("bench/{i}.txt", i=range(3)),
        expand("other/{i}.txt", i=range(3)),
        expand("set/{i}.txt", i=range(2)),

rule bench:
    output: "bench/{i}.txt"
    resources: runtime=1, mem_mb=100, constraint="ukko&c"
    shell: "echo {wildcards.i} > {output}"

rule other:
    output: "other/{i}.txt"
    resources: runtime=1, mem_mb=100
    shell: "echo {wildcards.i} > {output}"

rule viaset:
    output: "set/{i}.txt"
    resources: runtime=1, mem_mb=100
    shell: "echo {wildcards.i} > {output}"
"""

PROFILE = """\
default-resources:
  - constraint="c"
set-resources:
  - viaset:constraint="ukko|c"
"""


def history(wf: Workflow, rule: str) -> list[HistoryRecord]:
    records: list[HistoryRecord] = []
    for path in (wf.state / "history" / rule).glob("*.jsonl"):
        records += read_self_describing(HistoryRecord, path.read_bytes()).strict().lines
    return records


def test_e2e_constraint_resource_per_rule(wf: Workflow) -> None:
    wf.write(RULES)
    profile = Path(wf.dir) / "profile"
    profile.mkdir()
    (profile / "config.yaml").write_text(PROFILE)
    result = wf.run("--profile", str(profile), settings={"hold-time": 1})
    assert result.returncode == 0, result
    # The resource is used, not ignored with the stock plugin's warning.
    assert "ignores these settings" not in result.output
    jobs = wf.jobs()
    assert {j.constraint for j in jobs} == {"c", "ukko&c", "ukko|c"}
    for j in jobs:
        script = Path(j.script).read_text()
        assert f"#SBATCH --constraint={j.constraint}" in script
    # Never shared: every worker's runs have the worker's constraint.
    by_worker: dict[str, set[str | None]] = {}
    for rule in ("bench", "other", "viaset"):
        for r in history(wf, rule):
            by_worker.setdefault(str(r.worker), set()).add(r.constraint)
    assert {j.name for j in jobs} >= set(by_worker)
    for j in jobs:
        if j.name in by_worker:
            assert by_worker[j.name] == {j.constraint}, (j.name, by_worker)
    assert {r.constraint for r in history(wf, "bench")} == {"ukko&c"}
    assert {r.constraint for r in history(wf, "other")} == {"c"}
    assert {r.constraint for r in history(wf, "viaset")} == {"ukko|c"}


def test_e2e_constraint_must_be_a_string(wf: Workflow) -> None:
    """An unquoted value is no string for Snakemake; the job is refused with
    a message that says how to write it."""
    wf.write(
        """
rule all:
    input: "x.txt"

rule x:
    output: "x.txt"
    resources: constraint=3
    shell: "touch {output}"
"""
    )
    result = wf.run()
    assert result.returncode != 0
    assert 'constraint="<features>"' in result.output
    assert not wf.jobs()
