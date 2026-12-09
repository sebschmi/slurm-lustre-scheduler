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


MODEL_RULES = """
rule all:
    input: expand("m/{s}/{k}/out.txt", s=range(2), k=["a", "b"])

rule m:
    input: binary="tool.txt"
    output: "m/{s}/{k}/out.txt"
    resources: runtime=1, mem_mb=100RESOURCES
    shell: "echo {wildcards.s} > {output}"
"""

SLS = (
    ', sls_input_wildcards="s", sls_version_inputs="binary", sls_version_factor_by="k"'
)


def test_e2e_model_resources_per_rule(wf: Workflow) -> None:
    """The model's per-rule choices are the rule's string resources: they
    shape the history records (input key, factor group, wildcards) and are
    not features. Adding resources to a rule does not rerun its outputs; a
    rule whose jobs disagree has the odd job refused."""
    (Path(wf.dir) / "tool.txt").write_text("v1\n")
    # 1. Without the resources: no input key, no factor group.
    wf.write(MODEL_RULES.replace("RESOURCES", ""))
    result = wf.run(settings={"hold-time": 1})
    assert result.returncode == 0, result
    plain = history(wf, "m")
    assert len(plain) == 4
    assert {r.input_key for r in plain} == {None}
    assert {r.factor_group for r in plain} == {None}
    jobs_before = len(wf.jobs())
    # 2. Adding resources is no rerun trigger: nothing to do.
    wf.write(MODEL_RULES.replace("RESOURCES", SLS))
    result = wf.run(settings={"hold-time": 1})
    assert result.returncode == 0, result
    assert "Nothing to be done" in result.output, result.output[-3000:]
    assert len(wf.jobs()) == jobs_before
    # 3. Forced to run again: the resources shape the records.
    result = wf.run("--forceall", settings={"hold-time": 1})
    assert result.returncode == 0, result
    records = [r for r in history(wf, "m") if r not in plain]
    assert len(records) == 4
    assert {r.input_key for r in records} == {"s=0", "s=1"}
    assert {r.factor_group for r in records} == {"k=a", "k=b"}
    assert {tuple(r.wildcards) for r in records} == {(("k", "a"),), (("k", "b"),)}
    assert {r.version_hash for r in records}.isdisjoint({r.version_hash for r in plain})
    # 4. Jobs of one rule that disagree: the odd job is refused.
    varying = ', sls_input_wildcards=lambda wc: "s" if wc.k == "a" else "k"'
    wf.write(MODEL_RULES.replace("RESOURCES", varying))
    result = wf.run("--forceall", "--keep-going", settings={"hold-time": 1})
    assert result.returncode != 0
    assert "must be the same for every job of a rule" in result.output
