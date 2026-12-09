"""Building tasks from jobs (plan §3.2) with stand-ins for Snakemake's Job."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from snakemake_executor_plugin_slurm_lustre.formats import to_canonical
from snakemake_executor_plugin_slurm_lustre.settings import (
    ExecutorSettings,
    parse_settings,
)
from snakemake_executor_plugin_slurm_lustre.taskbuild import (
    TBD,
    THREAD_VARIABLES,
    Deployment,
    Evaluator,
    ShellInfo,
    build_args,
    cold_start_resources,
    gpu_request,
    shell_prefix,
)


class IOFile(str):
    def __new__(cls, value: str, **flags: Any) -> IOFile:
        self = super().__new__(cls, value)
        self.flags = flags  # type: ignore[attr-defined]
        self.is_storage = False  # type: ignore[attr-defined]
        return self


class Named(list):  # type: ignore[type-arg]
    def __init__(self, items: dict[str, Any] | list[Any] | None = None) -> None:
        if isinstance(items, dict):
            super().__init__(items.values())
            self._map = dict(items)
        else:
            super().__init__(items or [])
            self._map = {}

    def items(self) -> list[tuple[str, Any]]:
        return list(self._map.items())

    def __str__(self) -> str:
        return " ".join(str(x) for x in self)

    def __format__(self, spec: str) -> str:
        return format(str(self), spec)

    def get(self, name: str, default: Any = None) -> Any:
        return self._map.get(name, default)

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["_map"][name]
        except KeyError:
            raise AttributeError(name) from None


class Env:
    def __init__(self, address: str, external: bool = False) -> None:
        self.address = address
        self.is_externally_managed = external
        self.content = b"deps: [x]"


class Rule:
    def __init__(self, name: str, shellcmd: str | None) -> None:
        self.name = name
        self.shellcmd = shellcmd


class Job:
    def __init__(
        self,
        rule: str = "r",
        shellcmd: str | None = "echo {wildcards.i} > {output}",
        *,
        jobid: int = 7,
        threads: int = 2,
        output: list[IOFile] | None = None,
        log: list[IOFile] | None = None,
        input: dict[str, IOFile] | None = None,
        resources: dict[str, Any] | None = None,
        wildcards: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        conda_env: Env | None = None,
        **attrs: Any,
    ) -> None:
        self.rule = Rule(rule, shellcmd)
        self.name = rule
        self.jobid = jobid
        self.attempt = 1
        self.restart_times = 0
        self.threads = threads
        self.output = Named(output if output is not None else [IOFile("out/1.txt")])
        self.log = Named(log or [])
        self.input = Named(input or {})
        self.resources = Named(resources or {"tmpdir": TBD})
        self.wildcards = Named(wildcards or {"i": "1"})
        self.params = Named(params or {})
        self.conda_env = conda_env
        self.conda_env_spec = "env.yaml" if conda_env else None
        self.is_shell = shellcmd is not None
        self.is_shadow = False
        self.benchmark = None
        self.container_img = None
        self.env_modules = None
        for k, v in attrs.items():
            setattr(self, k, v)

    def is_group(self) -> bool:
        return False

    def format_wildcards(self, string: str, **variables: Any) -> str:
        values: dict[str, Any] = {
            "output": self.output,
            "input": self.input,
            "wildcards": self.wildcards,
            "resources": self.resources,
            "params": self.params,
            "threads": self.threads,
        }
        values.update(variables)
        return string.format(**values)

    @property
    def shellcmd(self) -> str | None:
        if self.rule.shellcmd is None:
            return None
        return self.format_wildcards(self.rule.shellcmd)


SHELL = ShellInfo(
    process_prefix=None,
    process_suffix="",
    executable="/bin/bash",
    block_conda_vars=True,
)


def evaluator(
    tmp_path: Path, deployment: Deployment | None = None, **settings: Any
) -> tuple[Evaluator, list[str]]:
    messages: list[str] = []
    ev = Evaluator(
        parse_settings(ExecutorSettings(**settings)),
        str(tmp_path),
        deployment or Deployment(),
        lambda job: f"python -m snakemake --target-jobs x --cores {job.threads}",
        info=messages.append,
        warning=messages.append,
        shell_info=lambda: SHELL,
    )
    return ev, messages


def test_task_command_is_rendered_shellcmd(tmp_path: Path) -> None:
    ev, _ = evaluator(tmp_path)
    rec = ev.evaluate(Job())
    assert rec.error is None
    assert rec.kind == "shell"
    assert rec.shell is not None
    assert rec.shell.command == "set -euo pipefail;  echo 1 > out/1.txt"
    assert rec.shell.executable == "/bin/bash"
    assert rec.outputs[0].path == str(tmp_path / "out/1.txt")


def test_task_environment(tmp_path: Path) -> None:
    ev, _ = evaluator(tmp_path)
    rec = ev.evaluate(Job(threads=3))
    assert rec.shell is not None
    for name in THREAD_VARIABLES:
        assert rec.shell.env_set[name] == "3"
    assert "VECLIB_MAXIMUM_THREADS" in rec.shell.env_set
    # TMPDIR and friends are the worker's (set by the worker itself).
    assert "TMPDIR" not in rec.shell.env_set


def test_shell_prefix_rules() -> None:
    assert shell_prefix("/bin/bash", None) == "set -euo pipefail; "
    assert shell_prefix("/usr/bin/zsh", None) == ""
    assert shell_prefix("/bin/bash", "set -x; ") == "set -x; "


def test_classification(tmp_path: Path) -> None:
    ev, _ = evaluator(tmp_path)
    cases = {
        "run": Job(shellcmd=None),
        "shadow": Job(is_shadow=True),
        "bench": Job(benchmark="b.tsv"),
        "pipe": Job(output=[IOFile("p", pipe=True)]),
        "protected": Job(output=[IOFile("p", protected=True)]),
        "update": Job(output=[IOFile("p", update=True)]),
    }
    for name, job in cases.items():
        rec = ev.evaluate(job)
        assert rec.kind == "fallback", name
        assert rec.fallback_exec is not None
        assert "--cores 2" in rec.fallback_exec
    # Containers/modules only when that deployment is active.
    assert ev.evaluate(Job(container_img="x.sif")).kind == "shell"
    ev2, _ = evaluator(tmp_path, Deployment(apptainer=True))
    assert ev2.evaluate(Job(container_img="x.sif")).kind == "fallback"
    group = Job()
    group.is_group = lambda: True  # type: ignore[method-assign]
    assert ev.evaluate(group).kind == "fallback"


def test_fallback_info_message_once_per_rule(tmp_path: Path) -> None:
    ev, messages = evaluator(tmp_path)
    ev.evaluate(Job(shellcmd=None, jobid=1))
    ev.evaluate(Job(shellcmd=None, jobid=2))
    ev.evaluate(Job("other", shellcmd=None, jobid=3))
    assert len([m for m in messages if "fallback" in m]) == 2


def test_gpu_and_oversized_jobs_refused(tmp_path: Path) -> None:
    ev, _ = evaluator(tmp_path)
    rec = ev.evaluate(Job(resources={"gpu": 1}))
    assert rec.refused is not None
    assert "GPU" in rec.refused
    rec = ev.evaluate(Job(threads=200))
    assert rec.refused is not None
    assert "max_worker_cores" in rec.refused
    # Declared memory never refuses a job, unless it cannot be represented
    # (P9 review: such a record could never be planned and hung the run).
    rec = ev.evaluate(Job(resources={"mem_mb": 10_000_000}))
    assert rec.refused is None
    rec = ev.evaluate(Job(resources={"mem_mb": 2**44 - 1}))
    assert rec.refused is None
    for huge in ({"mem_mb": 2**45}, {"mem_mib": 2**44}, {"mem_mb": float("inf")}):
        rec = ev.evaluate(Job(resources=huge))
        assert rec.refused is not None, huge
    rec = ev.evaluate(Job(resources={"runtime": float("inf")}))
    assert rec.refused is not None
    assert "runtime" in rec.refused
    # Snakemake always passes mem_mib too (derived from mem_mb): the
    # threshold is mem_mib >= 2^44 (P9R2-2).
    rec = ev.evaluate(Job(resources={"mem_mb": 2**44, "mem_mib": 2**44 - 1}))
    assert rec.refused is None
    assert gpu_request({"gres": "gpu:a100:1"}) == "gres=gpu:a100:1"


def test_unwritable_jobs_refused(tmp_path: Path) -> None:
    """P9R2-1: a value the formats cannot carry refuses the job at
    evaluation, instead of failing every status cycle (or crashing
    ``plan --serve``) and holding all other jobs with it."""
    ev, _ = evaluator(tmp_path)
    for threads in (0, -1):
        rec = ev.evaluate(Job(threads=threads))
        assert rec.refused is not None, threads
        assert "threads" in rec.refused
    bad: list[dict[str, Any]] = [
        {"params": {"p": "a\ud800b"}},
        {"wildcards": {"i": "\ud800"}, "shellcmd": "true > {output}"},
        {"wildcards": {"": "x"}, "shellcmd": "true > {output}"},
        {"output": [IOFile("out/\ud800.txt")], "shellcmd": "true"},
        {"input": {"a": IOFile("in/\ud800")}, "shellcmd": "true"},
        {"log": [IOFile("logs/a\0b")]},
        {"shellcmd": "echo \ud800 > {output}"},
    ]
    for kw in bad:
        rec = ev.evaluate(Job(**kw))
        # Refused, or (a lone surrogate in the command) an evaluation
        # error of this job alone: both are reported per job.
        assert rec.refused is not None or rec.error is not None, kw
        assert rec.features is None
    # A lone surrogate rendered into the command: that job alone is refused
    # (reported per job).
    rec = ev.evaluate(Job(wildcards={"i": "\ud800"}))
    assert rec.refused is not None
    # The fallback path is checked too.
    rec = ev.evaluate(Job(shellcmd=None, params={"p": "\ud800"}))
    assert rec.refused is not None
    # Snakemake keeps is_shell for `shell: ""` but its shellcmd is None
    # (review P9R3-2): refused with a clear message, not an assertion.
    for empty in (None, ""):
        rec = ev.evaluate(Job(shellcmd=empty, is_shell=True))
        assert rec.error is None, rec.error
        assert rec.refused == "its shell command is empty"
    # Ordinary values pass.
    rec = ev.evaluate(Job(params={"p": "ä ü 😀", "n": 3}, threads=1))
    assert rec.refused is None
    assert rec.features is not None
    assert gpu_request({"gpu": 0}) is None


def test_evaluation_error_reported_per_job(tmp_path: Path) -> None:
    ev, _ = evaluator(tmp_path)
    rec = ev.evaluate(Job(shellcmd="echo {params.missing}"))
    assert rec.error is not None
    assert rec.failed


def test_tbd_tmpdir_sentinel(tmp_path: Path) -> None:
    ev, _ = evaluator(tmp_path)
    job = Job(shellcmd="sort -T {resources.tmpdir} x > {output}")
    assert TBD in str(job.shellcmd)
    rec = ev.evaluate(job)
    assert rec.kind == "shell"
    assert rec.shell is not None
    assert rec.tmpdir_sentinel is not None
    assert rec.tmpdir_sentinel in rec.shell.command
    assert TBD not in rec.shell.command


def test_resources_in_command_warns_and_defers_to_snakemake(tmp_path: Path) -> None:
    ev, messages = evaluator(tmp_path)
    rec = ev.evaluate(
        Job(shellcmd="x --mem {resources.mem_mb}", resources={"mem_mb": 5})
    )
    assert rec.renders_resources
    assert any("renders {resources}" in m and "--retries is 0" in m for m in messages)
    assert not ev.evaluate(Job()).renders_resources


def test_conda_activation_env(tmp_path: Path) -> None:
    env_dir = tmp_path / "env"
    (env_dir / "bin").mkdir(parents=True)
    ev, _ = evaluator(tmp_path, Deployment(conda=True, conda_base_path="/base"))
    rec = ev.evaluate(Job(conda_env=Env(str(env_dir))))
    assert rec.shell is not None
    assert rec.shell.env_prepend == {}
    path = rec.shell.env_set["PATH"].split(":")
    assert path[0] == f"{env_dir}/bin"
    assert rec.shell.env_set["CONDA_PREFIX"] == str(env_dir)
    assert rec.shell.env_set["CONDA_SHLVL"] == "1"
    assert set(rec.shell.env_unset) == {"PYTHONPATH", "R_LIBS", "PERLLIB", "PERL5LIB"}
    assert "activate" not in rec.shell.command


def test_conda_activate_d_fallback(tmp_path: Path) -> None:
    env_dir = tmp_path / "env"
    (env_dir / "etc" / "conda" / "activate.d").mkdir(parents=True)
    ev, messages = evaluator(tmp_path, Deployment(conda=True, conda_base_path="/base"))
    rec = ev.evaluate(Job(conda_env=Env(str(env_dir))))
    assert rec.shell is not None
    assert rec.shell.command.startswith(f"source /base/bin/activate '{env_dir}'; ")
    assert rec.shell.env_prepend == {}
    ev.evaluate(Job(conda_env=Env(str(env_dir)), jobid=8))
    assert len([m for m in messages if "source activate" in m]) == 1
    rec = ev.evaluate(Job(conda_env=Env("named", external=True)))
    assert rec.shell is not None
    assert "activate 'named'" in rec.shell.command


def test_cold_start_resources() -> None:
    r = cold_start_resources({"runtime": 10, "mem_mb": 2000})
    assert r.runtime_s == 600
    assert r.mem_bytes == 2000 << 20
    assert cold_start_resources({"mem_mib": 3, "mem_mb": 9}).mem_bytes == 3 << 20
    assert cold_start_resources({"runtime": "1h"}).runtime_s is None


def test_long_command_to_script_file() -> None:
    assert build_args("echo hi") == (["-c", "echo hi"], False)
    assert build_args("x" * 70000) == (None, True)


MODEL_RESOURCES = {
    "sls_input_wildcards": "seed",
    "sls_version_factor_by": "method",
    "sls_version_inputs": "binary",
}


def test_features_and_version(tmp_path: Path) -> None:
    """The rule's model choices come from its string resources; they never
    become features (the cold start reads runtime/memory only)."""
    (tmp_path / "bin").write_text("v1")
    ev, _ = evaluator(tmp_path)
    job = Job(
        shellcmd="echo {wildcards.k}",
        wildcards={"seed": "3", "method": "astar", "k": "5"},
        params={"size_mb": 12},
        input={"binary": IOFile("bin")},
        resources={"tmpdir": TBD, **MODEL_RESOURCES},
    )
    rec = ev.evaluate(job)
    assert rec.error is None, rec.error
    assert rec.refused is None, rec.refused
    f = rec.features
    assert f is not None
    assert f.input_key == "seed=3"
    assert f.factor_group == "method=astar"
    assert f.wildcards == [("method", "astar"), ("k", "5")]
    assert f.params == [("size_mb", "12")]
    assert "sls_" not in to_canonical(f)
    first = f.version_hash
    (tmp_path / "bin").write_text("v2 changed")
    f2 = ev.evaluate(job).features
    assert f2 is not None
    assert f2.version_hash != first


def test_no_model_resources_no_input_or_factor(tmp_path: Path) -> None:
    ev, _ = evaluator(tmp_path)
    f = ev.evaluate(Job(wildcards={"i": "1", "seed": "3"})).features
    assert f is not None
    assert f.input_key is None
    assert f.factor_group is None
    assert f.wildcards == [("i", "1"), ("seed", "3")]


@pytest.mark.parametrize("missing", ["nosuch"])
def test_version_input_missing_is_an_error(tmp_path: Path, missing: str) -> None:
    ev, _ = evaluator(tmp_path)
    rec = ev.evaluate(Job(resources={"tmpdir": TBD, "sls_version_inputs": missing}))
    assert rec.error is not None
    assert "sls_version_inputs" in str(rec.error)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (3, "is not a string"),
        ("a b", "not a wildcard or input name"),
        ("a,a", "twice"),
        ("rule:a", "not a wildcard or input name"),
    ],
)
def test_model_resources_must_be_name_lists(
    tmp_path: Path, value: Any, message: str
) -> None:
    ev, _ = evaluator(tmp_path)
    rec = ev.evaluate(Job(resources={"tmpdir": TBD, "sls_input_wildcards": value}))
    assert rec.refused is not None
    assert message in rec.refused
    assert "sls_input_wildcards" in rec.refused


def test_model_resources_must_agree_within_a_rule(tmp_path: Path) -> None:
    """The model is per rule: a job whose sls_* resources differ from the
    first job of its rule is refused, naming both values."""
    ev, _ = evaluator(tmp_path)
    first = ev.evaluate(
        Job(jobid=1, resources={"tmpdir": TBD, "sls_input_wildcards": "seed"})
    )
    assert first.refused is None
    same = ev.evaluate(
        Job(jobid=2, resources={"tmpdir": TBD, "sls_input_wildcards": " seed "})
    )
    assert same.refused is None
    other = ev.evaluate(
        Job(jobid=3, resources={"tmpdir": TBD, "sls_input_wildcards": "length"})
    )
    assert other.refused is not None
    assert 'sls_input_wildcards="length"' in other.refused
    assert 'sls_input_wildcards="seed"' in other.refused
    assert "same for every job of a rule" in other.refused
    none = ev.evaluate(Job(jobid=4))
    assert none.refused is not None
    assert "none of them" in none.refused


def test_conda_path_drops_the_inherited_env() -> None:
    """A5: as 'source activate', the bin of the conda env Snakemake runs in
    leaves PATH."""
    from snakemake_executor_plugin_slurm_lustre.taskbuild import conda_path

    environ = {"CONDA_PREFIX": "/c/envs/sm", "PATH": "/c/envs/sm/bin:/usr/bin:/bin"}
    assert conda_path("/w/env", environ) == "/w/env/bin:/usr/bin:/bin"
    assert conda_path("/w/env", {"PATH": "/usr/bin"}) == "/w/env/bin:/usr/bin"


def test_tmpdir_alone_does_not_count_as_rendering_resources(tmp_path: Path) -> None:
    """A3."""
    ev, _ = evaluator(tmp_path)
    assert not ev.evaluate(
        Job(shellcmd="sort -T {resources.tmpdir} x")
    ).renders_resources
    assert ev.evaluate(
        Job(shellcmd="x {resources.mem_mb}", resources={"mem_mb": 1})
    ).renders_resources
    assert ev.evaluate(
        Job(shellcmd="x {resources}", resources={"mem_mb": 1})
    ).renders_resources
