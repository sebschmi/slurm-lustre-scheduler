"""Building tasks from Snakemake jobs (plan §3.2, §1.1 ``run_jobs``).

:meth:`Evaluator.evaluate` runs on Snakemake's scheduler thread inside
``run_jobs``: it evaluates everything Snakemake-side the plugin needs later
(R8, S13) — the rendered command, params, resources, threads, wildcards,
the conda env, the IO flags, and for fallback jobs ``format_job_exec`` — and
returns an immutable :class:`JobRecord`. An exception is stored in the
record (the status thread reports it); it never reaches Snakemake's
scheduler.

**Classification.** A job is a ``shell`` task when ``is_shell`` holds and
none of these applies: group job (checked first), ``shadow``, ``benchmark``,
a container, environment modules, ``pipe()``/``service()`` outputs, storage
IO, ``update``/``protected`` outputs, an un-renderable ``<TBD>``. Every
other job is a ``fallback`` task: ``bash -c <format_job_exec(job)>`` with
``--cores <threads>``.

**The command** mirrors ``snakemake.shell.shell`` (shell.py 225-311): the
process prefix (``set -euo pipefail; `` for bash without a prefix), the
command, the suffix; the executable is the ``shell_exec`` resource or the
shell's executable, ``argv[0]`` is ``/bin/sh`` (as CPython's
``Popen(shell=True, executable=...)``); the thread variables. Conda: the
activation is precomputed once per env (``PATH`` prepended by the worker,
``CONDA_PREFIX``, ``CONDA_DEFAULT_ENV``, ``CONDA_SHLVL``); an env with
``etc/conda/activate.d`` or a named/external env keeps Snakemake's own
``source <base>/bin/activate '<env>'; `` prefix (D13, R26).

**``<TBD>``** (``resources.tmpdir``, not evaluated for remote jobs): the
command is rendered again with a unique sentinel for ``resources.tmpdir``,
which is replaced by the worker's tmp dir at pack time (R8).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import secrets
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from .conflicts import JobDirs, normalize
from .formats import (
    U32_MAX,
    U64_MAX,
    ColdStartResources,
    Features,
    FormatError,
    Output,
    TaskFlags,
    to_canonical,
)
from .settings import ParsedSettings
from .statefiles import FileHashCache

TaskKind = Literal["shell", "fallback"]

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
CONDA_BLOCKED_VARIABLES = ("R_LIBS", "PYTHONPATH", "PERLLIB", "PERL5LIB")
TBD = "<TBD>"
#: A command longer than this goes to a script file (shell.py MAX_ARG_LEN).
MAX_ARG_LEN = 16 * 4096 - 1
#: Resources that request GPUs (refused, D20).
GPU_RESOURCES = ("gpu", "gpus", "nvidia_gpu", "gpu_model", "gpu_manufacturer")
#: ``{resources...}`` or ``{attempt}`` in a command template, except
#: ``{resources.tmpdir}`` (the worker's tmp dir, not a limit; #17 A3).
_RESOURCES_IN_COMMAND = re.compile(
    r"\{\s*(resources(?!\s*\.\s*tmpdir\s*[}!:])\b|attempt\b)"
)


@dataclass(frozen=True)
class ShellCommand:
    """The parts of a ``shell`` task's process."""

    command: str
    executable: str
    env_set: dict[str, str]
    env_unset: list[str]
    env_prepend: dict[str, str]


@dataclass(frozen=True)
class JobRecord:
    """Everything the status thread needs about one job; immutable."""

    job: Any
    arrival: float
    rule: str
    jobid: int
    attempt: int
    error: BaseException | None = None
    refused: str | None = None
    kind: TaskKind = "shell"
    fallback_reason: str | None = None
    threads: int = 1
    workdir: str = ""
    outputs: tuple[Output, ...] = ()
    logs: tuple[str, ...] = ()
    inputs: tuple[Output, ...] = ()
    shell: ShellCommand | None = None
    #: The sentinel standing for resources.tmpdir in ``shell.command``.
    tmpdir_sentinel: str | None = None
    fallback_exec: str | None = None
    renders_resources: bool = False
    features: Features | None = None
    dirs: JobDirs = field(default_factory=JobDirs)

    def describe(self) -> str:
        """Rule, job id and wildcards, for log messages."""
        wildcards = ""
        if self.features is not None:
            pairs = [*self.features.wildcards]
            if self.features.input_key:
                pairs.append(("input", self.features.input_key))
            wildcards = ", wildcards " + ",".join(f"{k}={v}" for k, v in pairs)
        return f"rule {self.rule}, jobid {self.jobid}{wildcards}"

    @property
    def failed(self) -> bool:
        return self.error is not None or self.refused is not None

    def outputs_key(self) -> tuple[str, tuple[str, ...]]:
        """The key of the escalation state: (rule, outputs) (plan §5.4)."""
        return (self.rule, tuple(o.path for o in self.outputs))

    def flags(self, blocked: bool, own_worker: bool) -> TaskFlags:
        return TaskFlags(
            blocked=blocked, fallback=self.kind == "fallback", own_worker=own_worker
        )


def _flags(f: Any) -> dict[str, Any]:
    flags = getattr(f, "flags", None)
    return dict(flags) if isinstance(flags, dict) else {}


def _flagged(f: Any, name: str) -> bool:
    return bool(_flags(f).get(name))


def _items(namedlist: Any) -> list[tuple[str, Any]]:
    if namedlist is None:
        return []
    try:
        return [(str(k), v) for k, v in namedlist.items()]
    except AttributeError:
        return []


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def cold_start_resources(resources: dict[str, Any]) -> ColdStartResources:
    """Snakemake's declared runtime (minutes) and memory (``mem_mib``, else
    ``mem_mb`` taken as MiB) for the cold start (R11)."""
    runtime = _number(resources.get("runtime"))
    mem = _number(resources.get("mem_mib"))
    if mem is None:
        mem = _number(resources.get("mem_mb"))
    return ColdStartResources(
        runtime_s=runtime * 60 if runtime is not None and runtime > 0 else None,
        mem_bytes=int(mem) << 20 if mem is not None and mem > 0 else None,
    )


#: The resource that names a job's Slurm ``--constraint`` (the stock Slurm
#: plugin's name, so profiles stay portable).
CONSTRAINT_RESOURCE = "constraint"


def slurm_constraint(resources: dict[str, Any]) -> str | None:
    """The job's ``constraint`` resource: None if absent or empty. Raises
    ValueError for a value that is not a usable constraint (not a string,
    or with spaces or non-ASCII characters)."""
    value = resources.get(CONSTRAINT_RESOURCE)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"its resource constraint={value!r} is not a string; write it as "
            'constraint="<features>" (quoted)'
        )
    value = value.strip()
    if not value:
        return None
    bad = next((c for c in value if not ("!" <= c <= "~")), None)
    if bad is not None:
        raise ValueError(
            f"its resource constraint={value!r} contains {bad!r}; a Slurm "
            "constraint is printable ASCII without spaces"
        )
    return value


#: The rule's choices for the prediction model, declared as string resources
#: (comma-separated names; Sebastian, 2026-12-09): the wildcards that
#: identify a run's input, the named inputs whose content hash is the code
#: version, and the wildcards that split the code-version factor. They are
#: read here only: they never become model features, and Snakemake does not
#: schedule by string resources.
INPUT_WILDCARDS_RESOURCE = "sls_input_wildcards"
VERSION_INPUTS_RESOURCE = "sls_version_inputs"
VERSION_FACTOR_BY_RESOURCE = "sls_version_factor_by"
MODEL_RESOURCES = (
    INPUT_WILDCARDS_RESOURCE,
    VERSION_INPUTS_RESOURCE,
    VERSION_FACTOR_BY_RESOURCE,
)
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class ModelResources:
    """A job's ``sls_*`` resources, parsed (empty: not declared)."""

    input_wildcards: tuple[str, ...] = ()
    version_inputs: tuple[str, ...] = ()
    version_factor_by: tuple[str, ...] = ()

    def describe(self) -> str:
        return (
            ", ".join(
                f'{name}="{",".join(names)}"'
                for name, names in zip(
                    MODEL_RESOURCES,
                    (self.input_wildcards, self.version_inputs, self.version_factor_by),
                    strict=True,
                )
                if names
            )
            or "none of them"
        )


def _names(resources: dict[str, Any], name: str) -> tuple[str, ...]:
    value = resources.get(name)
    if value is None or value == "":
        return ()
    if not isinstance(value, str):
        raise ValueError(
            f"its resource {name}={value!r} is not a string; write it as "
            f'{name}="a,b" (quoted, comma-separated names)'
        )
    names = tuple(part.strip() for part in value.split(",") if part.strip())
    for part in names:
        if not _NAME_RE.match(part):
            raise ValueError(
                f"its resource {name}={value!r} names {part!r}, which is not "
                "a wildcard or input name (comma-separated identifiers)"
            )
    if len(set(names)) != len(names):
        raise ValueError(f"its resource {name}={value!r} names a value twice")
    return names


def model_resources(resources: dict[str, Any]) -> ModelResources:
    """The job's ``sls_*`` resources. Raises ValueError for a value that is
    not a comma-separated list of identifiers."""
    return ModelResources(
        input_wildcards=_names(resources, INPUT_WILDCARDS_RESOURCE),
        version_inputs=_names(resources, VERSION_INPUTS_RESOURCE),
        version_factor_by=_names(resources, VERSION_FACTOR_BY_RESOURCE),
    )


def unrepresentable_resources(resources: dict[str, Any]) -> str | None:
    """Why the declared runtime or memory cannot be written to the formats
    (memory beyond u64 bytes, a non-finite runtime), else None. Such a job
    is refused at evaluation: the record could never be planned."""
    try:
        cold = cold_start_resources(resources)
    except (OverflowError, ValueError) as e:
        return f"its declared resources are not usable numbers ({e})"
    if cold.mem_bytes is not None and cold.mem_bytes > U64_MAX:
        return (
            f"it declares {cold.mem_bytes >> 20} MiB of memory, more than "
            "slurm-lustre can represent (2^64 bytes)"
        )
    if cold.runtime_s is not None and not math.isfinite(cold.runtime_s):
        return f"its declared runtime is not finite ({cold.runtime_s})"
    try:
        slurm_constraint(resources)
    except ValueError as e:
        return str(e)
    return None


def _unwritable_text(name: str, value: str) -> str | None:
    if "\0" in value:
        return f"its {name} contains a NUL byte"
    try:
        value.encode()
    except UnicodeEncodeError:
        return f"its {name} is not valid Unicode (a lone surrogate)"
    return None


def unwritable_job(
    features: Features,
    texts: Iterable[tuple[str, str]],
) -> str | None:
    """Why the job's user-derived values cannot be written to the formats,
    else None (review P9R2-1). The production writers skip the read-back
    validation (formats.md), so one bad record would otherwise fail in
    every status cycle or crash ``plan --serve``, holding every other job
    with it; such a job is refused at evaluation instead.

    ``features`` (the planner's record: names, wildcards, params, threads,
    resources) is checked by the fast writer, which applies the semantic
    rules and refuses NaN/infinity and lone surrogates, plus the integer
    range of ``threads`` (the fast writer does not range-check). ``texts``
    are the strings that go into ``.tasks.json``/``batch.json`` (paths,
    command, environment): no NUL bytes, valid Unicode."""
    if not 1 <= features.threads <= U32_MAX:
        return f"it has {features.threads} threads; slurm-lustre needs 1 to {U32_MAX}"
    try:
        to_canonical(features, validate=False)
    except FormatError as e:
        return f"its rule, wildcards, params or resources cannot be recorded ({e})"
    for name, value in texts:
        problem = _unwritable_text(name, value)
        if problem is not None:
            return problem
    return None


def gpu_request(resources: dict[str, Any]) -> str | None:
    for name in GPU_RESOURCES:
        value = resources.get(name)
        if value not in (None, 0, "", False, "0"):
            return f"{name}={value}"
    gres = resources.get("gres")
    if isinstance(gres, str) and "gpu" in gres.lower():
        return f"gres={gres}"
    return None


def conda_path(address: str, environ: Any) -> str:
    """``PATH`` for a precomputed activation of the env at ``address``:
    its ``bin`` first, then the inherited ``PATH`` without the ``bin`` of
    the inherited ``$CONDA_PREFIX`` (what conda's activate removes)."""
    drop = set()
    inherited = environ.get("CONDA_PREFIX")
    if inherited:
        drop.add(os.path.normpath(os.path.join(inherited, "bin")))
    entries = [
        entry
        for entry in environ.get("PATH", "").split(os.pathsep)
        if entry and os.path.normpath(entry) not in drop
    ]
    return os.pathsep.join([os.path.join(address, "bin"), *entries])


def shell_prefix(executable: str, process_prefix: str | None) -> str:
    """shell._get_process_prefix: ``set -euo pipefail; `` for bash without a
    user prefix."""
    name = os.path.split(executable)[-1].lower() if executable else ""
    if name == "bash" and process_prefix is None:
        return "set -euo pipefail; "
    return process_prefix or ""


@dataclass
class ShellInfo:
    """What the plugin reads from ``snakemake.shell.shell`` (self-tested)."""

    process_prefix: str | None
    process_suffix: str
    executable: str | None
    block_conda_vars: bool

    @classmethod
    def current(cls) -> ShellInfo:
        from snakemake.shell import shell

        return cls(
            process_prefix=shell._process_prefix,
            process_suffix=shell._process_suffix or "",
            executable=shell.get_executable(),
            block_conda_vars=bool(shell.conda_block_conflicting_envvars),
        )


@dataclass
class Deployment:
    conda: bool = False
    apptainer: bool = False
    env_modules: bool = False
    conda_base_path: str | None = None

    @classmethod
    def of(cls, workflow: Any) -> Deployment:
        from snakemake_interface_executor_plugins.settings import DeploymentMethod

        methods = workflow.deployment_settings.deployment_method
        conda = DeploymentMethod.CONDA in methods
        return cls(
            conda=conda,
            apptainer=DeploymentMethod.APPTAINER in methods,
            env_modules=DeploymentMethod.ENV_MODULES in methods,
            conda_base_path=workflow.conda_base_path if conda else None,
        )


class Evaluator:
    """Builds :class:`JobRecord` s on the scheduler thread. Its caches are
    used by that thread only."""

    def __init__(
        self,
        settings: ParsedSettings,
        workdir: str,
        deployment: Deployment,
        format_fallback: Callable[[Any], str],
        *,
        info: Callable[[str], None],
        warning: Callable[[str], None],
        shell_info: Callable[[], ShellInfo] = ShellInfo.current,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self.workdir = workdir
        self.deployment = deployment
        self.format_fallback = format_fallback
        self.info = info
        self.warning = warning
        self.shell_info = shell_info
        self.now = now
        self.hashes = FileHashCache()
        self._conda: dict[str, tuple[str, str] | None] = {}
        self._fallback_rules: set[str] = set()
        self._resource_rules: set[str] = set()
        #: The ``sls_*`` resources of each rule, from its first job: the
        #: model is per rule, so every job of a rule must declare the same.
        self._model_resources: dict[str, ModelResources] = {}
        self._bash = "/bin/bash"

    # --- entry point -------------------------------------------------------

    def evaluate(self, job: Any) -> JobRecord:
        arrival = self.now()
        rule = str(getattr(job, "name", "?"))
        try:
            raw = job.jobid
            # Group jobs have a uuid; the engine numbers them.
            jobid = raw if isinstance(raw, int) and not isinstance(raw, bool) else -1
            attempt = int(getattr(job, "attempt", 1) or 1)
        except Exception as e:
            return JobRecord(job, arrival, rule, 0, 1, error=e)
        try:
            return self._evaluate(job, arrival, rule, jobid, attempt)
        except Exception as e:
            return JobRecord(job, arrival, rule, jobid, attempt, error=e)

    # --- the parts -----------------------------------------------------------

    def _evaluate(  # noqa: PLR0912
        self, job: Any, arrival: float, rule: str, jobid: int, attempt: int
    ) -> JobRecord:
        resources = dict(_items(job.resources))
        threads = int(job.threads)
        refused = None
        gpu = gpu_request(resources)
        if gpu is not None:
            refused = f"it requests GPUs ({gpu}); slurm-lustre runs CPU jobs only"
        elif threads < 1:
            refused = f"it has {threads} threads; slurm-lustre needs at least 1"
        elif threads > self.settings.raw.max_worker_cores:
            refused = (
                f"it has {threads} threads, more than the largest worker "
                f"(max_worker_cores = {self.settings.raw.max_worker_cores})"
            )
        else:
            refused = unrepresentable_resources(resources)
        outputs = tuple(
            Output(
                path=normalize(str(f), self.workdir),
                is_directory=_flagged(f, "directory"),
            )
            for f in job.output
        )
        logs = tuple(normalize(str(f), self.workdir) for f in job.log)
        inputs = tuple(
            Output(
                path=normalize(str(f), self.workdir),
                is_directory=_flagged(f, "directory"),
            )
            for f in job.input
        )
        dirs = JobDirs.of(
            ((o.path, o.is_directory) for o in outputs),
            logs,
            ((i.path, i.is_directory) for i in inputs),
        )
        base = JobRecord(
            job,
            arrival,
            rule,
            jobid,
            attempt,
            refused=refused,
            threads=threads,
            workdir=self.workdir,
            outputs=outputs,
            logs=logs,
            inputs=inputs,
            dirs=dirs,
        )
        if refused is None:
            declared, refused = self._rule_model_resources(rule, resources)
        if refused is not None:
            return _replace(base, refused=refused)
        features = self._features(job, rule, threads, resources, declared)
        reason = self._fallback_reason(job)
        shellcmd = None if job.is_group() else job.shellcmd
        if reason is None and not shellcmd:
            # Snakemake keeps is_shell for `shell: ""` but gives no command
            # (review P9R3-2).
            return _replace(base, refused="its shell command is empty")
        sentinel = None
        command_text = shellcmd
        if reason is None and shellcmd is not None and TBD in shellcmd:
            sentinel = f"@@SLS-TMPDIR-{secrets.token_hex(8)}@@"
            command_text = self._render_with_tmpdir(job, resources, sentinel)
            if TBD in command_text:
                reason = "its command has an un-renderable <TBD>"
        renders = bool(
            not job.is_group()
            and job.rule.shellcmd
            and _RESOURCES_IN_COMMAND.search(job.rule.shellcmd)
        )
        if renders:
            self._warn_resources_rule(rule, int(getattr(job, "restart_times", 0) or 0))
        record_fields: dict[str, Any] = {
            "features": features,
            "renders_resources": renders,
        }
        if reason is None:
            assert command_text is not None
            shell = self._shell(job, command_text, resources, threads)
            texts = [
                ("command", shell.command),
                ("shell executable", shell.executable),
                *(("environment", v) for v in shell.env_set.values()),
                *(("environment", v) for v in shell.env_prepend.values()),
            ]
        else:
            fallback_exec = self.format_fallback(job)
            texts = [("command", fallback_exec)]
        unwritable = unwritable_job(
            features,
            [
                *texts,
                *(("output path", o.path) for o in outputs),
                *(("log path", p) for p in logs),
                *(("input path", i.path) for i in inputs),
            ],
        )
        if unwritable is not None:
            return _replace(base, refused=unwritable)
        if reason is None:
            return _replace(
                base,
                kind="shell",
                shell=shell,
                tmpdir_sentinel=sentinel,
                **record_fields,
            )
        self._info_fallback(rule, reason)
        return _replace(
            base,
            kind="fallback",
            fallback_reason=reason,
            fallback_exec=fallback_exec,
            **record_fields,
        )

    def _fallback_reason(self, job: Any) -> str | None:  # noqa: PLR0911
        if job.is_group():
            return "it is a group job"
        if not job.is_shell:
            return (
                "it has no shell command (run:, script:, notebook:, wrapper: or cwl:)"
            )
        if job.is_shadow:
            return "it uses shadow"
        if job.benchmark is not None:
            return "it has a benchmark file"
        if self.deployment.apptainer and job.container_img:
            return "it runs in a container"
        if self.deployment.env_modules and job.env_modules:
            return "it uses environment modules"
        for f in job.output:
            for flag in ("pipe", "service", "update", "protected"):
                if _flagged(f, flag):
                    return f"it has a {flag}() output"
        for f in [*job.input, *job.output, *job.log]:
            if getattr(f, "is_storage", False):
                return "it uses a storage plugin"
        return None

    def _render_with_tmpdir(
        self, job: Any, resources: dict[str, Any], sentinel: str
    ) -> str:
        from snakemake.iocontainers import ResourceList

        copy = ResourceList(fromdict={**resources, "tmpdir": sentinel})
        return str(job.format_wildcards(job.rule.shellcmd, resources=copy))

    def _shell(
        self, job: Any, command: str, resources: dict[str, Any], threads: int
    ) -> ShellCommand:
        shell = self.shell_info()
        shell_exec = resources.get("shell_exec")
        executable = str(shell_exec) if shell_exec else (shell.executable or "/bin/sh")
        prefix = shell_prefix(executable, shell.process_prefix)
        cmd = " ".join((prefix, command, shell.process_suffix)).strip()
        env_set = {name: str(threads) for name in THREAD_VARIABLES}
        env_unset: list[str] = []
        env_prepend: dict[str, str] = {}
        conda_env = job.conda_env if self.deployment.conda else None
        if conda_env is not None:
            address = str(conda_env.address)
            mode = self._conda_mode(conda_env, address)
            if mode is None:
                # As 'source activate' would: the env's bin first, and the
                # bin of a conda env this process runs in (the inherited
                # $CONDA_PREFIX) taken out (#17 A5).
                env_set["PATH"] = conda_path(address, os.environ)
                env_set["CONDA_PREFIX"] = address
                env_set["CONDA_DEFAULT_ENV"] = address
                env_set["CONDA_SHLVL"] = "1"
            else:
                base = self.deployment.conda_base_path or ""
                activate = os.path.join(base, "bin", "activate")
                cmd = f"source {activate} '{address}'; {cmd}"
            if shell.block_conda_vars:
                env_unset.extend(CONDA_BLOCKED_VARIABLES)
        return ShellCommand(cmd, executable, env_set, env_unset, env_prepend)

    def _conda_mode(self, env: Any, address: str) -> str | None:
        """None: precomputed activation; otherwise why Snakemake's own
        ``source activate`` is used (one info message per env)."""
        if address in self._conda:
            cached = self._conda[address]
            return cached[0] if cached else None
        reason = None
        if getattr(env, "is_externally_managed", False):
            reason = "it is a named or external environment"
        elif os.path.isdir(os.path.join(address, "etc", "conda", "activate.d")):
            reason = "it has activation scripts (etc/conda/activate.d)"
        self._conda[address] = (reason, address) if reason else None
        if reason:
            self.info(
                f"slurm-lustre: conda environment {address} is activated with "
                f"'source activate' in each run, because {reason}."
            )
        return reason

    def _rule_model_resources(
        self, rule: str, resources: dict[str, Any]
    ) -> tuple[ModelResources, str | None]:
        """The job's ``sls_*`` resources, and why the job is refused: a
        value that does not parse, or one that differs from the first job of
        its rule (the model is per rule; refused rather than guessed)."""
        try:
            declared = model_resources(resources)
        except ValueError as e:
            return ModelResources(), str(e)
        first = self._model_resources.setdefault(rule, declared)
        if declared != first:
            return declared, (
                f"its resources {declared.describe()} differ from those of the "
                f"first job of rule {rule} ({first.describe()}); "
                f"{', '.join(MODEL_RESOURCES)} must be the same for every job "
                "of a rule (the prediction model is per rule)"
            )
        return declared, None

    def _features(
        self,
        job: Any,
        rule: str,
        threads: int,
        resources: dict[str, Any],
        declared: ModelResources,
    ) -> Features:
        wildcards = [(k, str(v)) for k, v in _items(getattr(job, "wildcards", None))]
        input_wc = declared.input_wildcards
        factor_wc = declared.version_factor_by
        lookup = dict(wildcards)
        input_key = (
            ",".join(f"{w}={lookup.get(w, '')}" for w in input_wc) if input_wc else None
        )
        factor_group = (
            ",".join(f"{w}={lookup.get(w, '')}" for w in factor_wc)
            if factor_wc
            else None
        )
        params = [] if job.is_group() else [(k, str(v)) for k, v in _items(job.params)]
        return Features(
            rule=rule,
            version_hash=self._version_hash(job, rule, declared.version_inputs),
            # Set by the status thread (FirstSeen) before the job is added.
            version_first_seen=0.0,
            factor_group=factor_group,
            wildcards=[(k, v) for k, v in wildcards if k not in input_wc],
            params=params,
            threads=threads,
            input_key=input_key,
            resources=cold_start_resources(resources),
            constraint=slurm_constraint(resources),
        )

    def _version_hash(self, job: Any, rule: str, names: tuple[str, ...]) -> str:
        """``sls_version_inputs``: the content hash of those named inputs;
        default: the shell template plus the conda env file (plan §5.2)."""
        h = hashlib.sha256()
        if names:
            for name in names:
                value = job.input.get(name) if hasattr(job.input, "get") else None
                if value is None:
                    raise ValueError(
                        f"rule {rule} has no input named {name!r} "
                        f"(resource {VERSION_INPUTS_RESOURCE})"
                    )
                files = (
                    [value] if isinstance(value, (str, os.PathLike)) else list(value)
                )
                for f in files:
                    path = normalize(str(f), self.workdir)
                    h.update(f"{name}={self.hashes.digest(path)};".encode())
            return h.hexdigest()[:16]
        if job.is_group():
            h.update(f"group:{rule}".encode())
            return h.hexdigest()[:16]
        r = job.rule
        template = r.shellcmd
        if template is None:
            func = getattr(r, "run_func", None)
            code = getattr(func, "__code__", None)
            template = code.co_code.hex() if code is not None else f"rule:{rule}"
            script = getattr(r, "script", None)
            if script:
                template += f"\0script:{script}"
        h.update(str(template).encode())
        spec = getattr(job, "conda_env_spec", None)
        if spec:
            h.update(b"\0conda:")
            env = job.conda_env if self.deployment.conda else None
            content = getattr(env, "content", None) if env is not None else None
            h.update(content if isinstance(content, bytes) else str(spec).encode())
        return h.hexdigest()[:16]

    def _info_fallback(self, rule: str, reason: str) -> None:
        if rule not in self._fallback_rules:
            self._fallback_rules.add(rule)
            self.info(
                f"slurm-lustre: jobs of rule {rule} run an inner Snakemake in "
                f"their worker (fallback), because {reason}."
            )

    def _warn_resources_rule(self, rule: str, restart_times: int) -> None:
        if rule in self._resource_rules:
            return
        self._resource_rules.add(rule)
        message = (
            f"slurm-lustre: rule {rule} renders {{resources}} or {{attempt}} into "
            "its command, so its limit hits are reported to Snakemake (which "
            "retries with a new attempt); the larger limits are kept per job."
        )
        if restart_times == 0:
            message += (
                " Snakemake's --retries is 0 for it, so a limit hit fails the job."
            )
        self.warning(message)


def _replace(record: JobRecord, **changes: Any) -> JobRecord:
    import dataclasses

    return dataclasses.replace(record, **changes)


def build_args(command: str) -> tuple[list[str] | None, bool]:
    """``(args, needs_script)``: ``["-c", command]``, or a script file for
    commands over 64 KiB (as shell.py does)."""
    if len(command.replace("'", r"'\''")) + 2 > MAX_ARG_LEN:
        return None, True
    return ["-c", command], False
