"""Plugin settings of the ``slurm-lustre`` executor.

Every setting is one field of :class:`ExecutorSettings`. Snakemake turns each
field ``name`` into the command line option ``--slurm-lustre-<name>`` (with
``_`` replaced by ``-``) and the profile key of the same name.

Adding or changing a setting means editing its field here; everything else
(CLI, help, validation) follows from the field and its metadata:

* ``help``: the help text (Snakemake requires one for every field);
* ``choices``: the allowed values of a string setting;
* ``sls_min`` / ``sls_max``: inclusive bounds, checked by :func:`parse_settings`;
* ``sls_question``: the open design question (``Q1`` ... ``Q9`` of the design
  review) whose recommended answer is the provisional default.

Per-rule settings are strings in the *rule map* format::

    rule_a:name1,name2;rule_b:name3

i.e. ``;``-separated entries of ``<rule>:<comma-separated names>``. Whitespace
around names is ignored, and an entry with no names (``rule_a:``) maps the rule
to an empty list. Rule lists (``shared_dirs_ok``) are comma-separated rule names.

Note: this module must not use ``from __future__ import annotations`` or
``X | None``: Snakemake's settings parser inspects the field types at runtime
and only understands plain types and ``typing.Optional``.
"""

import fnmatch
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional, TypeVar

from snakemake_interface_common.exceptions import WorkflowError
from snakemake_interface_executor_plugins.settings import (
    CommonSettings,
    ExecutorSettingsBase,
)

T = TypeVar("T")

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PATTERN_RE = re.compile(r"^[A-Za-z0-9_*?\[\]-]+$")

# Slurm may deliver the --signal warning up to 60 s early (plan §1.3, R6).
USR1_EARLY_MARGIN_S = 60
# Smallest allowed task time cap (the floor of the time limits).
MIN_TASK_TIME_CAP_S = 60

# Snakemake's default for --seconds-between-status-checks; used to tell
# whether the user changed it.
SNAKEMAKE_DEFAULT_SECONDS_BETWEEN_STATUS_CHECKS = 10


def _setting(
    default: T,
    help: str,
    *,
    choices: Optional[tuple[str, ...]] = None,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    question: Optional[str] = None,
) -> T:
    """Declare one plugin setting (a dataclass field with Snakemake metadata)."""
    if question is not None:
        help = f"{help} [Provisional default for open design question {question}.]"
    metadata: dict[str, Any] = {"help": help, "env_var": False, "required": False}
    if choices is not None:
        metadata["choices"] = choices
    if minimum is not None:
        metadata["sls_min"] = minimum
    if maximum is not None:
        metadata["sls_max"] = maximum
    if question is not None:
        metadata["sls_question"] = question
    return field(default=default, metadata=metadata)


@dataclass
class ExecutorSettings(ExecutorSettingsBase):  # type: ignore[misc]
    """Settings of the slurm-lustre executor plugin.

    Durations are in seconds, memory sizes in GB (10^9 bytes), unless the name
    says otherwise. See docs/plan.md for the behaviour behind each setting.
    """

    # --- Files and the binary -------------------------------------------------
    state_dir: Path = _setting(
        Path(".snakemake/slurm-lustre"),
        "Directory of the plugin state (run indexes, worker directories, "
        "history), relative to the working directory unless absolute.",
    )
    binary: Optional[Path] = _setting(
        None,
        "Path of the slurm-lustre-scheduler binary. Default: the one installed "
        "with this plugin (the environment's scripts directory). For "
        "development and testing.",
    )
    keep_worker_dirs: str = _setting(
        "failed",
        "Which worker directories to keep after collection: never, failed "
        "(those with a failed task, for the error logs) or always.",
        choices=("never", "failed", "always"),
    )
    per_task_tmpdir: bool = _setting(
        False,
        "Give every task its own TMPDIR inside the worker directory. Default: "
        "one TMPDIR per worker, shared by its tasks (fewer metadata "
        "operations).",
    )
    recover_foreign_runs: str = _setting(
        "auto",
        "Whether start-up recovery takes over the workers of other runs whose "
        "main process is gone: auto (decided by the run index lock, or by the "
        "heartbeat where flock does not work), never or always.",
        choices=("auto", "never", "always"),
    )

    # --- Status checks and Slurm ---------------------------------------------
    status_interval: int = _setting(
        5,
        "Seconds between the plugin's status cycles (holding decision, "
        "collection). Overrides Snakemake's --seconds-between-status-checks "
        "unless that is set to a value other than its default.",
        minimum=1,
    )
    slurm_poll_interval: int = _setting(
        60,
        "Minimum seconds between two squeue polls.",
        minimum=1,
    )
    slurm_cmd_timeout: int = _setting(
        120,
        "Timeout in seconds of every Slurm command (sbatch, squeue, sacct, "
        "scancel). A timeout counts as a failure of that call.",
        minimum=1,
    )
    sbatch_failure_budget: int = _setting(
        900,
        "Seconds of consecutive sbatch failures (retried with a backoff of "
        "30 s to 5 min) after which the affected jobs are reported as errors.",
        minimum=0,
    )
    max_cycle_error_time: int = _setting(
        1800,
        "Seconds of continuously failing status cycles after which the held "
        "jobs are reported as errors. Submitted workers are kept.",
        minimum=0,
    )
    fatal_pending_reasons: str = _setting(
        "BadConstraints,PartitionConfig,QOSMax*PerJob*",
        "Comma-separated Slurm pending reasons (shell-style patterns) that can "
        "never resolve: a worker pending for one of them is cancelled and its "
        "jobs are reported as errors. Other pending reasons only mean waiting. "
        "Empty: none. QOSMax*PerJob* covers Slurm's QOSMax...PerJob and "
        "QOSMax...PerJobLimit reasons.",
    )
    constraint: str = _setting(
        "ukko&c",
        "Slurm --constraint of every worker.",
    )
    signal_grace: int = _setting(
        300,
        "Seconds before the walltime at which Slurm signals a worker "
        "(sbatch --signal=B:USR1@<grace>); the worker then stops starting tasks.",
        minimum=0,
    )
    term_lead: int = _setting(
        45,
        "Seconds before the walltime at which the worker records its running "
        "tasks as interrupted and terminates them.",
        minimum=0,
    )
    mem_watchdog_interval: float = _setting(
        0.5,
        "Seconds between two process scans of the worker's memory watchdog.",
        minimum=0.01,
    )
    fsync_interval: int = _setting(
        30,
        "Seconds between two fsyncs of a worker's result manifest (it is also "
        "synced at worker exit).",
        minimum=1,
    )
    io_buffer_bytes: int = _setting(
        1_048_576,
        "Bytes of the worker's buffer per task for its stdout and stderr.",
        minimum=4096,
    )
    worker_creates_dirs: bool = _setting(
        False,
        "Let the worker create the parent directories of task outputs and logs "
        "(mkdir -p). Default: the plugin creates them before sbatch.",
        question="Q1",
    )

    # --- Holding -------------------------------------------------------------
    hold_time: int = _setting(
        30,
        "Seconds the oldest packable held job may wait before its worker is submitted.",
        minimum=0,
    )
    target_worker_time: int = _setting(
        3600,
        "Walltime of a full worker in seconds: workers are filled while "
        "makespan x slack + walltime_extra stays within it. A run that does "
        "not fit an empty worker this way is a long run and gets its own worker.",
        minimum=60,
    )
    calibration_runs: int = _setting(
        20,
        "Observations a (rule, version-factor group) needs before its runs are "
        "packed normally; below that, a sample of this many random runs is "
        "submitted first in short workers. 0 disables calibration.",
        minimum=0,
        question="Q3",
    )
    calibration_max_wait: int = _setting(
        1200,
        "Maximum seconds the rest of a group waits for its calibration sample.",
        minimum=0,
        question="Q3",
    )

    # --- Packing -------------------------------------------------------------
    plan_time_statistic: str = _setting(
        "mean",
        "Statistic of the predicted runtime used to fill workers: mean "
        "(exp(mu + sd^2/2)) or median.",
        choices=("mean", "median"),
        question="Q4",
    )
    admission_memory: str = _setting(
        "limit",
        "Memory per task used for worker admission and --mem: limit (the kill "
        "limit) or median.",
        choices=("limit", "median"),
        question="Q5",
    )
    worker_cores: int = _setting(
        16,
        "Cores of a default worker. A worker gets more when one of its tasks "
        "has more threads.",
        minimum=1,
    )
    worker_mem_gb: int = _setting(
        64,
        "Admission memory of a default worker in GB. A worker gets more when "
        "one of its tasks has a larger limit.",
        minimum=1,
    )
    max_worker_cores: int = _setting(
        128,
        "Largest worker in cores. Jobs with more threads are refused.",
        minimum=1,
    )
    max_worker_mem_gb: int = _setting(
        500,
        "Largest worker --mem in GB. Initial memory limits are clamped below "
        "it; only a run whose escalated limit exceeds it is reported as an "
        "error.",
        minimum=1,
    )
    worker_overhead_base: int = _setting(
        512,
        "Base memory overhead of a worker in MB, added to its admission memory "
        "for --mem (plus 2 x io_buffer_bytes per task, capped at 4 GB, plus "
        "3 percent).",
        minimum=0,
    )
    max_tasks_per_worker: int = _setting(
        2000,
        "Maximum number of runs in one worker.",
        minimum=1,
        question="Q10",
    )
    slack: float = _setting(
        1.3,
        "Factor on the planned makespan of a worker for its walltime.",
        minimum=1.0,
    )
    walltime_extra: int = _setting(
        360,
        "Seconds added to the walltime of every worker after the slack factor "
        "(signal grace + 60 s).",
        minimum=0,
    )
    max_walltime: int = _setting(
        41400,
        "Largest worker walltime in seconds (default 11 h 30 min, below the "
        "12 h preemption limit). Task time limits are capped at max_walltime "
        "- signal_grace - 60 s - term_lead.",
        minimum=60,
        question="Q7",
    )
    fallback_tasks_per_worker: int = _setting(
        1,
        "Jobs without a rendered shell command (run:, script:, ...) that one "
        "worker runs one after another. 1 = each such job gets its own worker.",
        minimum=1,
        question="Q6",
    )

    # --- Conflicts -----------------------------------------------------------
    shared_dirs_ok: Optional[str] = _setting(
        None,
        "Comma-separated rules whose jobs are exempt from the directory "
        "conflict check.",
        question="Q2",
    )

    # --- Prediction ----------------------------------------------------------
    time_quantile: float = _setting(
        0.99,
        "Quantile of the predicted runtime used as the per-task time limit.",
        minimum=0.5,
        maximum=0.999999,
    )
    mem_quantile: float = _setting(
        0.8,
        "Quantile of the predicted peak memory used as the per-task memory limit.",
        minimum=0.5,
        maximum=0.999999,
    )
    cold_start_runtime: int = _setting(
        3600,
        "Runtime in seconds assumed as the time kill limit of a rule without "
        "history and without a declared runtime resource.",
        minimum=60,
    )
    input_wildcards: Optional[str] = _setting(
        None,
        "Per rule, the wildcards that identify the input of a run, as "
        "'rule:wc1,wc2;rule2:wc3'. Default: no input part.",
    )
    version_inputs: Optional[str] = _setting(
        None,
        "Per rule, the named inputs whose file content hash is the code "
        "version, as 'rule:input1,input2;rule2:input3'. Default: hash of the "
        "shell template and the conda env file.",
    )
    version_factor_by: Optional[str] = _setting(
        None,
        "Per rule, the wildcards that split the code-version factor, as "
        "'rule:wc1;rule2:wc2,wc3'. Default: one factor per rule.",
    )
    max_limit_retries: int = _setting(
        5,
        "Limit hits (time or memory) of a job after which it is reported as an error.",
        minimum=0,
    )
    max_interruptions: int = _setting(
        3,
        "Interruptions (walltime, preemption, node failure) of a job after "
        "which it is reported as an error.",
        minimum=1,
    )


RuleMap = Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class ParsedSettings:
    """The validated settings, with the string-encoded settings parsed."""

    raw: ExecutorSettings
    input_wildcards: RuleMap
    version_inputs: RuleMap
    version_factor_by: RuleMap
    shared_dirs_ok: frozenset[str]
    fatal_pending_reasons: tuple[str, ...]

    def state_dir(self, workdir: Path) -> Path:
        """Absolute state directory for the given working directory."""
        return workdir / self.raw.state_dir

    @property
    def task_time_cap(self) -> int:
        """Largest per-task time limit in seconds: a task at the cap hits its
        own limit before its worker's walltime ends (plan §4.2, S4)."""
        raw = self.raw
        return raw.max_walltime - raw.signal_grace - USR1_EARLY_MARGIN_S - raw.term_lead

    def is_fatal_pending_reason(self, reason: str) -> bool:
        """Whether a Slurm pending reason can never resolve (plan §1.1)."""
        return any(
            fnmatch.fnmatchcase(reason, pattern)
            for pattern in self.fatal_pending_reasons
        )


def _check_name(name: str, setting: str, what: str) -> str:
    if not _NAME_RE.match(name):
        raise WorkflowError(
            f"Invalid {what} {name!r} in setting slurm-lustre {setting}: "
            "expected a Python identifier."
        )
    return name


def parse_rule_list(value: Optional[str], setting: str) -> frozenset[str]:
    """Parse a comma-separated list of rule names."""
    if value is None:
        return frozenset()
    names = [part.strip() for part in value.split(",")]
    return frozenset(_check_name(name, setting, "rule name") for name in names if name)


def parse_pattern_list(value: str, setting: str) -> tuple[str, ...]:
    """Parse a comma-separated list of shell-style patterns."""
    patterns = tuple(part.strip() for part in value.split(",") if part.strip())
    for pattern in patterns:
        if not _PATTERN_RE.match(pattern):
            raise WorkflowError(
                f"Invalid pattern {pattern!r} in setting slurm-lustre {setting}."
            )
    return patterns


def parse_rule_map(value: Optional[str], setting: str) -> dict[str, tuple[str, ...]]:
    """Parse a rule map ``rule:a,b;rule2:c`` into ``{rule: (a, b), ...}``."""
    result: dict[str, tuple[str, ...]] = {}
    if value is None:
        return result
    for raw_entry in value.split(";"):
        entry = raw_entry.strip()
        if not entry:
            continue
        rule, sep, names = entry.partition(":")
        if not sep:
            raise WorkflowError(
                f"Invalid entry {entry!r} in setting slurm-lustre {setting}: "
                "expected '<rule>:<name>,<name>,...'."
            )
        rule = _check_name(rule.strip(), setting, "rule name")
        if rule in result:
            raise WorkflowError(
                f"Rule {rule!r} appears twice in setting slurm-lustre {setting}."
            )
        parsed = tuple(
            _check_name(name.strip(), setting, "name")
            for name in names.split(",")
            if name.strip()
        )
        if len(set(parsed)) != len(parsed):
            raise WorkflowError(
                f"Duplicate name for rule {rule!r} in setting slurm-lustre {setting}."
            )
        result[rule] = parsed
    return result


def _check_bounds(settings: ExecutorSettings) -> None:
    for thefield in fields(settings):
        value = getattr(settings, thefield.name)
        if value is None or isinstance(value, bool):
            continue
        minimum = thefield.metadata.get("sls_min")
        maximum = thefield.metadata.get("sls_max")
        if minimum is not None and value < minimum:
            raise WorkflowError(
                f"Setting slurm-lustre {thefield.name} must be at least {minimum}, "
                f"got {value}."
            )
        if maximum is not None and value > maximum:
            raise WorkflowError(
                f"Setting slurm-lustre {thefield.name} must be at most {maximum}, "
                f"got {value}."
            )
        choices = thefield.metadata.get("choices")
        if choices is not None and value not in choices:
            raise WorkflowError(
                f"Setting slurm-lustre {thefield.name} must be one of "
                f"{', '.join(choices)}, got {value!r}."
            )


def parse_settings(settings: ExecutorSettings) -> ParsedSettings:
    """Validate the settings and parse the string-encoded ones.

    Raises WorkflowError with a message naming the setting on invalid values.
    """
    _check_bounds(settings)
    if settings.worker_cores > settings.max_worker_cores:
        raise WorkflowError(
            "Setting slurm-lustre worker_cores must not exceed max_worker_cores."
        )
    if settings.worker_mem_gb > settings.max_worker_mem_gb:
        raise WorkflowError(
            "Setting slurm-lustre worker_mem_gb must not exceed max_worker_mem_gb."
        )
    if settings.target_worker_time > settings.max_walltime:
        raise WorkflowError(
            "Setting slurm-lustre target_worker_time must not exceed max_walltime."
        )
    if (
        settings.max_walltime
        - settings.signal_grace
        - USR1_EARLY_MARGIN_S
        - settings.term_lead
        < MIN_TASK_TIME_CAP_S
    ):
        raise WorkflowError(
            "Settings slurm-lustre max_walltime - signal_grace - 60 s - term_lead "
            f"(the task time cap) must be at least {MIN_TASK_TIME_CAP_S} s."
        )
    if settings.walltime_extra >= settings.target_worker_time:
        raise WorkflowError(
            "Setting slurm-lustre walltime_extra must be below target_worker_time."
        )
    return ParsedSettings(
        raw=settings,
        input_wildcards=parse_rule_map(settings.input_wildcards, "input_wildcards"),
        version_inputs=parse_rule_map(settings.version_inputs, "version_inputs"),
        version_factor_by=parse_rule_map(
            settings.version_factor_by, "version_factor_by"
        ),
        shared_dirs_ok=parse_rule_list(settings.shared_dirs_ok, "shared_dirs_ok"),
        fatal_pending_reasons=parse_pattern_list(
            settings.fatal_pending_reasons, "fatal_pending_reasons"
        ),
    )


common_settings = CommonSettings(
    # Jobs run on the cluster, not in the Snakemake process.
    non_local_exec=True,
    # Workers run on the cluster's shared (Lustre) file system.
    implies_no_shared_fs=False,
    job_deploy_sources=False,
    # Fallback jobs run a Snakemake call like the stock Slurm plugin, so they
    # get the same arguments (plan §3.2).
    pass_default_storage_provider_args=True,
    pass_default_resources_args=True,
    pass_envvar_declarations_to_cmd=False,
    auto_deploy_default_storage_provider=False,
    can_transfer_local_files=False,
    # Snakemake waits this long before the first status cycle. The holding
    # decision runs in the status cycle, so this is short. check_active_jobs
    # may run before Executor.__post_init__ finishes (the status thread starts
    # first) and must tolerate that.
    init_seconds_before_status_checks=5,
)
