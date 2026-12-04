"""Self-test of the Snakemake internals the plugin relies on (D21).

The plugin reads attributes of Snakemake's ``Job``, ``Rule``, IO file,
``shell`` and scheduler objects that are not part of the executor plugin
interface. The self-test checks that they exist, so an incompatible Snakemake
version stops the plugin with a clear error instead of failing later in the
middle of a run.

It has two stages:

* :func:`run_selftest` checks the classes, the rules and the workflow. It runs
  when the executor is created.
* :func:`run_scheduler_selftest` checks the job scheduler. The scheduler does
  not exist yet when the executor is created (``JobScheduler.__init__``
  creates the executor), so this stage runs in the first status cycle
  (plan §1.1 "Start-up"); it returns False while there is no scheduler yet.

Attributes are looked up with :func:`inspect.getattr_static`, so properties
are found without being evaluated (evaluating ``Job.shellcmd`` would render
the command). Everything is checked against objects passed in, so the tests
can use fake classes.
"""

import importlib
import inspect
from collections.abc import Callable, Iterable
from typing import Any

from snakemake_interface_common.exceptions import WorkflowError

# Attributes of snakemake.jobs.Job (properties, methods or slots) the plugin
# uses: classifying a job as shell/fallback (plan §3.2), building a task,
# re-rendering <TBD> and computing its conflict directories (plan §4.3).
JOB_ATTRIBUTES: tuple[str, ...] = (
    "shellcmd",
    "is_shell",
    "is_run",
    "is_script",
    "is_notebook",
    "is_wrapper",
    "is_cwl",
    "is_shadow",
    "is_group",
    "benchmark",
    "conda_env",
    "container_img",
    "env_modules",
    "format_wildcards",
    "output",
    "log",
    "wildcards",
    "params",
    "rule",
    "restart_times",
    "attempt",
)

# Attributes of the IO file objects in Job.output / Job.log.
IOFILE_ATTRIBUTES: tuple[str, ...] = ("flags", "is_storage", "storage_object")

# The flag names the plugin reads from IOFile.flags (plan §3.2, §4.3), with the
# Snakefile function that sets each: (module, function) -> flag name. The
# storage flag ("storage_object") is checked through IOFile.is_storage.
IOFILE_FLAG_FUNCTIONS: tuple[tuple[str, str, str], ...] = (
    ("snakemake.io", "directory", "directory"),
    ("snakemake.io", "pipe", "pipe"),
    ("snakemake.io", "service", "service"),
    ("snakemake.io", "protected", "protected"),
    ("snakemake.io", "touch", "touch"),
    ("snakemake.io", "temp", "temp"),
    ("snakemake.io", "ensure", "ensure"),
    ("snakemake.ioflags", "update", "update"),
)

# Attributes of snakemake.deployment.conda.Env (plan §3.2: precomputed
# activation, and the fallback for named or external envs).
CONDA_ENV_ATTRIBUTES: tuple[str, ...] = ("address", "is_externally_managed")

# Attributes of workflow.deployment_settings.
DEPLOYMENT_SETTINGS_ATTRIBUTES: tuple[str, ...] = (
    "conda_not_block_search_path_envvars",
)

# Instance attributes of snakemake.rules.Rule.
RULE_ATTRIBUTES: tuple[str, ...] = ("shellcmd",)

# Class attributes of snakemake.shell.shell, used to build the command the
# way shell() does (plan §3.2).
SHELL_ATTRIBUTES: tuple[str, ...] = (
    "_process_prefix",
    "_process_suffix",
    "get_executable",
    "conda_block_conflicting_envvars",
)

# Attributes of the workflow object.
WORKFLOW_ATTRIBUTES: tuple[str, ...] = ("scheduler", "conda_base_path", "dag")

# Methods of workflow.dag: the shutdown summary of possible conflicts with
# local jobs (D6) walks the DAG.
DAG_ATTRIBUTES: tuple[str, ...] = ("jobs", "finished", "dependencies", "depending")

# Instance attributes of the job scheduler, read defensively to detect that
# Snakemake stops scheduling after an error without --keep-going, or after a
# graceful kill (D22).
SCHEDULER_ATTRIBUTES: tuple[str, ...] = (
    "_errors",
    "keepgoing",
    "_user_kill",
    "_executor_error",
    # Quiet error reports of held jobs at a stop (P10).
    "error_callback",
)

# Attributes of workflow.dag_settings read in the first status cycle (I2:
# warn when --rerun-incomplete is not set).
DAG_SETTINGS_ATTRIBUTES: tuple[str, ...] = ("force_incomplete",)

_MISSING = object()


def missing_attributes(obj: Any, names: Iterable[str], label: str) -> list[str]:
    """Return ``label.name`` for each of ``names`` that ``obj`` lacks."""
    return [
        f"{label}.{name}"
        for name in names
        if inspect.getattr_static(obj, name, _MISSING) is _MISSING
    ]


def check_job_class(job_cls: type) -> list[str]:
    return missing_attributes(job_cls, JOB_ATTRIBUTES, "Job")


def check_iofile_class(iofile_cls: type) -> list[str]:
    return missing_attributes(iofile_cls, IOFILE_ATTRIBUTES, "IOFile")


def check_conda_env_class(env_cls: type) -> list[str]:
    return missing_attributes(env_cls, CONDA_ENV_ATTRIBUTES, "conda.Env")


def check_iofile_flags(
    flag_functions: Iterable[tuple[str, Callable[[str], Any], str]],
) -> list[str]:
    """Apply each flag function to a dummy path and check the flag it sets."""
    missing = []
    for label, function, flag in flag_functions:
        try:
            flags = function("sls-selftest").flags
        except Exception:
            missing.append(f"{label}()")
            continue
        if flag not in flags:
            missing.append(f"{label}() flag {flag!r}")
    return missing


def _default_flag_functions(
    missing: list[str],
) -> list[tuple[str, Callable[[str], Any], str]]:
    functions = []
    for module, name, flag in IOFILE_FLAG_FUNCTIONS:
        try:
            function = getattr(importlib.import_module(module), name)
        except (ImportError, AttributeError):
            missing.append(f"{module}.{name}")
            continue
        functions.append((f"{module}.{name}", function, flag))
    return functions


def check_shell_class(shell_cls: type) -> list[str]:
    return missing_attributes(shell_cls, SHELL_ATTRIBUTES, "shell")


def check_rules(rules: Iterable[Any]) -> list[str]:
    """Check the rule instances (the attributes are set in ``Rule.__init__``)."""
    missing: list[str] = []
    for rule in rules:
        for item in missing_attributes(rule, RULE_ATTRIBUTES, "Rule"):
            if item not in missing:
                missing.append(item)
    return missing


def check_workflow(workflow: Any) -> list[str]:
    missing = missing_attributes(workflow, WORKFLOW_ATTRIBUTES, "workflow")
    deployment = getattr(workflow, "deployment_settings", _MISSING)
    if deployment is _MISSING:
        missing.append("workflow.deployment_settings")
    else:
        missing.extend(
            missing_attributes(
                deployment,
                DEPLOYMENT_SETTINGS_ATTRIBUTES,
                "workflow.deployment_settings",
            )
        )
    return missing


def check_scheduler(scheduler: Any) -> list[str]:
    return missing_attributes(scheduler, SCHEDULER_ATTRIBUTES, "workflow.scheduler")


def _import_class(module: str, name: str, missing: list[str]) -> type | None:
    try:
        cls = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        missing.append(f"{module}.{name}")
        return None
    if not isinstance(cls, type):
        missing.append(f"{module}.{name} (not a class)")
        return None
    return cls


def run_selftest(  # noqa: PLR0912
    workflow: Any,
    *,
    job_cls: type | None = None,
    iofile_cls: type | None = None,
    shell_cls: type | None = None,
    env_cls: type | None = None,
    flag_functions: Iterable[tuple[str, Callable[[str], Any], str]] | None = None,
    check_resource_list: bool = True,
) -> None:
    """Check the classes, rules and workflow (first stage).

    ``job_cls``, ``iofile_cls``, ``shell_cls``, ``env_cls`` and
    ``flag_functions`` default to Snakemake's own. Raises WorkflowError
    listing everything that is missing. If the scheduler already exists, it is
    checked as well.
    """
    missing: list[str] = []
    if job_cls is None:
        job_cls = _import_class("snakemake.jobs", "Job", missing)
    if iofile_cls is None:
        iofile_cls = _import_class("snakemake.io", "_IOFile", missing)
    if shell_cls is None:
        shell_cls = _import_class("snakemake.shell", "shell", missing)
    if env_cls is None:
        env_cls = _import_class("snakemake.deployment.conda", "Env", missing)
    if flag_functions is None:
        flag_functions = _default_flag_functions(missing)
    if job_cls is not None:
        missing.extend(check_job_class(job_cls))
    if iofile_cls is not None:
        missing.extend(check_iofile_class(iofile_cls))
    if shell_cls is not None:
        missing.extend(check_shell_class(shell_cls))
    if env_cls is not None:
        missing.extend(check_conda_env_class(env_cls))
    missing.extend(check_iofile_flags(flag_functions))
    if check_resource_list:
        # Copied with a sentinel for <TBD> (plan §3.2).
        _import_class("snakemake.iocontainers", "ResourceList", missing)
    missing.extend(check_workflow(workflow))
    dag = getattr(workflow, "dag", None)
    if dag is not None:
        missing.extend(missing_attributes(dag, DAG_ATTRIBUTES, "workflow.dag"))
    if inspect.getattr_static(workflow, "rules", _MISSING) is _MISSING:
        missing.append("workflow.rules")
    else:
        missing.extend(check_rules(workflow.rules))
    scheduler = getattr(workflow, "scheduler", None)
    if scheduler is not None:
        missing.extend(check_scheduler(scheduler))
    raise_if_missing(missing)


def run_scheduler_selftest(workflow: Any) -> bool:
    """Check the job scheduler (second stage, first status cycle).

    Returns False if the scheduler does not exist yet (call again in the next
    cycle), True once it has been checked. Raises WorkflowError if attributes
    are missing.
    """
    scheduler = getattr(workflow, "scheduler", None)
    if scheduler is None:
        return False
    missing = check_scheduler(scheduler)
    dag_settings = getattr(workflow, "dag_settings", _MISSING)
    if dag_settings is _MISSING:
        missing.append("workflow.dag_settings")
    else:
        missing.extend(
            missing_attributes(
                dag_settings, DAG_SETTINGS_ATTRIBUTES, "workflow.dag_settings"
            )
        )
    raise_if_missing(missing)
    return True


#: The local version label of Sebastian's Snakemake fork starts with this
#: (9.27.2+sls1). The plugin is developed and tested on the fork until
#: Snakemake 10 (P11); stock 9.27.x is supported with known stalls (D14).
FORK_LABEL = "sls"


def snakemake_is_fork(version: str) -> bool:
    """True for Sebastian's Snakemake fork (a ``+sls…`` local version)."""
    from packaging.version import InvalidVersion, Version

    try:
        local = Version(version).local
    except InvalidVersion:
        return False
    return local is not None and local.startswith(FORK_LABEL)


def snakemake_version_message(version: str) -> tuple[bool, str]:
    """The start-up message naming the Snakemake in use: (is_warning, text).

    Stock Snakemake gets a warning: it works, but has the stalls the fork
    fixes (docs/user-guide.md, "Installation").
    """
    if snakemake_is_fork(version):
        return False, f"slurm-lustre: running on Snakemake {version} (the fork)."
    return True, (
        f"slurm-lustre: running on stock Snakemake {version}. It works, but "
        "has known stalls with this plugin (its scheduler loop spins while "
        "ready jobs cannot be selected, SIGTERM can deadlock, Ctrl-C can be "
        "deferred, --local-cores is ignored, Job.prepare is quadratic in the "
        "inputs). Use Sebastian's fork 9.27.2+sls1 (docs/user-guide.md, "
        '"Installation").'
    )


def raise_if_missing(missing: list[str]) -> None:
    if missing:
        raise WorkflowError(
            "The slurm-lustre executor plugin does not support this Snakemake "
            "version: these internal attributes are missing: "
            + ", ".join(missing)
            + ". Use the Snakemake versions the plugin declares "
            "(snakemake>=9.27,<10; recommended: Sebastian's fork 9.27.2+sls1, "
            'docs/user-guide.md, "Installation").'
        )
