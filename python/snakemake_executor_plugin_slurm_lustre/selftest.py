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
from collections.abc import Iterable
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
)

# Attributes of the IO file objects in Job.output / Job.log (the flags dict
# carries directory/update/protected/pipe/service/touch/storage).
IOFILE_ATTRIBUTES: tuple[str, ...] = ("flags",)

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
WORKFLOW_ATTRIBUTES: tuple[str, ...] = ("scheduler",)

# Instance attributes of the job scheduler, read defensively to detect that
# Snakemake stops scheduling after an error without --keep-going, or after a
# graceful kill (D22).
SCHEDULER_ATTRIBUTES: tuple[str, ...] = (
    "_errors",
    "keepgoing",
    "_user_kill",
    "_executor_error",
)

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
    return missing_attributes(workflow, WORKFLOW_ATTRIBUTES, "workflow")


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


def run_selftest(
    workflow: Any,
    job_cls: type | None = None,
    iofile_cls: type | None = None,
    shell_cls: type | None = None,
) -> None:
    """Check the classes, rules and workflow (first stage).

    ``job_cls``, ``iofile_cls`` and ``shell_cls`` default to Snakemake's own
    classes. Raises WorkflowError listing everything that is missing. If the
    scheduler already exists, it is checked as well.
    """
    missing: list[str] = []
    if job_cls is None:
        job_cls = _import_class("snakemake.jobs", "Job", missing)
    if iofile_cls is None:
        iofile_cls = _import_class("snakemake.io", "_IOFile", missing)
    if shell_cls is None:
        shell_cls = _import_class("snakemake.shell", "shell", missing)
    if job_cls is not None:
        missing.extend(check_job_class(job_cls))
    if iofile_cls is not None:
        missing.extend(check_iofile_class(iofile_cls))
    if shell_cls is not None:
        missing.extend(check_shell_class(shell_cls))
    missing.extend(check_workflow(workflow))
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
    raise_if_missing(check_scheduler(scheduler))
    return True


def raise_if_missing(missing: list[str]) -> None:
    if missing:
        raise WorkflowError(
            "The slurm-lustre executor plugin does not support this Snakemake "
            "version: these internal attributes are missing: "
            + ", ".join(missing)
            + ". Use the Snakemake versions the plugin declares "
            "(snakemake>=9.27,<10)."
        )
