"""Start-up self-test of the Snakemake internals the plugin relies on (D21).

The plugin reads attributes of Snakemake's ``Job``, ``Rule``, IO file and
scheduler objects that are not part of the executor plugin interface. The
self-test checks that they exist, so an incompatible Snakemake version stops
the plugin with a clear error instead of failing later in the middle of a run.

Attributes are looked up with :func:`inspect.getattr_static`, so properties
are found without being evaluated (evaluating ``Job.shellcmd`` would render
the command). Everything is checked against objects passed in, so the tests
can use fake classes.
"""

import inspect
from collections.abc import Iterable
from typing import Any

from snakemake_interface_common.exceptions import WorkflowError

# Attributes of snakemake.jobs.Job (properties, methods or slots) the plugin
# uses: classifying a job as shell/fallback (plan §3.2), building a task and
# computing its conflict directories (plan §4.3).
JOB_ATTRIBUTES: tuple[str, ...] = (
    "shellcmd",
    "is_shell",
    "is_run",
    "is_script",
    "is_notebook",
    "is_wrapper",
    "is_cwl",
    "is_shadow",
    "benchmark",
    "conda_env",
    "output",
    "log",
    "wildcards",
    "params",
    "rule",
)

# Attributes of the IO file objects in Job.output / Job.log (the flags dict
# carries directory/update/pipe/service/touch).
IOFILE_ATTRIBUTES: tuple[str, ...] = ("flags",)

# Instance attributes of snakemake.rules.Rule.
RULE_ATTRIBUTES: tuple[str, ...] = ("shellcmd",)

# Attributes of the workflow object.
WORKFLOW_ATTRIBUTES: tuple[str, ...] = ("scheduler",)

# Instance attributes of the job scheduler, read defensively to detect that
# Snakemake stops scheduling after an error without --keep-going (D22). The
# scheduler does not exist yet when the executor is created, so these are
# checked by check_scheduler() once it does.
SCHEDULER_ATTRIBUTES: tuple[str, ...] = ("_errors", "keepgoing")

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


def _default_classes() -> tuple[type | None, type | None, list[str]]:
    missing: list[str] = []
    job_cls: type | None = None
    iofile_cls: type | None = None
    try:
        from snakemake.jobs import Job

        job_cls = Job
    except ImportError:
        missing.append("snakemake.jobs.Job")
    try:
        from snakemake.io import _IOFile

        iofile_cls = _IOFile
    except ImportError:
        missing.append("snakemake.io._IOFile")
    return job_cls, iofile_cls, missing


def run_selftest(
    workflow: Any,
    job_cls: type | None = None,
    iofile_cls: type | None = None,
) -> None:
    """Check every internal attribute the plugin relies on.

    ``job_cls`` and ``iofile_cls`` default to Snakemake's own classes. Raises
    WorkflowError listing everything that is missing.
    """
    missing: list[str] = []
    if job_cls is None or iofile_cls is None:
        default_job, default_iofile, import_missing = _default_classes()
        missing.extend(import_missing)
        job_cls = job_cls or default_job
        iofile_cls = iofile_cls or default_iofile
    if job_cls is not None:
        missing.extend(check_job_class(job_cls))
    if iofile_cls is not None:
        missing.extend(check_iofile_class(iofile_cls))
    missing.extend(check_workflow(workflow))
    rules = inspect.getattr_static(workflow, "rules", _MISSING)
    if rules is _MISSING:
        missing.append("workflow.rules")
    else:
        missing.extend(check_rules(workflow.rules))
    scheduler = getattr(workflow, "scheduler", None)
    if scheduler is not None:
        missing.extend(check_scheduler(scheduler))
    raise_if_missing(missing)


def raise_if_missing(missing: list[str]) -> None:
    if missing:
        raise WorkflowError(
            "The slurm-lustre executor plugin does not support this Snakemake "
            "version: these internal attributes are missing: "
            + ", ".join(missing)
            + ". Use the Snakemake versions the plugin declares "
            "(snakemake>=9.27,<10)."
        )
