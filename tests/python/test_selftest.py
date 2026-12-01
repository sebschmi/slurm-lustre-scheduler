"""Tests of the start-up self-test of Snakemake internals."""

from typing import Any, ClassVar

import pytest
from snakemake_interface_common.exceptions import WorkflowError

from snakemake_executor_plugin_slurm_lustre.selftest import (
    JOB_ATTRIBUTES,
    SCHEDULER_ATTRIBUTES,
    SHELL_ATTRIBUTES,
    check_job_class,
    check_scheduler,
    check_shell_class,
    run_scheduler_selftest,
    run_selftest,
)


def _prop(self: Any) -> None:
    raise AssertionError("the self-test must not evaluate properties")


def make_job_class(missing: tuple[str, ...] = ()) -> type:
    attrs = {name: property(_prop) for name in JOB_ATTRIBUTES if name not in missing}
    return type("FakeJob", (), attrs)


class FakeIOFile:
    @property
    def flags(self) -> dict[str, Any]:
        raise AssertionError("not evaluated")


FakeShell = type("FakeShell", (), dict.fromkeys(SHELL_ATTRIBUTES))


class FakeRule:
    def __init__(self) -> None:
        self.shellcmd = "echo {output}"


class FakeScheduler:
    def __init__(self) -> None:
        self._errors = False
        self.keepgoing = False
        self._user_kill = None
        self._executor_error = None


class FakeWorkflow:
    def __init__(self, rules: list[Any], scheduler: Any = None) -> None:
        self._rules = rules
        self._scheduler = scheduler

    @property
    def rules(self) -> list[Any]:
        return self._rules

    @property
    def scheduler(self) -> Any:
        return self._scheduler


def test_fake_objects_pass() -> None:
    run_selftest(
        FakeWorkflow([FakeRule(), FakeRule()], FakeScheduler()),
        job_cls=make_job_class(),
        iofile_cls=FakeIOFile,
        shell_cls=FakeShell,
    )


def test_missing_job_attributes_are_all_reported() -> None:
    with pytest.raises(WorkflowError) as excinfo:
        run_selftest(
            FakeWorkflow([FakeRule()]),
            job_cls=make_job_class(missing=("shellcmd", "is_cwl")),
            iofile_cls=FakeIOFile,
            shell_cls=FakeShell,
        )
    message = str(excinfo.value)
    assert "Job.shellcmd" in message
    assert "Job.is_cwl" in message
    assert "snakemake>=9.27,<10" in message


def test_missing_iofile_flags() -> None:
    with pytest.raises(WorkflowError, match=r"IOFile\.flags"):
        run_selftest(
            FakeWorkflow([]),
            job_cls=make_job_class(),
            iofile_cls=type("F", (), {}),
            shell_cls=FakeShell,
        )


def test_missing_rule_attribute() -> None:
    class OldRule:
        pass

    with pytest.raises(WorkflowError, match=r"Rule\.shellcmd"):
        run_selftest(
            FakeWorkflow([FakeRule(), OldRule()]),
            job_cls=make_job_class(),
            iofile_cls=FakeIOFile,
            shell_cls=FakeShell,
        )


def test_missing_workflow_scheduler() -> None:
    class OldWorkflow:
        rules: ClassVar[list[Any]] = []

    with pytest.raises(WorkflowError, match=r"workflow\.scheduler"):
        run_selftest(
            OldWorkflow(),
            job_cls=make_job_class(),
            iofile_cls=FakeIOFile,
            shell_cls=FakeShell,
        )


def test_scheduler_attributes() -> None:
    assert check_scheduler(FakeScheduler()) == []
    assert check_scheduler(object()) == [
        f"workflow.scheduler.{name}" for name in SCHEDULER_ATTRIBUTES
    ]
    assert set(SCHEDULER_ATTRIBUTES) == {
        "_errors",
        "keepgoing",
        "_user_kill",
        "_executor_error",
    }
    with pytest.raises(WorkflowError, match=r"workflow\.scheduler\._errors"):
        run_selftest(
            FakeWorkflow([], scheduler=object()),
            job_cls=make_job_class(),
            iofile_cls=FakeIOFile,
            shell_cls=FakeShell,
        )


def test_real_snakemake_classes_pass() -> None:
    pytest.importorskip("snakemake")
    from snakemake.io import _IOFile
    from snakemake.jobs import Job

    assert check_job_class(Job) == []
    run_selftest(FakeWorkflow([FakeRule()]), job_cls=Job, iofile_cls=_IOFile)
    # The defaults are Snakemake's own classes.
    run_selftest(FakeWorkflow([FakeRule()]))


def test_real_snakemake_rule_and_scheduler_attributes() -> None:
    pytest.importorskip("snakemake")
    import inspect

    from snakemake.rules import Rule
    from snakemake.scheduling.job_scheduler import JobScheduler

    # Instance attributes are set in __init__; check the source as a cheap
    # proxy (the end-to-end smoke test checks a real workflow).
    assert "self.shellcmd" in inspect.getsource(Rule.__init__)
    init = inspect.getsource(JobScheduler.__init__)
    for name in SCHEDULER_ATTRIBUTES:
        assert f"self.{name} =" in init, name


def test_job_attributes_include_the_v4_additions() -> None:
    for name in ("is_group", "container_img", "env_modules", "format_wildcards"):
        assert name in JOB_ATTRIBUTES


def test_missing_shell_attributes() -> None:
    assert check_shell_class(FakeShell) == []
    with pytest.raises(WorkflowError, match=r"shell\._process_suffix"):
        run_selftest(
            FakeWorkflow([]),
            job_cls=make_job_class(),
            iofile_cls=FakeIOFile,
            shell_cls=type("OldShell", (), {"_process_prefix": None}),
        )


def test_scheduler_selftest_waits_for_the_scheduler() -> None:
    workflow = FakeWorkflow([])
    assert run_scheduler_selftest(workflow) is False
    workflow._scheduler = FakeScheduler()
    assert run_scheduler_selftest(workflow) is True
    workflow._scheduler = object()
    with pytest.raises(WorkflowError, match=r"workflow\.scheduler\._user_kill"):
        run_scheduler_selftest(workflow)


def test_real_snakemake_shell_class_passes() -> None:
    pytest.importorskip("snakemake")
    from snakemake.shell import shell

    assert check_shell_class(shell) == []
