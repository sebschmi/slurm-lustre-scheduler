"""Tests of the self-test of Snakemake internals."""

import inspect
import os
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from snakemake_interface_common.exceptions import WorkflowError

from conftest import installed_snakemake
from snakemake_executor_plugin_slurm_lustre.selftest import (
    CONDA_ENV_ATTRIBUTES,
    IOFILE_ATTRIBUTES,
    IOFILE_FLAG_FUNCTIONS,
    JOB_ATTRIBUTES,
    SCHEDULER_ATTRIBUTES,
    SHELL_ATTRIBUTES,
    check_conda_env_class,
    check_iofile_flags,
    check_job_class,
    check_scheduler,
    check_shell_class,
    run_scheduler_selftest,
    run_selftest,
    snakemake_is_fork,
    snakemake_version_message,
)


def _prop(self: Any) -> None:
    raise AssertionError("the self-test must not evaluate properties")


def make_class(
    name: str, attributes: tuple[str, ...], missing: tuple[str, ...] = ()
) -> type:
    return type(
        name, (), {attr: property(_prop) for attr in attributes if attr not in missing}
    )


def make_job_class(missing: tuple[str, ...] = ()) -> type:
    return make_class("FakeJob", JOB_ATTRIBUTES, missing)


FakeIOFile = make_class("FakeIOFile", IOFILE_ATTRIBUTES)
FakeEnv = make_class("FakeEnv", CONDA_ENV_ATTRIBUTES)
FakeShell = type("FakeShell", (), dict.fromkeys(SHELL_ATTRIBUTES))


def flag_function(flag: str) -> Callable[[str], Any]:
    return lambda path: SimpleNamespace(flags={flag: True})


FAKE_FLAG_FUNCTIONS = [
    (f"{module}.{name}", flag_function(flag), flag)
    for module, name, flag in IOFILE_FLAG_FUNCTIONS
]


class FakeRule:
    def __init__(self) -> None:
        self.shellcmd = "echo {output}"


class FakeScheduler:
    def __init__(self) -> None:
        self._errors = False
        self.keepgoing = False
        self._user_kill = None
        self._executor_error = None

    def error_callback(self, job: Any) -> None:
        pass


class FakeWorkflow:
    def __init__(
        self,
        rules: list[Any],
        scheduler: Any = None,
        deployment_settings: Any = None,
    ) -> None:
        self._rules = rules
        self._scheduler = scheduler
        self.deployment_settings = deployment_settings or SimpleNamespace(
            conda_not_block_search_path_envvars=False
        )
        self.dag_settings = SimpleNamespace(force_incomplete=True)
        self.conda_base_path = None
        self.dag = SimpleNamespace(
            jobs=[], finished=None, dependencies={}, depending={}
        )

    @property
    def rules(self) -> list[Any]:
        return self._rules

    @property
    def scheduler(self) -> Any:
        return self._scheduler


def fake_selftest(workflow: Any, **overrides: Any) -> None:
    kwargs: dict[str, Any] = {
        "job_cls": make_job_class(),
        "iofile_cls": FakeIOFile,
        "shell_cls": FakeShell,
        "env_cls": FakeEnv,
        "flag_functions": FAKE_FLAG_FUNCTIONS,
        "check_resource_list": False,
    }
    kwargs.update(overrides)
    run_selftest(workflow, **kwargs)


def test_fake_objects_pass() -> None:
    fake_selftest(FakeWorkflow([FakeRule(), FakeRule()], FakeScheduler()))


def test_missing_job_attributes_are_all_reported() -> None:
    with pytest.raises(WorkflowError) as excinfo:
        fake_selftest(
            FakeWorkflow([FakeRule()]),
            job_cls=make_job_class(missing=("shellcmd", "is_cwl")),
        )
    message = str(excinfo.value)
    assert "Job.shellcmd" in message
    assert "Job.is_cwl" in message
    assert "snakemake>=9.27,<10" in message


@pytest.mark.parametrize("attribute", IOFILE_ATTRIBUTES)
def test_missing_iofile_attributes(attribute: str) -> None:
    with pytest.raises(WorkflowError, match=rf"IOFile\.{attribute}"):
        fake_selftest(
            FakeWorkflow([]),
            iofile_cls=make_class("OldIOFile", IOFILE_ATTRIBUTES, (attribute,)),
        )


def test_iofile_flag_names() -> None:
    assert {flag for _, _, flag in IOFILE_FLAG_FUNCTIONS} == {
        "directory",
        "pipe",
        "service",
        "protected",
        "update",
        "touch",
        "temp",
        "ensure",
    }
    assert check_iofile_flags(FAKE_FLAG_FUNCTIONS) == []
    renamed = [("snakemake.io.pipe", flag_function("piped"), "pipe")]
    assert check_iofile_flags(renamed) == ["snakemake.io.pipe() flag 'pipe'"]

    def broken(path: str) -> Any:
        raise TypeError("changed signature")

    assert check_iofile_flags([("snakemake.io.service", broken, "service")]) == [
        "snakemake.io.service()"
    ]
    with pytest.raises(WorkflowError, match="flag 'pipe'"):
        fake_selftest(FakeWorkflow([]), flag_functions=renamed)


def test_missing_conda_env_attributes() -> None:
    assert check_conda_env_class(FakeEnv) == []
    with pytest.raises(WorkflowError, match=r"conda\.Env\.is_externally_managed"):
        fake_selftest(
            FakeWorkflow([]),
            env_cls=make_class(
                "OldEnv", CONDA_ENV_ATTRIBUTES, ("is_externally_managed",)
            ),
        )


def test_missing_deployment_setting() -> None:
    with pytest.raises(
        WorkflowError,
        match=r"workflow\.deployment_settings\.conda_not_block_search_path_envvars",
    ):
        fake_selftest(FakeWorkflow([], deployment_settings=SimpleNamespace()))


def test_missing_rule_attribute() -> None:
    class OldRule:
        pass

    with pytest.raises(WorkflowError, match=r"Rule\.shellcmd"):
        fake_selftest(FakeWorkflow([FakeRule(), OldRule()]))


def test_missing_workflow_scheduler() -> None:
    class OldWorkflow:
        rules: ClassVar[list[Any]] = []
        deployment_settings = SimpleNamespace(conda_not_block_search_path_envvars=False)

    with pytest.raises(WorkflowError, match=r"workflow\.scheduler"):
        fake_selftest(OldWorkflow())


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
        "error_callback",
    }
    with pytest.raises(WorkflowError, match=r"workflow\.scheduler\._errors"):
        fake_selftest(FakeWorkflow([], scheduler=object()))


def test_job_attributes_include_the_plan_additions() -> None:
    for name in ("is_group", "container_img", "env_modules", "format_wildcards"):
        assert name in JOB_ATTRIBUTES


def test_missing_shell_attributes() -> None:
    assert check_shell_class(FakeShell) == []
    with pytest.raises(WorkflowError, match=r"shell\._process_suffix"):
        fake_selftest(
            FakeWorkflow([]), shell_cls=type("OldShell", (), {"_process_prefix": None})
        )


def test_scheduler_selftest_waits_for_the_scheduler() -> None:
    workflow = FakeWorkflow([])
    assert run_scheduler_selftest(workflow) is False
    workflow._scheduler = FakeScheduler()
    assert run_scheduler_selftest(workflow) is True
    workflow.dag_settings = SimpleNamespace()
    with pytest.raises(
        WorkflowError, match=r"workflow\.dag_settings\.force_incomplete"
    ):
        run_scheduler_selftest(workflow)
    workflow._scheduler = object()
    with pytest.raises(WorkflowError, match=r"workflow\.scheduler\._user_kill"):
        run_scheduler_selftest(workflow)


def test_real_snakemake_classes_pass() -> None:
    pytest.importorskip("snakemake")
    from snakemake.deployment.conda import Env
    from snakemake.io import _IOFile
    from snakemake.jobs import Job
    from snakemake.settings.types import DeploymentSettings
    from snakemake.shell import shell

    assert check_job_class(Job) == []
    assert check_shell_class(shell) == []
    assert check_conda_env_class(Env) == []
    workflow = FakeWorkflow([FakeRule()], deployment_settings=DeploymentSettings())
    run_selftest(
        workflow, job_cls=Job, iofile_cls=_IOFile, shell_cls=shell, env_cls=Env
    )
    # The defaults are Snakemake's own classes and flag functions.
    run_selftest(workflow)


def test_real_snakemake_rule_and_scheduler_attributes() -> None:
    pytest.importorskip("snakemake")
    from snakemake.rules import Rule
    from snakemake.scheduling.job_scheduler import JobScheduler

    # Instance attributes are set in __init__; check the source as a cheap
    # proxy (the smoke tests check a real workflow and scheduler).
    assert "self.shellcmd" in inspect.getsource(Rule.__init__)
    init = inspect.getsource(JobScheduler.__init__)
    for name in SCHEDULER_ATTRIBUTES:
        # A method (error_callback) or an attribute set in __init__.
        assert callable(getattr(JobScheduler, name, None)) or (
            f"self.{name} =" in init
        ), name


def test_dag_and_job_retry_attributes_are_checked() -> None:
    workflow = FakeWorkflow([FakeRule()], FakeScheduler())
    workflow.dag = SimpleNamespace(jobs=[])
    with pytest.raises(WorkflowError, match=r"workflow\.dag\.depending"):
        fake_selftest(workflow)
    del workflow.conda_base_path
    with pytest.raises(WorkflowError, match=r"workflow\.conda_base_path"):
        fake_selftest(workflow)


@pytest.mark.parametrize(
    ("version", "fork"),
    [
        ("9.27.2+sls1", True),
        ("9.27.2+sls2", True),
        ("9.27.3+sls2", True),
        ("9.27.2", False),
        ("9.27.1", False),
        ("9.27.2+local", False),
        ("not a version", False),
    ],
)
def test_snakemake_is_fork(version: str, fork: bool) -> None:
    assert snakemake_is_fork(version) is fork
    is_warning, message = snakemake_version_message(version)
    assert is_warning is not fork
    assert version in message
    assert ("stock" in message) is not fork


def test_installed_snakemake_is_the_intended_one() -> None:
    """P11: CI sets SLS_SNAKEMAKE=fork (the default) or =stock, so that a
    job cannot silently test another Snakemake than it says (e.g. pip
    replacing the fork with a PyPI release)."""
    intended = os.environ.get("SLS_SNAKEMAKE")
    if intended is None:
        pytest.skip("SLS_SNAKEMAKE is not set")
    assert intended in {"fork", "stock"}
    version = installed_snakemake()
    assert version is not None
    assert snakemake_is_fork(version) is (intended == "fork"), version
