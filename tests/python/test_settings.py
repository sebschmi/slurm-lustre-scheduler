"""Tests of the plugin settings (ExecutorSettings) and their parsing."""

import argparse
from dataclasses import MISSING, fields, replace
from pathlib import Path
from typing import Any

import pytest
from snakemake_interface_common.exceptions import WorkflowError
from snakemake_interface_executor_plugins.registry import ExecutorPluginRegistry

from snakemake_executor_plugin_slurm_lustre.executor import effective_status_interval
from snakemake_executor_plugin_slurm_lustre.settings import (
    ExecutorSettings,
    parse_rule_map,
    parse_settings,
)

# Settings the plan names (docs/plan.md, v4), with their defaults.
PLAN_DEFAULTS = {
    "keep_worker_dirs": "failed",
    "max_workers": 100,
    "per_task_tmpdir": False,
    "ignore_node_local_python": False,
    "recover_foreign_runs": "auto",
    "status_interval": 5,
    "slurm_poll_interval": 60,
    "slurm_cmd_timeout": 120,
    "cancel_wait": 60,
    "sbatch_failure_budget": 900,
    "max_cycle_error_time": 1800,
    "fatal_pending_reasons": "BadConstraints,PartitionConfig,QOSMax*PerJob*",
    "fatal_pending_min_s": 300,
    "constraint": "ukko&c",
    "signal_grace": 300,
    "term_lead": 45,
    "mem_watchdog_interval": 0.5,
    "fsync_interval": 30,
    "task_output_files": "failed",
    "io_buffer_bytes": 1_048_576,
    "hold_time": 30,
    "target_worker_time": 3600,
    "calibration_runs": 20,
    "calibration_max_wait": 1200,
    "plan_time_statistic": "mean",
    "admission_memory": "limit",
    "worker_cores": 16,
    "worker_mem_gib": 64,
    "max_worker_cores": 128,
    "max_worker_mem_gib": 500,
    "worker_overhead_base_mib": 512,
    "max_tasks_per_worker": 2000,
    "slack": 1.3,
    "walltime_extra": 360,
    "max_walltime": 41400,
    "fallback_tasks_per_worker": 1,
    "time_quantile": 0.99,
    "mem_quantile": 0.8,
    "cold_start_runtime": 3600,
    "input_wildcards": None,
    "version_inputs": None,
    "version_factor_by": None,
    "max_limit_retries": 5,
    "max_interruptions": 3,
}

# Settings that plan v4 §8 removed or renamed.
REMOVED_SETTINGS = (
    "sbatch_max_failures",
    "max_consecutive_cycle_errors",
    "max_plan_crashes",
    "long_run_threshold",
    "worker_cores_step",
    "worker_mem_step_gb",
    "history_max_records",
    "keep_empty_task_files",
    # Renamed to binary units (plan v8, review C4).
    "worker_mem_gb",
    "max_worker_mem_gb",
    "worker_overhead_base",
)


def test_plan_defaults() -> None:
    settings = ExecutorSettings()
    for name, default in PLAN_DEFAULTS.items():
        assert getattr(settings, name) == default, name


def test_plan_settings_and_nothing_else() -> None:
    names = {thefield.name for thefield in fields(ExecutorSettings)}
    # Every setting except the development override `binary` and `state_dir`
    # (a path) is pinned above.
    assert names - {"binary", "state_dir"} == set(PLAN_DEFAULTS)
    assert not names & set(REMOVED_SETTINGS)


def test_max_worker_mem_help_does_not_refuse_declared_memory() -> None:
    (thefield,) = [
        f for f in fields(ExecutorSettings) if f.name == "max_worker_mem_gib"
    ]
    assert "refused" not in thefield.metadata["help"]
    assert "escalated" in thefield.metadata["help"]


def test_every_field_is_documented_and_has_a_default() -> None:
    for thefield in fields(ExecutorSettings):
        assert thefield.metadata.get("help"), thefield.name
        assert "%" not in thefield.metadata["help"], "breaks argparse help"
        assert thefield.default is not MISSING, thefield.name
        assert thefield.type is not bool or thefield.default is False, (
            "Snakemake maps bool settings to store_true flags"
        )
        choices = thefield.metadata.get("choices")
        if choices is not None:
            assert thefield.default in choices, thefield.name


def test_provisional_settings_name_their_question() -> None:
    questions = {
        thefield.name: thefield.metadata["sls_question"]
        for thefield in fields(ExecutorSettings)
        if "sls_question" in thefield.metadata
    }
    assert questions == {}
    for thefield in fields(ExecutorSettings):
        if thefield.name in questions:
            assert questions[thefield.name] in thefield.metadata["help"]


def test_answered_questions_state_their_decision() -> None:
    """Q1-Q10 were answered (#3): no provisional marker, the decision is
    stated, and the settings the answers removed are gone."""
    help_of = {f.name: f.metadata["help"] for f in fields(ExecutorSettings)}
    assert "worker_creates_dirs" not in help_of
    assert "shared_dirs_ok" not in help_of
    for name, question in (
        ("calibration_runs", "Q3"),
        ("calibration_max_wait", "Q3"),
        ("plan_time_statistic", "Q4"),
        ("admission_memory", "Q5"),
        ("fallback_tasks_per_worker", "Q6"),
        ("max_walltime", "Q7"),
        ("task_output_files", "Q8"),
        ("max_tasks_per_worker", "Q10"),
    ):
        assert f"Design question {question}, answered" in help_of[name]
        assert "Provisional" not in help_of[name]


def test_defaults_are_valid() -> None:
    parsed = parse_settings(ExecutorSettings())
    assert parsed.input_wildcards == {}
    assert parsed.version_inputs == {}
    assert parsed.version_factor_by == {}


def test_parse_rule_map() -> None:
    assert parse_rule_map(None, "x") == {}
    assert parse_rule_map("", "x") == {}
    assert parse_rule_map(
        " tsalign : seed_a, seed_b ; fpa_scan:seed_a,seed_b;empty:;", "x"
    ) == {
        "tsalign": ("seed_a", "seed_b"),
        "fpa_scan": ("seed_a", "seed_b"),
        "empty": (),
    }


@pytest.mark.parametrize(
    "value",
    [
        "tsalign",
        "tsalign:a;tsalign:b",
        "tsalign:a,a",
        "tsalign:a b",
        "tsalign:a-b",
        "ts align:a",
        ":a",
    ],
)
def test_parse_rule_map_rejects(value: str) -> None:
    with pytest.raises(WorkflowError, match="input_wildcards"):
        parse_rule_map(value, "input_wildcards")


def test_rule_names_need_not_be_identifiers() -> None:
    # Snakemake names unnamed rules 1, 2, ...; `name:` accepts any string.
    assert parse_rule_map("1:a;ts-align:b;rule.x:c", "x") == {
        "1": ("a",),
        "ts-align": ("b",),
        "rule.x": ("c",),
    }
    # Wildcard and input names stay identifiers.
    with pytest.raises(WorkflowError, match="expected a Python identifier"):
        parse_rule_map("1:a-b", "x")


def test_parse_settings_parses_rule_maps() -> None:
    settings = ExecutorSettings(
        input_wildcards="tsalign:a,b",
        version_inputs="tsalign:binary",
        version_factor_by="tsalign:alignment_method",
    )
    parsed = parse_settings(settings)
    assert parsed.input_wildcards == {"tsalign": ("a", "b")}
    assert parsed.version_inputs == {"tsalign": ("binary",)}
    assert parsed.version_factor_by == {"tsalign": ("alignment_method",)}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"time_quantile": 1.0}, "time_quantile must be at most"),
        ({"mem_quantile": 0.1}, "mem_quantile must be at least"),
        ({"slack": 0.9}, "slack must be at least"),
        ({"hold_time": -1}, "hold_time must be at least"),
        ({"keep_worker_dirs": "sometimes"}, "keep_worker_dirs must be one of"),
        ({"plan_time_statistic": "mode"}, "plan_time_statistic must be one of"),
        ({"worker_cores": 256}, "worker_cores must not exceed"),
        ({"worker_mem_gib": 600}, "worker_mem_gib must not exceed"),
        ({"walltime_extra": 359}, "walltime_extra must be at least signal_grace"),
        (
            {"signal_grace": 600, "walltime_extra": 600},
            "walltime_extra must be at least signal_grace",
        ),
        ({"term_lead": 300}, "term_lead must be below signal_grace"),
        ({"term_lead": 301}, "term_lead must be below signal_grace"),
        ({"target_worker_time": 50000}, "target_worker_time must not exceed"),
        ({"signal_grace": 41300}, "task time cap"),
        ({"term_lead": 41000}, "task time cap"),
        ({"walltime_extra": 3600}, "walltime_extra must be below"),
        ({"recover_foreign_runs": "maybe"}, "recover_foreign_runs must be one of"),
        ({"fatal_pending_reasons": "Bad Constraints"}, "Invalid pattern"),
        ({"max_tasks_per_worker": 0}, "max_tasks_per_worker must be at least"),
    ],
)
def test_parse_settings_rejects(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(WorkflowError, match=message):
        parse_settings(replace(ExecutorSettings(), **changes))


def test_state_dir_is_relative_to_the_workdir() -> None:
    parsed = parse_settings(ExecutorSettings())
    assert parsed.state_dir(Path("/work")) == Path("/work/.snakemake/slurm-lustre")
    parsed = parse_settings(ExecutorSettings(state_dir=Path("/abs/state")))
    assert parsed.state_dir(Path("/work")) == Path("/abs/state")


def test_task_time_cap() -> None:
    parsed = parse_settings(ExecutorSettings())
    assert parsed.task_time_cap == 41400 - 300 - 60 - 45


def test_fatal_pending_reasons() -> None:
    parsed = parse_settings(ExecutorSettings())
    assert parsed.fatal_pending_reasons == (
        "BadConstraints",
        "PartitionConfig",
        "QOSMax*PerJob*",
    )
    assert parsed.is_fatal_pending_reason("BadConstraints")
    assert parsed.is_fatal_pending_reason("QOSMaxCpuPerJob")
    assert parsed.is_fatal_pending_reason("QOSMaxMemoryPerJob")
    assert parsed.is_fatal_pending_reason("QOSMaxWallDurationPerJobLimit")
    # Per-user limits resolve when the user's other jobs end.
    assert not parsed.is_fatal_pending_reason("QOSMaxJobsPerUserLimit")
    assert not parsed.is_fatal_pending_reason("QOSMaxCpuPerUserLimit")
    assert not parsed.is_fatal_pending_reason("ReqNodeNotAvail")
    assert not parsed.is_fatal_pending_reason("Priority")
    none = parse_settings(ExecutorSettings(fatal_pending_reasons=""))
    assert none.fatal_pending_reasons == ()
    assert not none.is_fatal_pending_reason("BadConstraints")


def test_effective_status_interval() -> None:
    settings = ExecutorSettings()
    assert effective_status_interval(10, settings) == 5
    assert effective_status_interval(30, settings) == 30
    assert effective_status_interval(10, ExecutorSettings(status_interval=2)) == 2


def _plugin() -> Any:
    registry = ExecutorPluginRegistry()
    assert registry.is_installed("slurm-lustre")
    return registry.get_plugin("slurm-lustre")


def test_plugin_is_registered_with_its_settings() -> None:
    plugin = _plugin()
    assert plugin.settings_cls is ExecutorSettings
    common = plugin.common_settings
    # The eight values plan §1.1 prescribes.
    assert common.non_local_exec is True
    assert common.implies_no_shared_fs is False
    assert common.job_deploy_sources is False
    assert common.pass_envvar_declarations_to_cmd is False
    assert common.auto_deploy_default_storage_provider is False
    assert common.can_transfer_local_files is False
    assert common.pass_default_resources_args is True
    assert common.pass_default_storage_provider_args is True
    info = {item["name"]: item for item in plugin.get_settings_info()}
    assert set(info) == {thefield.name for thefield in fields(ExecutorSettings)}
    assert info["hold_time"]["cliarg"] == "--slurm-lustre-hold-time"
    assert info["hold_time"]["default"] == 30


def test_cli_arguments_round_trip() -> None:
    plugin = _plugin()
    parser = argparse.ArgumentParser()
    plugin.register_cli_args(parser, "executor")
    args = parser.parse_args(
        [
            "--slurm-lustre-hold-time",
            "10",
            "--slurm-lustre-slack",
            "1.5",
            "--slurm-lustre-keep-worker-dirs",
            "always",
            "--slurm-lustre-input-wildcards",
            "tsalign:a,b",
            "--slurm-lustre-binary",
            "/opt/bin/slurm-lustre-scheduler",
        ]
    )
    settings = plugin.get_settings(args)
    assert isinstance(settings, ExecutorSettings)
    assert settings.hold_time == 10
    assert settings.slack == 1.5
    assert settings.keep_worker_dirs == "always"
    assert settings.binary is not None
    assert str(settings.binary) == "/opt/bin/slurm-lustre-scheduler"
    assert parse_settings(settings).input_wildcards == {"tsalign": ("a", "b")}
    # Unset options keep their defaults.
    assert settings.max_walltime == 41400

    with pytest.raises(SystemExit):
        parser.parse_args(["--slurm-lustre-keep-worker-dirs", "sometimes"])


def test_cross_checks_accept_the_boundaries() -> None:
    parse_settings(
        ExecutorSettings(walltime_extra=360, signal_grace=300, term_lead=299)
    )


@pytest.mark.parametrize(
    "setting",
    ["input_wildcards", "version_inputs", "version_factor_by"],
)
def test_none_sentinel_means_empty(setting: str) -> None:
    changes: dict[str, Any] = {setting: "none"}
    parsed = parse_settings(replace(ExecutorSettings(), **changes))
    assert not getattr(parsed, setting)
    changes = {setting: " none "}
    parsed = parse_settings(replace(ExecutorSettings(), **changes))
    assert not getattr(parsed, setting)


def test_none_sentinel_for_fatal_pending_reasons() -> None:
    parsed = parse_settings(ExecutorSettings(fatal_pending_reasons="none"))
    assert parsed.fatal_pending_reasons == ()


def test_profile_directory_path_gives_a_hint() -> None:
    # Snakemake turns "" in a profile into the profile directory's path.
    with pytest.raises(WorkflowError, match="an empty value as none"):
        parse_settings(ExecutorSettings(input_wildcards="/home/user/profile"))


def test_rule_names_are_checked_against_the_workflow() -> None:
    parsed = parse_settings(
        ExecutorSettings(
            input_wildcards="tsalign:a",
            version_inputs="build:binary",
            version_factor_by="tsalign:m",
        )
    )
    parsed.check_rule_names(["tsalign", "build", "other"])
    with pytest.raises(WorkflowError) as excinfo:
        parsed.check_rule_names(["tsalign"])
    message = str(excinfo.value)
    assert "version_inputs: build" in message
    assert "input_wildcards" not in message


@pytest.mark.parametrize("value", [0, -1, 100_001, 2**32])
def test_max_workers_bounds(value: int) -> None:
    """P10: the cap is never 0 (a deadlock), and never beyond what the
    protocol's u32 carries (review P10R1-3)."""
    with pytest.raises(WorkflowError, match="max_workers"):
        parse_settings(ExecutorSettings(max_workers=value))
    assert parse_settings(ExecutorSettings(max_workers=100_000)).raw.max_workers == (
        100_000
    )
