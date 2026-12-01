"""Plugin settings given in Snakemake profiles (review C1).

Snakemake's profile loader drops YAML mappings for plugin keys and turns an
empty string into the profile directory's path. Per-rule settings are
therefore quoted strings, empty values are written as ``none``, and the plugin
reports mappings and empty strings it finds in the profiles.
"""

from pathlib import Path

import pytest

from conftest import wheel_installed
from snakemake_executor_plugin_slurm_lustre.profile_check import (
    check_profiles,
    cli_plugin_keys,
    launch_directory,
    problems_in_profile,
    problems_in_profiles,
    profile_config_files,
)
from test_smoke import run_snakemake

pytest.importorskip("snakemake")

SNAKEFILE = 'rule a:\n    output: "a.txt"\n    shell: "touch {output}"\n'


def make_workflow(tmp_path: Path, profile_lines: str, fake_binary: Path) -> Path:
    workdir = tmp_path / "workflow"
    (workdir / "profile").mkdir(parents=True)
    (workdir / "Snakefile").write_text(SNAKEFILE)
    binary = "" if wheel_installed() else f"slurm-lustre-binary: {fake_binary}\n"
    (workdir / "profile" / "config.yaml").write_text(
        "executor: slurm-lustre\njobs: 1\n" + binary + profile_lines
    )
    return workdir


def run_with_profile(
    tmp_path: Path,
    profile_lines: str,
    fake_binary: Path,
    extra_args: tuple[str, ...] = (),
) -> str:
    workdir = make_workflow(tmp_path, profile_lines, fake_binary)
    result = run_snakemake(["--profile", "profile", *extra_args], workdir)
    assert result.returncode != 0
    assert not (workdir / "a.txt").exists()
    return result.stdout + result.stderr


def test_string_form_reaches_the_plugin(tmp_path: Path, fake_binary: Path) -> None:
    # The rule name check (C2) proves that the value arrived.
    output = run_with_profile(
        tmp_path,
        'slurm-lustre-input-wildcards: "nosuchrule:x,y;a:z"\n',
        fake_binary,
    )
    assert "input_wildcards: nosuchrule" in output, output


def test_valid_string_form_and_none_sentinel(tmp_path: Path, fake_binary: Path) -> None:
    output = run_with_profile(
        tmp_path,
        'slurm-lustre-input-wildcards: "a:x"\n'
        "slurm-lustre-version-factor-by: none\n"
        "slurm-lustre-version-inputs: none\n"
        "slurm-lustre-fatal-pending-reasons: none\n",
        fake_binary,
    )
    assert "cannot run jobs yet" in output, output


def test_mapping_is_reported(tmp_path: Path, fake_binary: Path) -> None:
    output = run_with_profile(
        tmp_path,
        "slurm-lustre-input-wildcards:\n  a: [x, y]\n",
        fake_binary,
    )
    assert "slurm-lustre-input-wildcards is a YAML mapping" in output, output
    assert "cannot run jobs yet" not in output


def test_empty_string_is_reported(tmp_path: Path, fake_binary: Path) -> None:
    output = run_with_profile(
        tmp_path, 'slurm-lustre-version-factor-by: ""\n', fake_binary
    )
    assert "slurm-lustre-version-factor-by is an empty string" in output, output


def test_problems_in_profile() -> None:
    parsed = {
        "jobs": 1,
        "resources": {"mem_mb": 1},
        "slurm-lustre-input-wildcards": {"a": "x"},
        "slurm-lustre-fatal-pending-reasons": "",
        "slurm-lustre-version-inputs": "a:b",
        "slurm-lustre-version-factor-by": None,
    }
    problems = problems_in_profile(parsed, "p.yaml")
    assert len(problems) == 3
    assert any("version-factor-by has no value (YAML null)" in p for p in problems)
    assert problems_in_profile(["not", "a", "mapping"], "p.yaml") == []


def test_profile_files_are_resolved(tmp_path: Path) -> None:
    (tmp_path / "prof").mkdir()
    (tmp_path / "prof" / "config.yaml").write_text("jobs: 1\n")
    (tmp_path / "profiles" / "default").mkdir(parents=True)
    (tmp_path / "profiles" / "default" / "config.yaml").write_text("jobs: 1\n")
    (tmp_path / "Snakefile").write_text(SNAKEFILE)
    files = profile_config_files(["--profile", "prof", "--jobs", "1"], tmp_path)
    assert [f.resolve() for f in files] == [
        (tmp_path / "prof" / "config.yaml").resolve(),
        (tmp_path / "profiles" / "default" / "config.yaml").resolve(),
    ]
    files = profile_config_files(["--workflow-profile", "none"], tmp_path)
    assert files == []


def test_workflow_profile_mapping_is_reported(tmp_path: Path) -> None:
    from snakemake_interface_common.exceptions import WorkflowError

    (tmp_path / "profiles" / "default").mkdir(parents=True)
    (tmp_path / "profiles" / "default" / "config.yaml").write_text(
        "slurm-lustre-version-factor-by:\n  a: m\n"
    )
    (tmp_path / "Snakefile").write_text(SNAKEFILE)
    with pytest.raises(WorkflowError, match="version-factor-by is a YAML mapping"):
        check_profiles([], str(tmp_path / "Snakefile"))


def test_null_is_reported(tmp_path: Path, fake_binary: Path) -> None:
    output = run_with_profile(tmp_path, "slurm-lustre-version-inputs:\n", fake_binary)
    assert "version-inputs has no value (YAML null)" in output, output


def test_cli_value_overrides_a_profile_mapping(
    tmp_path: Path, fake_binary: Path
) -> None:
    output = run_with_profile(
        tmp_path,
        "slurm-lustre-input-wildcards:\n  a: [x, y]\n",
        fake_binary,
        ("--slurm-lustre-input-wildcards", "a:x"),
    )
    assert "YAML mapping" not in output, output
    assert "cannot run jobs yet" in output, output


def test_later_profile_overrides_an_earlier_mapping() -> None:
    earlier = {"slurm-lustre-input-wildcards": {"a": "x"}, "slurm-lustre-x": ""}
    later = {"slurm-lustre-input-wildcards": "a:x", "slurm-lustre-x": None}
    problems = problems_in_profiles([("1.yaml", earlier), ("2.yaml", later)], set())
    # The mapping is overridden; the empty string is not (null does not count),
    # and the later null is reported itself.
    assert problems == [
        "1.yaml: slurm-lustre-x is an empty string, which Snakemake replaces by "
        "the profile directory; write none instead",
        "2.yaml: slurm-lustre-x has no value (YAML null), which Snakemake "
        "ignores; write none for an empty value",
    ]
    assert problems_in_profiles([("2.yaml", later), ("1.yaml", earlier)], set())
    assert problems_in_profiles(
        [("1.yaml", earlier)], {"slurm-lustre-input-wildcards"}
    ) == [problems[0]]


def test_cli_plugin_keys() -> None:
    assert cli_plugin_keys(
        ["--jobs", "1", "--slurm-lustre-hold-time=3", "--slurm-lustre-slack", "2"]
    ) == {"slurm-lustre-hold-time", "slurm-lustre-slack"}


def test_launch_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PWD", raising=False)
    root = tmp_path / "launch"
    (root / "workflow").mkdir(parents=True)
    (root / "workflow" / "Snakefile").write_text(SNAKEFILE)
    main = str(root / "workflow" / "Snakefile")
    # Default locations: the launch dir is where Snakemake found the file.
    assert launch_directory(main, []) == root
    # Ambiguous (workflow/Snakefile from root, or Snakefile from root/workflow):
    # $PWD decides.
    monkeypatch.setenv("PWD", str(root / "workflow"))
    assert launch_directory(main, []) == root / "workflow"
    monkeypatch.setenv("PWD", str(root))
    assert launch_directory(main, []) == root
    # With a Snakefile in root itself, workflow/Snakefile cannot have been
    # picked from root.
    (root / "Snakefile").write_text(SNAKEFILE)
    monkeypatch.delenv("PWD")
    assert launch_directory(main, []) == root / "workflow"
    # -s: strip the given relative path.
    assert launch_directory(main, ["-s", "workflow/Snakefile"]) == root
    assert launch_directory(main, ["--snakefile", "./Snakefile"]) == root / "workflow"
    # -s that does not match, an absolute -s or a URI: fall back to $PWD.
    assert launch_directory(main, ["-s", "other/Snakefile"]) is None
    monkeypatch.setenv("PWD", str(tmp_path))
    assert launch_directory(main, ["-s", main]) == tmp_path
    assert launch_directory("https://example.org/Snakefile", []) == tmp_path


def test_snakemake_profile_env_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "prof").mkdir()
    (tmp_path / "prof" / "config.yaml").write_text("jobs: 1\n")
    monkeypatch.setenv("SNAKEMAKE_PROFILE", str(tmp_path / "prof"))
    files = profile_config_files(["--workflow-profile", "none"], tmp_path)
    assert [f.resolve() for f in files] == [
        (tmp_path / "prof" / "config.yaml").resolve()
    ]
    # An explicit --profile wins over the environment variable.
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "config.yaml").write_text("jobs: 1\n")
    files = profile_config_files(
        ["--profile", "other", "--workflow-profile", "none"], tmp_path
    )
    assert [f.resolve() for f in files] == [
        (tmp_path / "other" / "config.yaml").resolve()
    ]


def make_directory_case(tmp_path: Path, fake_binary: Path) -> tuple[Path, Path]:
    """A launch dir with the Snakefile and a profile, and a separate
    --directory target with its own profiles/default."""
    launch = tmp_path / "launch"
    target = tmp_path / "target"
    (launch / "profile").mkdir(parents=True)
    (target / "profiles" / "default").mkdir(parents=True)
    (launch / "Snakefile").write_text(SNAKEFILE)
    binary = "" if wheel_installed() else f"slurm-lustre-binary: {fake_binary}\n"
    (launch / "profile" / "config.yaml").write_text(
        "executor: slurm-lustre\njobs: 1\n" + binary
    )
    return launch, target


def test_directory_option_profile_in_launch_dir(
    tmp_path: Path, fake_binary: Path
) -> None:
    launch, target = make_directory_case(tmp_path, fake_binary)
    with open(launch / "profile" / "config.yaml", "a") as f:
        f.write("slurm-lustre-input-wildcards:\n  a: [x]\n")
    result = run_snakemake(["--profile", "profile", "--directory", str(target)], launch)
    output = result.stdout + result.stderr
    assert "slurm-lustre-input-wildcards is a YAML mapping" in output, output


def test_directory_option_ignores_target_profiles(
    tmp_path: Path, fake_binary: Path
) -> None:
    # Snakemake reads workflow profiles relative to the launch dir, so a
    # profiles/default in the --directory target is not used and must not
    # trigger an error.
    launch, target = make_directory_case(tmp_path, fake_binary)
    (target / "profiles" / "default" / "config.yaml").write_text(
        "slurm-lustre-input-wildcards:\n  a: [x]\n"
    )
    result = run_snakemake(["--profile", "profile", "--directory", str(target)], launch)
    output = result.stdout + result.stderr
    assert "YAML mapping" not in output, output
    assert "cannot run jobs yet" in output, output
