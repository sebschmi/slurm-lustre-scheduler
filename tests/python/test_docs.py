"""Consistency of the user guide and the TSE example profile with the code
(P8: X1, A14, I2, D14 docs rows)."""

import re
import subprocess
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

import pytest

from conftest import plugin_ran, wheel_installed
from snakemake_executor_plugin_slurm_lustre import selftest
from snakemake_executor_plugin_slurm_lustre.profile_check import (
    problems_in_profile,
    read_profile_file,
)
from snakemake_executor_plugin_slurm_lustre.settings import (
    ExecutorSettings,
    parse_settings,
)
from test_smoke import run_snakemake

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "user-guide.md"
PROFILE = ROOT / "profiles" / "tse" / "config.yaml"
PREFIX = "slurm-lustre-"

#: The rules of template-switch-experiments (Snakefile at commit b1b60c8)
#: that the profile may name.
TSE_RULES = (
    "tsverify",
    "tsalign_preprocess",
    "tsalign",
    "tsshow",
    "fpa_scan",
    "generate_sequence_pair",
    "build_tsalign",
)

#: The local rules of template-switch-experiments (``localrules:`` in its
#: Snakefile at commit b1b60c8): each declares ``local_slots=1`` in TSE's
#: Snakefile, under the profile's global ``local_slots=2``.
TSE_LOCAL_RULES = (
    "report_all",
    "report_ari_email",
    "report_heli_email",
    "report_preliminary_bench",
    "report_bench",
    "report_test",
    "test_tschainalign",
    "copy_show_svg",
    "copy_show_png",
    "tsalign_ari_window",
    "tsalign_heli_window",
    "tsalign_statistics_files",
    "fpa_filter",
    "fpa_extract_ts",
    "fpa_combine_statistics",
    "generate_named_sequence_pair",
    "create_human_ngram_model",
    "download_reference_genome",
    "download_tsalign",
    "download_tsgen",
    "download_tsstat",
    "download_tsverify",
    "download_fpa",
    # A local rule since TSE 824a316.
    "compare_ts",
)

ROW = re.compile(r"^\| `slurm-lustre-([a-z0-9-]+)` \| `([^`]*)` \|")


def render_default(value: Any) -> str:
    """How the guide writes a default."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def guide_rows() -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in GUIDE.read_text().splitlines():
        m = ROW.match(line)
        if m:
            name = m.group(1).replace("-", "_")
            assert name not in rows, f"{name} listed twice"
            rows[name] = m.group(2)
    return rows


def test_user_guide_lists_every_setting_with_its_default() -> None:
    rows = guide_rows()
    expected = {}
    for f in fields(ExecutorSettings):
        assert f.default is not MISSING, f.name
        default = f.default
        expected[f.name] = render_default(default)
    assert rows == expected


def test_user_guide_covers_the_required_topics() -> None:
    text = GUIDE.read_text()
    for needle in (
        "--rerun-incomplete",
        "--unlock",
        "--max-jobs-per-timespan",
        "jobs:",
        "max_workers",
        "--drop-metadata",
        "latency-wait",
        "logs/{rule}/{sample}.log",
        "results/{sample}.x",
        "compare_ts",
        "profiles/tse/config.yaml",
        "undeclared",
        "local rule",
        "slurm_extra",
    ):
        assert needle in text, needle


def load_profile() -> dict[str, Any]:
    """Read like Snakemake reads profiles (YAML via yte)."""
    data = read_profile_file(PROFILE)
    assert isinstance(data, dict)
    return data


def test_tse_profile_core_keys() -> None:
    profile = load_profile()
    assert profile["executor"] == "slurm-lustre"
    assert profile["rerun-incomplete"] is True
    # P10: jobs very high (never reached), the plugin caps its Slurm jobs.
    assert profile["jobs"] >= 1_000_000
    assert 1 <= profile["slurm-lustre-max-workers"] <= 1000
    rate = profile["max-jobs-per-timespan"]
    count, _, span = rate.partition("/")
    assert int(count) > 100
    assert span == "1s"
    # Settings the plugin would ignore are not in the example.
    text = PROFILE.read_text()
    for ignored in ("slurm_extra=", "slurm-requeue:", "clusters=", "slurm_partition="):
        assert ignored not in text


def test_tse_profile_plugin_settings_are_valid() -> None:
    profile = load_profile()
    assert problems_in_profile(profile, str(PROFILE)) == []
    known = {f.name: f for f in fields(ExecutorSettings)}
    values: dict[str, Any] = {}
    for key, value in profile.items():
        if not key.startswith(PREFIX):
            continue
        name = key[len(PREFIX) :].replace("-", "_")
        assert name in known, key
        values[name] = value
    assert {"input_wildcards", "version_inputs", "version_factor_by"} <= set(values)
    parsed = parse_settings(ExecutorSettings(**values))
    parsed.check_rule_names(TSE_RULES)
    assert parsed.version_factor_by == {"tsalign": ("alignment_method",)}
    assert parsed.input_wildcards["tsalign"] == ("test_sequence_name", "length", "seed")


RERUN_WARNING = "slurm-lustre: --rerun-incomplete is not set"


def run_with_tse_profile(tmp_path: Path, fake_binary: Path, profile_dir: Path) -> str:
    """Runs a workflow with TSE's rule names and the given profile; its job
    requests a GPU, so the plugin refuses it without any Slurm call."""
    pytest.importorskip("snakemake")
    workdir = tmp_path / "wf"
    workdir.mkdir()
    rules = "".join(
        f'rule {r}:\n    output: "{r}/{{x}}.txt"\n    shell: "touch {{output}}"\n'
        for r in TSE_RULES
    )
    (workdir / "Snakefile").write_text(
        'rule all:\n    output: "a.txt"\n    resources: gpu=1\n'
        '    shell: "touch {output}"\n' + rules
    )
    args = ["--profile", str(profile_dir), "--shadow-prefix", str(tmp_path)]
    if not wheel_installed():
        args += ["--slurm-lustre-binary", str(fake_binary)]
    result = run_snakemake(args, workdir)
    output = result.stdout + result.stderr
    assert plugin_ran(output), output
    return output


CONDA_LINE = 'software-deployment-method: "conda"\n'


def tse_profile_copy(tmp_path: Path, *drop: str) -> Path:
    """A copy of the TSE profile without conda deployment (TSE needs conda,
    but Snakemake then runs `conda info` at start-up, and CI has no conda;
    no rule of the test workflow uses an env) and without the lines in
    ``drop``."""
    text = PROFILE.read_text()
    for line in (CONDA_LINE, *drop):
        assert line in text, line
        text = text.replace(line, "")
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "config.yaml").write_text(text)
    return profile


def test_tse_profile_starts_the_executor(tmp_path: Path, fake_binary: Path) -> None:
    """Snakemake (the fork or stock 9.27.x) reads the profile and the plugin
    validates its settings against a workflow with TSE's rule names; it names
    the Snakemake it runs on (P11)."""
    from snakemake import __version__

    output = run_with_tse_profile(tmp_path, fake_binary, tse_profile_copy(tmp_path))
    assert RERUN_WARNING not in output, output
    assert "not in the workflow" not in output, output
    _, message = selftest.snakemake_version_message(str(__version__))
    assert output.count(message) == 1, output


def test_rerun_incomplete_warning_without_the_key(
    tmp_path: Path, fake_binary: Path
) -> None:
    """I2: the same profile without rerun-incomplete gets the start-up
    warning (so the check above is not vacuous)."""
    profile = tse_profile_copy(tmp_path, "rerun-incomplete: true\n")
    output = run_with_tse_profile(tmp_path, fake_binary, profile)
    assert output.count(RERUN_WARNING) == 1, output


def test_tse_profile_caps_every_local_rule() -> None:
    """P8R3-1: the login node has 2 ``local_slots``; every TSE local rule
    takes one in its own ``resources:`` in TSE's Snakefile. The profile only
    sets defaults (Sebastian, 2026-12-09): no ``set-resources``."""
    profile = load_profile()
    # local-cores: the fork's cap (stock 9.27 ignores it); local_slots: stock's.
    assert profile["local-cores"] == 2
    assert profile["resources"] == ["local_slots=2"]
    assert "set-resources" not in profile


def test_tse_profile_default_constraint() -> None:
    """The default Slurm constraint of TSE's jobs is ``c`` (a Python string
    expression, as Snakemake evaluates resources); the benchmarked rules
    declare ``ukko&c`` themselves."""
    profile = load_profile()
    assert 'constraint="c"' in profile["default-resources"]


LOCAL_RULE = "tsalign_statistics_files"


def max_concurrent_local_jobs(tmp_path: Path, fake_binary: Path, profile: Path) -> int:
    """Runs 6 local jobs of 1 s with the slurm-lustre executor and the given
    profile; returns how many ran at the same time."""
    pytest.importorskip("snakemake")
    workdir = tmp_path / "local-wf"
    workdir.mkdir()
    (workdir / "Snakefile").write_text(
        f"localrules: all, {LOCAL_RULE}\n"
        'rule all:\n    input: expand("o/{i}.txt", i=range(6))\n'
        f"rule {LOCAL_RULE}:\n"
        '    output: "o/{i}.txt"\n'
        # As in TSE's Snakefile: each local rule takes one slot.
        "    resources: local_slots=1\n"
        '    shell: "date +%s.%N > {output}; sleep 1; date +%s.%N >> {output}"\n'
        # TSE's remote rule names, which the profile's settings name (unused).
        + "".join(
            f'rule {r}:\n    output: "{r}/{{x}}.txt"\n    shell: "touch {{output}}"\n'
            for r in TSE_RULES
        )
    )
    args = ["--profile", str(profile), "--shadow-prefix", str(tmp_path)]
    if not wheel_installed():
        args += ["--slurm-lustre-binary", str(fake_binary)]
    result = run_snakemake(args, workdir)
    assert result.returncode == 0, result.stdout + result.stderr
    events: list[tuple[float, int]] = []
    for out in (workdir / "o").glob("*.txt"):
        start, end = (float(x) for x in out.read_text().split())
        events += [(start, 1), (end, -1)]
    assert len(events) == 12
    running = peak = 0
    for _, step in sorted(events):
        running += step
        peak = max(peak, running)
    return peak


def snakemake_is_fork() -> bool:
    """Sebastian's Snakemake fork (9.27.2+sls1), which applies --local-cores
    to local jobs in remote mode; stock 9.27.x ignores it."""
    from snakemake import __version__

    return selftest.snakemake_is_fork(str(__version__))


def profile_variant(tmp_path: Path, name: str, local_cores: bool) -> Path:
    """The TSE profile without the local_slots cap, with or without
    local-cores."""
    text = PROFILE.read_text()
    start = text.index("resources:\n  - local_slots=2")
    end = text.index("# Lustre is coherent")
    text = text[:start] + text[end:]
    if not local_cores:
        text = text.replace("local-cores: 2\n", "")
    profile = tmp_path / name / "profile"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(text.replace(CONDA_LINE, ""))
    return profile


@pytest.mark.usefixtures("require_wheel")
def test_tse_profile_caps_local_jobs(tmp_path: Path, fake_binary: Path) -> None:
    """P8R3-1: with the profile, Snakemake runs at most 2 local jobs at a
    time, with stock 9.27.x (the local_slots resource) and with the fork
    (also local-cores); without both caps all 6 run at once (the profile's
    cores: 100000 sizes the local thread pool). local-cores alone caps them
    only with the fork. Needs the wheel: the executor starts plan --serve
    even for local jobs."""
    (tmp_path / "capped").mkdir()
    capped = max_concurrent_local_jobs(
        tmp_path / "capped", fake_binary, tse_profile_copy(tmp_path / "capped")
    )
    assert 1 <= capped <= 2
    none = profile_variant(tmp_path, "uncapped", local_cores=False)
    assert max_concurrent_local_jobs(none.parent, fake_binary, none) > 2
    only_cores = profile_variant(tmp_path, "local-cores", local_cores=True)
    peak = max_concurrent_local_jobs(only_cores.parent, fake_binary, only_cores)
    if snakemake_is_fork():
        assert 1 <= peak <= 2
    else:
        assert peak > 2


def _settings_lines(text: str) -> list[str]:
    """Non-empty lines without comments (a whole-line comment is dropped,
    a trailing one cut off)."""
    lines = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        kept = re.sub(r"\s+#.*$", "", line).rstrip()
        if kept:
            lines.append(kept)
    return lines


def test_guide_shows_the_tse_profile() -> None:
    """The profile shown in the user guide is the file (without comments)."""
    text = GUIDE.read_text()
    section = text[text.index("## Example: the TSE profile") :]
    block = section.split("```yaml\n", 1)[1].split("```", 1)[0]
    assert _settings_lines(block) == _settings_lines(PROFILE.read_text())


#: Backticked names in the test columns that are not tests (settings,
#: blocks, fields).
NOT_TESTS = {"d", "inbox_quiet", "msrv", "test_"}
TEST_NAME = re.compile(r"[a-z_][a-z0-9_]*")


def requirement_test_names() -> dict[str, set[str]]:
    """Backticked names in the test column of every requirements file,
    without planned tests (in italics) and without settings."""
    settings = {f.name for f in fields(ExecutorSettings)}
    names: dict[str, set[str]] = {}
    for path in sorted((ROOT / "docs" / "requirements").glob("P*.md")):
        # Each table names its columns; the test column is counted from the
        # end (some rows leave out the "also" column).
        from_end: int | None = None
        for line in path.read_text().splitlines():
            cols = line.split(" | ")
            if line.startswith("| id "):
                header = [c.strip(" |") for c in cols]
                from_end = (
                    len(header) - header.index("test") if "test" in header else None
                )
                continue
            if not line.startswith("| ") or from_end is None or len(cols) < 5:
                continue
            cell = re.sub(r"\*[^*]*\*", "", cols[-from_end])
            for raw in re.findall(r"`([^`]+)`", cell):
                m = re.fullmatch(r"(\w*)\{([\w,]+)\}(\w*)", raw)
                parts = (
                    [m.group(1) + x + m.group(3) for x in m.group(2).split(",")]
                    if m
                    else [raw.split("[")[0]]
                )
                for name in parts:
                    if TEST_NAME.fullmatch(name) and name not in NOT_TESTS | settings:
                        names.setdefault(path.name, set()).add(name)
    return names


def test_requirement_files_name_existing_tests() -> None:
    sources = [
        *ROOT.glob("tests/**/*.py"),
        *ROOT.glob("crates/**/*.rs"),
    ]
    text = "\n".join(p.read_text() for p in sources)
    defined = set(re.findall(r"\b(?:fn|def) ([a-z_][a-z0-9_]*)", text))
    missing = {
        f: sorted(n - defined)
        for f, n in requirement_test_names().items()
        if n - defined
    }
    assert missing == {}


def test_guide_prose_numbers_follow_the_defaults() -> None:
    """The numbers in the guide's "How it works" follow the defaults."""
    d = ExecutorSettings()
    long_run_min = (d.target_worker_time - d.walltime_extra) / d.slack / 60
    holding = next(
        line for line in GUIDE.read_text().splitlines() if "**Holding.**" in line
    )
    for needle in (
        f"about {d.target_worker_time // 3600} h of predicted work",
        f"or {d.max_tasks_per_worker} runs",
        f"`hold_time` ({d.hold_time} s)",
        f"about {round(long_run_min, -1):.0f} min",
        f"+ {d.walltime_extra // 60} min would not fit",
        f"{d.calibration_runs} random runs go first",
        f"at most {d.calibration_max_wait // 60} min",
    ):
        assert needle in holding, needle


#: Where the Snakemake fork is pinned (P11): one commit everywhere.
FORK_PIN = re.compile(
    r"snakemake @ git\+https://github\.com/sebschmi/snakemake\.git@([0-9a-f]+)"
)
FORK_PIN_FILES = (
    "requirements-dev.txt",
    ".github/workflows/ci.yml",
    "docs/user-guide.md",
    "README.md",
)
#: Every reference to the fork's repository, with what follows it.
FORK_REF = re.compile(r"github\.com/sebschmi/snakemake(\S*)")
#: A short commit hash next to "commit" (the TSE profile's comment).
SHORT_COMMIT = re.compile(r"commit ([0-9a-f]{7,40})\b")


def test_snakemake_fork_pinned_to_one_commit() -> None:
    """P11: CI, the dev requirements and the docs install the same commit
    of the fork (a full commit hash, not a branch); every reference to the
    fork's repository anywhere in the repository carries that full pin,
    and a short hash (the TSE profile's comment) is its prefix (review
    P11R1-3)."""
    commits: dict[str, set[str]] = {}
    for name in FORK_PIN_FILES:
        commits[name] = set(FORK_PIN.findall((ROOT / name).read_text()))
    assert all(commits.values()), commits
    pins = set().union(*commits.values())
    assert len(pins) == 1, commits
    (pin,) = pins
    assert len(pin) == 40, pin
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    names = tracked.stdout.split() if tracked.returncode == 0 else list(FORK_PIN_FILES)
    for name in names:
        path = ROOT / name
        if not path.is_file() or path.suffix in {".png", ".gz", ".whl"}:
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for rest in FORK_REF.findall(text):
            assert rest.startswith(f".git@{pin}"), (name, rest)
    profile = PROFILE.read_text()
    shorts = SHORT_COMMIT.findall(profile)
    assert shorts, "the TSE profile names the fork's commit"
    assert all(pin.startswith(short) for short in shorts), shorts
