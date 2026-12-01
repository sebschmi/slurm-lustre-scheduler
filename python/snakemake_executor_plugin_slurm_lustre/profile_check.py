"""Detect plugin settings that Snakemake's profile loader drops or mangles.

Snakemake's profile loader (``snakemake/profiles.py``) expands YAML mappings
only for its own keys (``resources``, ``set-resources``, ...). A mapping given
for a plugin key is silently dropped, and an empty string is replaced by the
profile directory's path (it "exists in the profile dir"). For this plugin
that would silently lose per-rule settings, so at start-up the plugin reads
the profiles Snakemake used and reports such values.

This is best effort: it re-resolves the profiles the way ``snakemake.cli``
does (``--profile``, ``$SNAKEMAKE_PROFILE``, ``--workflow-profile`` and the
default ``profiles/default``). If that fails for an unexpected reason (for
example Snakemake was called through its API with unrelated ``sys.argv``), the
check is skipped.
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from snakemake_interface_common.exceptions import WorkflowError

KEY_PREFIX = "slurm-lustre-"


def problems_in_profile(parsed: Any, source: str) -> list[str]:
    """Return a message per plugin key whose value the profile loader drops
    (a mapping) or turns into a path (an empty string)."""
    if not isinstance(parsed, dict):
        return []
    problems = []
    for key, value in parsed.items():
        if not (isinstance(key, str) and key.startswith(KEY_PREFIX)):
            continue
        if isinstance(value, dict):
            problems.append(
                f"{source}: {key} is a YAML mapping, which Snakemake ignores for "
                "plugin settings; write it as one quoted string such as "
                "'rule:a,b;rule2:c'"
            )
        elif isinstance(value, str) and value.strip() == "":
            problems.append(
                f"{source}: {key} is an empty string, which Snakemake replaces by "
                "the profile directory; write none instead"
            )
    return problems


def read_profile_file(config_file: Path) -> Any:
    """Read a profile file like Snakemake does (YAML, optionally YTE)."""
    import yte

    with open(config_file) as stream:
        return yte.process_yaml(stream, require_use_yte=True)


def _parse_profile_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--profile", action="append", default=None)
    parser.add_argument("--workflow-profile", default=None)
    parser.add_argument("--snakefile", "-s", default=None)
    args, _ = parser.parse_known_args(list(argv))
    if args.profile is None and os.environ.get("SNAKEMAKE_PROFILE"):
        args.profile = [os.environ["SNAKEMAKE_PROFILE"]]
    return args


def profile_config_files(argv: Sequence[str], cwd: Path) -> list[Path]:
    """The profile files Snakemake reads for this command line, resolved
    relative to the directory Snakemake was started in."""
    from snakemake.cli import get_profile_dir

    args = _parse_profile_args(argv)
    files: list[Path] = []
    for profile in args.profile or []:
        if profile == "none":
            continue
        candidate = cwd / profile
        entry = get_profile_dir(str(candidate) if candidate.exists() else profile)
        if entry is not None:
            files.append(entry[1])
    if args.workflow_profile != "none":
        name = Path(args.workflow_profile or "default")
        candidates = [cwd / name, cwd / "profiles" / name]
        if args.snakefile:
            candidates.append((cwd / args.snakefile).parent / "profiles" / name)
        else:
            for snakefile in ("Snakefile", "snakefile", "workflow/Snakefile"):
                if (cwd / snakefile).exists():
                    candidates.append((cwd / snakefile).parent / "profiles" / name)
                    break
        for candidate in candidates:
            if candidate.exists():
                entry = get_profile_dir(str(candidate))
                if entry is not None:
                    files.append(entry[1])
                break
    return files


def check_profiles(argv: Sequence[str], cwd: Path) -> None:
    """Raise WorkflowError if a profile holds a plugin value that Snakemake
    drops or mangles. Unexpected failures of the check itself are ignored."""
    problems: list[str] = []
    try:
        for config_file in profile_config_files(argv, cwd):
            problems.extend(
                problems_in_profile(read_profile_file(config_file), str(config_file))
            )
    except Exception:
        return
    if problems:
        raise WorkflowError(
            "The slurm-lustre executor settings in the profile would be "
            "silently lost: " + "; ".join(problems) + "."
        )
