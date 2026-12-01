"""Detect plugin settings that Snakemake's profile loader drops or mangles.

Snakemake's profile loader (``snakemake/profiles.py``) expands YAML mappings
only for its own keys (``resources``, ``set-resources``, ...). A mapping given
for a plugin key is silently dropped, a YAML null is dropped too, and an empty
string is replaced by the profile directory's path (it "exists in the profile
dir"). For this plugin that would silently lose per-rule settings, so at
start-up the plugin reads the profiles Snakemake used and reports such values.

This is best effort: it re-resolves the profiles the way ``snakemake.cli``
does (``--profile``, ``$SNAKEMAKE_PROFILE``, ``--workflow-profile`` and the
default ``profiles/default``), relative to the directory Snakemake was
started in. That directory is derived from the absolute path of the main
Snakefile (Snakemake has already changed into ``--directory`` when the
plugin starts), else taken from ``$PWD``; if neither works, or the check
fails for an unexpected reason (for example Snakemake was called through its
API with unrelated ``sys.argv``), the check is skipped.

A problem value is not reported when the same key is also given on the
command line or in a later profile, which then overrides it.
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from snakemake_interface_common.exceptions import WorkflowError

KEY_PREFIX = "slurm-lustre-"

# Snakemake's default Snakefile locations (snakemake.common.SNAKEFILE_CHOICES).
SNAKEFILE_CHOICES = (
    "Snakefile",
    "snakefile",
    "workflow/Snakefile",
    "workflow/snakefile",
)


def _problem(key: str, value: Any) -> str | None:
    if isinstance(value, dict):
        return (
            f"{key} is a YAML mapping, which Snakemake ignores for plugin "
            "settings; write it as one quoted string such as 'rule:a,b;rule2:c'"
        )
    if value is None:
        return (
            f"{key} has no value (YAML null), which Snakemake ignores; write "
            "none for an empty value"
        )
    if isinstance(value, str) and value.strip() == "":
        return (
            f"{key} is an empty string, which Snakemake replaces by the profile "
            "directory; write none instead"
        )
    return None


def _overrides(value: Any) -> bool:
    """Whether a value in a later profile replaces an earlier one."""
    return _problem("", value) is None


def _plugin_keys(parsed: Any) -> list[tuple[str, Any]]:
    if not isinstance(parsed, dict):
        return []
    return [
        (key, value)
        for key, value in parsed.items()
        if isinstance(key, str) and key.startswith(KEY_PREFIX)
    ]


def problems_in_profile(parsed: Any, source: str) -> list[str]:
    """Return a message per plugin key whose value the profile loader drops
    (a mapping, a null) or turns into a path (an empty string)."""
    return problems_in_profiles([(source, parsed)], set())


def problems_in_profiles(
    profiles: Sequence[tuple[str, Any]], cli_keys: set[str]
) -> list[str]:
    """Problems over several profiles in Snakemake's order (later ones
    override earlier ones). A key given on the command line (``cli_keys``) or
    with a usable value in a later profile is not reported."""
    problems = []
    for index, (source, parsed) in enumerate(profiles):
        for key, value in _plugin_keys(parsed):
            problem = _problem(key, value)
            if problem is None or key in cli_keys:
                continue
            if any(
                isinstance(other, dict) and key in other and _overrides(other[key])
                for _, other in profiles[index + 1 :]
            ):
                continue
            problems.append(f"{source}: {problem}")
    return problems


def cli_plugin_keys(argv: Sequence[str]) -> set[str]:
    """Plugin keys given on the command line (``--slurm-lustre-x[=v]``)."""
    return {
        arg[2:].split("=", 1)[0] for arg in argv if arg.startswith("--" + KEY_PREFIX)
    }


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


def launch_directory(main_snakefile: str, argv: Sequence[str]) -> Path | None:
    """The directory Snakemake was started in.

    ``main_snakefile`` is absolute (Snakemake makes it absolute before it
    changes into ``--directory``). The launch directory is that path minus
    the ``-s`` value, or minus the matching default Snakefile location.
    Falls back to ``$PWD``; returns None if neither works.
    """
    pwd_value = os.environ.get("PWD")
    pwd = (
        Path(pwd_value)
        if pwd_value and Path(pwd_value).is_absolute() and Path(pwd_value).is_dir()
        else None
    )
    main = Path(main_snakefile)
    launch_dirs: list[Path] = []
    if main.is_absolute():
        given = _parse_profile_args(argv).snakefile
        if given is not None and Path(given).is_absolute():
            candidates: list[str] = []
        elif given is not None:
            candidates = [given]
        else:
            candidates = list(SNAKEFILE_CHOICES)
        for index, candidate in enumerate(candidates):
            relative = Path(os.path.normpath(candidate))
            n = len(relative.parts)
            if ".." in relative.parts or main.parts[-n:] != relative.parts:
                continue
            launch = Path(*main.parts[:-n])
            # Without -s, Snakemake takes the first default location that
            # exists, so an earlier one must not exist in this directory.
            if given is None and any(
                (launch / earlier).exists() for earlier in candidates[:index]
            ):
                continue
            launch_dirs.append(launch)
    if pwd is not None and pwd in launch_dirs:
        return pwd
    if launch_dirs:
        # Ambiguous without $PWD (e.g. workflow/Snakefile from the repository
        # root, or Snakefile from inside workflow/): prefer the outermost
        # directory, the recommended layout's launch dir.
        return launch_dirs[-1]
    return pwd


def profile_config_files(argv: Sequence[str], cwd: Path) -> list[Path]:
    """The profile files Snakemake reads for this command line, in its order
    (``--profile`` entries, then the workflow profile), resolved relative to
    the directory Snakemake was started in."""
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
            for snakefile in SNAKEFILE_CHOICES:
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


def check_profiles(argv: Sequence[str], main_snakefile: str) -> None:
    """Raise WorkflowError if a profile holds a plugin value that Snakemake
    drops or mangles. The check is skipped if the launch directory cannot be
    determined or the check itself fails unexpectedly."""
    try:
        cwd = launch_directory(main_snakefile, argv)
        if cwd is None:
            return
        profiles = [
            (str(config_file), read_profile_file(config_file))
            for config_file in profile_config_files(argv, cwd)
        ]
        problems = problems_in_profiles(profiles, cli_plugin_keys(argv))
    except Exception:
        return
    if problems:
        raise WorkflowError(
            "The slurm-lustre executor settings in the profile would be "
            "silently lost: " + "; ".join(problems) + "."
        )
