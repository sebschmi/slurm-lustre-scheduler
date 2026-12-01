"""e2e: conda environments with a fake conda (no network; plan §3.2, D13)."""

from __future__ import annotations

import sys
from pathlib import Path

from e2e_harness import Workflow

FAKE_CONDA = r'''#!{python}
"""A fake conda: just enough for Snakemake 9 to create file-based envs."""
import json, os, sys

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[1:]
if args == ["--version"]:
    print("conda 24.11.3")
elif args[:2] == ["info", "--json"]:
    print(json.dumps({{"conda_prefix": base, "platform": "linux-64",
                      "conda_version": "24.11.3"}}))
elif args[:2] == ["config", "--get"]:
    print(json.dumps({{"get": {{"channel_priority": "strict"}}}}))
elif args[:2] == ["env", "create"]:
    def value(flag):
        for a in args:
            if a.startswith(flag + "="):
                return a.split("=", 1)[1]
        return args[args.index(flag) + 1]
    spec = open(value("--file").strip('"')).read()
    prefix = value("--prefix").strip('"')
    os.makedirs(os.path.join(prefix, "bin"))
    os.makedirs(os.path.join(prefix, "conda-meta"))
    tool = os.path.join(prefix, "bin", "tool")
    with open(tool, "w") as f:
        f.write("#!/bin/sh\necho tool-from=$CONDA_PREFIX hook=${{SLS_HOOK:-none}} pp=${{PYTHONPATH:-unset}}\n")
    os.chmod(tool, 0o755)
    if "activate_d" in spec:
        d = os.path.join(prefix, "etc", "conda", "activate.d")
        os.makedirs(d)
        with open(os.path.join(d, "hook.sh"), "w") as f:
            f.write("export SLS_HOOK=ran\n")
elif args[:1] == ["clean"]:
    pass
else:
    sys.exit(f"fake conda: unsupported {{args}}")
'''

FAKE_ACTIVATE = """# sourced by 'source <base>/bin/activate <env>'
export CONDA_PREFIX="$1"
export PATH="$1/bin:$PATH"
for f in "$1"/etc/conda/activate.d/*.sh; do [ -e "$f" ] && . "$f"; done
"""


def fake_conda(root: Path) -> Path:
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    conda = bin_dir / "conda"
    conda.write_text(FAKE_CONDA.format(python=sys.executable))
    conda.chmod(0o755)
    (bin_dir / "activate").write_text(FAKE_ACTIVATE)
    return bin_dir


SNAKEFILE = """
rule all:
    input: "c/plain.txt", "c/hooked.txt"

rule plain:
    output: "c/plain.txt"
    conda: "envs/plain.yaml"
    shell: "tool > {output}"

rule hooked:
    output: "c/hooked.txt"
    conda: "envs/hooked.yaml"
    shell: "tool > {output}"
"""


def test_e2e_conda_activation(wf: Workflow) -> None:
    bin_dir = fake_conda(wf.dir.parent / "conda")
    wf.write(SNAKEFILE)
    (wf.dir / "envs").mkdir()
    (wf.dir / "envs/plain.yaml").write_text("dependencies: [tool]\n")
    (wf.dir / "envs/hooked.yaml").write_text("dependencies: [tool]\n# activate_d\n")
    env = wf.env()
    path = f"{bin_dir}:{env['PATH']}"
    result = wf.run(
        "--sdm",
        "conda",
        "--conda-prefix",
        str(wf.dir.parent / "condaenvs"),
        env={"PATH": path, "PYTHONPATH": "/blocked"},
    )
    assert result.returncode == 0, result
    plain = (wf.dir / "c/plain.txt").read_text().split()
    hooked = (wf.dir / "c/hooked.txt").read_text().split()
    # Precomputed activation: PATH and CONDA_PREFIX, PYTHONPATH unset, no
    # activation hooks.
    assert plain[0].startswith("tool-from=" + str(wf.dir.parent / "condaenvs"))
    assert plain[1:] == ["hook=none", "pp=unset"]
    # An env with activate.d keeps Snakemake's own 'source activate' prefix.
    assert hooked[1:] == ["hook=ran", "pp=unset"]
    assert result.output.count("is activated with 'source activate'") == 1
