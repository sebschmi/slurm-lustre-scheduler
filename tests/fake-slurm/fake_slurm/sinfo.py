"""Fake sinfo: the node list only (``-N``), for the plugin's node memory
query. The nodes are the job node (``node_name``, ``node_mem_mib``,
``node_features``, in ``partition``, the default partition) plus
``extra_nodes``."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from .common import ExitError, SlurmArgParser, apply_fault, split_list, write
from .model import Config, State

_SPEC = re.compile(r"%(\.?)(\d*)([A-Za-z%])")


def nodes(cfg: Config) -> list[dict[str, Any]]:
    """name, partition, mem_mib, features, cpus per node and partition."""
    first = {
        "name": cfg.node_name,
        "partition": cfg.partition,
        "mem_mib": cfg.node_mem_mib,
        "features": cfg.node_features,
        "cpus": cfg.node_cpus,
    }
    return [first, *cfg.extra_nodes]


def main(argv: list[str]) -> int:
    p = SlurmArgParser("sinfo")
    a = p.add_argument
    a("-N", "--Node", action="store_true")
    a("-h", "--noheader", action="store_true")
    a("-o", "--format")
    a("-p", "--partition", action="append")
    opts = p.parse_args(argv)
    state = State.from_env()
    apply_fault(state, state.take_fault("sinfo"), "sinfo")
    cfg = state.config()
    if not opts.Node or not opts.format:
        raise ExitError("sinfo (fake): only -N with -o is supported")
    partitions = set(split_list(opts.partition))
    Node = dict[str, Any]
    fields: dict[str, tuple[str, Callable[[Node], str]]] = {
        "N": ("NODELIST", lambda n: n["name"]),
        "P": (
            "PARTITION",
            lambda n: n["partition"] + ("*" if n["partition"] == cfg.partition else ""),
        ),
        "m": ("MEMORY", lambda n: str(n["mem_mib"])),
        "f": ("AVAIL_FEATURES", lambda n: n["features"] or "(null)"),
        "c": ("CPUS", lambda n: str(n.get("cpus", 1))),
    }
    fmt = opts.format

    def line(values: Callable[[str], str]) -> str:
        out = []
        pos = 0
        for m in _SPEC.finditer(fmt):
            out.append(fmt[pos : m.start()])
            letter = m.group(3)
            if letter == "%":
                out.append("%")
            elif letter not in fields:
                raise ExitError(
                    f"sinfo: error: Invalid node format specification: {letter}"
                )
            else:
                out.append(values(letter))
            pos = m.end()
        out.append(fmt[pos:])
        return "".join(out)

    lines = []
    if not opts.noheader:
        lines.append(line(lambda letter: fields[letter][0]))
    for node in nodes(cfg):
        if partitions and node["partition"] not in partitions:
            continue
        lines.append(line(lambda letter, node=node: fields[letter][1](node)))  # type: ignore[misc]
    write("".join(f"{x}\n" for x in lines))
    return 0
