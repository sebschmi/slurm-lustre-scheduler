"""The start-up check of the plugin's Python interpreter (pilot S4, #28)."""

import os
from pathlib import Path

from snakemake_executor_plugin_slurm_lustre.interpreter import (
    fs_type,
    interpreter_warning,
    node_local_interpreters,
    parse_mountinfo,
)

# A login node like turso's: / and /opt local, /home and /appl shared.
MOUNTINFO = """\
22 1 253:0 / / rw,relatime shared:1 - xfs /dev/mapper/root rw
23 22 0:21 / /proc rw shared:2 - proc proc rw
30 22 253:3 / /opt rw shared:5 - xfs /dev/mapper/opt rw
31 22 0:50 / /appl rw shared:6 - nfs4 nfs:/appl rw
32 22 0:51 / /home rw shared:7 - lustre 10.0.0.1@tcp:/vakka2 rw,flock
33 22 0:52 / /opt/shared rw shared:8 - nfs nfs:/opt rw
34 22 0:53 / /cvmfs/soft.example.org rw - fuse cvmfs2 rw
35 22 0:54 / /my\\040dir rw - nfs nfs:/x rw
"""


def test_parse_mountinfo() -> None:
    mounts = parse_mountinfo(MOUNTINFO + "garbage line\n")
    assert ("/", "xfs") in mounts
    assert ("/home", "lustre") in mounts
    assert ("/my dir", "nfs") in mounts
    assert len(mounts) == 8


def test_fs_type_longest_prefix() -> None:
    mounts = parse_mountinfo(MOUNTINFO)
    assert fs_type("/usr/bin/python3.11", mounts) == "xfs"
    assert fs_type("/opt/python/bin/python3", mounts) == "xfs"
    assert fs_type("/opt/shared/py/bin/python3", mounts) == "nfs"
    assert fs_type("/optx/python", mounts) == "xfs"
    assert fs_type("/home/u/venv/bin/python", mounts) == "lustre"
    assert fs_type("relative", []) is None


def test_system_python_on_a_local_disk_is_flagged() -> None:
    """The pilot's case: a venv on /home whose base is /usr/bin/python3.11."""
    flagged = node_local_interpreters(
        ["/home/u/venv/bin/python3.11", "/usr/bin/sls-python3.11"], MOUNTINFO
    )
    assert flagged == ["/usr/bin/sls-python3.11"]
    for local in ("/bin/sls-py", "/lib64/sls-x/python", "/opt/sls-py/bin/python3"):
        real = os.path.realpath(local)  # /bin may be a symlink to /usr/bin
        assert node_local_interpreters([local], MOUNTINFO) == [real]


def test_shared_interpreters_are_not_flagged() -> None:
    for shared in (
        "/appl/easybuild/Python/3.14.2/bin/python3.14",  # not a system dir
        "/home/u/micromamba/envs/x/bin/python",
        "/opt/shared/py/bin/python3",  # /opt, but on NFS
        "/cvmfs/soft.example.org/python/bin/python3",
    ):
        assert node_local_interpreters([shared], MOUNTINFO) == [], shared


def test_without_mountinfo_a_system_dir_counts() -> None:
    assert node_local_interpreters(["/usr/bin/sls-py"], None) == ["/usr/bin/sls-py"]
    assert node_local_interpreters(["/home/u/bin/python3"], None) == []


def test_symlinks_are_resolved(tmp_path: Path) -> None:
    # A venv's python is a symlink to its base: the target is what counts.
    link = tmp_path / "python"
    link.symlink_to("/usr/bin/python3-that-may-not-exist")
    assert node_local_interpreters([str(link)], MOUNTINFO) == [
        "/usr/bin/python3-that-may-not-exist"
    ]


def test_warning_text() -> None:
    warning = interpreter_warning(
        "/home/u/venv/bin/python3.11", "/usr/bin/sls-python3.11", MOUNTINFO
    )
    assert warning is not None
    assert "/usr/bin/sls-python3.11" in warning
    assert "exit code 127" in warning
    assert "slurm-lustre-ignore-node-local-python: true" in warning
    assert (
        interpreter_warning(
            "/home/u/venv/bin/python3", "/appl/py/bin/python3", MOUNTINFO
        )
        is None
    )
