"""Check the installed distribution independently of the checkout directory."""

from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest


def test_import_outside_checkout(tmp_path):
    probe = """
from importlib import metadata, util
import forge_core

dist = metadata.distribution("forge-core")
assert dist.name == "forge-core"
assert dist.version == forge_core.__version__
assert util.find_spec("forge") is None
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", probe], cwd=tmp_path,
                   check=True, timeout=30)


def test_wheel_rejects_application_file(tmp_path):
    from wheel_contents import check_members, expected_members

    wheel = tmp_path / "contaminated.whl"
    with ZipFile(wheel, "w") as archive:
        for name in expected_members():
            archive.writestr(name, b"")
        archive.writestr("forge/cli.py", b"")
    with ZipFile(wheel) as archive, pytest.raises(ValueError, match="forge/cli.py"):
        check_members(archive.namelist())


def test_wheel_needs_exactly_one_copy_of_each_file():
    from wheel_contents import check_members, expected_members

    names = sorted(expected_members())
    check_members(names)
    check_members([*names, "forge_core/"])
    with pytest.raises(ValueError, match="unexpected"):
        check_members([*names, "forge/"])
    with pytest.raises(ValueError, match="missing"):
        check_members(names[1:])
    with pytest.raises(ValueError, match="duplicate"):
        check_members([*names, names[0]])


def test_distribution_license_matches_repository():
    root = Path(__file__).resolve().parents[2]
    license_text = (root / "python/LICENSE").read_bytes()
    assert license_text == (root / "LICENSE").read_bytes()
    assert b"Copyright (c) 2026 ForgeCode contributors" in license_text
    assert b"Copyright (c) 2026 DeepSeek" in license_text
    assert license_text.count(b"Permission is hereby granted") == 2


def test_shared_types_are_visible_to_type_checkers():
    from importlib.resources import files

    assert files("forge_core").joinpath("py.typed").is_file()
