"""Reject reverse imports, checkout paths and incomplete distributions."""
from zipfile import ZipFile

import pytest

import check_boundaries
import check_install
from wheel_contents import PROJECT, expected_members


@pytest.mark.parametrize("source,diagnostic", [
    ("def work():\n    import forge.tasks", "forbidden dependency forge.tasks"),
    ("import importlib\nimportlib.import_module('forge.api')", "forbidden dependency forge.api"),
    ("import importlib\nimportlib.import_module(target)", "unresolved dynamic import"),
    ("from pathlib import Path\nroot = Path('../forgecode/forge')", "product checkout path"),
    ("import sys\nsys.path.insert(0, r'D:\\projects\\forgecode')", "product checkout path"),
    ("from pathlib import Path\napp = Path(__file__).parent / 'forgecode'", "product checkout path"),
])
def test_boundary_diagnostics(tmp_path, source, diagnostic):
    (tmp_path / "unit.py").write_text(source, encoding="utf-8")
    assert check_boundaries.violations(tmp_path) == [f"unit.py:2: {diagnostic}"]


def test_install_rejects_missing_catalog_before_import(tmp_path):
    wheel = tmp_path / check_install.FILENAME
    with ZipFile(wheel, "w") as archive:
        for member in expected_members() - {"forge_core/_events.json"}:
            archive.writestr(member, "")
    with pytest.raises(ValueError, match=r"missing=.*forge_core/_events.json"):
        check_install.describe(wheel, "a" * 40)


def test_runtime_dependency_boundary():
    assert PROJECT["name"] == "forge-core"
    assert set(PROJECT["dependencies"]) == {"jsonschema==4.26.0", "referencing>=0.37,<1"}
    assert all(item.startswith(("forge_core/", "forge_core-")) for item in expected_members())
