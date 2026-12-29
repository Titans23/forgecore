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


def test_optional_providers_are_scoped_to_their_transport(tmp_path):
    assert PROJECT["optional-dependencies"] == {
        "anthropic": ["anthropic>=0.116,<0.117", "httpx>=0.28,<1"],
        "openai": ["openai>=2.53,<3", "httpx>=0.28,<1"],
        "gemini": ["httpx>=0.28,<1"],
    }
    folder = tmp_path / "models/providers"
    folder.mkdir(parents=True)
    (folder / "openai.py").write_text("import openai, httpx")
    assert not check_boundaries.violations(tmp_path)
    for name in ("openai", "anthropic", "httpx"):
        (tmp_path / "other.py").write_text("import " + name)
        assert len(check_boundaries.violations(tmp_path)) == 1
    (folder / "gemini.py").write_text("import anthropic")
    assert len(check_boundaries.violations(tmp_path)) == 2
