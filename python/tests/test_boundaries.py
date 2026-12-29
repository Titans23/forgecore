import pytest

import check_boundaries


@pytest.mark.parametrize(("source", "line"), [
    ("import os, forge.api", 1),
    ("from forge_core.runtime.state import ModelClient", 1),
    ("from forge_core.runtime.capabilities import ModelCapabilities", 1),
    ("def f(): import forge.api", 1),
    ("if TYPE_CHECKING:\n    from forge import api", 2),
    ("import importlib as il\nil.import_module('forge.tools')", 2),
    ("from importlib import import_module as load\nload(name='forge.api')", 2),
    ("__import__('forge')", 1),
    ("import openai", 1),
    ("from serviceflow import api", 1),
    ("importlib.import_module(name)", 1),
])
def test_dependency_violation_includes_location(tmp_path, source, line):
    path = tmp_path / "nested" / "example.py"
    path.parent.mkdir()
    path.write_text(source, encoding="utf-8")
    errors = check_boundaries.violations(tmp_path)
    assert len(errors) == 1
    assert f"nested/example.py:{line}" in errors[0]


def test_independent_imports_and_literals(tmp_path):
    (tmp_path / "ok.py").write_text(
        "import forge_core\nfrom . import messages\nimportlib.import_module('json')\n"
        "label = 'import forge'\n", encoding="utf-8"
    )
    assert check_boundaries.violations(tmp_path) == []
