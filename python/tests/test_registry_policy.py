import asyncio
import subprocess
import sys

import pytest


class Lookup:
    name = "verify"
    effect = "read_only"
    result_kind = "verification"
    supports_background = True
    provenance = {"source": "test"}
    calls = 0

    @property
    def definition(self):
        return {"name": self.name, "input_schema": {"type": "object", "required": ["order"]}}

    def validate(self, arguments):
        from forge_core.tool_types import ToolResult
        if set(arguments) != {"order"}:
            return ToolResult.fail("invalid_arguments", "order required")

    async def run(self, arguments):
        from forge_core.tool_types import ToolResult
        self.calls += 1
        return ToolResult.ok("ok", content="WAITING")


def test_registry_order_validation_and_no_special_roles():
    from forge_core.tools.registry import ToolRegistry
    visible, hidden = Lookup(), Lookup()
    hidden.name = "hidden"
    registry = ToolRegistry([visible, hidden], hidden_tools=["hidden"])
    assert registry.names == ("verify", "hidden")
    assert registry.definitions == [visible.definition]
    assert registry.definition("hidden") == hidden.definition
    assert registry.provenance("verify") == visible.provenance
    assert registry.result_kind("verify") == "ordinary"
    assert not registry.has_background_tools and not registry.has_submission
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(visible)
    invalid = asyncio.run(registry.execute("verify", {}))
    assert invalid.error.code == "invalid_arguments" and visible.calls == 0
    assert asyncio.run(registry.execute("verify", {"order": 1})).content == "WAITING"
    registry.unregister("verify")
    assert asyncio.run(registry.execute("verify", {})).error.code == "unknown_tool"
    assert visible.calls == 1


def test_effect_is_pinned_and_checked_at_dispatch():
    from forge_core.tools.registry import ToolRegistry
    tool = Lookup()
    tool.effect = "unknown"
    with pytest.raises(ValueError, match="effect"):
        ToolRegistry([tool])
    tool.effect = "read_only"
    registry = ToolRegistry([tool])
    for effect in ("process", "unknown", None):
        tool.effect = effect
        assert registry.effect("verify") == "read_only"
        assert registry.validate("verify", {"order": 1}).error.code == "invalid_tool_effect"
        assert not asyncio.run(registry.execute("verify", {"order": 1})).success
    tool.effect = "read_only"
    tool.validate = lambda args: setattr(tool, "effect", "workspace_write")
    assert not asyncio.run(registry.execute("verify", {"order": 1})).success
    assert tool.calls == 0


def test_no_workspace_import(tmp_path):
    subprocess.run([sys.executable, "-I", "-B", "-c", """
import sys
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] == 'forge':
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from forge_core.tools.registry import ToolRegistry
assert ToolRegistry().definitions == []
"""], cwd=tmp_path, check=True, timeout=20)
