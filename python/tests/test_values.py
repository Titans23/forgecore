"""Synthetic values captured at the original public boundary."""

import asyncio
from dataclasses import FrozenInstanceError
import json
import subprocess
import sys

import pytest


def test_detached_input():
    from forge_core.messages import image_block, input_text, normalize_input

    assert normalize_input(" hello ") == " hello "
    with pytest.raises(ValueError, match="prompt must not be empty"):
        normalize_input(" ")
    blocks = [{"type": "text", "text": "hello"}, image_block(b"GIF89a")]
    value = normalize_input(blocks)
    assert value[1] == {"type": "image", "source": {
        "type": "base64", "media_type": "image/gif", "data": "R0lGODlh"}}
    assert value[1]["source"] is not blocks[1]["source"]
    assert input_text(value) == "hello"
    with pytest.raises(ValueError, match="base64"):
        normalize_input([{"type": "image", "source": {**value[1]["source"], "data": "??"}}])


def test_calls_keep_identifiers_and_errors():
    from forge_core.runtime.state import ToolCall, build_assistant_message, build_tool_result_message
    from forge_core.tool_types import ToolResult

    with pytest.raises(ValueError, match="id must not be empty"):
        ToolCall(0, "", "demo", {})
    call = ToolCall(0, "call-1", "lookup", {"id": 1})
    with pytest.raises(FrozenInstanceError):
        call.id = "other"
    assert build_assistant_message("ok", [call]) == {"role": "assistant", "content": [
        {"type": "text", "text": "ok"},
        {"type": "tool_use", "id": "call-1", "name": "lookup", "input": {"id": 1}}]}
    bad = ToolResult.fail("invalid_arguments", "bad input", details={"field": "id"})
    reply = build_tool_result_message([(call, bad)])
    block, = reply["content"]
    assert reply["role"] == "user" and block["tool_use_id"] == "call-1" and block["is_error"]
    assert json.loads(block["content"]) == {
        "success": False, "summary": "bad input", "content": "", "metadata": {},
        "error": {"code": "invalid_arguments", "message": "bad input", "details": {"field": "id"}}}


def test_cancellation_and_compatibility_records():
    from forge_core.runtime.state import TokenUsage, TurnResult, VerificationEvidence
    from forge_core.tool_types import ToolExecutionCancelled

    error = ToolExecutionCancelled({"state": "clean"})
    assert isinstance(error, asyncio.CancelledError) and str(error) == "Tool execution cancelled"
    assert error.cleanup == {"state": "clean"}
    turn = TurnResult("ok", TokenUsage(1, 2, 3, 4))
    assert turn.usage.total_tokens == 10
    old = VerificationEvidence.from_dict(dict(command="check", cwd=".", exit_code=0,
        duration_seconds=1, timed_out=False, workspace_revision=1, coverage=["sample"]))
    assert old.coverage == ("sample",) and old.freshness == "unknown"


def test_nested_scopes_restore_after_failure():
    from forge_core.observability.events import Scope, active, bind, current

    outer = Scope()
    with bind("first", outer):
        with pytest.raises(RuntimeError), bind("second", outer.child()):
            assert current() == "second" and active.get().scope.parent_span_id == outer.span_id
            raise RuntimeError("test")
        assert current() == "first"
    assert active.get() is None


def test_package_has_no_application_import(tmp_path):
    program = """
import sys
class Deny:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'forge', 'typer', 'anthropic', 'openai'}:
            raise AssertionError(name)
sys.meta_path.insert(0, Deny())
from forge_core.runtime.state import build_tool_result_message, ToolCall
from forge_core.observability.events import Scope
from forge_core.tool_types import ToolResult
from forge_core.messages import image_block
reply = ToolResult.ok('ok', metadata={'image': image_block(b'GIF89a')})
assert build_tool_result_message([(ToolCall(0, 'x', 'read', {}), reply)])['content'][0]['tool_use_id'] == 'x'
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", program], cwd=tmp_path,
                   check=True, timeout=30)
