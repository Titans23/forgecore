import asyncio
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from forge_core.context.compactor import CompactionConfig, atomic_message_units
from forge_core.context.manager import ContextManager
from forge_core.runtime.state import ModelTextDelta, ModelUsageUpdate, TokenUsage


def pair(key, result="delivered"):
    return [
        {"role": "assistant", "content": [{"type": "tool_use", "id": key, "name": "lookup"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": key, "content": result}]},
    ]


def orders():
    return [{"role": "user", "content": "Where is order 42?"},
            *pair("old", "dispatched " * 200), *pair("recent")]


class Summary:
    def __init__(self, text='{"goal":"check shipping"}'):
        self.text = text
        self.calls = []

    async def stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.text is None:
            raise TimeoutError("summary timeout")
        yield ModelTextDelta(self.text)
        yield ModelUsageUpdate(TokenUsage(7, 3))


def test_read_only_cwd_and_neutral_summary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    history = orders()
    history[2]["content"][0]["content"] = "x" * 10000
    original = deepcopy(history)
    client = Summary()
    tmp_path.chmod(0o555)
    try:
        manager = ContextManager(history)
        assert manager.prepare(history) == original
        report = asyncio.run(manager.compact_history(history, client, force=True, task_goal="order 42"))
        assert report.success and report.transcript_path is None
        assert report.usage == TokenUsage(7, 3)
        assert not list(tmp_path.iterdir())
    finally:
        tmp_path.chmod(0o700)
    assert history == original
    assert manager.messages != history
    assert atomic_message_units(manager.messages)[-1] == pair("recent")
    assert "order 42" in manager.messages[0]["content"]
    request, = client.calls
    assert request["tools"] is None and "dispatched" not in str(request)
    for forbidden in ("coding-agent", "modified_files", "ForgeCode", "read_file"):
        assert forbidden not in str(request)
    with pytest.raises(ValueError, match="disabled"):
        manager.read_artifact("0" * 64)


@pytest.mark.parametrize("text", [None, "bad json", json.dumps({"goal": "x" * 10000})])
def test_failure_preserves_original_history(text):
    history = orders()
    original = deepcopy(history)
    manager = ContextManager(history)
    report = asyncio.run(manager.compact_history(history, Summary(text), force=True))
    assert not report.success and history == manager.messages == original


def test_tool_pairs_and_unfinished_calls_are_indivisible():
    config = CompactionConfig(message_limit=3, keep_first_messages=1, keep_recent_messages=1)
    history = pair("first") + pair("middle") + pair("last")
    manager = ContextManager(history, config=config)
    units = atomic_message_units(manager.prepare(history))
    assert units[0] == pair("first") and units[-1] == pair("last")
    assert len(units) == 3 and "middle" not in str(units[0] + units[-1])
    history[3]["content"][0]["tool_use_id"] = "unrelated"
    client = Summary()
    for sample in (history, history[:3] + history[4:]):
        assert manager.prepare(sample) == sample
        assert not asyncio.run(manager.compact_history(sample, client, force=True)).success
    assert not client.calls


def test_private_storage_read_limits_and_recovery(tmp_path):
    private = tmp_path / "store"
    result = "好" * 10000
    history = pair("old", result) + pair("last")
    manager = ContextManager(history, artifact_dir=private)
    prepared = manager.prepare(history)
    digest = sha256(result.encode()).hexdigest()
    assert digest in str(prepared)
    assert manager.read_artifact(digest, offset=9999, max_characters=4) == "好"
    with pytest.raises(ValueError):
        manager.read_artifact("../" + digest)
    report = asyncio.run(manager.compact_history(history, Summary(), force=True))
    path = Path(report.transcript_path)
    assert path.is_relative_to(private)
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == history
    assert history[1]["content"][0]["content"] == result
