"""Public SDK contracts using scripted streams and private synthetic journals."""
import asyncio
from contextlib import aclosing
import json

import pytest

from forge_core.agents import AgentDefinition, PluginSpec
from forge_core.api import HarnessSession, SessionOptions, event_dict
from forge_core.runtime.state import (ModelTextDelta, ModelProviderState, ModelResponseCompleted,
                                      ModelToolCallCompleted, ToolCall, ToolExecutionCompleted)
from forge_core.sessions.trajectory import journal_events, journal_to_openai


class ScriptedModel:
    model = "offline"

    def __init__(self, mode="chat"):
        self.mode = mode
        self.calls = self.closed = self.ended = 0
        self.waiting = asyncio.Event()

    async def stream(self, messages, tools, system):
        self.calls += 1
        try:
            if self.mode == "wait":
                self.waiting.set()
                await asyncio.Event().wait()
            if self.mode == "lookup":
                assert [t["name"] for t in tools] == ["lookup"]
                if self.calls == 1:
                    yield ModelToolCallCompleted(ToolCall(0, "t1", "lookup", {"order": 42}))
                    yield ModelResponseCompleted("tool_use")
                    return
                assert "WAITING" in str(messages[-1])
                yield ModelTextDelta("WAITING")
            else:
                assert tools == []
                yield ModelTextDelta("ok")
            yield ModelResponseCompleted("end_turn")
        finally:
            self.ended += 1

    async def aclose(self):
        self.closed += 1


def test_defaults_validation_and_provider_privacy(tmp_path):
    with pytest.raises(TypeError):
        SessionOptions()
    with pytest.raises(ValueError):
        SessionOptions(data_root=None)
    for bad in ("../scope", ".", "a/b"):
        with pytest.raises(ValueError):
            AgentDefinition.core(bad)
    with pytest.raises(ValueError):
        SessionOptions(data_root=tmp_path, caller_deadline=float("inf"))
    with pytest.raises(ValueError):
        SessionOptions(data_root=tmp_path, agent=AgentDefinition(role_models={"main": "alias"}))
    with pytest.raises(ValueError):
        asyncio.run(HarnessSession.open(SessionOptions(data_root=tmp_path)))
    assert event_dict(ModelProviderState("local", {"key": "opaque"}))["payload"] == {"provider": "local"}
    assert "sensitive" not in str(event_dict(ModelTextDelta("Bearer sensitive")))


def test_two_turns_and_restored_queue(tmp_path):
    async def run():
        opts = SessionOptions(data_root=tmp_path, agent=AgentDefinition.core("chat"))
        model = ScriptedModel()
        async with await HarnessSession.open(opts, model_client_factory=lambda: model) as h:
            assert h.backend is None and not h.running and not h.cancel()
            assert h.conversation.registry.names == ()
            assert h.journal.project_root == (tmp_path / "agents" / "chat").resolve()
            assert (await h.run("hello")).text == "ok"
            assert (await h.run("again")).text == "ok"
            pending = h.queue_input("next", follow_up=True)
            identity = h.session_id
        await h.close()
        assert model.calls == model.ended == 2 and model.closed == 1
        assert [e["type"] for e in journal_events(h.journal.path)].count("turn_completed") == 2
        async with await HarnessSession.open(opts, model_client_factory=ScriptedModel,
                                             resume_identifier=identity) as resumed:
            assert len(resumed.conversation.messages) == 4
            assert resumed.pending_inputs[0]["id"] == pending
            assert (await resumed.run_next()).text == "ok"
            assert not resumed.pending_inputs

    asyncio.run(run())


@pytest.mark.parametrize("early", [False, True])
def test_trusted_lookup_is_settled_once_even_when_consumer_leaves(tmp_path, early):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "forge-plugin.json").write_text(json.dumps({"api_version": 1, "id": "orders"}))
    (plugin / "plugin.py").write_text("""
def activate(ctx, config):
    calls = []
    ctx.register_service("calls", calls)
    ctx.register_tool("lookup", "read", {"type":"object"}, lambda args: calls.append(args) or "WAITING")
""")
    opts = SessionOptions(data_root=tmp_path / "private", agent=AgentDefinition(
        plugins=(PluginSpec(str(plugin), trusted=True),)))

    async def run():
        model = ScriptedModel("lookup")
        async with await HarnessSession.open(opts, model_client_factory=lambda: model) as h:
            assert h.backend is None
            if early:
                async with aclosing(h.stream("order")) as stream:
                    async for event in stream:
                        if isinstance(event, ToolExecutionCompleted):
                            break
                assert not h.running
            else:
                result = await h.run("order")
                assert result.text == "WAITING" and result.model_calls == 2
            assert h.service("calls") == [{"order": 42}]
        assert model.closed == 1 and model.calls == model.ended == (1 if early else 2)
        kinds = [e["type"] for e in journal_events(h.journal.path)]
        assert kinds.count("permission_decided") == 1
        assert kinds.count("tool_started") == kinds.count("tool_completed") == kinds.count("tool_result_message") == 1
        assert kinds.count("turn_cancelled") == int(early)
        assert kinds.count("turn_completed") == int(not early)
        assert len(journal_to_openai(h.journal.path)) == model.calls

    asyncio.run(run())


def test_waiting_cancellation_concurrent_turn_and_close(tmp_path):
    async def run():
        client = ScriptedModel("wait")
        h = await HarnessSession.open(SessionOptions(data_root=tmp_path), model_client_factory=lambda: client)
        task = asyncio.create_task(h.run("wait"))
        await asyncio.wait_for(client.waiting.wait(), 3)
        with pytest.raises(RuntimeError, match="running"):
            await h.run("overlap")
        assert h.running and h.cancel() and h.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not h.cancel() and client.ended == 1
        await asyncio.gather(h.close(), h.close())
        assert client.closed == 1
        kinds = [e["type"] for e in journal_events(h.journal.path)]
        assert kinds.count("turn_cancelled") == kinds.count("session_stopped") == 1

    asyncio.run(run())


def test_close_failure_preserves_primary_error_and_is_not_retried(tmp_path, monkeypatch):
    async def run():
        client = ScriptedModel()
        h = await HarnessSession.open(SessionOptions(data_root=tmp_path), model_client_factory=lambda: client)
        calls = []

        def failed():
            calls.append(1)
            raise OSError("stop write")

        monkeypatch.setattr(h.journal, "record_stopped", failed)
        primary = RuntimeError("user code")
        with pytest.raises(RuntimeError) as caught:
            async with h:
                raise primary
        assert caught.value is primary and primary.cleanup_report["state"] == "unknown"
        with pytest.raises(OSError, match="stop write"):
            await h.close()
        assert calls == [1] and client.closed == 1

    asyncio.run(run())


def test_reject_scope_escape_before_client_creation(tmp_path):
    import os
    import subprocess

    root = tmp_path / "private"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "agents"
    if os.name == "nt":
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(outside)],
                       capture_output=True, check=True)
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(ValueError, match="scope"):
            asyncio.run(HarnessSession.open(SessionOptions(data_root=root),
                                            model_client_factory=lambda: pytest.fail("created")))
        assert not list(outside.iterdir())
    finally:
        link.rmdir() if os.name == "nt" else link.unlink()


def test_unavailable_client_and_provider_plugin_cannot_enable_fallback(tmp_path):
    with pytest.raises(TypeError, match="streaming client"):
        asyncio.run(HarnessSession.open(SessionOptions(data_root=tmp_path), model_client_factory=object))
    plugin = tmp_path / "provider"
    plugin.mkdir()
    (plugin / "forge-plugin.json").write_text(json.dumps({"api_version": 1, "id": "extra"}))
    (plugin / "plugin.py").write_text(
        "def activate(ctx, config):\n    ctx.register_provider('other', lambda: None)\n")
    opts = SessionOptions(data_root=tmp_path / "private", agent=AgentDefinition(
        plugins=(PluginSpec(str(plugin), trusted=True),)))
    with pytest.raises(ValueError, match="host model registry") as caught:
        asyncio.run(HarnessSession.open(opts, model_client_factory=lambda: pytest.fail("created")))
    assert caught.value.plugin_cleanup["state"] == "clean"


def test_async_factory_is_not_a_streaming_client(tmp_path):
    async def unsupported():
        return ScriptedModel()

    with pytest.raises(TypeError, match="synchronous"):
        asyncio.run(HarnessSession.open(SessionOptions(tmp_path), model_client_factory=unsupported))


@pytest.mark.parametrize("mode", ["incomplete", "invalid", "failed", "after-terminal"])
def test_unsafe_tool_response_does_not_execute(tmp_path, mode):
    plugin = tmp_path / "p"
    plugin.mkdir()
    (plugin / "forge-plugin.json").write_text('{"id":"look","api_version":1}')
    (plugin / "plugin.py").write_text("""
def activate(ctx, config):
    calls = []
    ctx.register_service('calls', calls)
    ctx.register_tool('lookup', 'read', {'type':'object'}, lambda args: calls.append(args) or 'unexpected')
""")
    options = SessionOptions(data_root=tmp_path / "data", agent=AgentDefinition(plugins=(PluginSpec(str(plugin), trusted=True),)))

    class Partial:
        async def stream(self, **kwargs):
            from forge_core.runtime.state import ModelUsageUpdate, TokenUsage
            yield ModelUsageUpdate(TokenUsage(1, 2))
            yield ModelToolCallCompleted(ToolCall(0, "c", "lookup", [] if mode == "invalid" else {}))
            if mode != "incomplete":
                yield ModelResponseCompleted("failed" if mode == "failed" else "tool_use")
            if mode == "after-terminal":
                yield ModelTextDelta("late")

    async def run():
        async with await HarnessSession.open(options, model_client_factory=Partial) as h:
            result = await h.run("lookup")
            assert result.status == "failed" and not h.service("calls")
            assert "tool_started" not in [row["type"] for row in journal_events(h.journal.path)]
    asyncio.run(run())


def test_explicit_provider_plugin_is_local_to_the_session(tmp_path):
    from forge_core.models import ProviderConfig, ProviderError
    plugin = tmp_path / "p"
    plugin.mkdir()
    (plugin / "forge-plugin.json").write_text('{"id":"local","api_version":1}')
    (plugin / "plugin.py").write_text("""
from forge_core.events import ModelTextDelta, ModelResponseCompleted
class Demo:
    async def stream(self, **kwargs):
        yield ModelTextDelta('private')
        yield ModelResponseCompleted('end_turn')
def activate(ctx, config):
    ctx.register_provider('local', lambda config, **kwargs: Demo())
""")
    options = SessionOptions(data_root=tmp_path / "private", agent=AgentDefinition(plugins=(PluginSpec(str(plugin), trusted=True),)))
    config = ProviderConfig("local", "x", "fixture", "https://offline.invalid")

    async def run():
        from forge_core.models import ModelGateway
        async with await HarnessSession.open(options, provider_config=config) as h:
            assert isinstance(h.conversation.client, ModelGateway)
            assert (await h.run("hi")).text == "private"
        async with await HarnessSession.open(options, provider_config=config, model_client_factory=ScriptedModel) as h:
            assert (await h.run("hi")).text == "ok"
        with pytest.raises(ProviderError, match="not registered"):
            await HarnessSession.open(SessionOptions(data_root=tmp_path / "other"), provider_config=config)
    asyncio.run(run())


def test_model_transition_commits_once_and_reopens_without_replaying(tmp_path):
    async def run():
        opts = SessionOptions(data_root=tmp_path)
        first, alternate, rejected = ScriptedModel(), ScriptedModel(), ScriptedModel()
        alternate.model = 'other'
        rejected.context_window = 32
        async with await HarnessSession.open(opts, model_client_factory=lambda: first) as h:
            await h.run('initial')
            old = h.journal.path.read_bytes()
            with pytest.raises(ValueError):
                await h.set_model(model_client_factory=lambda: rejected)
            assert rejected.closed == 1 and h.conversation.client is first
            assert old == h.journal.path.read_bytes()
            assert (await h.set_model(model_client_factory=lambda: alternate))['model'] == 'other'
            assert alternate.calls == 0
            await h.run('next')
            assert alternate.calls == 1 and first.calls == 1
            sid = h.session_id
        assert first.closed == alternate.closed == 1
        latest = ScriptedModel()
        latest.model = 'other'
        async with await HarnessSession.open(opts, model_client_factory=lambda: latest,
                                             resume_identifier=sid) as restored:
            assert latest.calls == 0 and len(restored.conversation.messages) == 4
            assert sum(r['type'] == 'model_selected' for r in journal_events(restored.journal.path)) == 1
    asyncio.run(run())


def test_public_journal_accounting_is_read_only(tmp_path):
    from forge_core.sessions.trajectory import request_accounting
    async def run():
        async with await HarnessSession.open(SessionOptions(data_root=tmp_path),
                                             model_client_factory=ScriptedModel) as h:
            await h.run('first')
            path = h.journal.path
        data = path.read_bytes()
        report = request_accounting(path)
        assert report['observed_requests'] == 1
        assert not report['usage_complete']
        assert report['reported_usage'] is None
        assert len(journal_events(path, kinds={'user_message'})) == 1
        assert request_accounting(path) == report and path.read_bytes() == data
    asyncio.run(run())


def test_agent_configuration_roundtrip_and_invalid_capabilities():
    from forge_core.agents import AgentDefinition, PluginSpec
    agent = AgentDefinition(tools=('agenda',), plugins=(PluginSpec('calendar', requires=('base',)),))
    assert AgentDefinition.from_dict(agent.as_dict()) == agent
    for params in ({'tools': ('agenda', 'agenda')}, {'plugins': ('x',)}, {'features': ('unsupported',)}):
        with pytest.raises(ValueError):
            AgentDefinition(**params)
