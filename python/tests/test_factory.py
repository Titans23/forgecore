"""Model and plugin ownership, recovery and isolation at composition time."""
import asyncio
import os

import pytest

from forge_core.agents import AgentDefinition
from forge_core.plugins import PluginHost, PluginContext, PluginTool
from forge_core.runtime.factory import open_runtime
from forge_core.runtime.ports import RuntimeParts
from forge_core.runtime.state import ModelTextDelta, ModelResponseCompleted
from forge_core.sessions.errors import SessionError
from forge_core.sessions.store import SessionStore
from forge_core.tools.registry import ToolRegistry


class Model:
    model = "offline"
    provider = "first"

    def __init__(self):
        self.closed = 0

    async def stream(self, **kwargs):
        yield ModelTextDelta("ok")
        yield ModelResponseCompleted("end_turn")

    async def aclose(self):
        self.closed += 1


def test_create_resume_defer_and_fork_in_two_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FORGE_MODEL", raising=False)
    (tmp_path / ".env").write_text("FORGE_MODEL=must-not-load")
    created = []

    def factory():
        created.append(Model())
        return created[-1]

    async def run():
        scope = tmp_path / "logical"
        data = tmp_path / "private"
        async def start(root=data, **kwargs):
            return await open_runtime(scope, data_root=root, model_client_factory=factory, **kwargs)

        chat, journal, state = await start(defer_new_session=True)
        assert journal.deferred and not journal.path.exists() and state is None
        assert chat.backend is None and chat.registry.names == ()
        assert not scope.exists() and not (tmp_path / ".forge").exists()
        assert "FORGE_MODEL" not in os.environ
        journal.commit()
        journal.record_user_message({"role": "user", "content": "hello"}, None)
        journal.record_assistant_message({"role": "assistant", "content": "hi", "provider_state": {"opaque": "x"}})
        queued = chat.queue_input("later")
        await chat.runtime_close()
        with pytest.raises(SessionError):
            await start(tmp_path / "different", resume_identifier=journal.session_id)
        with pytest.raises(ValueError, match="fork_session"):
            await start(model_override="another")
        assert len(created) == 1
        chat, reopened, restored = await start(resume_identifier=journal.session_id)
        assert chat.inbox.pending[0]["id"] == queued
        assert len(chat.messages) == len(restored.messages) == 2
        assert reopened.session_id == journal.session_id
        await chat.runtime_close()
        chat, branch, _ = await start(continue_session=True, fork_session=True)
        assert branch.session_id != journal.session_id and len(chat.messages) == 2
        assert not chat.inbox.pending
        await chat.runtime_close()
        assert len(created) == 3 and all(c.closed == 1 for c in created)

    asyncio.run(run())


def test_incompatible_resume_requires_explicit_conversion(tmp_path):
    scope, root = tmp_path / "logical", tmp_path / "private"
    store = SessionStore(scope, data_root=root)
    source = store.create(model="old", provider="old")
    source.record_user_message({"role": "user", "content": "hi"}, None)
    source.record_assistant_message({"role": "assistant", "content": "ok", "provider_state": {"secret": "local"}})
    before = source.path.read_bytes()

    async def run():
        for fork in (False, True):
            client = Model()
            with pytest.raises(ValueError, match="provider|conversion"):
                await open_runtime(scope, data_root=root, model_client_factory=lambda: client,
                                   resume_identifier=source.session_id, fork_session=fork)
            assert client.closed == 1
        def convert(history):
            return [{k: msg[k] for k in ("content", "role")} for msg in history]
        chat, journal, state = await open_runtime(scope, data_root=root, model_client_factory=Model,
            resume_identifier=source.session_id, fork_session=True, convert_history=convert)
        assert journal.path != source.path and state.info.provider == "first"
        assert len(chat.messages) == 2 and "provider_state" not in chat.messages[1]
        await chat.runtime_close()
        assert source.path.read_bytes() == before

    asyncio.run(run())


@pytest.mark.parametrize("fault", ["model", "collision", "missing", "unknown"])
def test_assembly_failures_keep_primary_error_and_dispose_once(tmp_path, fault):
    model, closed, calls = Model(), [], []
    host = PluginHost(data_root=tmp_path)
    context = PluginContext(host, "orders")
    context.effect(lambda: closed.append(True))
    context.register_tool("lookup", "", {"type": "object"}, lambda _: "ok")
    problem = LookupError("factory stopped")

    def factory():
        calls.append(True)
        if fault == "model":
            raise problem
        return model

    class Duplicate:
        def assemble(self, scope, state, journal, client):
            tool = PluginTool("other", "lookup", "", {"type": "object"}, lambda _: "ok", "read_only")
            return RuntimeParts(ToolRegistry([tool]))

    with pytest.raises((LookupError, ValueError, SessionError)) as caught:
        asyncio.run(open_runtime(tmp_path / "scope", data_root=tmp_path / "data",
            plugin_host=host, model_client_factory=factory,
            agent=AgentDefinition(tools=("missing",)) if fault == "unknown" else AgentDefinition(),
            composition=Duplicate() if fault == "collision" else None,
            resume_identifier="missing" if fault == "missing" else None))
    if fault == "model":
        assert caught.value is problem
    assert len(calls) == int(fault != "missing")
    assert model.closed == int(fault in {"collision", "unknown"})
    assert closed == [True] and not host.tools
