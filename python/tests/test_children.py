"""Foreground children can inherit authority but cannot widen it."""
import asyncio

import pytest

from forge_core.agents import AgentDefinition, PluginSpec
from forge_core.api import HarnessSession, SessionOptions
from forge_core.runtime.agent_loop import Conversation
from forge_core.runtime.state import ModelTextDelta, ModelUsageUpdate, TokenUsage
from forge_core.runtime.turn_state import TurnState, parent_turn
from forge_core.sessions.trajectory import journal_events


class Child:
    model = "offline"

    def __init__(self, mode="ok"):
        self.mode = mode
        self.closed = 0
        self.started = asyncio.Event()

    async def stream(self, **kwargs):
        self.started.set()
        yield ModelUsageUpdate(TokenUsage(7, 1))
        if self.mode == "wait":
            await asyncio.Event().wait()
        if self.mode == "fail":
            raise LookupError("child failed")
        yield ModelTextDelta("child answer")

    async def aclose(self):
        self.closed += 1
        if self.mode == "cleanup":
            raise OSError("child not clean")


class Parent(Child):
    async def stream(self, **kwargs):
        self.prior = parent_turn.get()
        try:
            result = await self.chat.run_child("subtask", AgentDefinition.core("child"))
            assert result.text == "child answer" and result.usage == TokenUsage(7, 1)
        finally:
            self.reset = parent_turn.get() is self.prior
        yield ModelUsageUpdate(TokenUsage(3, 2))
        yield ModelTextDelta("parent answer")


@pytest.mark.parametrize("mode", ["ok", "wait", "fail", "cleanup"])
def test_owned_children_preserve_usage_and_original_failure(tmp_path, mode):
    async def run():
        main, child = Parent(), Child(mode)
        models = iter([main, child])
        async with await HarnessSession.open(SessionOptions(tmp_path),
                                             model_client_factory=lambda: next(models)) as parent:
            main.chat = parent.conversation
            if mode == "wait":
                turn = asyncio.create_task(parent.run("main"))
                await asyncio.wait_for(child.started.wait(), 5)
                assert parent.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await turn
            elif mode in {"fail", "cleanup"}:
                with pytest.raises(LookupError if mode == "fail" else RuntimeError):
                    await parent.run("main")
            else:
                result = await parent.run("main")
                assert result.usage == TokenUsage(10, 3) and result.model_calls == 2
            assert main.reset and parent_turn.get() is None
            assert child.closed == 1 and main.closed == 0
            kinds = [r["type"] for r in journal_events(parent.journal.path)]
            assert kinds.count("child_session_started") == 1
            assert kinds.count("child_session_finished") == int(mode == "ok")
            assert kinds.count("child_cleanup_unknown") == int(mode == "cleanup")
        assert main.closed == 1

    asyncio.run(asyncio.wait_for(run(), 10))


def test_inactive_missing_factory_and_wider_requests_are_refused_before_open(tmp_path):
    async def run():
        client = Child()
        chat = Conversation(client)
        with pytest.raises(RuntimeError, match="active"):
            await chat.run_child("hi", AgentDefinition())
        chat._running, chat.turn_state = True, TurnState()
        with pytest.raises(RuntimeError, match="factory"):
            await chat.run_child("hi", AgentDefinition())
        chat._running = False
        await chat.runtime_close()

        class Guard(Child):
            async def stream(self, **kwargs):
                delegate = self.chat.run_child
                for definition in (AgentDefinition(), AgentDefinition(tools=("write",)),
                                   AgentDefinition(tools=(), role_models={"worker": "other"}),
                                   AgentDefinition(tools=(), plugins=(PluginSpec("missing", trusted=True),))):
                    with pytest.raises(ValueError):
                        await delegate("untrusted", definition)
                with pytest.raises(ValueError):
                    await delegate("unknown role", AgentDefinition(tools=()), role="admin")
                yield ModelTextDelta("safe")
                yield ModelUsageUpdate(TokenUsage(1, 1))

        calls = []
        guard = Guard()
        opts = SessionOptions(tmp_path, agent=AgentDefinition(tools=()))
        async with await HarnessSession.open(opts,
                model_client_factory=lambda: calls.append(True) or guard) as session:
            guard.chat = session.conversation
            assert (await session.run("go")).text == "safe"
        assert calls == [True]

    asyncio.run(run())


def test_shared_client_is_borrowed_and_parallel_parents_do_not_share_usage(tmp_path):
    class Shared(Child):
        async def stream(self, messages, **kwargs):
            if messages[-1]["content"] == "main":
                result = await self.chat.run_child("subtask", AgentDefinition.core("child"))
                assert self.closed == 0 and result.usage == TokenUsage(self.amount, 1)
                yield ModelUsageUpdate(TokenUsage(1, 1))
            else:
                await asyncio.sleep(0)
                yield ModelUsageUpdate(TokenUsage(self.amount, 1))
            yield ModelTextDelta("ok")

    async def entry(amount):
        client = Shared()
        client.amount = amount
        async with await HarnessSession.open(SessionOptions(tmp_path / str(amount)),
                                             model_client_factory=lambda: client) as parent:
            client.chat = parent.conversation
            result = await parent.run("main")
            assert result.model_calls == 2 and result.usage == TokenUsage(amount + 1, 2)
        assert client.closed == 1

    async def run():
        await asyncio.gather(entry(3), entry(8))

    asyncio.run(run())


def test_changed_plugin_config_cannot_reactivate_even_a_trusted_plugin(tmp_path):
    import json
    from forge_core.runtime.children import child_request

    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "forge-plugin.json").write_text(json.dumps({"api_version": 1, "id": "probe"}))
    (plugin / "plugin.py").write_text("""
def activate(ctx, config):
    with (ctx.data_dir / "activated").open("a") as stream:
        stream.write("1")
""")
    spec = PluginSpec(str(plugin), trusted=True, config={"scope": "orders"})
    changed = PluginSpec(str(plugin), trusted=True, config={"scope": "other"})

    async def run():
        options = SessionOptions(tmp_path, agent=AgentDefinition(plugins=(spec,)))
        async with await HarnessSession.open(options, model_client_factory=Child) as parent:
            with pytest.raises(ValueError, match="plugins"):
                child_request(parent.conversation, AgentDefinition(plugins=(changed,)), "worker")
        assert (tmp_path / "plugins/probe/activated").read_text() == "1"

    asyncio.run(run())
