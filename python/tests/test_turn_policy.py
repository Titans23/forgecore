"""Turn-scoped policy and standalone conversation behavior."""
import asyncio

from forge_core.runtime.ports import TurnContext
from forge_core.runtime.policy import NeutralPolicy
from forge_core.runtime.turn_state import TurnState


def test_plain_chat_finishes_without_claiming_verification():
    async def run():
        subject = NeutralPolicy()
        first = TurnContext(TurnState(goal="hi"), [])
        policy = subject.for_turn(first)
        async with policy.enter(first):
            assert (await policy.enrich(first)).checkpoint_id is None
            decision = await policy.assess(first)
            assert decision.status == "completed"
            final = await policy.complete(first, decision.status, decision.reason, decision.reasons)
            assert final.report.verification_status == "unverified"
            assert final.report.acceptance_status == "not_configured"
            policy.delivery_repair_reasons.add(("gap",))
        second = subject.for_turn(TurnContext(TurnState(goal="next"), []))
        assert not second.delivery_repair_reasons and second.state is not first.state

    asyncio.run(run())


def test_host_checks_run_and_failure_is_not_an_acceptance():
    async def broken():
        raise ValueError

    ctx = TurnContext(TurnState(), [])
    policy = NeutralPolicy({"required": lambda: ["missing"], "broken": broken}).for_turn(ctx)
    decision = asyncio.run(policy.assess(ctx))
    assert decision.status == "partial"
    assert decision.reasons == ("required: missing", "broken: check failed (ValueError)")


def test_terminal_is_durable_before_publication_and_close_is_owned_once(tmp_path):
    from forge_core.runtime.agent_loop import Conversation
    from forge_core.runtime.state import ModelTextDelta, ModelUsageUpdate, TokenUsage, TurnCompleted
    from forge_core.runtime.turn_state import parent_turn
    from forge_core.sessions.store import SessionStore
    from forge_core.sessions.trajectory import journal_events

    class Model:
        closed = 0

        async def stream(self, **kwargs):
            yield ModelTextDelta("ok")
            yield ModelUsageUpdate(TokenUsage(4, 2))

        async def aclose(self):
            self.closed += 1

    async def run():
        model = Model()
        journal = SessionStore(tmp_path / "scope", data_root=tmp_path / "private").create(model="test")
        chat = Conversation(model, session_journal=journal)
        parent = TurnState()
        token = parent_turn.set(parent)
        try:
            item = chat.queue_input("hi")
            terminals = []
            async for event in chat.stream("hi", input_id=item):
                if isinstance(event, TurnCompleted):
                    terminals.append(event.result)
                    records = journal_events(journal.path)
                    assert sum(row["type"] == "turn_completed" for row in records) == 1
                    assert not chat.inbox.pending
            assert len(terminals) == 1 and terminals[0].text == "ok"
            assert terminals[0].usage == parent.usage == TokenUsage(4, 2)
            assert parent.model_calls == 1
        finally:
            parent_turn.reset(token)
            await asyncio.gather(chat.runtime_close(), chat.runtime_close())
        assert model.closed == 1

    asyncio.run(run())


def test_elapsed_caller_deadline_and_operation_timeout_are_distinct():
    import pytest
    from forge_core.runtime.agent_loop import Conversation
    from forge_core.runtime.state import TurnCompleted

    class Model:
        calls = 0

        async def stream(self, **kwargs):
            self.calls += 1
            raise TimeoutError("operation")
            yield

    async def run():
        model = Model()
        chat = Conversation(model, caller_deadline=0)
        try:
            end, = [e.result async for e in chat.stream("hi") if isinstance(e, TurnCompleted)]
            assert model.calls == 0 and end.stop_reason == "caller_deadline_exceeded"
            chat.caller_deadline = asyncio.get_running_loop().time() + 30
            with pytest.raises(TimeoutError, match="operation"):
                async for _ in chat.stream("next"):
                    pass
            assert model.calls == 1
        finally:
            await chat.runtime_close()

    asyncio.run(run())


def test_standalone_stream_exits_in_clean_interpreter(tmp_path):
    import subprocess
    import sys

    program = r'''"""Exercise all four stream exits without importing the application."""
import asyncio
from contextlib import aclosing
from pathlib import Path
import sys


class BlockHost:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {"forge", "openai", "anthropic", "httpx", "harbor", "typer", "yaml", "mcp"}:
            raise AssertionError(fullname)


sys.meta_path.insert(0, BlockHost())
from forge_core.permissions.policy import PermissionRule, SessionPolicy
from forge_core.plugins import PluginTool
from forge_core.runtime.agent_loop import Conversation
from forge_core.runtime.state import (ModelTextDelta, ModelResponseCompleted, ModelToolCallCompleted,
                                      ToolCall, ToolExecutionCompleted, TurnCompleted)
from forge_core.sessions.store import SessionStore
from forge_core.sessions.trajectory import journal_events
from forge_core.tools.registry import ToolRegistry


async def exercise(mode):
    calls = []
    started = asyncio.Event()
    store = SessionStore(Path("logical"), data_root=Path("private") / mode)
    journal = store.create(model="offline")

    class Script:
        requests = closed = streams_closed = 0

        async def stream(self, messages, tools, system):
            self.requests += 1
            try:
                if mode == "cancel":
                    started.set()
                    await asyncio.Event().wait()
                if mode in ("lookup", "close"):
                    if self.requests == 1:
                        yield ModelToolCallCompleted(ToolCall(0, "order-1", "verify", {"id": 42}))
                        yield ModelResponseCompleted("tool_use")
                        return
                    assert messages[-2]["content"][0]["id"] == "order-1"
                    assert messages[-1]["content"][0]["tool_use_id"] == "order-1"
                    assert "WAITING" in str(messages[-1])
                yield ModelTextDelta("ok")
                yield ModelResponseCompleted("end_turn")
            finally:
                self.streams_closed += 1

        async def aclose(self):
            self.closed += 1

    registry = None
    if mode in ("lookup", "close"):
        registry = ToolRegistry([PluginTool("orders", "verify", "lookup", {"type": "object"},
            lambda args: calls.append(args) or "WAITING", "read_only",
            capability_mapper=lambda *_: "orders.read")])
    client = Script()
    policy = SessionPolicy(capabilities=["orders.read"], rules=[PermissionRule("allow", "orders.read")])
    chat = Conversation(client, registry=registry, permission_manager=policy, session_journal=journal)
    terminal = []

    async def consume():
        async with aclosing(chat.stream("check")) as stream:
            async for event in stream:
                if mode == "close" and isinstance(event, ToolExecutionCompleted):
                    break
                if isinstance(event, TurnCompleted):
                    terminal.append(event.result)

    try:
        if mode == "cancel":
            task = asyncio.create_task(consume())
            await asyncio.wait_for(started.wait(), 3)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError("cancellation suppressed")
        else:
            await consume()
    finally:
        await chat.runtime_close()
        await chat.runtime_close()

    assert client.closed == 1
    assert client.requests == client.streams_closed == (2 if mode == "lookup" else 1)
    records = journal_events(journal.path)
    kinds = [r["type"] for r in records]
    assert len(terminal) == kinds.count("turn_completed") == int(mode in ("lookup", "chat"))
    assert kinds.count("turn_cancelled") == int(mode in ("cancel", "close"))
    if terminal:
        assert terminal[0].text == "ok" and terminal[0].status == "completed"
        assert not terminal[0].verification_history
    if registry:
        assert calls == [{"id": 42}]
        assert kinds.count("tool_started") == kinds.count("tool_completed") == kinds.count("tool_result_message") == 1
        result, = [r["payload"]["message"] for r in records if r["type"] == "tool_result_message"]
        assert result["content"][0]["tool_use_id"] == "order-1"
        assert "WAITING" in str(result)


async def main():
    for mode in ("chat", "lookup", "cancel", "close"):
        await asyncio.wait_for(exercise(mode), 10)
    assert not any(m == "forge" or m.startswith("forge.") for m in sys.modules)
    assert not Path(".forge").exists()


asyncio.run(main())
'''
    result = subprocess.run([sys.executable, "-I", "-B", "-c", program], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_async_policy_entry_owns_session_and_sees_goal_before_waiting():
    from contextlib import asynccontextmanager
    import pytest
    from forge_core.runtime.agent_loop import Conversation
    from forge_core.runtime.state import ModelTextDelta, ModelResponseCompleted

    async def run():
        entered = asyncio.Event()
        goals = []

        class Paused(NeutralPolicy):
            @asynccontextmanager
            async def enter(self, ctx):
                goals.append(ctx.state.goal)
                if len(goals) == 1:
                    entered.set()
                    await asyncio.Event().wait()
                yield

        class Client:
            async def stream(self, **kwargs):
                yield ModelTextDelta("ok")
                yield ModelResponseCompleted("end_turn")

        chat = Conversation(Client(), turn_policy=Paused())

        async def consume(prompt):
            return [event async for event in chat.stream(prompt)]

        first = asyncio.create_task(consume("first"))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            with pytest.raises(RuntimeError, match="running"):
                await consume("overlap")
        finally:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        try:
            assert (await consume("next"))[-1].result.text == "ok"
            assert goals == ["first", "next"]
        finally:
            await chat.runtime_close()

    asyncio.run(run())
