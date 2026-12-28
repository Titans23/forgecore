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
