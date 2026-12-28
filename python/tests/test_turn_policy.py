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
