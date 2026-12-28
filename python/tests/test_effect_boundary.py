"""Effects are routed by the registered capability, after authorization."""
import asyncio

import pytest

from forge_core.permissions.policy import PermissionDecision, PermissionRequest, PermissionRule, SessionPolicy
from forge_core.plugins import PluginTool
from forge_core.runtime.state import ToolCall
from forge_core.tools.registry import ToolRegistry


def fixture(log, effect="read_only"):
    tool = PluginTool("orders", "verify", "look up", {"type": "object"},
                      lambda args: log.append("execute") or "WAITING", effect,
                      capability_mapper=lambda owner, effect: "orders.read")
    return ToolRegistry([tool]), ToolCall(0, "one", "verify", {"order": 1})


def policy():
    return SessionPolicy(capabilities={"orders.read"},
                         rules=[PermissionRule("allow", "orders.read", "*", scope="session")])


def test_no_implicit_grant_or_handler():
    from forge_core.runtime.ports import ApprovedCall, EffectPlan, RegistryEffects, select_effect

    registry, call = fixture([], "process")
    request = PermissionRequest(call.name, "orders.read", "low")
    plan = EffectPlan(call, call, request)
    with pytest.raises(ValueError):
        ApprovedCall(plan, "process", PermissionDecision("deny", request, "no", "test"))
    assert select_effect(registry, call, {"read_only": RegistryEffects(registry)}) is None
    assert registry.result_kind(call.name) == "ordinary"


@pytest.mark.parametrize("fail", [True, False])
def test_lease_with_cross_task_settlement(fail):
    from forge_core.runtime.ports import ApprovedCall, EffectLease, RegistryEffects

    log = []
    registry, call = fixture(log)

    class Fake(RegistryEffects):
        async def reserve(self, approved):
            log.append("reserve")
            return EffectLease(approved, lambda: log.append("release"))

        async def observe(self, lease, result):
            log.append("observe")
            return await super().observe(lease, result)

    async def run():
        handler = Fake(registry)
        plan = handler.plan(call, "read_only")
        approved = ApprovedCall(plan, "read_only", await policy().authorize(plan.request))
        lease = await asyncio.create_task(handler.reserve(approved))
        try:
            result = await handler.execute(lease)
            assert (await handler.observe(lease, result)).result.content == "WAITING"
            log.append("settle")
            if fail:
                raise RuntimeError("settlement")
        finally:
            lease.release()
            lease.release()
    if fail:
        with pytest.raises(RuntimeError, match="settlement"):
            asyncio.run(run())
    else:
        asyncio.run(run())
    assert log == ["reserve", "execute", "observe", "settle", "release"]
