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


@pytest.mark.parametrize("case", ["denied", "missing", "allowed", "failed", "cancelled", "replaced", "abort"])
def test_actual_executor_does_not_retry_or_release_before_settlement(case):
    from forge_core.runtime.executor import ToolExecutor, ExecutionOutcome
    from forge_core.runtime.ports import EffectLease, RegistryEffects

    log = []
    registry, call = fixture(log)

    class Traced(RegistryEffects):
        async def reserve(self, approved):
            log.append("reserve")
            return EffectLease(approved, lambda: log.append("release"))

        async def observe(self, lease, result):
            log.append("observe")
            return await super().observe(lease, result)

    class Journal:
        def record_tool_started(self, *args, **kwargs):
            log.append("started")

        def record_tool_completed(self, *args, **kwargs):
            log.append(kwargs["status"])

    async def settle(result):
        log.append("settle")
        if case == "failed":
            raise RuntimeError("broken")
        if case == "cancelled":
            raise asyncio.CancelledError
        return result

    async def run():
        executor = ToolExecutor(registry, SessionPolicy() if case == "denied" else policy(),
                                handlers={} if case == "missing" else {"read_only": Traced(registry)},
                                session_journal=Journal())
        prepared = await executor.prepare(call, result_transformer=settle)
        if isinstance(prepared, ExecutionOutcome):
            return prepared
        if case == "replaced":
            registry.unregister(call.name)
            registry.register(fixture(log)[0].implementation(call.name))
        dispatched = await executor.dispatch(prepared)
        if case == "abort":
            return dispatched.context.run(dispatched.abort)
        return await executor.finish(dispatched)

    outcome = asyncio.run(run())
    if case in ("denied", "missing", "replaced"):
        assert log == ["rejected"] and not outcome.result.success
    elif case == "abort":
        assert log == ["reserve", "started", "execute", "cancelled", "release"]
    else:
        status = {"failed": "indeterminate", "cancelled": "cancelled"}.get(case, "executed")
        assert log == ["reserve", "started", "execute", "observe", "settle", status, "release"]


def test_refill_before_ordered_settlement_and_drain_on_close():
    from contextlib import aclosing
    from forge_core.runtime.executor import ToolExecutor
    from forge_core.runtime.state import ToolExecutionReady
    from forge_core.runtime.tool_batch import schedule_calls

    async def run(close):
        started, ready, settled = [], [], {}
        release_first = asyncio.Event()

        async def callback(args):
            n = args["n"]
            started.append(n)
            if n == 0:
                await release_first.wait()
            elif n == 2:
                release_first.set()
            return str(n)

        tool = PluginTool("orders", "verify", "", {"type": "object"}, callback, "read_only",
                          concurrency_safe=True, capability_mapper=lambda *_: "orders.read")
        executor = ToolExecutor(ToolRegistry([tool]), policy())
        calls = [ToolCall(i, str(i), "verify", {"n": i}) for i in range(3)]
        async with aclosing(schedule_calls(calls, executor, executor.prepare, limit=2, completed=settled)) as stream:
            async for item in stream:
                if isinstance(item, ToolExecutionReady):
                    ready.append(item.tool_call.index)
                    if close:
                        break
        assert ready[0] == 1
        assert list(settled) == ["0", "1", "2"]
        if close:
            assert started == [0, 1] and settled["0"].record.status == "cancelled"
            assert settled["1"].result.success
            assert settled["2"].result.error.code == "not_executed_after_interruption"
        else:
            assert started == [0, 1, 2] and all(x.result.success for x in settled.values())

    for close in (False, True):
        asyncio.run(asyncio.wait_for(run(close), 5))
