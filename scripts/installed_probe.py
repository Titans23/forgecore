"""Run with the isolated interpreter. This script never imports checkout modules."""
import asyncio
from contextlib import aclosing
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import sys
from zipfile import ZipFile


def inventory(wheel, version):
    if util.find_spec("forge") is not None:
        raise ValueError("Unexpected application package in standalone environment")
    dist = metadata.distribution("forge-core")
    if dist.version != version or not Path(dist.locate_file("")).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError("Wrong distribution or installation path")
    with ZipFile(wheel) as archive:
        for entry in archive.namelist():
            if not entry.startswith("forge_core/") or entry.endswith("/"):
                continue
            path = Path(dist.locate_file(entry))
            if not path.is_file() or path.read_bytes() != archive.read(entry):
                raise ValueError(f"Installed file missing or changed: {entry}")
    return Path(dist.locate_file("forge_core")).resolve()


class Script:
    provider = 'local'
    model = 'demo'

    def __init__(self, mode):
        self.mode = mode
        self.calls = self.closed = self.streams = 0
        self.waiting = asyncio.Event()

    async def stream(self, messages, tools, system):
        from forge_core.runtime.state import ModelTextDelta, ModelResponseCompleted, ModelToolCallCompleted, ToolCall
        self.calls += 1
        try:
            if self.mode == "wait":
                self.waiting.set()
                await asyncio.Event().wait()
            if self.mode == "calendar":
                if self.calls == 1:
                    yield ModelToolCallCompleted(ToolCall(0, "lookup", "agenda", {"day": "mon"}))
                    yield ModelResponseCompleted("tool_use")
                    return
                result = messages[-1]["content"][0]
                assert result["tool_use_id"] == "lookup" and json.loads(result["content"])["content"] == "lunch"
            if self.mode == "square":
                if self.calls == 1:
                    assert [tool["name"] for tool in tools] == ["square"]
                    yield ModelToolCallCompleted(ToolCall(0, "calc", "square", {"n": 7}))
                    yield ModelResponseCompleted("tool_use")
                    return
                result = messages[-1]["content"][0]
                assert result["tool_use_id"] == "calc" and json.loads(result["content"])["content"] == "49"
            yield ModelTextDelta("49" if self.mode == "square" else "ok")
            yield ModelResponseCompleted("end_turn")
        finally:
            self.streams += 1

    async def aclose(self):
        self.closed += 1


def personal_strategy(request):
    """Example of a non-coding, credential-free host policy."""
    from forge_core.models import ModelPlan, ModelTarget
    if request.role != "assistant" or "local" in request.forbidden:
        raise ValueError("Unsupported assignment")
    return ModelPlan((ModelTarget("local", "demo", request.selected),), request.requirements, max_retries=0)


async def exercise():
    from forge_core.agents import AgentDefinition, PluginSpec
    from forge_core.api import HarnessSession, SessionOptions
    from forge_core.events import event_bundle
    from forge_core.events.model import ModelTextDelta as Delta
    from forge_core.events.conversation import TurnCompleted as Terminal
    from forge_core.models import Binding, ModelCapabilities, ModelGateway, ModelRequest, Requirements
    from forge_core.runtime.state import ModelTextDelta, TurnCompleted
    from forge_core.runtime.agent_loop import Conversation
    from forge_core.sessions.trajectory import journal_events, journal_to_openai, journal_to_atif, request_accounting
    assert Delta is ModelTextDelta and Terminal is TurnCompleted
    assert event_bundle()["events"]["context.prepared"]["payload_schema"] == "event.context.prepared"
    direct = Conversation(Script("chat"))
    try:
        end, = [e.result async for e in direct.stream("hello") if isinstance(e, TurnCompleted)]
        assert end.text == "ok" and end.completion_report.verification_status == "unverified"
    finally:
        await direct.runtime_close()
    root = Path.cwd()
    plugin = root / "calculator"
    plugin.mkdir()
    (plugin / "forge-plugin.json").write_text('{"id":"calculator","api_version":1}')
    (plugin / "plugin.py").write_text(
        'def activate(ctx, config):\n'
        '    def square(args):\n'
        '        with (ctx.data_dir / "calls").open("a") as out: out.write("1")\n'
        '        return str(args["n"] ** 2)\n'
        '    ctx.register_tool("square", "square", {"type":"object", "properties":{"n":{"type":"integer"}},'
        ' "required":["n"]}, square)\n')
    data = root / "data"
    schedule = root / "schedule"
    schedule.mkdir()
    (schedule / "forge-plugin.json").write_text('{"id":"schedule","api_version":1}')
    (schedule / "plugin.py").write_text(
        'def activate(ctx, config):\n'
        '    meetings = {"mon": "lunch"}\n'
        '    def lookup(args): return meetings.pop(args["day"])\n'
        '    ctx.register_tool("agenda", "agenda", {"type":"object","properties":{"day":{"type":"string"}},'
        ' "required":["day"]}, lookup)\n')
    opts = SessionOptions(data_root=data, agent=AgentDefinition(
        name="personal", plugins=(PluginSpec(str(schedule), trusted=True),)))
    plan = personal_strategy(ModelRequest("assistant", requirements=Requirements(tools=True)))
    calendar, replacement = Script("calendar"), Script("chat")
    replacement.model = "next"
    grants = {plan.candidates[0]: Binding(lambda: calendar, ModelCapabilities())}
    async with await HarnessSession.open(opts, model_client_factory=lambda: ModelGateway(plan, grants)) as handle:
        assert (await handle.run("lookup")).text == "ok"
        assert (await handle.set_model(model_client_factory=lambda: replacement))["model"] == "next"
        assert (await handle.run("confirm")).text == "ok"
        personal = handle.journal.path
    assert calendar.calls == 2 and replacement.calls == 1 and calendar.closed == replacement.closed == 1
    fresh = Script("chat")
    fresh.model = "next"
    async with await HarnessSession.open(opts, model_client_factory=lambda: fresh,
                                         resume_identifier=handle.session_id) as reopened:
        assert len(reopened.conversation.messages) == 6
    usage = request_accounting(personal)
    assert usage["observed_requests"] == 3 and usage["observed_tool_calls"] == 1
    assert fresh.calls == 0 and fresh.closed == 1
    assert len(list(journal_events(personal, kinds={"model_selected"}))) == 1
    for mode in ("chat", "square", "early", "wait"):
        agent = AgentDefinition(plugins=(PluginSpec(str(plugin), trusted=True),)) if mode == "square" else AgentDefinition()
        opts = SessionOptions(data_root=data, agent=agent)
        model = Script(mode)
        plan = personal_strategy(ModelRequest("assistant", requirements=Requirements(tools=mode == "square")))
        grants = {plan.candidates[0]: Binding(lambda: model, ModelCapabilities())}
        async with await HarnessSession.open(opts, model_client_factory=lambda: ModelGateway(plan, grants)) as handle:
            assert handle.backend is None
            if mode == "early":
                async with aclosing(handle.stream("stop")) as stream:
                    async for event in stream:
                        if isinstance(event, ModelTextDelta):
                            break
            elif mode == "wait":
                task = asyncio.create_task(handle.run("wait"))
                await asyncio.wait_for(model.waiting.wait(), 5)
                assert handle.cancel()
                await asyncio.gather(task, return_exceptions=True)
                assert task.cancelled()
            else:
                answer = await handle.run(mode)
                assert answer.text == ("49" if mode == "square" else "ok")
        await handle.close()
        assert model.calls == model.streams == (2 if mode == "square" else 1) and model.closed == 1
        path = handle.journal.path
        kinds = [r["type"] for r in journal_events(path)]
        assert kinds.count("turn_cancelled") == int(mode in ("early", "wait"))
        if mode in ("chat", "square"):
            resumed = Script("chat")
            async with await HarnessSession.open(opts, model_client_factory=lambda: resumed,
                                                 resume_identifier=handle.session_id) as reopened:
                assert len(reopened.conversation.messages) == (2 if mode == "chat" else 4)
            assert resumed.calls == 0 and resumed.closed == 1
        if mode == "square":
            assert kinds.count("tool_completed") == kinds.count("tool_result_message") == 1
            before = path.read_bytes()
            assert len(journal_to_openai(path)) == 2 and journal_to_atif(path)["steps"]
            assert path.read_bytes() == before and (data / "plugins/calculator/calls").read_text() == "1"


if __name__ == "__main__":
    wheel = Path(sys.argv[1])
    package = inventory(wheel, sys.argv[2])
    asyncio.run(exercise())
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] == "forge_core":
            assert Path(module.__file__).resolve().is_relative_to(package), name
    for name in ("forge", "typer", "yaml", "anthropic", "openai", "httpx"):
        assert util.find_spec(name) is None, name
    print(json.dumps({"standalone": "passed", "package": str(package), "model_requests": 2,
                      "tool_calls": 1, "result": "49", "resumed": True, "cancelled": True,
                      "early_close": True, "calendar_switch": True, "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                      "installed": sorted(d.name + "==" + d.version for d in metadata.distributions())}))
