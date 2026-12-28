import asyncio

import pytest

from forge_core.models import ModelClient
from forge_core.runtime import state
from forge_core.runtime.model_observation import ObservedModelClient, request_observer
from forge_core.runtime.request_snapshot import RequestSnapshot
from forge_core.runtime.startup import ModelStartup
from forge_core.runtime.turn_state import TurnState


@pytest.mark.parametrize("mode", ["complete", "disconnect", "arguments", "cancel"])
def test_observer_freezes_input_and_never_replays(mode):
    messages = [{"role": "user", "content": "order 42"}]
    tools = [{"name": "lookup"}]
    events = []

    def sink(kind, payload):
        events.append((kind, payload))
        if kind == "model_input_snapshot":
            messages[0]["content"] = "changed"
            tools.clear()

    class Client:
        api_key = "must-never-appear"
        calls = 0

        async def stream(self, **kwargs):
            self.received = kwargs
            self.calls += 1
            if mode == "arguments":
                yield state.ModelToolCallStarted(0, "t", "lookup")
                yield state.ModelToolCallArgumentsDelta(0, '{"id":')
                return
            yield state.ModelTextDelta("ok")
            if mode == "disconnect":
                raise ConnectionError
            if mode == "cancel":
                raise asyncio.CancelledError
            yield state.ModelUsageUpdate(state.TokenUsage(4, 1), usage_is_final=True)
            yield state.ModelResponseCompleted("end_turn")

    client = Client()
    parent = TurnState()
    turn = TurnState(parent=parent, request_event_sink=sink)

    async def consume():
        async for event in ObservedModelClient(client, turn).stream(messages, tools):
            assert not isinstance(event, state.ModelToolCallCompleted)

    if mode in ("disconnect", "cancel"):
        with pytest.raises(ConnectionError if mode == "disconnect" else asyncio.CancelledError):
            asyncio.run(consume())
    else:
        asyncio.run(consume())
    assert ModelClient is state.ModelClient
    assert client.received == dict(messages=[dict(role="user", content="order 42")],
                                   tools=[dict(name="lookup")], system=None)
    snapshot = events[0][1]
    assert RequestSnapshot.restore(snapshot).payload["messages"] == client.received["messages"]
    assert client.api_key not in repr(events)
    with pytest.raises(ValueError, match="digest"):
        RequestSnapshot.restore({**snapshot, "request": {}})
    end, = [data for kind, data in events if kind == "model_request_finished"]
    assert end["response_complete"] is (mode == "complete")
    assert turn.model_calls == parent.model_calls == client.calls == 1
    assert turn.tool_requests == 0 and not turn.execution_records
    if mode == "complete":
        assert parent.usage == state.TokenUsage(4, 1)
    else:
        assert turn.unknown_usage_requests == parent.unknown_usage_requests == 1
        assert end["usage"] is None
    if mode == "arguments":
        assert end["tool_blocks"]["0"]["complete"] is False
    if mode == "cancel":
        assert end["outcome"] == "cancelled"


@pytest.mark.parametrize("late_retry", [False, True])
def test_attempts_share_one_invocation_only_before_output(late_retry):
    events = []
    turn = TurnState(request_event_sink=lambda k, p: events.append((k, p)))

    class Client:
        observes_requests = True

        async def stream(self, **kwargs):
            request_observer.get()()
            if late_retry:
                yield state.ModelTextDelta("already shown")
            yield state.ModelRetryScheduled(2, "server_error", 0)
            request_observer.get()()
            yield state.ModelResponseCompleted("end_turn")

    async def consume():
        return [e async for e in ObservedModelClient(Client(), turn).stream([])]

    if late_retry:
        with pytest.raises(state.ModelProtocolError):
            asyncio.run(consume())
        assert turn.model_calls == 1
        return
    asyncio.run(consume())
    first, second = [p for k, p in events if k == "model_request_started"]
    assert first["invocation_id"] == second["invocation_id"]
    assert first["request_id"] != second["request_id"]
    assert (first["attempt_no"], second["attempt_no"]) == (1, 2)
    assert turn.unknown_usage_requests == turn.model_calls == 2


def test_startup_transfers_or_releases_once():
    class Client:
        closed = 0

        async def aclose(self):
            self.closed += 1

    def factory(fail=False):
        if fail:
            raise RuntimeError("factory")
        return client

    client = Client()
    startup = ModelStartup(factory)
    with pytest.raises(RuntimeError, match="factory"):
        assert startup.create() is startup.create()
        startup.create(fail=True)
    assert asyncio.run(startup.close()) == asyncio.run(startup.close()) == []
    assert client.closed == 1
    owner = ModelStartup(factory)
    session_client = owner.create()
    owner.release()
    asyncio.run(owner.close())
    assert client.closed == 1
    asyncio.run(session_client.aclose())
    assert client.closed == 2


@pytest.mark.parametrize("mode", ["complete", "cancel", "partial", "reuse"])
def test_read_only_projections_of_verified_journal(mode, tmp_path):
    import json
    from forge_core import __version__
    from forge_core.plugins import PluginTool
    from forge_core.sessions.store import SessionStore
    from forge_core.sessions.trajectory import journal_to_openai, journal_to_atif
    from forge_core.tools.registry import ToolRegistry

    journal = SessionStore(tmp_path / "scope", data_root=tmp_path / "private").create(model="offline")
    journal.inline_payload_bytes = 64
    executions = []

    def lookup(args):
        executions.append(args["order"])
        return "order-" + str(args["order"])

    registry = ToolRegistry([PluginTool("orders", "verify", "", {"type": "object"}, lookup, "read_only")])

    class Client:
        model = "offline"

        async def stream(self, **kwargs):
            if mode == "cancel":
                yield state.ModelTextDelta("Bearer hidden-value")
                raise asyncio.CancelledError
            yield state.ModelToolCallStarted(0, "same", "verify")
            if mode == "partial":
                yield state.ModelToolCallArgumentsDelta(0, '{"order":')
                raise ConnectionError
            yield state.ModelToolCallCompleted(call)
            yield state.ModelResponseCompleted("tool_use")

    async def record():
        nonlocal call
        for number in range(2 if mode == "reuse" else 1):
            call = state.ToolCall(0, "same", "verify", {"order": number, "password": "sensitive-value"})
            journal.record_turn_started("api_key=hidden-value", None)
            turn = TurnState(request_event_sink=journal.append)
            stream = ObservedModelClient(Client(), turn).stream([{"role": "user", "content": "private-order"}])
            try:
                async for _ in stream:
                    pass
            except asyncio.CancelledError:
                journal.append("turn_cancelled", {})
            except ConnectionError:
                journal.append("turn_error", {"reason": "connection lost"})
            else:
                journal.record_tool_started(call.id, call.name, call.arguments)
                result = await registry.execute(call.name, call.arguments)
                journal.record_tool_completed(call.id, call.name, True, result={"content": result.content})
                journal.record_tool_result_message({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": call.id, "content": result.content}]}, None)
                journal.append("turn_completed", {"status": "completed"})

    call = None
    asyncio.run(record())
    path = journal.path
    before = path.read_bytes(), executions.copy()
    rows = journal_to_openai(path, secrets=("private-order",))
    atif = journal_to_atif(path, secrets=("private-order",))
    assert (path.read_bytes(), executions) == before
    assert atif["agent"] == {"name": "ForgeCore", "version": __version__}
    for secret in ("hidden-value", "private-order", "sensitive-value"):
        assert secret not in json.dumps([rows, atif])
    steps = [step for step in atif["steps"] if step["source"] == "agent"]
    assert len(steps) == len(rows) == (2 if mode == "reuse" else 1)
    assert len({row["metadata"]["turn_id"] for row in rows}) == len(rows)
    for i, (row, step) in enumerate(zip(rows, steps, strict=True)):
        meta = row["metadata"]
        assert meta["turn_id"] == step["extra"]["turn_id"]
        assert meta["completeness"]["model_requests"] == len(rows)
        if mode in {"cancel", "partial"}:
            assert not executions and not meta["tool_results"] and "tool_calls" not in step
            assert "incomplete_response" in meta["completeness"]["problems"]
            assert step["extra"]["incomplete"]
            if mode == "partial":
                assert meta["partial_tools"][-1]["partial_json"] == '{"order":'
                assert step["extra"]["partial_tools"]["0"]["partial_json"] == '{"order":'
            else:
                assert meta["status"] == "cancelled"
        else:
            assert meta["completeness"]["responses_complete"] and not step["extra"]["incomplete"]
            assert executions[i] == i
            assert meta["tool_results"][0]["result"]["content"] == f"order-{i}"
            assert json.loads(step["observation"]["results"][0]["content"]) == f"order-{i}"


def test_metadata_recorder_uses_trusted_verification_and_never_enables_debug_by_name(tmp_path):
    from forge_core.observability.recorder import JournalRecorder
    from forge_core.observability.options import ObservationOptions
    from forge_core.sessions.store import SessionStore
    from forge_core.sessions.trajectory import journal_events

    journal = SessionStore(tmp_path / "scope", data_root=tmp_path / "private").create(model="offline")
    journal.observation_options = ObservationOptions(capture_mode="controlled_debug")
    recorder = JournalRecorder(journal)
    call = state.ToolCall(0, "lookup", "verify", {"secret": "hidden-value"})
    with recorder.turn(), recorder.tool(call):
        recorder.tool_started(call)
        assert recorder.capture_debug("test", call.arguments)["state"] == "disabled"
    events = [r["payload"]["event"] for r in journal_events(journal.path) if r["type"] == "observation"]
    assert [e["event_type"] for e in events] == ["tool.started"]
    assert "hidden-value" not in repr(events)
    assert not list(tmp_path.rglob("controlled-debug"))


def test_observed_requests_leave_no_debug_payload_or_zero_bill(tmp_path):
    from forge_core.observability.recorder import JournalRecorder
    from forge_core.sessions.store import SessionStore
    from forge_core.sessions.trajectory import journal_events

    journal = SessionStore(tmp_path / "scope", data_root=tmp_path / "private").create(model="offline")
    recorder = JournalRecorder(journal)
    turn = TurnState(request_event_sink=recorder.record_request)

    class Script:
        async def stream(self, **kwargs):
            yield state.ModelTextDelta("private answer")
            yield state.ModelUsageUpdate(state.TokenUsage(3, 1), usage_is_final=False)
            raise ConnectionError

    async def consume():
        with recorder.turn():
            async for _ in ObservedModelClient(Script(), turn).stream(
                    [{"role": "user", "content": "private message"}]):
                pass

    with pytest.raises(ConnectionError):
        asyncio.run(consume())
    observations = [r["payload"]["event"] for r in journal_events(journal.path) if r["type"] == "observation"]
    assert "private message" not in repr(observations) and "private answer" not in repr(observations)
    end, = [e["attributes"] for e in observations if e["event_type"] == "model.request.failed"]
    assert end["usage_quality"] == "unknown" and end["usage"] is None
    assert not recorder.requests and not recorder.inputs and turn.unknown_usage_requests == 1
