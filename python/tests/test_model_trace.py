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
