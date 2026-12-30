"""Selection and replay for a queue admitted before the first user turn."""
import asyncio
from datetime import datetime, timedelta, timezone
from itertools import count

import pytest

from forge_core.api import HarnessSession, SessionOptions
from forge_core.events import ModelResponseCompleted, ModelTextDelta
from forge_core.sessions import store as storage
from forge_core.sessions.errors import SessionNotFoundError
from forge_core.sessions.trajectory import journal_events


class Offline:
    model = "offline"

    def __init__(self):
        self.calls = 0

    async def stream(self, **kwargs):
        self.calls += 1
        yield ModelTextDelta("ok")
        yield ModelResponseCompleted("end_turn")


@pytest.fixture
def start(tmp_path, monkeypatch):
    # Deterministic ordering, including on a coarse system clock.
    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ticks = count()
    monkeypatch.setattr(storage, "now_iso", lambda: (epoch + timedelta(seconds=next(ticks))).isoformat())
    options = SessionOptions(data_root=tmp_path)

    def open_session(model=Offline, **kw):
        return HarnessSession.open(options, model_client_factory=model, **kw)
    return open_session


@pytest.mark.parametrize("older", [False, True], ids=["alone", "after-history"])
@pytest.mark.parametrize("follow_up", [False, True], ids=["steering", "follow-up"])
@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
def test_latest_includes_unconsumed_first_input(start, older, follow_up, deferred):
    async def run():
        if older:
            async with await start() as previous:
                await previous.run("old conversation")
        async with await start(defer_new_session=deferred) as queued:
            expected = queued.session_id
            item = queued.queue_input("lookup order", follow_up=follow_up)
            assert not queued.journal.deferred
            store = queued.conversation.session_store
            path = queued.journal.path
        # Check that the queue is durable even before automatic selection.
        before = store.load(expected)
        assert not before.messages and [x["id"] for x in before.pending_inputs] == [item]
        assert store.list()[0].session_id == expected
        client = Offline()
        async with await start(lambda: client, continue_session=True, defer_new_session=deferred) as resumed:
            assert resumed.session_id == expected
            assert resumed.pending_inputs == list(before.pending_inputs)
            assert resumed.pending_inputs[0]["mode"] == ("follow_up" if follow_up else "steering")
            assert client.calls == 0
            assert (await resumed.run_next()).text == "ok"
            assert client.calls == 1 and not resumed.pending_inputs
        async with await start(resume_identifier=expected) as check:
            assert not check.pending_inputs
            with pytest.raises(ValueError, match="No queued input"):
                await check.run_next()
        consumed = [row for row in journal_events(path)
                    if row["type"] == "user_message" and row["payload"].get("input_id") == item]
        assert len(consumed) == 1
    asyncio.run(run())


@pytest.mark.parametrize("discard", [False, True], ids=["empty", "discarded"])
def test_latest_skips_no_remaining_work(start, discard):
    async def run():
        async with await start() as older:
            await older.run("keep")
        async with await start() as blank:
            if discard:
                identity = blank.queue_input("drop")
                assert blank.conversation.inbox.discard(identity)
        async with await start(continue_session=True) as resumed:
            assert resumed.session_id == older.session_id
        async with await start(resume_identifier=blank.session_id) as named:
            assert named.session_id == blank.session_id and not named.pending_inputs
    asyncio.run(run())


def test_latest_does_not_create_a_conversation_from_empty(start):
    async def run():
        async with await start():
            pass
        with pytest.raises(SessionNotFoundError):
            async with await start(continue_session=True):
                pytest.fail("an empty session must not be resumed automatically")
    asyncio.run(run())


def test_explicit_id_and_fifo_before_first_turn(start):
    async def run():
        async with await start() as new:
            first = new.queue_input("one", follow_up=True)
            second = new.queue_input("two", follow_up=True)
        async with await start(resume_identifier=new.session_id) as same:
            assert [x["id"] for x in same.pending_inputs] == [first, second]
            await same.run_next()
        async with await start(resume_identifier=new.session_id) as last:
            assert [x["id"] for x in last.pending_inputs] == [second]
    asyncio.run(run())
