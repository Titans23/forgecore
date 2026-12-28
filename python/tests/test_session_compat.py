"""A fixed synthetic v2 chain with a real external payload and reused call ID."""

from hashlib import sha256
import json
from pathlib import Path

import pytest


@pytest.fixture
def sample():
    return json.loads((Path(__file__).parent / "fixtures/journal-v2.json").read_bytes())


def test_fixture_retains_parent_edges_tool_pair_and_pending_id(sample):
    rows = sample["records"]
    assert len(rows) == 17 and all(row["schema_version"] == 2 for row in rows)
    assert len({row["session_id"] for row in rows}) == 1
    assert [row["sequence"] for row in rows] == list(range(1, len(rows) + 1))
    assert [row["parent_uuid"] for row in rows] == [None, *(row["uuid"] for row in rows[:-1])]
    first, second = [row["turn_id"] for row in rows if row["type"] == "turn_started"]
    assert first != second
    assert [(row["turn_id"], row["type"]) for row in rows if row.get("tool_call_id") == "same"] == [
        (first, "tool_started"), (second, "tool_requested"),
        (second, "tool_started"), (second, "tool_completed"),
    ]
    ref, = [row["payload_ref"] for row in rows if "payload_ref" in row]
    assert sha256(sample["artifact_utf8"].encode()).hexdigest() == ref["sha256"]
    assert rows[-1]["payload"]["id"] == sample["pending_id"]


@pytest.fixture
def populated(tmp_path, sample):
    from forge_core.sessions.store import SessionStore

    store = SessionStore(tmp_path / "scope", data_root=tmp_path / "data")
    store.directory.mkdir(parents=True)
    rows = sample["records"]
    rows[0]["payload"].update(cwd=str(store.project_root), project_key=store.project_key)
    path = store.directory / (rows[0]["session_id"] + ".jsonl")
    path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    ref, = [row["payload_ref"] for row in rows if "payload_ref" in row]
    artifact = path.parent / ref["path"]
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(sample["artifact_utf8"].encode())
    return store, path, artifact


def test_reopen_old_external_record_and_branch(populated, sample):
    store, path, artifact = populated
    before = path.read_bytes(), artifact.read_bytes()
    state, writer = store.open(path.stem)
    assert state.info.sequence == writer.sequence == len(sample["records"])
    assert writer.parent_uuid == sample["records"][-1]["uuid"]
    assert [item["role"] for item in state.messages] == ["user", "assistant", "user"]
    assert state.messages[0]["content"] == "查单"
    assert state.pending_inputs[0]["id"] == sample["pending_id"]
    stale, = state.indeterminate_tools
    assert stale["turn_id"] == sample["records"][1]["turn_id"]
    assert stale["tool_call_id"] == "same" and stale["resolution_required"]
    assert writer._tool_completed_ids == {"same"}
    branch = store.fork(state, task=None, model="offline", messages=list(state.messages))
    assert store.load(branch.session_id).messages == state.messages
    assert store.transcript(branch.session_id)[0] == store.transcript(path.stem)[0]
    assert before == (path.read_bytes(), artifact.read_bytes())


@pytest.mark.parametrize("case", ["missing", "tamper", "escape", "shadow", "wrong-session"])
def test_reject_corrupt_tool_result(populated, sample, case):
    from forge_core.sessions.errors import SessionCorruptError

    store, path, artifact = populated
    if case == "missing":
        artifact.unlink()
    elif case == "tamper":
        artifact.write_bytes(b"{}")
    else:
        rows = sample["records"]
        row, = [record for record in rows if "payload_ref" in record]
        if case == "escape":
            (path.parent.parent / "outside.json").write_bytes(artifact.read_bytes())
            row["payload_ref"]["path"] = "../outside.json"
        elif case == "shadow":
            row["payload"] = {"success": True}
        else:
            row["session_id"] = "session-" + "f" * 24
        path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    before = path.read_bytes()
    with pytest.raises(SessionCorruptError):
        store.open(path.stem)
    assert path.read_bytes() == before


def test_identifiers_and_storage_key_are_stable(tmp_path):
    from datetime import datetime
    from uuid import UUID
    from forge_core.identifiers import encoded, new_id, utc_now
    from forge_core.sessions.store import project_storage_key

    assert UUID(new_id("evt").removeprefix("evt-")).version == 4
    assert datetime.fromisoformat(utc_now()).utcoffset().total_seconds() == 0
    assert encoded({"b": 1, "a": "中文"}) == '{"a":"中文","b":1}'
    assert project_storage_key(tmp_path) == project_storage_key(tmp_path / "sub" / "..")
    assert project_storage_key(tmp_path) != project_storage_key(tmp_path / "other")


def test_explicit_private_location_and_writer_identity(tmp_path, monkeypatch):
    from forge_core import __version__
    from forge_core.sessions.store import SessionStore

    scope = tmp_path / "project"
    monkeypatch.setenv("FORGE_DATA_DIR", str(scope / "hidden"))
    with pytest.raises(TypeError):
        SessionStore(scope)
    with pytest.raises(ValueError, match="outside"):
        SessionStore(scope, data_root=scope / "storage")
    store = SessionStore(scope, data_root=tmp_path / "private")
    journal = store.create(model="offline")
    journal.record_resumed()
    for row in store._read_records(journal.path):
        assert row["payload"]["writer"] == "forge-core"
        assert row["payload"]["forge_core_version"] == __version__
        assert "forge_version" not in row["payload"]


def test_tool_results_do_not_pair_with_a_cancelled_turn(tmp_path):
    from forge_core.sessions.store import SessionStore

    store = SessionStore(tmp_path / "scope", data_root=tmp_path / "data")
    journal = store.create(model="offline")
    journal.record_turn_started("first", None)
    journal.record_assistant_message({"role": "assistant", "content": [
        {"type": "tool_use", "id": "call", "name": "lookup", "input": {}}]})
    journal.record_turn_cancelled("cancelled")
    journal.record_turn_started("second", None)
    journal.record_tool_result_message({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "call", "content": "invalid"}]}, None)
    assert store.load(journal.session_id).messages == ()


def test_input_queue_is_restored_once_and_cancel_keeps_pending(tmp_path):
    from forge_core.sessions.inbox import SessionInbox
    from forge_core.sessions.store import SessionStore

    store = SessionStore(tmp_path / "scope", data_root=tmp_path / "data")
    journal = store.create(model="fixture", deferred=True)
    inbox = SessionInbox(lambda: journal)
    queued = inbox.queue("later")
    discarded = inbox.queue("discard", follow_up=True)
    assert inbox.discard(discarded)
    inbox.defer_steering()
    journal.record_turn_cancelled()
    state, writer = store.open(journal.session_id)
    resumed = SessionInbox(lambda: writer)
    resumed.restore(state.pending_inputs)
    assert resumed.peek("follow_up")["id"] == queued and len(resumed.pending) == 1
    writer.record_user_message({"role": "user", "content": "later"}, None, input_id=queued)
    resumed.consumed(queued)
    assert not resumed.pending and not store.load(journal.session_id).pending_inputs


@pytest.mark.parametrize("corruption", ["broken-parent", "duplicate-result", "wrong-turn"])
def test_invalid_chain_or_tool_pair_cannot_become_complete(populated, sample, corruption):
    from forge_core.sessions.errors import SessionCorruptError

    store, path, _ = populated
    rows = sample["records"][:12]
    if corruption == "broken-parent":
        rows[-1]["parent_uuid"] = "not-present"
    elif corruption == "duplicate-result":
        blocks = rows[-1]["payload"]["message"]["content"]
        blocks.append(dict(blocks[0]))
    else:
        rows[-1]["payload"]["turn_id"] = rows[1]["turn_id"]
    path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    with pytest.raises(SessionCorruptError):
        store.open(path.stem)
