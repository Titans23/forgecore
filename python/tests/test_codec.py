import subprocess
import sys

import pytest

from forge_core.sessions.codec import NeutralCodec
from forge_core.sessions.errors import SessionError, UnsupportedDomainError


def test_neutral_codec_does_not_promote_or_silently_drop_domain_tasks():
    codec = NeutralCodec()
    assert codec.encode(None) is codec.decode(None) is codec.replay(None, None) is None
    task = {"id": "unrecognized"}
    for call in (lambda: codec.encode(task), lambda: codec.decode(task),
                 lambda: codec.decode({}), lambda: codec.replay(task, None)):
        with pytest.raises(UnsupportedDomainError) as failure:
            call()
        assert isinstance(failure.value, SessionError)


def test_codec_imports_without_application(tmp_path):
    program = """
import sys
class Guard:
    def find_spec(self, name, *args):
        if name.split('.')[0] == 'forge':
            raise AssertionError(name)
sys.meta_path.insert(0, Guard())
from forge_core.sessions.codec import NeutralCodec
assert NeutralCodec().decode(None) is None
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", program], cwd=tmp_path, check=True, timeout=30)


class SampleCodec:
    def encode(self, task):
        return None if task is None else {"label": task}

    def decode(self, payload):
        return None if payload is None else payload["label"]

    def replay(self, current, previous):
        return current


@pytest.mark.parametrize("kind", ["task_state", "checkpoint_created", "conversation_rewound", "turn_started"])
def test_unrecognized_domain_is_preserved_and_read_only(tmp_path, kind):
    from forge_core.sessions.store import SessionJournal, SessionStore

    scope, data = tmp_path / "scope", tmp_path / "data"
    owner = SessionStore(scope, data_root=data, codec=SampleCodec())
    journal = owner.create(model="fixture")
    journal.inline_payload_bytes = 1
    raw = {"label": "private domain"}
    record = journal.append(kind, {"task": raw, "checkpoint_id": "c", "messages": []})
    journal.record_task_state(None)
    original = journal.path.read_bytes()
    reader = SessionStore(scope, data_root=data)
    state, writer = reader.open(journal.session_id)
    assert state.active_task is None and writer.read_only
    assert state.read_only_reason and writer.read_only_reason == state.read_only_reason
    opaque, = state.unsupported_tasks
    assert (opaque.sequence, opaque.event_type, opaque.payload) == (record["sequence"], kind, raw)
    direct = SessionJournal(journal.path, session_id=journal.session_id, project_root=scope,
                            sequence=journal.sequence, parent_uuid=journal.parent_uuid)
    for operation in (writer.record_resumed, writer.commit, direct.record_resumed,
                      lambda: reader.fork(state, task=None, model="fixture", messages=[]),
                      lambda: reader.checkpoint_state(journal.session_id, "c")):
        with pytest.raises(UnsupportedDomainError):
            operation()
    assert journal.path.read_bytes() == original
    assert list(reader.directory.glob("*.jsonl")) == [journal.path]
    assert not owner.open(journal.session_id)[1].read_only


def test_neutral_writer_rejects_domain_before_any_partial_message(tmp_path):
    from forge_core.sessions.store import SessionStore

    store = SessionStore(tmp_path / "scope", data_root=tmp_path / "data")
    writer = store.create(model="offline")
    saved = writer.path.read_bytes()
    with pytest.raises(UnsupportedDomainError):
        writer.record_user_message({"role": "user", "content": "hello"}, {"domain": "unknown"})
    with pytest.raises(UnsupportedDomainError):
        writer.append("task_state", {"task": {}})
    assert writer.path.read_bytes() == saved


def test_minimal_custom_codec_can_replay_and_fork_without_optional_hooks(tmp_path):
    from forge_core.sessions.store import SessionStore
    from forge_core.runtime.state import TokenUsage, TurnResult

    store = SessionStore(tmp_path / "scope", data_root=tmp_path / "data", codec=SampleCodec())
    journal = store.create(model="fixture")
    journal.record_turn_started("hello", "alpha")
    journal.record_turn_completed([], "alpha", TurnResult("ok", TokenUsage(1, 2), changed_paths=("any",)))
    state = store.load(journal.session_id)
    assert state.active_task == "alpha"
    branch = store.fork(state, messages=[], task=state.active_task, model="fixture")
    assert store.load(branch.session_id).active_task == "alpha"
    assert store.history(branch.session_id)[-1]["summary"] == "domain task"
