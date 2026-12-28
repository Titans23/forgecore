"""Journal failures before and after the first log write have different outcomes."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from forge_core.sessions.locking import exclusive_append
from forge_core.sessions.store import (
    DEFAULT_INLINE_PAYLOAD_BYTES, SessionCorruptError, SessionError, SessionJournal, SessionStore,
)
from forge_core.storage_paths import private_storage_path


LARGE = 'x' * (DEFAULT_INLINE_PAYLOAD_BYTES + 1)


@pytest.fixture
def store(tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    return SessionStore(project, data_root=tmp_path / 'data')


def put(journal, text=LARGE):
    return journal.append('user_message', {'message': {'role': 'user', 'content': text}})


def head(journal):
    return journal.sequence, journal.parent_uuid


@contextmanager
def fail_replace(journal):
    replace = os.replace
    hits = []

    def full(src, dst, *args, **kwargs):
        if Path(dst).parent.samefile(journal.artifact_directory):
            hits.append(dst)
            raise OSError(errno.ENOSPC, 'artifact replace')
        return replace(src, dst, *args, **kwargs)

    with patch.object(os, 'replace', full):
        yield
    assert len(hits) == 1


@contextmanager
def fail_log_sync(journal, *, at=1):
    sync = os.fsync
    calls = []

    def fail(fd):
        if journal.path.exists() and os.path.samestat(os.fstat(fd), journal.path.stat()):
            calls.append(fd)
            if len(calls) == at:
                raise OSError(errno.EIO, 'log sync')
        return sync(fd)

    with patch.object(os, 'fsync', fail):
        yield
    assert len(calls) == at


def assert_frozen(journal):
    saved = journal.path.read_bytes()
    for operation in (journal.record_resumed, journal.commit):
        with pytest.raises(SessionError, match='(?i)reopen'):
            operation()
    assert journal.path.read_bytes() == saved


def test_artifact_replace_failure_preserves_head(store):
    journal = store.create(model='offline')
    confirmed = head(journal)
    saved = journal.path.read_bytes()
    with journal.capture_appends() as captured, fail_replace(journal):
        with pytest.raises(OSError) as exc:
            put(journal)
    assert exc.value.errno == errno.ENOSPC
    assert head(journal) == confirmed
    assert journal.path.read_bytes() == saved and captured == []
    assert not list(journal.artifact_directory.iterdir())
    assert put(journal, 'new action')['sequence'] == 2
    assert [m['content'] for m in store.load(journal.session_id).messages] == ['new action']


def test_failed_log_sync_blocks_same_writer(store):
    journal = store.create(model='offline')
    confirmed = head(journal)
    with journal.capture_appends() as captured, fail_log_sync(journal):
        with pytest.raises((OSError, SessionError)) as exc:
            put(journal, 'visible')
    assert getattr(exc.value.__cause__ or exc.value, 'errno', None) == errno.EIO
    assert head(journal) == confirmed and captured == []
    assert_frozen(journal)
    state, reader = store.open(journal.session_id)
    assert state.info.sequence == reader.sequence == 2
    assert [m['content'] for m in state.messages] == ['visible']


@contextmanager
def fail_file_operation(journal, operation, *, artifact=False):
    """Fail one operation on the actual file object. All other I/O goes through."""
    original = Path.open
    hits = []

    def open_file(path, mode='r', *args, **kwargs):
        file = original(path, mode, *args, **kwargs)
        if artifact:
            target = path.parent == private_storage_path(journal.artifact_directory) and path.suffix == '.tmp'
        else:
            target = path == private_storage_path(journal.path) and 'a' in mode
        if not target:
            return file
        method = 'write' if operation in ('short', 'interrupt') else operation
        real = getattr(file, method)

        def fail(*args, **kwargs):
            setattr(file, method, real)
            hits.append(operation)
            if operation in ('short', 'interrupt'):
                written = real(args[0][:5])
                if operation == 'short':
                    return written
            if operation == 'close':
                real()
            raise BlockingIOError(errno.EAGAIN, 'file operation')

        setattr(file, method, fail)
        return file

    with patch.object(Path, 'open', open_file):
        yield
    assert hits == [operation]


@pytest.mark.parametrize('operation', ['interrupt', 'short', 'flush', 'close'])
def test_log_io_failure_never_becomes_lock_contention(store, operation):
    journal = store.create(model='offline')
    confirmed = head(journal)
    with journal.capture_appends() as captured, fail_file_operation(journal, operation):
        with pytest.raises((SessionError, OSError)) as exc:
            put(journal, 'new')
    assert 'another process' not in str(exc.value)
    assert (exc.value.__cause__ or exc.value).errno == (errno.EIO if operation == 'short' else errno.EAGAIN)
    assert head(journal) == confirmed and not captured
    assert_frozen(journal)


def test_temporary_write_failure_cleans_only_own_file(store):
    journal = store.create(model='offline')
    confirmed = head(journal)
    journal.artifact_directory.mkdir(parents=True)
    unrelated = journal.artifact_directory / 'unrelated.json.tmp'
    unrelated.write_bytes(b'keep')
    with fail_file_operation(journal, 'interrupt', artifact=True):
        with pytest.raises(BlockingIOError) as exc:
            put(journal)
    assert exc.value.errno == errno.EAGAIN
    assert head(journal) == confirmed
    assert list(journal.artifact_directory.iterdir()) == [unrelated]
    assert unrelated.read_bytes() == b'keep'
    assert put(journal, 'new')['sequence'] == 2


def test_artifact_fsync_failure_precedes_log_reference(store, monkeypatch):
    journal = store.create(model='offline')
    saved, confirmed = journal.path.read_bytes(), head(journal)
    sync = os.fsync
    hits = []

    def fail(fd):
        if any(os.path.samestat(os.fstat(fd), p.stat()) for p in journal.artifact_directory.glob('*.tmp')):
            hits.append(fd)
            raise OSError(errno.EIO, 'temporary file sync')
        sync(fd)

    with monkeypatch.context() as fault, journal.capture_appends() as captured:
        fault.setattr(os, 'fsync', fail)
        with pytest.raises(OSError) as exc:
            put(journal)
    assert len(hits) == 1 and exc.value.errno == errno.EIO
    assert journal.path.read_bytes() == saved and head(journal) == confirmed and not captured
    assert not list(journal.artifact_directory.iterdir())
    assert put(journal, 'next')['sequence'] == 2


def test_serialization_failure_does_not_advance_writer(store):
    journal = store.create(model='offline')
    confirmed = head(journal)
    circular = []
    circular.append(circular)
    with journal.capture_appends() as captured, pytest.raises(ValueError, match='Circular'):
        journal.append('invalid', {'cycle': circular})
    assert not captured and head(journal) == confirmed
    assert put(journal, 'ok')['parent_uuid'] == confirmed[1]


@pytest.mark.parametrize('unknown', [False, True])
def test_deferred_commit_confirms_only_the_successful_prefix(store, unknown):
    journal = store.create(model='offline', deferred=True)
    put(journal, 'second' if unknown else LARGE)
    fault = fail_log_sync(journal, at=2) if unknown else fail_replace(journal)
    with journal.capture_appends() as captured:
        with fault, pytest.raises((SessionError, OSError)) as exc:
            journal.commit()
        assert (exc.value.__cause__ or exc.value).errno == (errno.EIO if unknown else errno.ENOSPC)
        assert [item['type'] for item in captured] == ['session_started']
        assert head(journal) == (1, captured[0]['uuid'])
        assert journal.deferred and len(journal._pending) == 1
        if unknown:
            assert_frozen(journal)
            assert len(captured) == 1
        else:
            journal.commit()
            assert not journal.deferred
            assert [item['sequence'] for item in captured] == [1, 2]
    assert [row['type'] for row in store._read_records(journal.path)] == ['session_started', 'user_message']


@pytest.mark.parametrize('unknown', [False, True])
def test_failed_turn_start_keeps_previous_turn_and_tool_ids(store, unknown):
    journal = store.create(model='offline')
    journal.record_turn_started('first', None)
    journal.record_tool_started('one', 'lookup', {})
    journal.record_tool_completed('one', 'lookup', True)
    confirmed, turn = head(journal), journal.turn_id
    fault = fail_log_sync(journal) if unknown else fail_replace(journal)
    with fault, pytest.raises((SessionError, OSError)):
        journal.record_turn_started('next' if unknown else LARGE, None)
    assert head(journal) == confirmed and journal.turn_id == turn
    assert journal._tool_started_ids == journal._tool_completed_ids == {'one'}
    if unknown:
        with pytest.raises(SessionError, match='(?i)reopen'):
            journal.record_tool_started('one', 'lookup', {})
        with pytest.raises(SessionError, match='(?i)reopen'):
            journal.record_tool_completed('one', 'lookup', True)
        assert_frozen(journal)
    else:
        journal.record_tool_started('one', 'lookup', {})
        journal.record_tool_completed('one', 'lookup', True)
        assert head(journal) == confirmed
        journal.record_turn_started('independent', None)
        assert journal.turn_id != turn


def test_deferred_turn_state_follows_only_confirmed_events(store):
    journal = store.create(model='offline', deferred=True)
    journal.record_turn_started(LARGE, None)
    for _ in range(2):
        journal.record_tool_started('one', 'lookup', {})
        journal.record_tool_completed('one', 'lookup', True)
    with fail_replace(journal), pytest.raises(OSError):
        journal.commit()
    assert journal.sequence == 1 and not journal.turn_id
    assert not journal._tool_started_ids and not journal._tool_completed_ids
    journal.commit()
    rows = store._read_records(journal.path)
    assert [r['type'] for r in rows] == ['session_started', 'turn_started', 'tool_started', 'tool_completed']
    assert not rows[0]['turn_id'] and journal.turn_id
    assert {r['turn_id'] for r in rows[1:]} == {journal.turn_id}
    assert journal._tool_started_ids == journal._tool_completed_ids == {'one'}


def test_large_message_sync_order_and_round_trip(store, monkeypatch):
    journal = store.create(model='offline', deferred=True)
    events = []
    sync, replace = os.fsync, os.replace
    directory = journal.artifact_directory

    def observe_sync(fd):
        info = os.fstat(fd)
        sync(fd)
        paths = {
            'log': journal.path, 'sessions': journal.path.parent,
            'artifacts': directory.parent, 'result directory': directory,
        }
        for label, path in paths.items():
            if path.exists() and os.path.samestat(info, path.stat()):
                events.append(label)
                return
        if directory.is_dir() and any(os.path.samestat(info, p.stat()) for p in directory.glob('*.tmp')):
            assert info.st_size > len(LARGE)
            events.append('temporary result')

    def observe_replace(src, dst, *args, **kwargs):
        replace(src, dst, *args, **kwargs)
        if Path(dst).parent.samefile(directory):
            events.append('replace')

    monkeypatch.setattr(os, 'fsync', observe_sync)
    monkeypatch.setattr(os, 'replace', observe_replace)
    journal.commit()
    created = events.copy()
    events.clear()
    with journal.capture_appends() as captured:
        result = put(journal)
    print('create:', created, 'large append:', events)
    assert captured == [result] and 'payload_ref' in result
    state, fresh = store.open(journal.session_id)
    assert state.messages == ({'role': 'user', 'content': LARGE},)
    assert head(fresh) == head(journal)
    if os.name == 'nt':
        assert events == ['temporary result', 'replace', 'log']
    else:
        assert created.index('log') < created.index('sessions')
        assert 'sessions' in events and 'artifacts' in events
        assert events.index('temporary result') < events.index('replace') < events.index('result directory')
        assert events[-1] == 'log'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX directory fsync')
@pytest.mark.parametrize('stage', ['new-parent', 'after-replace', 'after-log'])
def test_directory_sync_errors_are_not_ignored(store, monkeypatch, stage):
    journal = store.create(model='offline', deferred=stage == 'after-log')
    directory = journal.artifact_directory
    target = {'new-parent': directory.parent, 'after-replace': directory,
              'after-log': journal.path.parent}[stage]
    confirmed = head(journal)
    hits = []
    sync = os.fsync

    def fail(fd):
        if target.exists() and os.path.samestat(os.fstat(fd), target.stat()):
            hits.append(target)
            raise OSError(errno.EIO, 'directory sync')
        sync(fd)

    with monkeypatch.context() as fault, journal.capture_appends() as captured:
        fault.setattr(os, 'fsync', fail)
        with pytest.raises((OSError, SessionError)) as exc:
            if stage == 'after-log':
                journal.commit()
            else:
                put(journal)
    assert hits == [target]
    assert (exc.value.__cause__ or exc.value).errno == errno.EIO
    assert head(journal) == confirmed and not captured
    if stage == 'after-log':
        assert_frozen(journal)
    else:
        assert b'payload_ref' not in journal.path.read_bytes()
        if stage == 'after-replace':
            assert len(list(directory.glob('*.json'))) == 1
        assert put(journal, 'independent')['sequence'] == 2


def messages(state):
    return [message['content'] for message in state.messages]


@contextmanager
def insert_b_after_read(journal):
    """Pause after the real read, without holding a write lock or faking any records."""
    read = SessionStore._read_records
    inserted = []

    def interleave(path):
        records = read(path)
        if path == journal.path and not inserted:
            assert records[-1]['sequence'] == 2
            event = pool.submit(put, journal, 'B').result(timeout=5)
            assert event['sequence'] == 3
            inserted.append(path.read_bytes())
        return records

    with ThreadPoolExecutor(max_workers=1) as pool:
        with patch.object(SessionStore, '_read_records', staticmethod(interleave)):
            yield inserted
    assert len(inserted) == 1 and journal.sequence == 3


def test_open_keeps_state_and_head_together(store):
    original = store.create(model='offline')
    a = put(original, 'A')
    with insert_b_after_read(original) as inserted:
        state, writer = store.open(original.session_id)

    assert state.info.sequence == writer.sequence
    if writer.sequence == 2:
        assert messages(state) == ['A']
        assert writer.parent_uuid == a['uuid']
        with pytest.raises(SessionError, match='Session changed'):
            writer.record_resumed()
        assert original.path.read_bytes() == inserted[0]
    else:
        assert writer.sequence == 3 and messages(state) == ['A', 'B']
        assert writer.parent_uuid == original.parent_uuid
        writer.record_resumed()
        assert store._read_records(original.path)[-1]['parent_uuid'] == original.parent_uuid
    reopened, current = store.open(original.session_id)
    assert messages(reopened) == ['A', 'B']
    assert reopened.info.sequence == current.sequence


def test_append_after_open_rejects_stale_writer(store):
    original = store.create(model='offline')
    put(original, 'A')
    _, stale = store.open(original.session_id)
    put(original, 'B')
    saved = original.path.read_bytes()
    with pytest.raises(SessionError, match='Session changed'):
        stale.record_resumed()
    assert original.path.read_bytes() == saved


def test_open_by_id_reads_log_once(store, monkeypatch):
    journal = store.create(model='offline')
    put(journal, 'A')
    reads = []
    original_open = Path.open

    def count_reads(path, mode='r', *args, **kwargs):
        if 'r' in mode and private_storage_path(path) == private_storage_path(journal.path):
            reads.append(mode)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', count_reads)
    with patch.object(SessionStore, '_read_records', wraps=SessionStore._read_records) as parse:
        store.open(journal.session_id)
    assert len(reads) == 1
    parse.assert_called_once_with(journal.path)


def test_legacy_snapshot_stays_read_only(store):
    journal = store.create(model='offline')
    put(journal, 'A')
    records = store._read_records(journal.path)
    legacy = b''.join(json.dumps(dict(row, schema_version=1)).encode() + b'\n' for row in records)
    journal.path.write_bytes(legacy)
    state, writer = store.open(journal.session_id)
    assert messages(state) == ['A'] and writer.read_only
    with pytest.raises(SessionError, match='read-only'):
        writer.record_resumed()
    assert journal.path.read_bytes() == legacy


def test_tool_id_deduplication_is_local_to_the_last_turn(store):
    journal = store.create(model='offline')
    journal.record_turn_started('first', None)
    journal.record_tool_started('same', 'lookup', {})
    journal.record_tool_completed('same', 'lookup', True)
    journal.record_turn_started('second', None)
    _, writer = store.open(journal.session_id)
    assert writer.turn_id == journal.turn_id
    writer.record_tool_started('same', 'lookup', {})
    writer.record_tool_completed('same', 'lookup', True)
    assert writer.sequence == journal.sequence + 2
    _, reopened = store.open(journal.session_id)
    reopened.record_tool_started('same', 'lookup', {})
    reopened.record_tool_completed('same', 'lookup', True)
    assert reopened.sequence == writer.sequence


@pytest.mark.parametrize('side_last', [False, True])
def test_only_the_selected_branch_supplies_writer_state(store, tmp_path, side_last):
    main = store.create(model='offline')
    main.record_turn_started('shared', None)
    prefix = main.path.read_bytes()
    side_path = tmp_path / 'side.jsonl'
    side_path.write_bytes(prefix)
    side = SessionJournal(side_path, project_root=store.project_root, session_id=main.session_id,
                          sequence=main.sequence, parent_uuid=main.parent_uuid)
    side.record_tool_started('side-only', 'lookup', {})
    side.record_tool_completed('side-only', 'lookup', True)
    if side_last:
        side.record_turn_started('other', None)

    put(main, 'A')
    main.record_tool_started('main-only', 'lookup', {})
    main.record_tool_completed('main-only', 'lookup', True)
    put(main, 'B')
    # Both branches descend from the same turn. The longer one wins in either file order.
    left = main.path.read_bytes()[len(prefix):]
    right = side_path.read_bytes()[len(prefix):]
    saved = prefix + (left + right if side_last else right + left)
    main.path.write_bytes(saved)

    state, writer = store.open(main.session_id)
    assert messages(state) == ['A', 'B']
    assert writer.sequence == state.info.sequence == main.sequence
    assert writer.parent_uuid == main.parent_uuid
    assert writer.turn_id == main.turn_id
    if side_last:
        with pytest.raises(SessionError, match='Session changed'):
            writer.record_resumed()
        assert main.path.read_bytes() == saved
    else:
        writer.record_tool_started('main-only', 'lookup', {})
        writer.record_tool_completed('main-only', 'lookup', True)
        assert writer.sequence == main.sequence
        writer.record_tool_started('side-only', 'lookup', {})
        writer.record_tool_completed('side-only', 'lookup', True)
        assert writer.sequence == main.sequence + 2


def test_partial_tail_can_be_read_but_not_extended(store):
    journal = store.create(model='offline')
    put(journal, 'A')
    saved = journal.path.read_bytes() + b'{"sequence":'
    journal.path.write_bytes(saved)
    state, writer = store.open(journal.session_id)
    assert messages(state) == ['A']
    assert state.info.sequence == writer.sequence == 2
    with pytest.raises(SessionError, match='Cannot validate session append head'):
        writer.record_resumed()
    assert journal.path.read_bytes() == saved


def test_corrupt_middle_fails_without_rewriting(store):
    journal = store.create(model='offline')
    put(journal, 'A')
    put(journal, 'B')
    first, _, last = journal.path.read_bytes().splitlines(keepends=True)
    saved = first + b'{broken\n' + last
    journal.path.write_bytes(saved)
    with pytest.raises(SessionCorruptError, match='Invalid JSON'):
        store.open(journal.session_id)
    assert journal.path.read_bytes() == saved



def test_competing_process_cannot_cross_lock_or_extend_stale_head(store, tmp_path):
    journal = store.create(model='offline')
    put(journal, 'A')
    original = journal.path.read_bytes()
    program = """
from pathlib import Path
import sys
from forge_core.sessions.store import SessionStore, SessionError
store = SessionStore(Path(sys.argv[1]), data_root=Path(sys.argv[2]))
state, journal = store.open(sys.argv[3])
assert state.info.sequence == journal.sequence == 2
try:
    journal.record_user_message({'role': 'user', 'content': 'B'}, None)
except SessionError as exc:
    if sys.argv[4] != 'busy' or 'another process' not in str(exc):
        raise
    print('blocked')
else:
    print('committed')
"""
    def compete(expected):
        return subprocess.run([sys.executable, '-I', '-B', '-c', program, str(store.project_root),
                               str(store.data_root), journal.session_id, expected],
                              capture_output=True, text=True, timeout=30, cwd=tmp_path, check=True).stdout.strip()

    with exclusive_append(journal.path):
        assert compete('busy') == 'blocked'
        assert original == journal.path.read_bytes()
    assert compete('ready') == 'committed'
    committed = journal.path.read_bytes()
    with pytest.raises(SessionError, match='Session changed'):
        journal.record_resumed()
    assert journal.path.read_bytes() == committed and messages(store.load(journal.session_id)) == ['A', 'B']
