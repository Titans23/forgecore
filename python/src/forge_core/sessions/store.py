'''Crash-tolerant append-only session persistence for scoped conversations.'''

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import errno
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from forge_core import __version__
from forge_core.events.conversation import TurnResult, VerificationEvidence
from forge_core.storage_paths import private_storage_path
from .codec import DomainCodec, NeutralCodec, UnsupportedTask
from .errors import (
    SessionCorruptError, SessionError, SessionNotFoundError,
    SessionWriteUncertainError, UnsupportedDomainError,
)
from .locking import exclusive_append


TASK_EVENTS = frozenset({'task_state', 'turn_started', 'checkpoint_created', 'conversation_rewound'})


def _writer_metadata(version: str | None) -> dict[str, str]:
    if version is not None:
        return {'forge_version': version}
    return {'writer': 'forge-core', 'forge_core_version': __version__}


SESSION_ID_PATTERN = re.compile(r'session-[0-9a-f]{24}')
SCHEMA_VERSION = 2
DEFAULT_INLINE_PAYLOAD_BYTES = 256_000


def _sync_directory(path: Path) -> None:
    """Persist directory entries on POSIX. Windows lacks a directory fsync here."""
    if os.name == 'nt':
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_and_sync(file, data: str | bytes) -> None:
    """Close the file even on failure, keeping the first I/O error primary."""
    try:
        if file.write(data) != len(data):
            raise OSError(errno.EIO, 'Short write to session storage')
        file.flush()
        os.fsync(file.fileno())
    except BaseException as error:
        try:
            file.close()
        except OSError as close_error:
            error.add_note(f'Close also failed: {close_error}')
        raise
    file.close()


@dataclass(frozen=True, slots=True)
class SessionInfo:
    session_id: str
    project_root: Path
    path: Path
    created_at: str
    updated_at: str
    model: str
    name: str | None
    title: str
    status: str
    sequence: int
    message_count: int
    provider: str = ''


@dataclass(frozen=True, slots=True)
class SessionState[T]:
    info: SessionInfo
    messages: tuple[dict[str, Any], ...]
    active_task: T | None
    indeterminate_tools: tuple[dict[str, Any], ...]
    verification_history: tuple[VerificationEvidence, ...] = ()
    pending_inputs: tuple[dict[str, Any], ...] = ()
    model_selection: dict[str, Any] | None = None
    sandbox_mode: str | None = None
    approval_policy: str | None = None
    unsupported_tasks: tuple[UnsupportedTask, ...] = ()

    @property
    def read_only_reason(self) -> str | None:
        if self.unsupported_tasks:
            return f'Unsupported domain task at sequence {self.unsupported_tasks[0].sequence}; a codec is required.'
        return None


class SessionJournal[T]:
    '''Append exact resumable events for one session.'''

    def __init__(
        self,
        path: Path,
        *,
        session_id: str,
        project_root: Path,
        sequence: int = 0,
        parent_uuid: str | None = None,
        inline_payload_bytes: int = DEFAULT_INLINE_PAYLOAD_BYTES,
        deferred: bool = False,
        codec: DomainCodec[T] | None = None,
        writer_version: str | None = None,
        _records: list[dict[str, Any]] | None = None,
    ) -> None:
        self.codec = codec if codec is not None else NeutralCodec()
        self.writer_version = writer_version
        self.path = path
        self.session_id = session_id
        self.project_root = project_root.resolve()
        self.sequence = sequence
        self.parent_uuid = parent_uuid
        self.inline_payload_bytes = inline_payload_bytes
        self.artifact_directory = path.parent / 'artifacts' / session_id
        self.turn_id = ''
        self._tool_started_ids: set[str] = set()
        self._tool_completed_ids: set[str] = set()
        self.read_only = False
        self.read_only_reason: str | None = None
        self._pending: list[tuple[str, dict[str, Any]]] | None = [] if deferred else None
        self._append_capture = None
        self._unsynced_parent: Path | None = None
        self._write_error: BaseException | None = None
        if _records is None and private_storage_path(path).is_file():
            _records = SessionStore._read_records(path)
            if isinstance(self.codec, NeutralCodec):
                for record in _records:
                    if record['type'] in TASK_EVENTS and SessionStore._payload(record, path).get('task') is not None:
                        self.read_only_reason = 'Unsupported domain task; a codec is required.'
                        break
        if _records:
            self._hydrate_tool_event_ids(_records)
            self.read_only |= self.read_only_reason is not None

    def capture_appends(self):
        """Capture committed records for one live projection; historical reads stay independent."""
        @contextmanager
        def capture():
            if self._append_capture is not None:
                raise RuntimeError('This journal already has a live append capture')
            records = []
            self._append_capture = records
            try:
                yield records
            finally:
                self._append_capture = None
        return capture()

    @property
    def deferred(self) -> bool:
        return self._pending is not None

    @property
    def write_uncertain(self) -> bool:
        return self._write_error is not None

    def _check_writer(self) -> None:
        if self.read_only_reason:
            raise UnsupportedDomainError(self.read_only_reason)
        if self.write_uncertain:
            raise SessionWriteUncertainError(
                'Journal write outcome is uncertain. Reopen the session and check its records before continuing.'
            ) from self._write_error

    def commit(self) -> None:
        """Persist a new interactive session before its first actual turn."""
        self._check_writer()
        if self._pending is None:
            return
        with self._append_lock():
            while self._pending:
                kind, payload = self._pending[0]
                self._append_locked(kind, payload)
                self._pending.pop(0)
        self._pending = None

    def _hydrate_tool_event_ids(self, records: list[dict[str, Any]]) -> None:
        '''Restore compatibility and per-turn deduplication from the selected branch.'''
        for record in records:
            event_type = record.get('type')
            if event_type == 'session_started':
                self.read_only = record.get('schema_version', 1) != SCHEMA_VERSION
            if event_type == 'turn_started':
                self.turn_id = str(record.get('turn_id') or record.get('uuid', ''))
                self._tool_started_ids.clear()
                self._tool_completed_ids.clear()
            payload = record.get('payload')
            tool_call_id = record.get('tool_call_id') or (
                payload.get('tool_call_id') if isinstance(payload, dict) else None
            )
            if not isinstance(tool_call_id, str) or not tool_call_id:
                continue
            if event_type == 'tool_started':
                self._tool_started_ids.add(tool_call_id)
            elif event_type == 'tool_completed':
                self._tool_completed_ids.add(tool_call_id)

    def record_user_message(
        self,
        message: dict[str, Any],
        task: T | None,
        *, input_id: str | None = None,
    ) -> None:
        task_data = self.codec.encode(task)
        self.append('user_message', {'message': message, **({'input_id': input_id} if input_id else {})})
        self.append('task_state', {'task': task_data})

    def record_assistant_message(self, message: dict[str, Any]) -> None:
        self.append('assistant_message', {'message': message})
        content = message.get('content')
        if not isinstance(content, list):
            return
        for index, block in enumerate(content):
            if not isinstance(block, dict) or block.get('type') != 'tool_use':
                continue
            self.append(
                'tool_requested',
                {
                    'tool_call_id': str(block.get('id', '')),
                    'index': index,
                    'name': str(block.get('name', '')),
                    'arguments': block.get('input', {}),
                },
            )

    def record_tool_result_message(
        self,
        message: dict[str, Any],
        task: T | None,
    ) -> None:
        task_data = self.codec.encode(task)
        self.append('tool_result_message', {'message': message})
        self.append('task_state', {'task': task_data})

    def record_turn_started(
        self,
        prompt: str,
        task: T | None,
    ) -> None:
        '''Persist the start of a turn before model or tool side effects.'''
        self._check_writer()
        self.append(
            'turn_started',
            {
                'prompt': prompt,
                'task': self.codec.encode(task),
            },
        )

    def record_turn_cancelled(self, reason: str = '', *, details: dict[str, Any] | None = None) -> None:
        '''Persist cancellation without implying that a side effect completed.'''
        self.append('turn_cancelled', {**(details or {}), 'reason': reason})

    def record_context_compacted(
        self,
        messages: list[dict[str, Any]],
    ) -> None:
        self.append('context_compacted', {'messages': messages})

    def _tool_event_seen(self, kind: str, tool_call_id: str) -> bool:
        self._check_writer()
        # Deferred events can be duplicates too, but cannot advance confirmed state.
        for event_type, payload in reversed(self._pending or ()):
            if event_type == 'turn_started':
                return False
            if event_type == kind and payload.get('tool_call_id') == tool_call_id:
                return True
        seen = self._tool_started_ids if kind == 'tool_started' else self._tool_completed_ids
        return tool_call_id in seen

    def record_tool_started(
        self,
        tool_call_id: str,
        name: str,
        arguments: dict[str, Any],
        *,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        if self._tool_event_seen('tool_started', tool_call_id):
            return
        self.append(
            'tool_started',
            {
                'tool_call_id': tool_call_id,
                'name': name,
                'arguments': arguments,
                **(provenance or {}),
            },
        )

    def record_tool_completed(
        self,
        tool_call_id: str,
        name: str,
        success: bool,
        *,
        provenance: dict[str, Any] | None = None,
        status: str = 'executed',
        error_code: str | None = None,
        workspace_revision: int | None = None,
        environment_epoch: int | None = None,
        duration_seconds: float | None = None,
        exit_code: int | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        if self._tool_event_seen('tool_completed', tool_call_id):
            return
        execution = {
            'tool_call_id': tool_call_id,
            'name': name,
            'success': success,
            'status': status,
            'error_code': error_code,
            'duration_seconds': duration_seconds,
            'exit_code': exit_code,
            **(provenance or {}),
        }
        if workspace_revision is not None:
            execution['workspace_revision'] = workspace_revision
        if environment_epoch is not None:
            execution['environment_epoch'] = environment_epoch
        if result is not None:
            execution['result'] = result
        self.append(
            'tool_completed',
            execution,
        )

    def record_task_state(self, task: T | None) -> None:
        self.append(
            'task_state',
            {'task': self.codec.encode(task)},
        )

    def record_turn_completed(
        self,
        messages: list[dict[str, Any]],
        task: T | None,
        result: TurnResult,
    ) -> None:
        # This checkpoint preserves internal recovery feedback that is not
        # represented by the public user/assistant/tool-result events.
        task_data = self.codec.encode(task)
        self.append('message_checkpoint', {'messages': messages})
        self.append('task_state', {'task': task_data})
        self.append(
            'turn_completed',
            {
                'status': result.status,
                'text': result.text,
                'usage': asdict(result.usage),
                'changed_paths': result.changed_paths,
                'verification': (
                    asdict(result.verification)
                    if result.verification is not None
                    else None
                ),
                'verification_history': [
                    asdict(item) for item in result.verification_history
                ],
                'completion_reasons': result.completion_reasons,
                'stop_reason': result.stop_reason,
                'statistics': result.statistics,
                'completion_report': asdict(result.completion_report) if result.completion_report else None,
            },
        )

    def record_error(self, error: Exception) -> None:
        self.append(
            'turn_error',
            {
                'error_type': type(error).__name__,
                'message': str(error),
            },
        )

    def record_resumed(self) -> None:
        self.append('session_resumed', {'cwd': str(self.project_root), **_writer_metadata(self.writer_version)})

    def record_checkpoint_created(
        self,
        checkpoint_id: str,
        messages: list[dict[str, Any]],
        task: T | None,
    ) -> None:
        self.append(
            'checkpoint_created',
            {
                'checkpoint_id': checkpoint_id,
                'messages': messages,
                'task': self.codec.encode(task),
            },
        )

    def rename(self, name: str) -> str:
        cleaned = clean_session_name(name)
        if cleaned is None:
            raise ValueError('Session name must not be empty.')
        self.append('session_renamed', {'name': cleaned})
        return cleaned

    def record_stopped(self) -> None:
        self.append('session_stopped', {})

    def record_hook_execution(
        self,
        execution: dict[str, Any],
        *,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        paths: tuple[str, ...] = (),
    ) -> None:
        '''Append one sanitized lifecycle hook audit event.'''
        self.append(
            'hook_execution',
            {
                'execution': execution,
                'tool_name': tool_name,
                'tool_call_id': tool_call_id,
                'paths': paths,
            },
        )

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._check_writer()
        if self.read_only:
            raise SessionError('Legacy sessions are read-only. Fork this session to continue in the new format.')
        if isinstance(self.codec, NeutralCodec) and event_type in TASK_EVENTS:
            self.codec.decode(payload.get('task'))
        if self._pending is not None:
            if event_type != 'session_stopped':
                self._pending.append((event_type, payload))
            return {}
        with self._append_lock():
            return self._append_locked(event_type, payload)

    def _ensure_directory(self, path: Path) -> None:
        # A failed directory sync can leave the name visible but unconfirmed.
        if self._unsynced_parent is not None:
            _sync_directory(self._unsynced_parent)
            self._unsynced_parent = None
        if path.is_dir():
            return
        if path.parent != path:
            self._ensure_directory(path.parent)
        path.mkdir(exist_ok=True)
        self._unsynced_parent = path.parent
        _sync_directory(path.parent)
        self._unsynced_parent = None

    @contextmanager
    def _append_lock(self):
        if self.sequence == 0:
            self._ensure_directory(private_storage_path(self.path.parent))
        with ExitStack() as stack:
            try:
                stack.enter_context(exclusive_append(self.path))
            except BlockingIOError as error:
                raise SessionError('Session is being written by another process.') from error
            self._check_writer()
            yield

    def _append_locked(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        turn_id = uuid4().hex if event_type == 'turn_started' else self.turn_id
        payload = {**payload, **({'turn_id': turn_id} if turn_id else {})}
        self._assert_append_head()
        next_uuid = str(uuid4())
        next_sequence = self.sequence + 1
        encoded_payload = json.dumps(
            payload,
            ensure_ascii=False,
            default=str,
            separators=(',', ':'),
        ).encode('utf-8')
        record: dict[str, Any] = {
            'schema_version': SCHEMA_VERSION,
            'uuid': next_uuid,
            'parent_uuid': self.parent_uuid,
            'session_id': self.session_id,
            'sequence': next_sequence,
            'timestamp': now_iso(),
            'type': event_type,
            'turn_id': turn_id,
        }
        if 'tool_call_id' in payload:
            record['tool_call_id'] = payload['tool_call_id']
        if len(encoded_payload) > self.inline_payload_bytes:
            record['payload_ref'] = self._write_artifact(
                next_uuid,
                encoded_payload,
            )
        else:
            record['payload'] = payload
        serialized = json.dumps(
            record,
            ensure_ascii=False,
            default=str,
            separators=(',', ':'),
        )
        captured = json.loads(serialized) if self._append_capture is not None else None
        # Failures up to open() leave the log untouched. From the first write
        # onward even a readable line may not have been durably committed.
        path = private_storage_path(self.path)
        line = serialized + '\n'
        file = path.open('a', encoding='utf-8', newline='\n')
        try:
            _write_and_sync(file, line)
            if self.sequence == 0:
                _sync_directory(path.parent)
        except BaseException as error:
            self._write_error = error
            if isinstance(error, OSError):
                self._check_writer()
            raise
        self.sequence, self.parent_uuid = next_sequence, next_uuid
        if event_type in ('turn_started', 'tool_started', 'tool_completed'):
            self._hydrate_tool_event_ids([record])
        if captured is not None:
            self._append_capture.append(captured)
        return record

    def _assert_append_head(self) -> None:
        '''Refuse to fork a journal changed by another live writer.'''
        if not private_storage_path(self.path).exists():
            if self.sequence or self.parent_uuid is not None:
                raise SessionError('Session journal disappeared before append.')
            return
        try:
            # Validate under the append lock without rereading the whole ledger.
            with private_storage_path(self.path).open('rb') as file:
                file.seek(0, os.SEEK_END)
                position = file.tell()
                if position:
                    file.seek(-1, os.SEEK_END)
                    if file.read(1) != b'\n':
                        raise ValueError('Journal ends with an unterminated record')
                tail = b''
                last_line = b''
                while position:
                    size = min(position, 65536)
                    position -= size
                    file.seek(position)
                    tail = file.read(size) + tail
                    stripped = tail.rstrip(b' \t\r\n')
                    if b'\n' in stripped or position == 0:
                        last_line = stripped.rsplit(b'\n', 1)[-1]
                        break
            durable = json.loads(last_line)
            if not isinstance(durable, dict):
                raise ValueError('Journal head must be an object')
        except (OSError, ValueError) as error:
            raise SessionError(
                f'Cannot validate session append head: {self.path}'
            ) from error
        if (
            durable.get('sequence') != self.sequence
            or durable.get('uuid') != self.parent_uuid
        ):
            raise SessionError(
                'Session changed after it was opened, likely because another '
                'session process is still writing it. Stop the other process '
                'and resume again instead of creating a forked journal.'
            )

    def _write_artifact(
        self,
        event_uuid: str,
        content: bytes,
    ) -> dict[str, str]:
        self._ensure_directory(private_storage_path(self.artifact_directory))
        path = self.artifact_directory / f'{event_uuid}.json'
        temporary = private_storage_path(path.with_suffix('.json.tmp'))
        file = temporary.open('xb')
        try:
            _write_and_sync(file, content)
            temporary.replace(private_storage_path(path))
        except BaseException as error:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error.add_note(f'Temporary result cleanup also failed: {cleanup_error}')
            raise
        _sync_directory(private_storage_path(self.artifact_directory))
        return {
            'path': path.relative_to(self.path.parent).as_posix(),
            'sha256': hashlib.sha256(content).hexdigest(),
        }


class SessionStore[T]:
    '''Locate, create, load, and list project-scoped sessions.'''

    def __init__(
        self,
        scope: Path,
        *,
        data_root: Path,
        codec: DomainCodec[T] | None = None,
        writer_version: str | None = None,
    ) -> None:
        self.codec = codec if codec is not None else NeutralCodec()
        self.writer_version = writer_version
        self.project_root = scope.resolve()
        self.data_root = data_root.resolve()
        self.project_key = project_storage_key(self.project_root)
        self.directory = self.data_root / 'projects' / self.project_key / 'sessions'
        self.index_path = self.directory.parent / 'index.json'
        self._check_location()

    def _check_location(self) -> None:
        folder = self.directory.resolve()
        if not folder.is_relative_to(self.data_root) or folder.is_relative_to(self.project_root):
            raise ValueError('Session storage must be private and outside the supplied scope.')

    def create(
        self,
        *,
        model: str,
        name: str | None = None,
        provider: str = '',
        deferred: bool = False,
    ) -> SessionJournal:
        if not deferred and private_storage_path(self.index_path).exists():
            private_storage_path(self.index_path).unlink()
        session_id = f'session-{uuid4().hex[:24]}'
        path = self.directory / f'{session_id}.jsonl'
        journal = SessionJournal(
            path,
            session_id=session_id,
            codec=self.codec,
            writer_version=self.writer_version,
            project_root=self.project_root,
            deferred=deferred,
        )
        journal.append(
            'session_started',
            {
                'cwd': str(self.project_root),
                'model': model,
                'provider': provider,
                **_writer_metadata(self.writer_version),
                'name': clean_session_name(name),
                'project_key': self.project_key,
            },
        )
        return journal

    def fork(
        self,
        source: SessionState,
        *,
        messages: list[dict[str, Any]],
        task: T | None,
        model: str,
        name: str | None = None,
        provider: str | None = None,
        preserve_model_selection: bool = True,
    ) -> SessionJournal:
        if source.read_only_reason:
            raise UnsupportedDomainError(source.read_only_reason)
        task_data = self.codec.encode(task)
        journal = self.create(model=model, name=name, provider=provider or source.info.provider)
        journal.append(
            'session_forked',
            {'source_session_id': source.info.session_id, 'source_sequence': source.info.sequence},
        )
        journal.append('message_checkpoint', {'messages': messages})
        if source.sandbox_mode is not None and source.approval_policy is not None:
            journal.append('permissions_changed', {'sandbox_mode': source.sandbox_mode, 'approval_policy': source.approval_policy})
        elif source.sandbox_mode is not None:
            journal.append('sandbox_mode_changed', {'mode': source.sandbox_mode})
        elif source.approval_policy is not None:
            journal.append('permission_mode_changed', {'mode': source.approval_policy})
        if preserve_model_selection and source.model_selection and model == source.info.model and (provider is None or provider == source.info.provider):
            journal.append('model_selected', {**source.model_selection, 'messages': messages})
        journal.append('task_state', {'task': task_data})
        for evidence in source.verification_history:
            journal.append('verification_recorded', {
                'evidence': asdict(replace(evidence, freshness='unknown')),
                'source_session_id': source.info.session_id,
            })
        return journal

    def open(
        self,
        identifier: str | None = None,
    ) -> tuple[SessionState, SessionJournal]:
        # A concurrent append must make this writer stale, never advance it past
        # messages that the restored conversation has not seen.
        state, records = self._load_snapshot(identifier)
        last = records[-1]
        journal = SessionJournal(
            state.info.path,
            session_id=state.info.session_id,
            codec=self.codec,
            writer_version=self.writer_version,
            project_root=self.project_root,
            sequence=int(last['sequence']),
            parent_uuid=str(last['uuid']),
            _records=records,
        )
        if state.read_only_reason:
            journal.read_only = True
            journal.read_only_reason = state.read_only_reason
        return state, journal

    def checkpoint_state(
        self,
        session_id: str,
        checkpoint_id: str,
    ) -> tuple[list[dict[str, Any]], T | None]:
        state, records = self._load_snapshot(session_id)
        if state.read_only_reason:
            raise UnsupportedDomainError(state.read_only_reason)
        for record in reversed(records):
            if record.get('type') != 'checkpoint_created':
                continue
            payload = self._payload(record, state.info.path)
            if payload.get('checkpoint_id') != checkpoint_id:
                continue
            messages = payload.get('messages')
            if not isinstance(messages, list) or not all(
                isinstance(item, dict) for item in messages
            ):
                raise SessionCorruptError(
                    f'Invalid checkpoint conversation: {checkpoint_id}'
                )
            task_payload = payload.get('task')
            task = (
                self.codec.decode(task_payload)
                if isinstance(task_payload, dict)
                else None
            )
            return [dict(item) for item in messages], task
        raise SessionNotFoundError(
            f'Conversation checkpoint not found: {checkpoint_id}'
        )

    def history(self, identifier: str) -> tuple[dict[str, Any], ...]:
        state = self.load(identifier)
        history: list[dict[str, Any]] = []
        for record in self._read_records(state.info.path):
            payload = self._payload(record, state.info.path)
            history.append(
                {
                'sequence': int(record['sequence']),
                'timestamp': str(record['timestamp']),
                'type': str(record['type']),
                    'summary': event_summary(
                        str(record['type']),
                        payload, codec=self.codec,
                    ),
                }
            )
        return tuple(history)

    def transcript(self, identifier: str, *, through: int | None = None,
                   ancestors: frozenset[str] = frozenset()) -> tuple[list[dict[str, Any]], list[str]]:
        """Read visible history without substituting compacted model context."""
        state = self.load(identifier)
        if state.info.session_id in ancestors:
            raise SessionCorruptError('Session ancestry contains a cycle.')
        ancestors = ancestors | {state.info.session_id}
        messages: list[dict[str, Any]] = []
        notices: list[str] = []
        checkpoints: dict[str, int] = {}
        turn_prompt = False
        turn_boundary = 0
        for record in self._read_records(state.info.path):
            if through is not None and record['sequence'] > through:
                break
            kind = record['type']
            if kind not in {'session_forked', 'turn_started', 'user_message', 'assistant_message',
                            'tool_result_message', 'message_checkpoint', 'checkpoint_created',
                            'conversation_rewound'}:
                continue
            payload = self._payload(record, state.info.path)
            if kind == 'session_forked':
                if payload.get('source_sequence') is not None:
                    try:
                        messages, parent_notices = self.transcript(payload['source_session_id'],
                            through=payload['source_sequence'], ancestors=ancestors)
                        notices.extend(parent_notices)
                    except SessionError:
                        notices.append('Parent session history is unavailable; showing saved branch context.')
                else:
                    notices.append('Older branch has no historical boundary; showing its saved context.')
            elif kind == 'turn_started':
                turn_boundary = len(messages)
                messages.append({'role': 'user', 'content': payload.get('prompt', '')})
                turn_prompt = True
            elif kind == 'user_message':
                message = message_from(payload)
                if turn_prompt and messages and messages[-1] == message:
                    pass
                else:
                    messages.append(message)
                turn_prompt = False
            elif kind in {'assistant_message', 'tool_result_message'}:
                messages.append(message_from(payload))
                turn_prompt = False
            elif kind == 'message_checkpoint' and not messages:
                messages = list(payload.get('messages') or [])
            elif kind == 'checkpoint_created':
                # Checkpoints restore the conversation before this turn.
                checkpoints[payload['checkpoint_id']] = turn_boundary
            elif kind == 'conversation_rewound':
                boundary = checkpoints.get(payload.get('checkpoint_id', ''))
                if boundary is not None:
                    messages = messages[:boundary]
                else:
                    messages = list(payload.get('messages') or [])
                    notices.append('Rewind history boundary unavailable; showing saved context.')
                turn_prompt = False
        return messages, list(dict.fromkeys(notices))

    def latest(self) -> SessionState:
        return self._load_snapshot(None)[0]

    def load(self, identifier: str) -> SessionState:
        return self._load_snapshot(identifier)[0]

    def _load_snapshot(
        self, identifier: str | None,
    ) -> tuple[SessionState, list[dict[str, Any]]]:
        if identifier is None:
            for info in self.list():
                state, records = self._read_snapshot(info.path)
                if state.messages or state.pending_inputs or state.active_task is not None or state.unsupported_tasks:
                    return state, records
            raise SessionNotFoundError(f'No saved conversation for {self.project_root}')

        clean_identifier = identifier.strip()
        if not clean_identifier:
            raise SessionNotFoundError('Session identifier must not be empty.')
        direct_path = self.directory / f'{clean_identifier}.jsonl'
        if private_storage_path(direct_path).is_file() and SESSION_ID_PATTERN.fullmatch(
            clean_identifier
        ):
            return self._read_snapshot(direct_path)
        matches = [
            info
            for info in self.list()
            if info.name == clean_identifier
        ]
        if not matches:
            raise SessionNotFoundError(
                f'Session not found in this project: {clean_identifier}'
            )
        if len(matches) > 1:
            raise SessionError(
                f'Multiple sessions are named {clean_identifier!r}; '
                'resume one by session ID.'
            )
        return self._read_snapshot(matches[0].path)

    def _read_snapshot(
        self, path: Path,
    ) -> tuple[SessionState, list[dict[str, Any]]]:
        records = self._read_records(path)
        return self._build_state_from(path, records), records

    def list(self) -> tuple[SessionInfo, ...]:
        if not private_storage_path(self.directory).exists():
            return ()
        cached = self._read_index()
        if cached is not None:
            return cached
        sessions: list[SessionInfo] = []
        for storage_path in private_storage_path(self.directory).glob('session-*.jsonl'):
            path = self.directory / storage_path.name
            try:
                sessions.append(self._build_state(path).info)
            except SessionError:
                continue
        sessions.sort(key=lambda item: item.updated_at, reverse=True)
        result = tuple(sessions)
        self._write_index(result)
        return result

    def _read_index(self) -> tuple[SessionInfo, ...] | None:
        if not private_storage_path(self.index_path).is_file():
            return None
        try:
            payload = json.loads(private_storage_path(self.index_path).read_text(encoding='utf-8'))
            entries = payload['sessions']
            if not isinstance(entries, list):
                return None
            if {path.stem for path in private_storage_path(self.directory).glob('session-*.jsonl')} != {
                    entry.get('session_id') for entry in entries if isinstance(entry, dict)}:
                return None
            sessions: list[SessionInfo] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    return None
                path = (
                    self.directory
                    / (str(entry['session_id']) + '.jsonl')
                )
                if (
                    not private_storage_path(path).is_file()
                    or private_storage_path(path).stat().st_mtime_ns != entry.get('mtime_ns')
                    or private_storage_path(path).stat().st_size != entry.get('size_bytes')
                ):
                    return None
                sessions.append(
                    SessionInfo(
                        session_id=str(entry['session_id']),
                        project_root=self.project_root,
                        path=path,
                        created_at=str(entry['created_at']),
                        updated_at=str(entry['updated_at']),
                        model=str(entry.get('model', '')),
                        name=optional_string(entry.get('name')),
                        title=str(
                            entry.get('title')
                            or entry.get('session_id', '')
                        ),
                        status=str(entry.get('status', 'active')),
                        sequence=int(entry['sequence']),
                        message_count=int(entry['message_count']),
                    )
                )
            return tuple(sessions)
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def _write_index(self, sessions: tuple[SessionInfo, ...]) -> None:
        private_storage_path(self.index_path.parent).mkdir(parents=True, exist_ok=True)
        payload = {
            'schema_version': SCHEMA_VERSION,
            'project_root': str(self.project_root),
            'sessions': [
                {
                    'session_id': info.session_id,
                    'created_at': info.created_at,
                    'updated_at': info.updated_at,
                    'model': info.model,
                    'name': info.name,
                    'title': info.title,
                    'status': info.status,
                    'sequence': info.sequence,
                    'message_count': info.message_count,
                    'mtime_ns': private_storage_path(info.path).stat().st_mtime_ns,
                    'size_bytes': private_storage_path(info.path).stat().st_size,
                }
                for info in sessions
            ],
        }
        temporary = self.index_path.with_suffix('.json.tmp')
        private_storage_path(temporary).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        private_storage_path(temporary).replace(private_storage_path(self.index_path))

    def _build_state(self, path: Path) -> SessionState:
        return self._read_snapshot(path)[0]

    def _build_state_from(
        self, path: Path, records: list[dict[str, Any]],
    ) -> SessionState:
        if not records:
            raise SessionCorruptError(f'Empty session file: {path}')
        first = records[0]
        if first.get('type') != 'session_started':
            raise SessionCorruptError(
                f'Session does not start with session_started: {path}'
            )
        first_payload = self._payload(first, path)
        expected_root = Path(str(first_payload.get('cwd', ''))).resolve()
        if expected_root != self.project_root:
            raise SessionError(
                'The session belongs to a different project directory: '
                f'{expected_root}'
            )

        messages: list[dict[str, Any]] = []
        pending_assistant: dict[str, Any] | None = None
        task: T | None = None
        unsupported: list[UnsupportedTask] = []
        task_id = getattr(self.codec, 'task_id', None)
        changed_paths = getattr(self.codec, 'changed_paths', None)
        started_tools: dict[tuple[str, str], dict[str, Any]] = {}
        completed_tools: set[tuple[str, str]] = set()
        name = optional_string(first_payload.get('name'))
        first_prompt = ''
        status = 'active'
        indeterminate_records: dict[tuple[str, str], dict[str, Any]] = {}
        replay_turn = ''
        verification_history: dict[str, VerificationEvidence] = {}
        pending_inputs = {}
        model_selection = None
        sandbox_mode = approval_policy = None

        for record in records[1:]:
            payload = self._payload(record, path)
            if record['type'] in {'sandbox_mode_changed', 'permissions_changed'}:
                sandbox_mode = payload.get('sandbox_mode') if record['type'] == 'permissions_changed' else payload.get('mode')
                if sandbox_mode not in ('read-only', 'workspace-write', 'full-access'):
                    raise SessionCorruptError('Invalid stored sandbox mode')
            if record['type'] in {'permission_mode_changed', 'permissions_changed'}:
                approval_policy = payload.get('approval_policy') if record['type'] == 'permissions_changed' else payload.get('mode')
                if approval_policy not in ('ask', 'never', 'plan', 'supervised', 'auto'):
                    raise SessionCorruptError('Invalid stored approval policy')
            event_type = record['type']
            if event_type in TASK_EVENTS and payload.get('task') is not None:
                if not isinstance(payload['task'], dict):
                    raise SessionCorruptError('Invalid domain task payload')
                if isinstance(self.codec, NeutralCodec):
                    unsupported.append(UnsupportedTask(record['sequence'], event_type, payload['task']))
            if event_type == 'input_queued':
                pending_inputs[payload['id']] = payload
            elif event_type == 'input_discarded':
                pending_inputs.pop(payload['id'], None)
            elif event_type == 'input_deferred':
                for identity in payload['ids']:
                    if identity in pending_inputs:
                        pending_inputs[identity] = {**pending_inputs[identity], 'mode': 'follow_up'}
            elif event_type == 'user_message' and payload.get('input_id'):
                pending_inputs.pop(payload['input_id'], None)
            observations = []
            if event_type == 'verification_recorded':
                observations = [payload.get('evidence')]
            elif event_type == 'turn_completed':
                observations = payload.get('verification_history') or [payload.get('verification')]
            for observation in observations:
                if not isinstance(observation, dict):
                    continue
                try:
                    evidence = VerificationEvidence.from_dict(observation)
                except (TypeError, ValueError):
                    raise SessionCorruptError(f'Invalid verification evidence in {path}')
                evidence = replace(evidence, task_id=evidence.task_id or (task_id(task) if task is not None and task_id else ''),
                                   turn_id=evidence.turn_id or replay_turn)
                # Legacy observations may have no ID; retain their provenance.
                identity = evidence.verification_id or replay_turn + ':' + hashlib.sha256(
                    json.dumps(observation, sort_keys=True).encode()).hexdigest()
                verification_history[f'{evidence.task_id}:{identity}'] = evidence
            if event_type in ('turn_started', 'turn_cancelled', 'turn_error'):
                pending_assistant = None
            if event_type == 'turn_started':
                replay_turn = str(record.get('turn_id') or record.get('uuid', ''))
                status = 'active'
            if event_type in {'tool_requested', 'tool_started', 'tool_completed', 'tool_result_message'}:
                if record.get('turn_id') and payload.get('turn_id', record['turn_id']) != record['turn_id']:
                    raise SessionCorruptError('Tool payload belongs to another turn.')
                if record.get('tool_call_id') and payload.get('tool_call_id') != record['tool_call_id']:
                    raise SessionCorruptError('Tool payload has a different call ID.')
            tool_key = (str(payload.get('turn_id') or replay_turn),
                        str(payload.get('tool_call_id', '')))
            if event_type == 'user_message':
                message = message_from(payload)
                messages.append(message)
                if not first_prompt:
                    first_prompt = message_title(message)
            elif event_type == 'assistant_message':
                message = message_from(payload)
                if assistant_has_tools(message):
                    pending_assistant = message
                else:
                    messages.append(message)
            elif event_type == 'tool_result_message':
                message = message_from(payload)
                if pending_assistant is not None and tool_pair_matches(
                    pending_assistant,
                    message,
                ):
                    messages.extend((pending_assistant, message))
                pending_assistant = None
            elif event_type in {'context_compacted', 'message_checkpoint', 'model_selected'}:
                if event_type == 'model_selected':
                    model_selection = {'alias': payload['alias'], 'selection': payload['selection']}
                candidate = payload.get('messages')
                if isinstance(candidate, list) and all(
                    isinstance(item, dict) for item in candidate
                ):
                    messages = [dict(item) for item in candidate]
                    if not first_prompt:
                        first_prompt = first_message_title(messages)
                    pending_assistant = None
            elif event_type == 'task_state' and not unsupported:
                task_payload = payload.get('task')
                restored_task = (
                    self.codec.decode(task_payload)
                    if isinstance(task_payload, dict)
                    else None
                )
                task = self.codec.replay(restored_task, task)
            elif event_type == 'tool_started':
                tool_id = str(payload.get('tool_call_id', ''))
                if tool_id:
                    started_tools[tool_key] = {**payload, **({'turn_id': tool_key[0]} if tool_key[0] else {})}
            elif event_type == 'tool_completed':
                tool_id = str(payload.get('tool_call_id', ''))
                completed_tools.add(tool_key)
                if payload.get('status') == 'indeterminate' and tool_id:
                    indeterminate_records[tool_key] = {**payload, **({'turn_id': tool_key[0]} if tool_key[0] else {})}
            elif event_type == 'session_renamed':
                name = optional_string(payload.get('name'))
            elif event_type == 'turn_completed':
                status = str(payload.get('status', 'completed'))
                changed = payload.get('changed_paths')
                if task is not None and isinstance(changed, list) and changed_paths:
                    task = changed_paths(task, changed)
            elif event_type == 'session_stopped':
                status = 'stopped'
            elif event_type == 'session_resumed':
                status = 'active'
            elif event_type == 'conversation_rewound':
                verification_history.clear()
                candidate = payload.get('messages')
                if isinstance(candidate, list) and all(
                    isinstance(item, dict) for item in candidate
                ):
                    messages = [dict(item) for item in candidate]
                    if not first_prompt:
                        first_prompt = first_message_title(messages)
                    pending_assistant = None
                task_payload = payload.get('task')
                task = self.codec.decode(task_payload) if not unsupported else None

        info = SessionInfo(
            session_id=str(first['session_id']),
            project_root=self.project_root,
            path=path,
            created_at=str(first['timestamp']),
            updated_at=str(records[-1]['timestamp']),
            model=str(model_selection['selection']['model'] if model_selection else first_payload.get('model', '')),
            name=name,
            title=name or first_prompt or str(first['session_id']),
            status=status,
            sequence=int(records[-1]['sequence']),
            message_count=len(messages),
            provider=str(model_selection['selection']['provider'] if model_selection else first_payload.get('provider', '')),
        )
        indeterminate_tools: list[dict[str, Any]] = []
        for tool_id, payload in started_tools.items():
            if tool_id in completed_tools:
                continue
            indeterminate_tools.append(
                {
                    **payload,
                    'status': 'indeterminate',
                    'resolution_required': True,
                }
            )
        for tool_id, payload in indeterminate_records.items():
            if tool_id not in {
                (str(item.get('turn_id', '')), str(item.get('tool_call_id', '')))
                for item in indeterminate_tools
            }:
                indeterminate_tools.append(
                    {
                        **payload,
                        'resolution_required': True,
                    }
                )
        return SessionState(
            info=info,
            messages=tuple(messages),
            active_task=task,
            unsupported_tasks=tuple(unsupported),
            indeterminate_tools=tuple(indeterminate_tools),
            verification_history=tuple(verification_history.values()),
            pending_inputs=tuple(pending_inputs.values()),
            model_selection=model_selection,
            sandbox_mode=sandbox_mode,
            approval_policy=approval_policy,
        )

    @staticmethod
    def read_records(path: Path) -> list[dict[str, Any]]:
        """Read and verify a journal without opening a session or replaying work."""
        return SessionStore._read_records(path)

    @staticmethod
    def read_payload(record: dict[str, Any], path: Path) -> dict[str, Any]:
        """Resolve a validated journal record, including checked external payloads."""
        return SessionStore._payload(record, path)

    @staticmethod
    def _read_records(path: Path) -> list[dict[str, Any]]:
        try:
            lines = private_storage_path(path).read_text(encoding='utf-8').splitlines()
        except OSError as error:
            raise SessionError(f'Cannot read session {path}: {error}') from error
        records: list[dict[str, Any]] = []
        line_numbers: list[int] = []
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                if index == len(lines) - 1:
                    break
                raise SessionCorruptError(
                    f'Invalid JSON at {path}:{index + 1}'
                ) from error
            if not isinstance(record, dict):
                raise SessionCorruptError(
                    f'Invalid event at {path}:{index + 1}'
                )
            records.append(record)
            line_numbers.append(index + 1)
        return SessionStore._select_valid_record_chain(records, line_numbers, path)

    @staticmethod
    def _select_valid_record_chain(
        records: list[dict[str, Any]],
        line_numbers: list[int],
        path: Path,
    ) -> list[dict[str, Any]]:
        '''Recover a longest valid branch left by interrupted concurrent writers.'''
        if not records:
            return []
        by_uuid: dict[str, dict[str, Any]] = {}
        order: dict[str, int] = {}
        roots: list[str] = []
        referenced_parents: set[str] = set()
        for position, (record, line_number) in enumerate(
            zip(records, line_numbers, strict=True)
        ):
            event_uuid = str(record.get('uuid', '')).strip()
            if not event_uuid or event_uuid in by_uuid:
                raise SessionCorruptError(
                    f'Invalid event UUID at {path}:{line_number}'
                )
            if record.get('session_id') != records[0].get('session_id'):
                raise SessionCorruptError(f'Inconsistent session identity at {path}:{line_number}')
            sequence = record.get('sequence')
            parent_uuid = record.get('parent_uuid')
            if parent_uuid is None:
                if sequence != 1:
                    raise SessionCorruptError(
                        f'Invalid sequence at {path}:{line_number}'
                    )
                roots.append(event_uuid)
            else:
                parent_uuid = str(parent_uuid)
                parent = by_uuid.get(parent_uuid)
                if parent is None:
                    raise SessionCorruptError(
                        f'Broken event chain at {path}:{line_number}'
                    )
                if sequence != int(parent.get('sequence', 0)) + 1:
                    raise SessionCorruptError(
                        f'Invalid sequence at {path}:{line_number}'
                    )
                referenced_parents.add(parent_uuid)
            by_uuid[event_uuid] = record
            order[event_uuid] = position
        if len(roots) != 1:
            raise SessionCorruptError(f'Invalid session roots at {path}')
        terminals = [
            event_uuid
            for event_uuid in by_uuid
            if event_uuid not in referenced_parents
        ]
        winner = max(
            terminals,
            key=lambda event_uuid: (
                int(by_uuid[event_uuid].get('sequence', 0)),
                order[event_uuid],
            ),
        )
        selected: list[dict[str, Any]] = []
        cursor: str | None = winner
        while cursor is not None:
            record = by_uuid[cursor]
            selected.append(record)
            parent = record.get('parent_uuid')
            cursor = str(parent) if parent is not None else None
        selected.reverse()
        return selected

    @staticmethod
    def _payload(record: dict[str, Any], path: Path) -> dict[str, Any]:
        payload = record.get('payload')
        if isinstance(payload, dict):
            if 'payload_ref' in record:
                raise SessionCorruptError('Ambiguous session payload.')
            return payload
        reference = record.get('payload_ref')
        if not isinstance(reference, dict):
            if 'payload_ref' in record:
                raise SessionCorruptError('Invalid session payload reference.')
            return {}
        relative = Path(str(reference.get('path', '')))
        if relative.anchor or '..' in relative.parts or '\\' in str(reference.get('path', '')):
            raise SessionCorruptError('Unsafe session artifact path.')
        artifact = path.parent / relative
        try:
            if not private_storage_path(artifact).resolve().is_relative_to(private_storage_path(path.parent).resolve()):
                raise SessionCorruptError('Session artifact leaves private storage.')
            content = private_storage_path(artifact).read_bytes()
        except OSError as error:
            raise SessionCorruptError(
                f'Cannot read session artifact: {artifact}'
            ) from error
        expected_hash = str(reference.get('sha256', ''))
        if hashlib.sha256(content).hexdigest() != expected_hash:
            raise SessionCorruptError(
                f'Session artifact hash mismatch: {artifact}'
            )
        try:
            decoded = json.loads(content.decode('utf-8'))
        except ValueError as error:
            raise SessionCorruptError('Invalid session artifact JSON.') from error
        if not isinstance(decoded, dict):
            raise SessionCorruptError(
                f'Invalid session artifact payload: {artifact}'
            )
        return decoded



def project_storage_key(root: Path) -> str:
    root = root.resolve()
    normalized = os.path.normcase(str(root))
    digest = hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:16]
    slug = re.sub(r'[^a-zA-Z0-9._-]+', '-', root.name).strip('-') or 'project'
    return f'{slug[:48]}-{digest}'


def clean_session_name(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > 100:
        raise ValueError('Session names are limited to 100 characters.')
    return cleaned


def optional_string(value: Any) -> str | None:
    return str(value) if value not in {None, ''} else None


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def message_from(payload: dict[str, Any]) -> dict[str, Any]:
    message = payload.get('message')
    if not isinstance(message, dict):
        raise SessionCorruptError('Session message payload is invalid.')
    return dict(message)


def assistant_has_tools(message: dict[str, Any]) -> bool:
    content = message.get('content')
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get('type') == 'tool_use'
        for block in content
    )


def message_title(message: dict[str, Any]) -> str:
    if message.get('role') != 'user':
        return ''
    content = message.get('content')
    if not isinstance(content, str):
        return ''
    normalized = ' '.join(content.split())
    if not normalized:
        return ''
    return normalized[:72] + ('…' if len(normalized) > 72 else '')


def first_message_title(messages: list[dict[str, Any]]) -> str:
    return next(
        (
            title
            for message in messages
            if (title := message_title(message))
        ),
        '',
    )


def tool_pair_matches(
    assistant: dict[str, Any],
    result: dict[str, Any],
) -> bool:
    assistant_content = assistant.get('content')
    result_content = result.get('content')
    if not isinstance(assistant_content, list) or not isinstance(
        result_content,
        list,
    ):
        return False
    def identities(blocks, kind, field):
        found = set()
        for block in blocks:
            if not isinstance(block, dict) or block.get('type') != kind:
                continue
            identity = block.get(field)
            if not isinstance(identity, str) or not identity or identity in found:
                raise SessionCorruptError('Missing or duplicate tool call ID within a message.')
            found.add(identity)
        return found

    requested = identities(assistant_content, 'tool_use', 'id')
    completed = identities(result_content, 'tool_result', 'tool_use_id')
    return bool(requested) and requested == completed


def event_summary(event_type: str, payload: dict[str, Any], *, codec=None) -> str:
    if event_type == 'user_message':
        message = payload.get('message')
        content = message.get('content') if isinstance(message, dict) else ''
        rendered = str(content).replace('\n', ' ').strip()
        return rendered[:120] + ('…' if len(rendered) > 120 else '')
    if event_type == 'task_state':
        task = payload.get('task')
        if not isinstance(task, dict):
            return 'no active task'
        summarize = getattr(codec, 'summary', None)
        return summarize(task) if summarize else 'domain task'
    if event_type == 'turn_completed':
        parts = ['status={}'.format(payload.get('status', 'unknown'))]
        changed = payload.get('changed_paths')
        if isinstance(changed, list) and changed:
            parts.append('changed=' + ','.join(str(item) for item in changed))
        verification = payload.get('verification')
        if isinstance(verification, dict):
            parts.append(
                'verify={} exit={}'.format(
                    verification.get('command', ''),
                    verification.get('exit_code', '?'),
                )
            )
        return '; '.join(parts)
    if event_type in {'checkpoint_created', 'conversation_rewound'}:
        return str(payload.get('checkpoint_id', ''))
    if event_type in {'context_compacted', 'message_checkpoint'}:
        messages = payload.get('messages')
        count = len(messages) if isinstance(messages, list) else 0
        return '{} effective message(s)'.format(count)
    if event_type == 'tool_started':
        return '{} ({})'.format(
            payload.get('name', 'tool'),
            payload.get('tool_call_id', ''),
        )
    if event_type == 'tool_completed':
        return '{} success={}'.format(
            payload.get('name', 'tool'),
            payload.get('success', False),
        )
    if event_type == 'session_forked':
        return 'source={}'.format(payload.get('source_session_id', ''))
    if event_type == 'session_renamed':
        return str(payload.get('name', ''))
    return ''
