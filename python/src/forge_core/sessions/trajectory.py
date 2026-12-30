'''Append-only JSONL trajectory recording for M1 agent runs.'''

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from forge_core import __version__
from forge_core.events.conversation import (
    CompletionBlocked, ConversationEvent, ModelCallCompleted, ModelCallFailed, ModelCallStarted,
    ToolExecutionCompleted, ToolExecutionStarted, TurnCompleted, VerificationCompleted, WorkspaceChanged,
)
from forge_core.events.model import (
    ModelRetryScheduled, ModelResponseCompleted, ModelTextDelta, ModelReasoningDelta,
    ModelToolCallArgumentsDelta, ModelToolCallCompleted, ModelUsageUpdate,
)


from forge_core.observability.sanitize import (
    sanitize as sanitize,
    redact_text as redact_text,
    exception_diagnostics as exception_diagnostics,
)


class TrajectoryRecorder:
    '''Write compact, redacted runtime events without owning the Agent Loop.'''

    def __init__(self, path: Path) -> None:
        self.path = path
        self._model_started_at: dict[int, float] = {}
        self._tool_started_at: dict[str, float] = {}
        self._latest_usage: dict[str, Any] | None = None

    @classmethod
    def create(cls, directory: Path, *, session_metadata: dict | None = None) -> TrajectoryRecorder:
        '''Create one trajectory file for the current interactive session.'''
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')
        path = directory / f'{timestamp}-{uuid4().hex[:8]}.jsonl'
        recorder = cls(path)
        recorder._write('session_started', session_metadata or {})
        return recorder

    def record_user_message(self, content: str) -> None:
        self._write('user_message', {'content': sanitize(content)})

    def record_error(self, error: Exception) -> None:
        self._write(
            'turn_error',
            {
                'error_type': type(error).__name__,
                'message': redact_text(str(error)),
            },
        )

    def record_event(self, event: ConversationEvent) -> None:
        '''Record stable lifecycle events and skip high-volume stream deltas.'''
        if isinstance(event, (ModelTextDelta, ModelReasoningDelta, ModelToolCallArgumentsDelta)):
            return
        if isinstance(event, ModelUsageUpdate):
            self._latest_usage = asdict(event.usage)
            if event.request_usage is not None:
                self._latest_usage['last_request'] = asdict(
                    event.request_usage
                )
            self._latest_usage['model_calls'] = event.model_calls
            return
        if isinstance(event, ModelCallStarted):
            self._model_started_at[event.iteration] = time.perf_counter()
            self._latest_usage = None
            self._write('model_call_started', asdict(event))
            return
        if isinstance(event, ModelRetryScheduled):
            self._write('model_retry_scheduled', asdict(event))
            return
        if isinstance(event, ModelResponseCompleted):
            self._write('model_response_completed', asdict(event))
            return
        if isinstance(event, ModelCallCompleted):
            started_at = self._model_started_at.pop(event.iteration, None)
            payload: dict[str, Any] = asdict(event)
            payload['duration_seconds'] = elapsed_seconds(started_at)
            if self._latest_usage is not None:
                payload['turn_usage'] = self._latest_usage
            self._write('model_call_completed', payload)
            return
        if isinstance(event, ModelCallFailed):
            started_at = self._model_started_at.pop(event.iteration, None)
            payload = asdict(event)
            payload['duration_seconds'] = elapsed_seconds(started_at)
            self._write('model_call_failed', payload)
            return
        if isinstance(event, ModelToolCallCompleted):
            self._write(
                'tool_requested',
                {
                    'tool_call_id': event.tool_call.id,
                    'index': event.tool_call.index,
                    'name': event.tool_call.name,
                    'arguments': sanitize(event.tool_call.arguments),
                },
            )
            return
        if isinstance(event, ToolExecutionStarted):
            call = event.tool_call
            self._tool_started_at[call.id] = time.perf_counter()
            self._write(
                'tool_execution_started',
                {
                    'tool_call_id': call.id,
                    'name': call.name,
                    'arguments': sanitize(call.arguments),
                },
            )
            return
        if isinstance(event, ToolExecutionCompleted):
            call = event.tool_call
            result = event.result
            started_at = self._tool_started_at.pop(call.id, None)
            self._write(
                'tool_execution_completed',
                {
                    'tool_call_id': call.id,
                    'name': call.name,
                    'success': result.success,
                    'summary': redact_text(result.summary),
                    'error': (
                        sanitize(asdict(result.error))
                        if result.error is not None
                        else None
                    ),
                    'metadata': sanitize(result.metadata),
                    'duration_seconds': elapsed_seconds(started_at),
                },
            )
            return
        if isinstance(event, WorkspaceChanged):
            self._write('workspace_changed', asdict(event))
            return
        if isinstance(event, VerificationCompleted):
            self._write('verification_completed', asdict(event.evidence))
            return
        if isinstance(event, CompletionBlocked):
            self._write('completion_blocked', asdict(event))
            return
        if isinstance(event, TurnCompleted):
            result = event.result
            self._write(
                'turn_completed',
                {
                    'text': redact_text(result.text),
                    'usage': asdict(result.usage),
                    'last_request_usage': (
                        asdict(result.last_request_usage)
                        if result.last_request_usage is not None
                        else None
                    ),
                    'model_calls': result.model_calls,
                    'tool_calls': len(result.tool_calls),
                    'status': result.status,
                    'changed_paths': result.changed_paths,
                    'verification': (
                        asdict(result.verification)
                        if result.verification is not None
                        else None
                    ),
                    'completion_reasons': result.completion_reasons,
                    'completion_report': asdict(result.completion_report) if result.completion_report else None,
                },
            )

    def _write(self, event_type: str, payload: dict[str, Any]) -> None:
        record = {
            'type': event_type,
            'timestamp': datetime.now().astimezone().isoformat(),
            **sanitize(payload),
        }
        with self.path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(record, ensure_ascii=False, default=str))
            file.write('\n')


def elapsed_seconds(started_at: float | None) -> float | None:
    if started_at is None:
        return None
    return round(max(0.0, time.perf_counter() - started_at), 6)


def journal_events(path: Path, *, kinds=None) -> list[dict]:
    """Resolve selected types without touching payloads belonging to other consumers."""
    from forge_core.sessions.store import SessionStore
    return [{**record, 'payload': SessionStore.read_payload(record, path)}
            for record in SessionStore.read_records(path)
            if kinds is None or record['type'] in kinds]


def request_accounting(journal):
    """Read existing all-role observations; old root-only logs remain explicit."""
    from collections import Counter
    from dataclasses import asdict
    from forge_core.observability.usage import token_usage
    from forge_core.sessions.store import SessionStore
    records = SessionStore.read_records(journal)
    direct, observations, terminal_counts = [], [], []
    tool_ids = set()
    for record in records:
        kind = record.get('type')
        if kind not in {'observation', 'model_request_started', 'model_request_finished', 'tool_started', 'turn_completed'}:
            continue
        payload = SessionStore.read_payload(record, journal)
        if kind == 'turn_completed':
            count = (payload.get('statistics') or {}).get('model_requests')
            if count is not None:
                terminal_counts.append(count)
        elif kind != 'observation':
            direct.append((kind, payload))
        else:
            event = payload['event']
            attributes = event['attributes']
            if event['event_type'] == 'tool.intent':
                tool_ids.add(attributes['execution_id'])
            elif event['event_type'] == 'model.request.started':
                observations.append(('model_request_started', {
                    'request_id': attributes['model_request_id'], 'role': attributes['role']}))
            elif event['event_type'] in {'model.request.finished', 'model.request.failed'}:
                raw = attributes.get('raw_usage')
                usage = asdict(token_usage(attributes['provider'], raw)) if raw is not None else None
                observations.append(('model_request_finished', {
                    'request_id': attributes['model_request_id'], 'role': attributes['role'],
                    'outcome': 'completed' if event['event_type'] == 'model.request.finished' else 'failed',
                    'reason': attributes.get('error_kind', ''), 'usage': usage,
                    'usage_is_final': attributes.get('usage_is_final')}))
    all_roles = bool(observations)
    started, finished, tools = {}, {}, 0
    for kind, payload in observations if all_roles else direct:
        if kind == 'tool_started':
            tools += 1
            continue
        bucket = started if kind == 'model_request_started' else finished
        identity = payload['request_id']
        if identity in bucket:
            raise ValueError('Duplicate model request event')
        bucket[identity] = payload
    if finished.keys() - started.keys():
        raise ValueError('Finished request has no recorded start')
    totals = {key: 0 for key in ('input_tokens', 'output_tokens',
                                'cache_creation_input_tokens', 'cache_read_input_tokens')}
    unknown = []
    for identity in started:
        entry = finished.get(identity, {})
        usage = entry.get('usage')
        if usage is None or entry.get('usage_is_final') is not True:
            unknown.append(identity)
        if usage is not None:
            for key in totals:
                totals[key] += usage[key]
    expected = sum(terminal_counts) if terminal_counts else None
    complete = expected is not None and expected == len(started)
    return {'observed_requests': len(started), 'observed_tool_calls': len(tool_ids) if all_roles else tools,
            'accounting_complete': complete, 'terminal_shared_requests': expected,
            'missing_request_count': max(0, expected - len(started)) if expected is not None else None,
            'request_roles': dict(Counter(entry.get('role', 'root_unclassified') for entry in started.values())),
            'all_roles': all_roles,
            'reported_usage': totals if any(entry.get('usage') is not None for entry in finished.values()) else None,
            'usage_complete': not unknown and complete, 'unknown_usage_request_ids': unknown,
            'unfinished_request_ids': sorted(started.keys() - finished.keys()),
            'request_outcomes': [{key: entry.get(key) for key in ('request_id', 'role', 'outcome', 'reason', 'usage_is_final')}
                                 for entry in finished.values()]}


def journal_completeness(events, *, truncated_tail=False) -> dict:
    turns, ended, requests, finishes, inputs, tools, tool_ends = set(), set(), {}, {}, {}, set(), set()
    chunks, results = {}, set()
    jobs, job_ends = set(), {}
    for event in events:
        kind, payload = event['type'], event['payload']
        turn = event.get('turn_id') or payload.get('turn_id')
        if kind == 'turn_started': turns.add(turn)
        elif kind in {'turn_completed', 'turn_cancelled', 'turn_error'}: ended.add(turn)
        elif kind == 'model_input_snapshot': inputs[payload['sha256']] = payload
        elif kind == 'model_request_started': requests[payload['request_id']] = payload
        elif kind == 'model_request_finished': finishes[payload['request_id']] = payload
        elif kind == 'model_request_chunk':
            key = payload['request_id']
            chunks[key] = chunks.get(key, 0) + len(payload.get('text', ''))
        elif kind == 'tool_started': tools.add((turn, payload['tool_call_id']))
        elif kind == 'tool_completed': tool_ends.add((turn, payload['tool_call_id']))
        elif kind == 'job_started': jobs.add(payload['job_id'])
        elif kind == 'job_finished': job_ends[payload['job_id']] = payload['state']
        elif kind == 'tool_result_message':
            for block in payload.get('message', {}).get('content', []):
                if isinstance(block, dict) and block.get('type') == 'tool_result':
                    results.add((turn, block['tool_use_id']))
    closed = (bool(turns) and turns <= ended and requests.keys() <= finishes.keys()
              and tools <= tool_ends and jobs <= job_ends.keys() and not truncated_tail)
    problems = []
    if not closed: problems.append('open_lifecycle')
    if not requests: problems.append('no_model_requests')
    if tools - results: problems.append('missing_tool_results')
    from forge_core.runtime.request_snapshot import RequestSnapshot
    for key, request in requests.items():
        snapshot, finish = inputs.get(request.get('input_sha256')), finishes.get(key, {})
        if snapshot is None:
            problems.append('missing_model_input')
        else:
            RequestSnapshot.restore(snapshot)
        if finish.get('response_complete') is not True or finish.get('outcome') != 'completed':
            problems.append('incomplete_response')
        if finish.get('text_characters', 0) != chunks.get(key, 0):
            problems.append('missing_response_text')
    return {'record_closed': closed, 'responses_complete': not problems,
            'problems': sorted(set(problems)), 'model_requests': len(requests),
            'active_jobs': sorted(jobs - job_ends.keys()),
            'transferred_jobs': sorted(key for key, state in job_ends.items() if state == 'handed_off')}


def journal_to_openai(path: Path, *, secrets=()) -> list[dict]:
    """OpenAI messages JSONL rows, one per attempt, including partial failures.

    Messages contain the observed input and response. Diagnostics, partial tool
    arguments and full execution results remain in metadata, never invented as
    valid assistant tool calls. This is an export, not a replay or training gate.
    """
    from hashlib import sha256
    from forge_core.models.providers.chat_stream import chat_messages
    from forge_core.observability.options import redact
    events = journal_events(path)
    completeness = journal_completeness(events, truncated_tail=not path.read_bytes().endswith(b'\n'))
    snapshots, requests, finishes, text, reasoning, partial, results, states = {}, [], {}, {}, {}, {}, {}, {}
    turns, terminals = {}, {}
    jobs = {}
    for event in events:
        kind, payload, turn = event['type'], event['payload'], event.get('turn_id')
        key = payload.get('request_id')
        if kind == 'turn_started': turns[turn] = payload
        elif kind in {'turn_completed', 'turn_error', 'turn_cancelled'}: terminals[turn] = {'type': kind, **payload}
        elif kind == 'model_input_snapshot': snapshots[payload['sha256']] = payload['request']
        elif kind == 'model_request_started': requests.append(event)
        elif kind == 'model_request_finished': finishes[key] = payload
        elif kind == 'model_request_chunk': text.setdefault(key, []).append(payload['text'])
        elif kind == 'model_reasoning_chunk': reasoning.setdefault(key, []).append(payload['text'])
        elif kind == 'model_tool_chunk': partial.setdefault(key, []).append(payload)
        elif kind == 'model_provider_state': states[key] = payload
        elif kind == 'tool_completed': results[(turn, payload['tool_call_id'])] = payload
        elif kind in {'job_started', 'job_retained', 'job_finished'}:
            origin = payload.get('origin_turn_id') or turn
            jobs.setdefault((origin, payload['tool_call_id']), []).append(
                {'type':kind, 'recorded_turn_id':turn, 'payload':payload})
    rows, represented = [], set()
    digest = sha256(path.read_bytes()).hexdigest()
    for event in requests:
        start, turn = event['payload'], event.get('turn_id')
        represented.add(turn)
        key = start['request_id']
        request = snapshots.get(start.get('input_sha256'), {})
        finish = finishes.get(key, {})
        blocks = list((finish.get('tool_blocks') or {}).values())
        calls = [{'id': block['id'], 'type': 'function', 'function': {'name': block['name'],
                    'arguments': json.dumps(redact(sanitize(block['arguments']), secrets), ensure_ascii=False)}}
                 for block in blocks if block.get('complete') and 'arguments' in block]
        messages = chat_messages(redact(sanitize(request.get('messages', [])), secrets), request.get('system'), deepseek=False)
        content = ''.join(text.get(key, []))
        if content or calls:
            messages.append({'role': 'assistant', 'content': content, **({'tool_calls': calls} if calls else {})})
        tools = [{'type': 'function', 'function': {'name': tool['name'],
                  'description': tool.get('description', ''), 'parameters': tool['input_schema']}}
                 for tool in request.get('tools') or ()]
        rows.append({'messages': messages, 'tools': tools, 'metadata': {
            'journal_sha256': digest, 'session_id': event['session_id'], 'turn_id': turn,
            'request_id': key, 'input_sha256': start.get('input_sha256'),
            'status': finish.get('outcome', 'incomplete'), 'request': {**start, **finish},
            'reasoning': ''.join(reasoning.get(key, [])), 'partial_tools': partial.get(key, []),
            'provider_state': states.get(key), 'turn_outcome': terminals.get(turn),
            'tool_results': [results[(turn, call['id'])] for call in calls if (turn, call['id']) in results],
            'command_jobs': [job for call in calls for job in jobs.get((turn, call['id']), ())],
            'completeness': completeness}})
    for turn in turns.keys() - represented:
        rows.append({'messages': [{'role': 'user', 'content': turns[turn]['prompt']}], 'tools': [],
            'metadata': {'journal_sha256': digest, 'turn_id': turn, 'request_id': None,
                         'status': 'no_model_request', 'turn_outcome': terminals.get(turn), 'completeness': completeness,
                         'command_jobs': [job for (origin, _), events in jobs.items() if origin == turn for job in events]}})
    return redact(sanitize(rows), secrets)


def journal_to_atif(path: Path, *, secrets=(), exporter_version: str = __version__) -> dict:
    """Offline ATIF v1.7 projection of Journal facts; no inferred private reasoning."""
    from hashlib import sha256
    from forge_core.observability.options import redact
    events = journal_events(path)
    if not events:
        raise ValueError('Journal contains no events.')
    complete = journal_completeness(events, truncated_tail=not path.read_bytes().endswith(b'\n'))
    inputs, starts, texts, reasoning, partial_tools, steps, tool_steps = {}, {}, {}, {}, {}, [], {}
    tool_results = {}
    for event in events:
        if event['type'] == 'tool_result_message':
            message = event['payload'].get('message', event['payload'])
            for block in message.get('content', []):
                if isinstance(block, dict) and block.get('type') == 'tool_result':
                    tool_results[(event.get('turn_id'), block['tool_use_id'])] = block
    def step(source, message, event, **fields):
        value = {'step_id': len(steps) + 1, 'source': source, 'message': message,
                 'timestamp': event.get('timestamp'), 'extra': {'journal_event_uuid': event['uuid'],
                     'turn_id': event.get('turn_id'), **fields.pop('extra', {})}, **fields}
        steps.append(value)
        return value
    for event in events:
        kind, payload = event['type'], event['payload']
        if kind == 'model_input_snapshot': inputs[payload['sha256']] = payload
        elif kind == 'turn_started': step('user', payload['prompt'], event)
        elif kind == 'model_request_started': starts[payload['request_id']] = event
        elif kind == 'model_request_chunk': texts.setdefault(payload['request_id'], []).append(payload.get('text', ''))
        elif kind == 'model_reasoning_chunk': reasoning.setdefault(payload['request_id'], []).append(payload.get('text', ''))
        elif kind == 'model_tool_chunk':
            key = payload['request_id']
            block = partial_tools.setdefault(key, {}).setdefault(str(payload['index']), {'partial_json': ''})
            block.update({key: value for key, value in payload.items() if key not in {'partial_json', 'turn_id'}})
            block['partial_json'] += payload.get('partial_json', '')
        elif kind == 'model_request_finished':
            key = payload['request_id']
            snapshot = inputs.get(payload.get('input_sha256'), {})
            blocks = payload.get('tool_blocks') or {}
            calls = [{'tool_call_id': block['id'], 'function_name': block['name'], 'arguments': block['arguments']}
                     for block in blocks.values() if block.get('complete') and 'arguments' in block]
            value = step('agent', ''.join(texts.pop(key, [])), event,
                reasoning_content=''.join(reasoning.pop(key, [])) or None,
                model_name=payload.get('returned_model') or payload.get('requested_model'), llm_call_count=1,
                tool_calls=calls or None, extra={'request': payload, 'actual_model_input': snapshot.get('request'),
                    'partial_tools': partial_tools.get(key, {}), 'incomplete': payload.get('response_complete') is not True})
            for call in calls: tool_steps[(event.get('turn_id'), call['tool_call_id'])] = value
            starts.pop(key, None)
        elif kind == 'tool_completed':
            value = tool_steps.get((event.get('turn_id'), payload['tool_call_id']))
            if value:
                block = tool_results.get((event.get('turn_id'), payload['tool_call_id']), {})
                value.setdefault('observation', {'results': []})['results'].append({
                    'source_call_id': payload['tool_call_id'],
                    'content': json.dumps(redact(sanitize(payload.get('result', {}).get('content', block.get('content'))), secrets), ensure_ascii=False), 'extra': payload})
        elif kind in {'job_started', 'job_retained', 'job_finished'}:
            step('system', kind, event, extra={'command_job':payload, 'recorded_turn_id':event.get('turn_id')})
        elif kind in {'context_compacted', 'session_resumed', 'session_forked', 'conversation_rewound', 'turn_completed', 'turn_error', 'turn_cancelled'}:
            step('system', kind, event, extra={'relationship': payload})
    for key, event in starts.items():
        step('agent', ''.join(texts.get(key, [])), event, llm_call_count=1,
             reasoning_content=''.join(reasoning.get(key, [])) or None,
             extra={'request_id': key, 'incomplete': True, 'partial_tools': partial_tools.get(key, {})})
    if not steps:
        step('system', 'No conversation messages are available.', events[0])
    writers = set()
    for event in events:
        if event['type'] not in {'session_started', 'session_resumed'}:
            continue
        metadata = event['payload']
        if metadata.get('writer') == 'forge-core':
            writers.add(('ForgeCore', metadata.get('forge_core_version', 'unknown')))
        else:
            writers.add(('ForgeCode', metadata.get('forge_version', 'unknown')))
    names = {name for name, _ in writers}
    versions = sorted({version for _, version in writers})
    value = {'schema_version': 'ATIF-v1.7', 'session_id': events[0]['session_id'],
             'agent': {'name': next(iter(names)) if len(names) == 1 else 'mixed',
                       'version': versions[0] if len(writers) == 1 else 'mixed'}, 'steps': steps,
             'extra': {'journal_sha256': sha256(path.read_bytes()).hexdigest(), 'completeness': complete,
                       'exporter_version': exporter_version, 'recorded_agent_versions': versions,
                       'usage': 'diagnostic', 'redacted': True}}
    # Sharing projection only: raw Journal stays private and unmodified.
    shared = redact(sanitize(value), secrets)
    # ATIF omits absent optional step fields. Preserve nulls in diagnostic metadata.
    shared['steps'] = [{k: v for k, v in item.items() if v is not None} for item in shared['steps']]
    return shared
