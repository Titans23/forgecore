"""Provider-independent session state for the shared conversation loop."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing, nullcontext
from typing import Any

from forge_core.agents import CORE_SYSTEM_PROMPT
from forge_core.context.manager import ContextManager
from forge_core.hooks import HookEvent, HookOutcome
from forge_core.messages import UserInput, input_text, normalize_input
from forge_core.observability.recorder import JournalRecorder
from forge_core.permissions.policy import SessionPolicy
from forge_core.models.capabilities import ModelCapabilities
from forge_core.runtime.executor import ToolExecutor
from forge_core.runtime.policy import NeutralPolicy
from forge_core.events.conversation import (
    ConversationEvent, ToolExecutionStarted, ToolExecutionCompleted, TurnCompleted,
)
from forge_core.models.client import ModelClient
from forge_core.runtime.turn_state import execution_status_for_result
from forge_core.sessions.inbox import SessionInbox


class _TurnHistory(ContextManager):
    """Only mutate the runner's private list, never the caller's initial history."""

    def _commit_summary(self, original, compacted):
        original[:] = compacted

    def persist_tool_result_message(self, message):
        from forge_core.context.compactor import persist_large_tool_results
        return tuple(persist_large_tool_results([message], self._directory('tool-results'), self.config))


class Conversation:
    recorder_type = JournalRecorder
    active_task = None

    def __init__(
        self, client: ModelClient, *, system_prompt=None, tools=None, registry=None,
        initial_messages=None, session_journal=None, permission_manager=None,
        handlers=None, hook_manager=None, turn_policy=None, context_config=None,
        artifact_dir=None, event_recorder=None, caller_deadline=None,
        max_parallel_tools=10, max_protocol_recoveries=2, max_tool_protocol_recoveries=6,
        max_output_continuations=2,
    ):
        self.initialize_session(
            client, tools=tools, registry=registry, system_prompt=system_prompt, permission_manager=permission_manager,
            initial_messages=initial_messages, session_journal=session_journal, hook_manager=hook_manager,
            event_recorder=event_recorder, caller_deadline=caller_deadline, max_parallel_tools=max_parallel_tools,
            max_protocol_recoveries=max_protocol_recoveries, max_tool_protocol_recoveries=max_tool_protocol_recoveries,
            max_output_continuations=max_output_continuations)
        self.context = _TurnHistory(self.messages, context_config, artifact_dir=artifact_dir)
        self.turn_policy = turn_policy if turn_policy is not None else NeutralPolicy(self.completion_checks)
        self.tool_executor = ToolExecutor(
            registry, self.permission_manager, handlers=handlers, session_journal=session_journal,
            hook_runner=self._emit_hook, hook_context_sink=self._queue_hook_context,
        ) if registry is not None else None

    def initialize_session(self, client, *, tools, registry, system_prompt, permission_manager,
                           initial_messages, session_journal, hook_manager, event_recorder,
                           caller_deadline, max_parallel_tools, max_protocol_recoveries,
                           max_tool_protocol_recoveries, max_output_continuations):
        """Initialize common state once, before a host binds domain tools."""
        if tools is not None and registry is not None:
            raise ValueError('Pass tools or registry, not both.')
        if type(max_parallel_tools) is not int or max_parallel_tools < 1:
            raise ValueError('max_parallel_tools must be a positive integer')
        if max_protocol_recoveries < 0 or max_tool_protocol_recoveries < 1 or max_output_continuations < 0:
            raise ValueError('Invalid recovery limits')
        self.max_parallel_tools = max_parallel_tools
        self.max_protocol_recoveries = max_protocol_recoveries
        self.max_tool_protocol_recoveries = max_tool_protocol_recoveries
        self.max_output_continuations = max_output_continuations
        self.client = client
        self.system_prompt = CORE_SYSTEM_PROMPT if system_prompt is None else system_prompt
        self.registry = registry
        self.tools = tools
        self.permission_manager = permission_manager if permission_manager is not None else SessionPolicy()
        self.event_recorder = event_recorder
        self.caller_deadline = caller_deadline
        self.turn_baseline_handler = None
        self._init_history(initial_messages, session_journal, hook_manager)
        self.retired_model_clients = []
        self.role_model_clients = {}
        self.completion_checks = {}

    def role_client(self, role, create):
        if role not in self.role_model_clients:
            self.role_model_clients[role] = create()
        return self.role_model_clients[role]

    def _init_history(self, initial_messages, session_journal, hook_manager):
        from copy import deepcopy
        self._messages = deepcopy(list(initial_messages or ()))
        self.session_journal = session_journal
        self.inbox = SessionInbox(lambda: self.session_journal)
        self._running = False
        self._close_task = None
        self.hook_manager = hook_manager
        self._hooks_started = False
        self._pending_hook_context = []
        self._persisted_event_keys = set()
        self._persisted_turn_events = set()
        self._kernel_owns_events = False
        self.turn_state = None

    async def run_child(self, prompt, definition, *, role="worker"):
        from forge_core.runtime.children import run_child
        return await run_child(self, prompt, definition, role=role)

    def _accepts_images(self):
        capabilities = getattr(self.client, 'capabilities', None)
        return not isinstance(capabilities, ModelCapabilities) or capabilities.accepts_images

    def _tool_definitions(self):
        return self.registry.definitions if self.registry is not None else self.tools

    def _permission_filtered_tools(self, tools):
        return tools

    def _permission_system_context(self):
        return 'Only explicitly authorized tool calls may be executed.'

    def summary_model_client(self):
        return self.client

    def _bind_turn(self):
        pass

    @property
    def messages(self):
        return self._messages

    @messages.setter
    def messages(self, value):
        self._messages[:] = value

    def queue_input(self, prompt: UserInput, *, follow_up=False) -> str:
        if self._close_task is not None:
            raise RuntimeError('Conversation is closed')
        prompt = normalize_input(prompt)
        if isinstance(prompt, list) and any(block['type'] == 'image' for block in prompt):
            if not self._accepts_images():
                raise ValueError('Configured model adapter does not support image input')
        return self.inbox.queue(prompt, follow_up=follow_up)

    async def stream(self, prompt: UserInput, *, input_id=None) -> AsyncIterator[ConversationEvent]:
        '''Compatibility entry point delegated to the turn runner.'''
        prompt = normalize_input(prompt)
        if self._running or self._close_task is not None or getattr(self, '_switching', False):
            raise RuntimeError('Conversation is closed or already running a turn')
        if input_id is not None and not any(item['id'] == input_id and item['content'] == prompt
                                           for item in self.inbox.pending):
            raise ValueError('Queued input is missing or differs from the submitted content')
        if isinstance(prompt, list) and any(block['type'] == 'image' for block in prompt):
            if not self._accepts_images():
                raise ValueError('Configured model adapter does not support image input')
        from forge_core.runtime.runner import TurnRunner
        runner = TurnRunner(self)
        from forge_core.observability.events import current
        inherited=current()
        recorder=(self.recorder_type(self.session_journal,scope=getattr(self.session_journal,'observation_scope',None),
                  scope_sink=getattr(self.session_journal,'observation_scope_sink',None)) if self.session_journal else inherited)
        # Admission may await a host lease. Reserve the session before yielding control.
        runner.state.goal = input_text(prompt)
        runner.ctx.messages[:] = self.messages
        self._running = True
        try:
            async with runner.policy.enter(runner.ctx):
                with recorder.turn(nested=self.session_journal is None) if recorder else nullcontext():
                    if self.turn_baseline_handler is not None:
                        baseline = self.turn_baseline_handler()
                        if baseline is not None:
                            await baseline
                    async with aclosing(runner.run(prompt, input_id=input_id)) as stream:
                        async for event in stream:
                            if self.event_recorder is not None:
                                self.event_recorder.record(event)
                            yield event
        finally:
            self._running = False

    def record_model_request(self, kind: str, attributes: dict[str, Any]) -> None:
        if self.session_journal is not None:
            self.session_journal.append(kind, attributes)
        if self.event_recorder is not None:
            self.event_recorder.record_request(kind, attributes)
        from forge_core.observability.events import current
        recorder=current()
        if recorder:
            recorder.record_request(kind,attributes)

    async def session_start(self, *, source: str = 'new') -> None:
        '''Emit SessionStart at most once for the active session.'''
        if self.session_journal is not None and self.session_journal.deferred:
            return
        if self._hooks_started:
            return
        self._hooks_started = True
        outcome = await self._emit_hook(
            HookEvent(
                name='SessionStart',
                session_id=self._session_id(),
                payload={'source': source},
            )
        )
        self._queue_hook_context(outcome)

    async def session_end(self, *, reason: str = 'exit') -> None:
        '''Emit SessionEnd once before the current session is closed.'''
        if not self._hooks_started:
            return
        await self._emit_hook(
            HookEvent(
                name='SessionEnd',
                session_id=self._session_id(),
                payload={'reason': reason},
            )
        )
        self._hooks_started = False

    async def _emit_hook(self, event: HookEvent) -> HookOutcome:
        if self.hook_manager is None:
            return HookOutcome(arguments=event.arguments)
        outcome = await self.hook_manager.emit(event)
        journal = self.session_journal
        if journal is not None:
            for execution in outcome.executions:
                journal.record_hook_execution(
                    execution.as_dict(),
                    tool_name=event.tool_name,
                    tool_call_id=event.tool_call_id,
                    paths=event.paths,
                )
        return outcome

    def _queue_hook_context(self, outcome: HookOutcome) -> None:
        self._pending_hook_context.extend(outcome.additional_context)

    def _session_id(self) -> str | None:
        return (
            self.session_journal.session_id
            if self.session_journal is not None
            else None
        )

    def record_session_event(self, event: ConversationEvent) -> None:
        '''Persist runtime boundaries needed for safe session recovery.'''
        journal = self.session_journal
        if journal is None:
            return
        if self._kernel_owns_events and isinstance(event, (ToolExecutionStarted, ToolExecutionCompleted)):
            return  # ToolExecutor owns the durable lifecycle, even without a consumer.
        if isinstance(event, ToolExecutionStarted):
            call = event.tool_call
            key = ('started', call.id)
            if key in self._persisted_event_keys:
                return
            self._persisted_event_keys.add(key)
            journal.record_tool_started(
                call.id,
                call.name,
                (
                    self.registry.audit_arguments(call.name, call.arguments)
                    if self.registry is not None
                    else call.arguments
                ),
                provenance=(
                    self.registry.provenance(call.name)
                    if self.registry is not None
                    else None
                ),
            )
        elif isinstance(event, ToolExecutionCompleted):
            call = event.tool_call
            key = ('completed', call.id)
            if key in self._persisted_event_keys:
                return
            self._persisted_event_keys.add(key)
            journal.record_tool_completed(
                call.id,
                call.name,
                event.result.success,
                provenance=(
                    {
                        key: event.result.metadata[key]
                        for key in ('source', 'server', 'remote_tool')
                        if key in event.result.metadata
                    }
                    or (
                        self.registry.provenance(call.name)
                        if self.registry is not None
                        else {}
                    )
                ),
                status=execution_status_for_result(event.result),
                error_code=(
                    event.result.error.code
                    if event.result.error is not None
                    else None
                ),
                workspace_revision=optional_int(
                    event.result.metadata.get('workspace_revision')
                ),
                environment_epoch=optional_int(
                    event.result.metadata.get('environment_epoch')
                ),
            )
        elif isinstance(event, TurnCompleted):
            event_key = event.event_id
            if event_key in self._persisted_turn_events:
                return
            self._persisted_turn_events.add(event_key)
            journal.record_turn_completed(
                self.messages,
                self.active_task,
                event.result,
            )

    def record_session_error(self, error: Exception) -> None:
        if self.session_journal is None or self.session_journal.write_uncertain:
            return
        from forge_core.sessions.errors import SessionError
        try:
            self.session_journal.record_error(error)
        except (OSError, SessionError) as reporting_error:
            error.add_note(f'Could not record the turn error: {reporting_error}')


    async def _close_jobs(self):
        pass

    async def _close_extensions(self):
        pass

    def _model_clients(self):
        return (self.client, *self.retired_model_clients, *self.role_model_clients.values())

    async def _close_backend(self):
        return None

    async def runtime_close(self, *, reason: str = 'exit') -> dict | None:
        """Drain the owned resources once; children only close their own clients."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_runtime(reason=reason))
        return await asyncio.shield(self._close_task)

    async def _close_runtime(self, *, reason: str) -> dict | None:
        cleanup = None
        plugin_cleanup = None
        failures = []
        model_cleanup_error = None
        try:
            await self._close_jobs()
        except (Exception, asyncio.CancelledError) as error:
            failures.append(type(error).__name__)
        try:
            await self.session_end(reason=reason)
        except (Exception, asyncio.CancelledError) as error:
            failures.append(type(error).__name__)
        try:
            await self._close_extensions()
        except (Exception, asyncio.CancelledError) as error:
            failures.append(type(error).__name__)
        finally:
            try:
                seen = set()
                for client in self._model_clients():
                    if client is not None and id(client) not in seen:
                        seen.add(id(client))
                        close = getattr(client, 'aclose', None)
                        if close is not None:
                            try:
                                await close()
                            except (Exception, asyncio.CancelledError) as error:
                                failures.append(type(error).__name__)
                                model_cleanup_error = model_cleanup_error or type(error).__name__
            finally:
                try:
                    cleanup = await self._close_backend()
                finally:
                    host = getattr(self, 'plugin_host', None)
                    if host is not None:
                        plugin_cleanup = await host.close()
        if failures or plugin_cleanup and plugin_cleanup['state'] != 'clean':
            return {'state': 'unknown', 'plugins': plugin_cleanup, 'backend': cleanup,
                    'client_errors': failures, 'model_cleanup_error': model_cleanup_error}
        return cleanup or plugin_cleanup


def optional_int(value: object) -> int | None:
    '''Parse optional numeric execution metadata without trusting its shape.'''
    if isinstance(value, bool):
        return None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
