'''The single model/tool turn loop, independent of product event consumers.'''

from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import asdict
from time import monotonic
from typing import TYPE_CHECKING

from forge_core.hooks import HookEvent
from forge_core.runtime.model_observation import ObservedModelClient
from forge_core.models.errors import ModelCallError, ModelOutputTruncatedError, ModelProtocolError
from forge_core.models.errors import ModelResponseError
from forge_core.messages import build_assistant_message, build_tool_result_message
from forge_core.events.conversation import (
    ModelCallCompleted, ModelCallFailed, ModelCallStarted, ToolExecutionCompleted, TurnCompleted, TurnResult,
)
from forge_core.events.model import (
    ModelTextDelta, ModelReasoningDelta, ModelToolCallCompleted, ModelUsageUpdate, ToolCall,
    ModelProviderState, ModelResponseCompleted, ModelToolCallStarted, ModelToolCallArgumentsDelta,
)
from forge_core.runtime.turn_state import TurnState, add_usage, parent_turn
from forge_core.runtime.ports import TurnContext
from forge_core.runtime.deadline import _CallerDeadlineExceeded, before_deadline
from forge_core.tool_types import ToolResult

if TYPE_CHECKING:
    from forge_core.runtime.agent_loop import Conversation


def _place_request_context(messages, prefix, sections, positions, hook_context=''):
    """Keep one copy of each live section, at the boundary where it last changed."""
    end = len(messages)
    current = {text: positions.get(text, end) for text in sections if text}
    positions.clear()
    positions.update(current)
    groups = {}
    if prefix:
        groups[0] = [prefix]
    for text, index in current.items():
        groups.setdefault(index, []).append(text)
    if hook_context:
        groups.setdefault(end, []).append(hook_context)
    result = list(messages)
    for index in sorted(groups, reverse=True):
        result.insert(index, {'role': 'user', 'content':
            '[ForgeCode current context]\n' + '\n\n'.join(groups[index])})
    return result


class TurnRunner:
    '''Orchestrate requests, bounded tool batches, evidence and one terminal path.

    No recovery phase owns a tool list or grants permission. Usage counters
    describe execution; they do not terminate a valid diagnostic strategy.
    '''

    def __init__(self, conversation: Conversation) -> None:
        self.conversation = conversation
        self.state = TurnState(parent=parent_turn.get())
        if self.state.parent is not None:
            self.state.request_event_sink = self.state.parent.request_event_sink
        self.calls: list[ToolCall] = []
        self.messages: list[dict] = []
        self.checkpoint_id: str | None = None
        self.ctx = TurnContext(self.state, self.messages, conversation.caller_deadline, self._feedback)
        self.policy = conversation.turn_policy.for_turn(self.ctx)
        self.interruption: dict | None = None
        self.finished = False
        self.output_continuations = 0
        self.continued_text = ''
        self.reactive_compaction_used = False
        self.batch_active = False
        self.pending_feedback: list[str] = []
        self.context_positions: dict[str, int] = {}
        self.consecutive_tool_protocol_errors = 0
        self.deadline_warning_sent = False

    @property
    def terminal(self):
        return self.ctx.terminal

    @terminal.setter
    def terminal(self, value):
        self.ctx.terminal = value

    @property
    def tracker(self):
        return self.policy.tracker

    @property
    def delivery_repair_reasons(self):
        return self.policy.delivery_repair_reasons

    def _offer_delivery_repair(self, reasons):
        return self.policy._offer_delivery_repair(reasons)

    async def _finish_declaration(self, result):
        return await self.policy._finish_declaration(result)

    async def _review_delivery(self, result):
        return await self.policy._review_delivery(result)

    @property
    def journal(self):
        return self.conversation.session_journal

    async def run(self, prompt: str, *, input_id=None):
        from forge_core.messages import input_text, normalize_input
        content = normalize_input(prompt)
        prompt = input_text(content)
        c = self.conversation
        c.turn_state = self.state
        c._kernel_owns_events = True
        self.state.goal = prompt
        self.messages[:] = c.messages
        self.policy.begin(prompt)
        try:
            if self.journal is not None:
                self.journal.commit()
                self.journal.record_turn_started(prompt, c.active_task)
            user_message = {'role': 'user', 'content': prompt if content is None else content}
            self.messages.append(user_message)
            if self.journal is not None:
                self.journal.record_user_message(user_message, c.active_task, input_id=input_id)
            if input_id is not None:
                c.inbox.consumed(input_id)
            await self._before_deadline(lambda: self._prepare_turn(prompt))
            async with aclosing(self._loop()) as stream:
                while not self.finished:
                    try:
                        event = await self._before_deadline(lambda: anext(stream))
                    except StopAsyncIteration:
                        break
                    yield event
        except _CallerDeadlineExceeded:
            await self.policy.cancel(retain=True)
            c.inbox.defer_steering()
            reason = 'Caller deadline reached; active work was cancelled. Partial effects may remain.'
            if self.journal is not None:
                self.journal.append('caller_deadline_exceeded', {
                    'source': 'caller_deadline', 'reason': reason,
                    'deadline': c.caller_deadline,
                })
            yield await self._finish('failed', 'caller_deadline_exceeded', reason, (reason,))
        except (asyncio.CancelledError, GeneratorExit) as error:
            await self.policy.cancel()
            c.inbox.defer_steering()
            if self.journal is not None and not self.finished:
                from forge_core.observability.sanitize import exception_diagnostics
                diagnostic = exception_diagnostics(error)
                source = ('consumer_closed' if isinstance(error, GeneratorExit) else
                          'caller_cancelled' if asyncio.current_task().cancelling() else 'upstream_cancelled')
                details = self.interruption or {'source': source, 'exception': diagnostic}
                self._commit_messages()
                self.journal.record_turn_cancelled(
                    details.get('reason') or diagnostic[0]['message'] or f'Turn interrupted: {source}; no further reason supplied.',
                    details=details,
                )
            raise
        except Exception as error:
            await self.policy.cancel()
            self._commit_messages()
            c.record_session_error(error)
            raise
        finally:
            c._kernel_owns_events = False

    async def _before_deadline(self, operation):
        return await before_deadline(operation, self.conversation.caller_deadline, clock=monotonic)

    async def _prepare_turn(self, prompt: str) -> None:
        c = self.conversation
        from forge_core.observability.events import current
        recorder=current()
        if self.journal is not None or c.event_recorder is not None or recorder:
            self.state.request_event_sink = c.record_model_request
        if c.tool_executor is not None:
            c.tool_executor.session_journal = self.journal
        c._bind_turn()
        await c.session_start(source='stream')
        c._persisted_event_keys.clear()
        self.ctx.messages = self.messages
        delta = await self.policy.enrich(self.ctx)
        self.checkpoint_id = delta.checkpoint_id
        self._commit_messages()

    def _tools(self):
        c = self.conversation
        definitions = c._permission_filtered_tools(c._tool_definitions())
        return self.policy.filter_tools(definitions)

    def _system(self) -> str:
        return self.policy.system(self.conversation.system_prompt)

    def _request_context(self, tools) -> tuple[str, tuple[str, ...]]:
        names = [item['name'] for item in tools or ()]
        common = '\n\n'.join((
            self.conversation._permission_system_context(),
            '[Runtime request tools]\nOnly the following tools are included in this model request: '
            + (', '.join(names) or 'none'),
        ))
        deadline = self._deadline_context()
        return self.policy.request_parts(common, names, deadline)

    def _deadline_context(self):
        deadline = self.conversation.caller_deadline
        if deadline is None:
            return ''
        remaining = max(0, deadline - monotonic())
        warning = ''
        if remaining <= 120 and not self.deadline_warning_sent:
            self.deadline_warning_sent = True
            warning = ' Time is nearly exhausted: prioritize the requested artifact and a focused final check; avoid optional repeated checks.'
            if self.journal is not None:
                self.journal.append('caller_deadline_warning', {'remaining_seconds': remaining})
        note = self.policy.deadline_note
        return (f'[Caller deadline]\nApproximately {remaining:.0f} seconds remain until the caller cutoff. '
                'This is an external deadline, not a Harness budget.' + note + warning)

    async def _compact(self, system: str, tools, *, force: bool = False) -> str | None:
        c = self.conversation
        kwargs = dict(
            system_prompt=system, tools=tools,
            context_window_tokens=getattr(c.client, 'context_window', None),
            reserved_output_tokens=getattr(c.client, 'max_tokens', 0),
        )
        try:
            if not force and not c.context.compaction_required(self.messages, **kwargs):
                return None
        except ValueError as error:
            return str(error)
        outcome = await c._emit_hook(HookEvent(
            name='BeforeCompact', session_id=c._session_id(),
            payload={'automatic': not force, 'message_count': len(self.messages)},
        ))
        c._queue_hook_context(outcome)
        if not outcome.allowed:
            return
        from forge_core.observability.events import current, active, bind
        from contextlib import nullcontext
        recorder=current()
        scope=active.get().scope.child() if recorder else None
        if recorder:
            recorder.compaction_started(scope,self.messages,'forced' if force else 'automatic')
        try:
            with bind(recorder,scope,branch=active.get().branch,role=active.get().role) if recorder else nullcontext():
                report = await c.context.compact_history(
                    self.messages, ObservedModelClient(c.summary_model_client(), self.state, 'compaction'),
                    force=force, task_goal=self.state.goal, **kwargs,
                )
        except BaseException as error:
            if recorder:
                recorder.compaction_finished(scope,self.messages,None,error)
            raise
        if recorder:
            recorder.compaction_finished(scope,self.messages,report)
        if report is not None and report.success:
            self.context_positions.clear()
            if self.journal is not None:
                self.journal.record_context_compacted(self.messages)
        self._commit_messages()
        return report.reason if report is not None and not report.success else None

    async def _loop(self):
        c = self.conversation
        while True:
            self._admit_steering()
            tools = self._tools()
            system = self._system()
            prefix, sections = self._request_context(tools)
            context = '\n\n'.join(filter(None, (prefix, *sections)))
            # Account for the request-only context without persisting obsolete
            # runtime/evidence copies in conversation history.
            compaction_error = await self._compact(system + '\n\n' + context, tools)
            if compaction_error:
                yield await self._finish('failed', 'context_compaction_failed', compaction_error, (compaction_error,))
                return
            hook = await c._emit_hook(HookEvent(
                name='BeforeModelCall', session_id=c._session_id(),
                payload={'iteration': self.state.model_calls + 1, 'message_count': len(self.messages)},
            ))
            if not hook.allowed:
                yield await self._finish('failed', 'model_hook_denied', hook.reason, (hook.reason,))
                return
            contexts = [*c._pending_hook_context, *hook.additional_context]
            c._pending_hook_context.clear()
            hook_context = ('<forge_hook_context>\n' + '\n\n'.join(contexts) + '\n</forge_hook_context>') if contexts else ''
            iteration = self.state.model_calls + 1
            yield ModelCallStarted(iteration)
            parts: list[str] = []
            calls: list[ToolCall] = []
            usage = None
            partial_tools = False
            visible_reasoning = False
            provider_state = None
            provider_completed = False
            tool_fragments = set()
            completed_indexes = set()
            call_ids = set()
            stop_reason = None
            try:
                client = ObservedModelClient(c.client, self.state)
                request_messages = c.context.prepare(self.messages)
                if c.context.last_compaction.removed_messages:
                    self.context_positions.clear()
                request_messages = _place_request_context(request_messages, prefix, sections, self.context_positions, hook_context)
                async with aclosing(client.stream(request_messages, tools=tools, system=system)) as stream:
                    async for event in stream:
                        if provider_completed:
                            raise ModelProtocolError('Unexpected event after response terminal')
                        if isinstance(event, ModelProviderState):
                            provider_state = {'provider': event.provider, 'data': event.data}
                            continue
                        if isinstance(event, ModelResponseCompleted):
                            provider_completed = True
                            stop_reason = event.stop_reason
                        if isinstance(event, ModelTextDelta):
                            parts.append(event.text)
                        elif isinstance(event, ModelReasoningDelta):
                            visible_reasoning = visible_reasoning or bool(event.text)
                        elif isinstance(event, ModelToolCallCompleted):
                            call = event.tool_call
                            if not isinstance(call.arguments, dict) or call.id in call_ids or call.index in completed_indexes:
                                raise ModelProtocolError('Invalid or duplicate tool call', reason='invalid_tool_arguments')
                            completed_indexes.add(call.index)
                            call_ids.add(call.id)
                            calls.append(call)
                            self.calls.append(event.tool_call)
                            self.state.record_tool_request()
                        elif isinstance(event, ModelUsageUpdate):
                            usage = event.request_usage or event.usage
                            yield ModelUsageUpdate(add_usage(self.state.usage, usage), usage, self.state.model_calls)
                            continue
                        elif isinstance(event, (ModelToolCallStarted, ModelToolCallArgumentsDelta)):
                            partial_tools = True
                            tool_fragments.add(event.index)
                        yield event
                    # Usage is not a commit signal for pending side effects.
                    if (calls or partial_tools) and (
                            stop_reason not in ('tool_use', 'tool_calls') or not tool_fragments <= completed_indexes):
                        raise ModelProtocolError('Tool stream has no valid terminal', reason='stream_termination_missing')
            except (ModelProtocolError, ModelCallError) as error:
                yield ModelCallFailed(iteration, str(error), isinstance(error, ModelProtocolError))
                partial = ''.join(parts)
                if calls:
                    self._append_assistant(build_assistant_message(partial, calls))
                    self._record_unexecuted(calls, 'incomplete_model_response')
                elif partial.strip():
                    self._append_assistant(build_assistant_message(partial, []))
                if isinstance(error, ModelOutputTruncatedError) and partial.strip() and not calls and not error.tool_names:
                    if self.output_continuations < c.max_output_continuations:
                        self.output_continuations += 1
                        self.continued_text += partial
                        self._feedback(
                            'The output reached the max_tokens limit. The text already '
                            'generated has been preserved; continue from the last text '
                            'without repeating earlier content. Continuation attempt '
                            f'{self.output_continuations} of {c.max_output_continuations}.'
                        )
                        continue
                    yield await self._finish(
                        'failed', 'output_continuation_exhausted',
                        self.continued_text + partial,
                        ('Model output remained truncated after the configured continuations.',),
                    )
                    return
                # Transport/empty output correction is safe only before any
                # semantic output, including an incomplete tool block.
                safe_to_correct = not parts and not calls and not partial_tools and not visible_reasoning
                # All tools are staged until a valid response completes. A
                # malformed argument block can therefore receive explicit
                # correction feedback even after visible output. This is a new
                # observed request, never a replay of partially parsed tools.
                correctable_arguments = isinstance(error, ModelProtocolError) and error.reason in {
                    'invalid_tool_arguments', 'unavailable_tool',
                }
                if isinstance(error, ModelProtocolError) and (safe_to_correct or correctable_arguments) and self.state.response_errors < min(2, c.max_protocol_recoveries):
                    self.state.response_errors += 1
                    limit = min(2, c.max_protocol_recoveries)
                    available = ', '.join(item['name'] for item in (tools or ())) or 'none'
                    if isinstance(error, ModelOutputTruncatedError):
                        named = ', '.join(error.tool_names) or 'the tool call'
                        detail = (
                            'The output reached the max_tokens limit while generating '
                            f'{named}. Split the operation into smaller tool calls.'
                        )
                    else:
                        detail = f'Model protocol error: {error}.'
                    self._feedback(
                        f'{detail} No tool was executed from this response. '
                        f'Available tools: {available}. Correct the response format. '
                        f'Recovery attempt {self.state.response_errors} of {limit}.'
                    )
                    continue
                if isinstance(error, ModelCallError) and error.reason in {'context_length_exceeded', 'context_overflow'} and safe_to_correct and not self.reactive_compaction_used:
                    self.reactive_compaction_used = True
                    compaction_error = await self._compact(system + '\n\n' + context, tools, force=True)
                    if compaction_error:
                        yield await self._finish('failed', 'context_compaction_failed', compaction_error, (compaction_error,))
                        return
                    continue
                yield await self._finish('failed', getattr(error, 'reason', 'model_protocol_error'), str(error), (str(error),))
                return
            yield ModelCallCompleted(iteration)
            text = ''.join(parts)
            if usage is None and not provider_completed:
                raise ModelResponseError('Model response did not contain token usage.')
            if not text.strip() and not calls:
                if self.state.response_errors < min(2, c.max_protocol_recoveries):
                    self.state.response_errors += 1
                    self._feedback(
                        'The model response was empty. Return a final answer or '
                        'a valid tool call; no operation was executed.',
                    )
                    continue
                yield await self._finish(
                    'failed', 'empty_model_response',
                    'The model repeatedly returned an empty response.',
                    ('empty_model_response',),
                )
                return
            message = build_assistant_message(text, calls)
            if provider_state is not None:
                message['provider_state'] = provider_state
            self._append_assistant(message)
            if calls and c.registry is not None:
                async with aclosing(self._batch(calls)) as stream:
                    async for event in stream:
                        yield event
                if self.terminal is not None:
                    if self.terminal[0] in {'completed', 'partial'} and c.inbox.peek('steering'):
                        self.terminal = None
                        continue
                    yield await self._finish(*self.terminal)
                    return
                continue
            if c.inbox.peek('steering'):
                continue
            decision = await self.policy.assess(self.ctx)
            if decision.status == 'continue':
                if decision.feedback:
                    self._feedback(decision.feedback)
                continue
            yield await self._finish(decision.status, decision.reason, self.continued_text + text, decision.reasons)
            return

    def _admit_steering(self):
        from forge_core.messages import input_text
        c = self.conversation
        while (item := c.inbox.peek('steering')) is not None:
            message = {'role': 'user', 'content': item['content']}
            if self.journal is not None:
                self.journal.record_user_message(message, c.active_task, input_id=item['id'])
            c.inbox.consumed(item['id'])
            self.messages.append(message)
            directive = input_text(item['content'])
            self.policy.steer(directive)
            self.state.goal += ('\n\nLater user adjustment (supersedes conflicting earlier '
                                'user instructions; unchanged requirements still apply):\n' + directive)
            self._commit_messages()

    async def _batch(self, calls: list[ToolCall]):
        c = self.conversation
        executor = c.tool_executor
        assert executor is not None
        results: list[tuple[ToolCall, ToolResult]] = []
        ordered = sorted(calls, key=lambda call: call.index)
        from forge_core.runtime.tool_batch import schedule_calls
        completed = {}
        batch_error = self.policy.batch_error(ordered)
        interrupted = False
        self.batch_active = True

        async def prepare(call):
            if batch_error:
                return executor.record_result(call, ToolResult.fail(
                    'finish_must_be_alone', batch_error), status='cancelled')
            token = parent_turn.set(self.state)
            try:
                return await self.policy.prepare(executor, call, self.checkpoint_id)
            finally:
                parent_turn.reset(token)

        stream = schedule_calls(ordered, executor, prepare,
                                limit=c.max_parallel_tools, completed=completed)
        try:
            async for item in stream:
                if not isinstance(item, tuple):
                    yield item
                    continue
                call, outcome = item
                effective = ToolCall(call.index, call.id, call.name, outcome.arguments)
                results.append((effective, outcome.result))
                self.state.record_execution(outcome.record)
                self.state.add_time('tools', outcome.record.duration_seconds)
                self.state.observe_workspace(outcome.record.workspace_revision, outcome.record.environment_epoch)
                for event in await self.policy.observe(effective, outcome):
                    yield event
                yield ToolExecutionCompleted(effective, outcome.result)
                error = outcome.result.error
                cancelled = (outcome.record.status == 'cancelled' and error
                             and error.code == 'execution_cancelled')
                if (cancelled or outcome.record.status == 'indeterminate') and (
                    self.interruption is None or self.interruption['error_code'] == 'execution_cancelled'
                    and error and error.code != 'execution_cancelled'
                ):
                    from forge_core.observability.sanitize import redact_text
                    self.interruption = {
                        'source': 'tool_execution', 'tool_call_id': effective.id, 'tool_name': effective.name,
                        'execution_status': outcome.record.status, 'error_code': error.code if error else None,
                        'exception': error.details.get('exception', []) if error else [],
                        'reason': redact_text(f'{effective.name} ({effective.id}): {outcome.result.summary}')[:1600]
                                  + ' Inspect uncertain effects before retrying.',
                    }
                # Drain ordered results before raising: a cancelled sibling may
                # precede the tool whose exception actually stopped this batch.
                if cancelled or outcome.record.status == 'indeterminate':
                    interrupted = True
                elif not outcome.result.success:
                    self._diagnose(effective, outcome.result)
                    if (outcome.record.status == 'executed' and outcome.result.error
                            and outcome.result.error.code not in {'invalid_arguments', 'unknown_tool', 'unsupported_shell_syntax'}):
                        self.consecutive_tool_protocol_errors = 0
                elif outcome.record.status == 'executed':
                    self.consecutive_tool_protocol_errors = 0
            if batch_error:
                self._protocol_feedback(batch_error)
        finally:
            await stream.aclose()
            done = {call.id for call, _ in results}
            for call in ordered:
                if call.id not in done:
                    outcome = completed[call.id]
                    self.state.record_execution(outcome.record)
                    results.append((ToolCall(call.index, call.id, call.name, outcome.arguments), outcome.result))
            results.sort(key=lambda pair: pair[0].index)
            self._append_results(results)
            self.batch_active = False
            for feedback in self.pending_feedback:
                self._feedback(feedback)
            self.pending_feedback.clear()
        if interrupted:
            if self.interruption['execution_status'] == 'indeterminate':
                reason = self.interruption['reason']
                self.terminal = ('failed', 'tool_execution_indeterminate', reason, (reason,))
                return
            raise asyncio.CancelledError(self.interruption['reason'])

    def _protocol_feedback(self, reason: str) -> None:
        self.state.tool_protocol_errors += 1
        self.consecutive_tool_protocol_errors += 1
        recovery_limit = self.conversation.max_tool_protocol_recoveries
        if (self.consecutive_tool_protocol_errors >= recovery_limit
                or self.state.tool_protocol_errors > max(6, recovery_limit * 3)):
            self.terminal = ('failed', 'tool_protocol_exhausted', reason, (reason,))
        else:
            self._feedback(reason + ' Correct the tool parameters before retrying.')

    def _diagnose(self, call: ToolCall, result: ToolResult) -> None:
        code = result.error.code if result.error else 'failure'
        if code in {'invalid_arguments', 'unknown_tool', 'unsupported_shell_syntax'}:
            self._protocol_feedback(result.summary)
            return
        key = f'{call.name}:{code}'
        count = self.state.failure_counts.get(key, 0) + 1
        self.state.failure_counts[key] = count
        if count == 3:
            self._feedback(
                f'Three {key} failures have occurred. Review the diagnostics, '
                'state the cause and what evidence distinguishes your next approach. '
                'Diagnostic tools and original commands remain available. Do not '
                'weaken a check simply to obtain a zero exit code.',
            )

    def _feedback(self, text: str) -> None:
        if self.batch_active:
            self.pending_feedback.append(text)
            return
        self.state.feedback_count += 1
        self.messages.append({'role': 'user', 'content': '[Runtime feedback]\n' + text})
        self._commit_messages()

    def _append_assistant(self, message: dict) -> None:
        self.messages.append(message)
        if self.journal is not None:
            self.journal.record_assistant_message(message)
        self._commit_messages()

    def _append_results(self, results) -> None:
        project = getattr(self.policy, 'project_streams', None)
        message = build_tool_result_message(results, project_streams=project)
        self.conversation.context.persist_tool_result_message(message)
        self.messages.append(message)
        if self.journal is not None:
            self.journal.record_tool_result_message(message, self.conversation.active_task)
        self._commit_messages()

    def _record_unexecuted(self, calls, reason: str) -> None:
        executor = self.conversation.tool_executor
        results = []
        for call in calls:
            result = ToolResult.fail(reason, 'No tool executed from the incomplete model response.')
            if executor is not None:
                outcome = executor.record_result(call, result, status='cancelled')
                self.state.record_execution(outcome.record)
                result = outcome.result
            results.append((call, result))
        self._append_results(results)

    def _commit_messages(self) -> None:
        self.conversation.messages = self.messages

    async def _finish(self, status: str, reason: str, text: str, reasons: tuple[str, ...]):
        c = self.conversation
        self.state.stop_reason = reason
        decision = await self.policy.complete(self.ctx, status, reason, reasons)
        report = decision.report
        self._commit_messages()
        evidence = tuple(self.state.evidence.verification)
        from forge_core.observability.events import current
        recorder=current()
        if recorder:
            recorder.finish_turn_usage(self.state)
            recorder.evidence_state(self.state.workspace_revision,self.state.environment_epoch)
            recorder.completion(accepted=status=='completed',reason=reason,revision=self.state.workspace_revision,
                evidence_revision=evidence[-1].workspace_revision if evidence else self.state.workspace_revision,
                repairs_remaining=self.policy.repairs_remaining,report=asdict(report))
        event = TurnCompleted(TurnResult(
            text=text, status=status, stop_reason=reason,
            usage=self.state.usage, last_request_usage=self.state.last_request_usage,
            model_calls=self.state.model_calls, tool_calls=tuple(self.calls),
            changed_paths=self.policy.changed_paths,
            verification=evidence[-1] if evidence else None, verification_history=evidence,
            completion_reasons=reasons, statistics=self.state.statistics(),
            completion_report=report,
        ))
        # Persist the fully populated result before a CLI/channel sees it.
        c.record_session_event(event)
        self.finished = True
        return event
