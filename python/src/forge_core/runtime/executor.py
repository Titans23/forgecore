'''Unified validation, authorization, execution, and persistence boundary.'''

from __future__ import annotations

import asyncio
from copy import deepcopy
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, replace
from contextvars import Context, copy_context
from time import monotonic
from typing import Any
from uuid import uuid4

from forge_core.hooks import HookEvent, HookOutcome
from forge_core.permissions.policy import Authorizer
from forge_core.permissions.context import ToolApprovalContext, tool_approval_context
from forge_core.runtime.ports import ApprovedCall, EffectHandler, EffectLease, RegistryEffects, select_effect
from forge_core.runtime.state import ToolCall
from forge_core.runtime.turn_state import (
    ExecutionRecord,
    ExecutionStatus,
    execution_record_from_result,
)
from forge_core.observability.sanitize import exception_diagnostics
from forge_core.tools.registry import ToolRegistry
from forge_core.tool_types import ToolResult


HookRunner = Callable[[HookEvent], Awaitable[HookOutcome]]
ScopeChecker = Callable[[ToolCall], ToolResult | None]
PathResolver = Callable[[ToolCall], tuple[str, ...]]
HookContextSink = Callable[[HookOutcome], None]
ResultTransformer = Callable[[ToolResult], Awaitable[ToolResult]]


@dataclass(frozen=True, slots=True)
class ExecutionOutcome:
    '''Result plus a durable status record for one tool request.'''

    result: ToolResult
    record: ExecutionRecord
    arguments: dict[str, Any]
    workspace_change: Any = None


@dataclass(frozen=True, slots=True)
class PreparedExecution:
    call: ToolCall
    run: Callable[[], Awaitable[ExecutionOutcome | DispatchedExecution]]
    skip: Callable[[str], ExecutionOutcome]
    abort: Callable[[], ExecutionOutcome]
    context: Context


@dataclass(frozen=True, slots=True)
class DispatchedExecution:
    call: ToolCall
    result: ToolResult
    finish: Callable[[], Awaitable[ExecutionOutcome]]
    abort: Callable[[], ExecutionOutcome]
    failed: Callable[[Exception], ExecutionOutcome]
    context: Context
    lease: EffectLease | None = None


class ToolExecutor:
    '''The only component allowed to cross from a tool request to execution.'''
    def __init__(
        self, registry: ToolRegistry, permission_manager: Authorizer, *,
        handlers: Mapping[str, EffectHandler] | None = None,
        hook_runner: HookRunner | None = None, session_journal=None,
        hook_context_sink: HookContextSink | None = None, state=None,
    ):
        self.registry = registry
        self.permission_manager = permission_manager
        self.handlers = dict(handlers) if handlers is not None else {'read_only': RegistryEffects(registry)}
        self.hook_runner = hook_runner
        self.hook_context_sink = hook_context_sink
        self.session_journal = session_journal
        self._state = state or (lambda: (0, 0))

    async def execute(self, call: ToolCall, **options) -> ExecutionOutcome:
        prepared = await self.prepare(call, **options)
        if isinstance(prepared, ExecutionOutcome):
            return prepared
        dispatched = await self.dispatch(prepared)
        return await self.finish(dispatched)

    async def prepare(self, call: ToolCall, **options) -> PreparedExecution | ExecutionOutcome:
        from forge_core.observability.events import current
        from contextlib import nullcontext
        recorder = current()
        with recorder.tool(call) if recorder else nullcontext():
            return await self._prepare(call, **options)

    async def dispatch(self, prepared: PreparedExecution) -> DispatchedExecution | ExecutionOutcome:
        return await asyncio.create_task(prepared.run(), context=prepared.context.copy())

    async def finish(self, dispatched: DispatchedExecution | ExecutionOutcome) -> ExecutionOutcome:
        if isinstance(dispatched, ExecutionOutcome):
            return dispatched
        try:
            return await asyncio.create_task(dispatched.finish(), context=dispatched.context.copy())
        except asyncio.CancelledError:
            return dispatched.context.run(dispatched.abort)
        except Exception as error:
            return dispatched.context.run(dispatched.failed, error)
        finally:
            if dispatched.lease is not None:
                dispatched.lease.release()

    def skip(self, prepared: PreparedExecution, reason: str) -> ExecutionOutcome:
        return prepared.context.run(prepared.skip, reason)

    async def _prepare(
        self,
        call: ToolCall,
        *,
        checkpoint_id: str | None = None,
        scope_checker: ScopeChecker | None = None,
        result_transformer: ResultTransformer | None = None,
    ) -> PreparedExecution | ExecutionOutcome:
        '''Validate and authorize; the scheduler owns dispatch and settlement.'''
        started = monotonic()
        arguments = deepcopy(call.arguments)
        effect = self.registry.effect(call.name)
        revision, epoch = self._state()

        validation = self.registry.validate(call.name, arguments)
        if validation is not None:
            return self._outcome(
                call,
                validation,
                'rejected',
                started,
                arguments,
                revision,
                epoch,
            )

        implementation = self.registry.implementation(call.name)
        handler = select_effect(self.registry, call, self.handlers)
        if handler is None:
            return self._outcome(call, ToolResult.fail('permission_denied', 'No handler for registered effect.'),
                                 'rejected', started, arguments, revision, epoch)

        pre = await self._hook('PreToolUse', call, arguments)
        if pre.arguments is not None:
            arguments = deepcopy(pre.arguments)
        if not pre.allowed:
            result = ToolResult.fail(
                'hook_denied',
                'PreToolUse hook denied this operation.',
                content=pre.reason,
            )
            return self._outcome(
                call, result, 'rejected', started, arguments, revision, epoch
            )
        validation = self.registry.validate(call.name, arguments)
        if validation is not None:
            return self._outcome(
                call,
                validation,
                'rejected',
                started,
                arguments,
                revision,
                epoch,
            )

        effective_call = ToolCall(call.index, call.id, call.name, arguments)
        if effect == 'workspace_write':
            before_edit = await self._hook('BeforeFileEdit', effective_call, arguments)
            if before_edit.arguments is not None:
                arguments = deepcopy(before_edit.arguments)
                effective_call = ToolCall(
                    call.index,
                    call.id,
                    call.name,
                    arguments,
                )
                validation = self.registry.validate(call.name, arguments)
                if validation is not None:
                    return self._outcome(
                        call,
                        validation,
                        'rejected',
                        started,
                        arguments,
                        revision,
                        epoch,
                    )
            if not before_edit.allowed:
                result = ToolResult.fail(
                    'hook_denied',
                    'BeforeFileEdit hook denied this operation.',
                    content=before_edit.reason,
                )
                return self._outcome(
                    call, result, 'rejected', started, arguments, revision, epoch
                )

        if scope_checker is not None:
            scope_error = scope_checker(effective_call)
            if scope_error is not None:
                return self._outcome(
                    call,
                    scope_error,
                    'rejected',
                    started,
                    arguments,
                    revision,
                    epoch,
                )

        plan = handler.plan(effective_call, effect)
        if isinstance(plan, ToolResult):
            return self._outcome(call, plan, 'rejected', started, arguments, revision, epoch)
        request, background = plan.request, plan.background
        approved_arguments = deepcopy(arguments)
        from forge_core.observability.events import active, current
        recorder=current()
        if recorder:
            recorder.tool_intent(effective_call)
        execution_id=active.get().scope.execution_id if recorder else 'exec-'+str(uuid4())
        token = tool_approval_context.set(ToolApprovalContext(execution_id, deepcopy(effective_call), handler.tracker))
        try:
            decision = await self.permission_manager.authorize(request)
        finally:
            tool_approval_context.reset(token)
        if (decision.action != 'allow' or request.hard_deny or decision.request != request
                or request.tool_name != call.name or arguments != approved_arguments):
            result = ToolResult.fail(
                'permission_denied',
                decision.reason,
                details={
                    'tool': call.name,
                    'capability': request.capability,
                    'risk': request.risk,
                    'targets': list(request.targets),
                    'source': decision.source,
                },
            )
            return self._outcome(
                call, result, 'rejected', started, arguments, revision, epoch
            )

        approved = ApprovedCall(plan, effect, decision, checkpoint_id)
        cache_key, cached = await handler.lookup(approved)
        if cached is not None:
            await self._hook('PostToolUse', effective_call, arguments, result=cached)
            return self._outcome(call, cached, 'cached', started, arguments, *self._state())

        def operation_outcome(*args, **kwargs):
            return self._outcome(*args, **kwargs, persist=not background)

        async def operation(lease):
            cancellation = None
            try:
                if not background:
                    lease.on_start = lambda: self._journal_started(effective_call)
                result = await handler.execute(lease)
            except asyncio.CancelledError as error:
                cancellation = error
                execution_started = lease.started
            except handler.checkpoint_errors as error:
                execution_started = lease.started
                result = ToolResult.fail(
                    'checkpoint_failed',
                    ('The operation ran but its checkpoint result could not be recorded. Inspect current files before any retry.'
                     if execution_started else
                     'Workspace execution was refused because its checkpoint could not be created.'),
                    content=str(error),
                    details={'exception': exception_diagnostics(error), 'stage': 'checkpoint',
                             'execution_started': execution_started},
                )
                return operation_outcome(
                    call,
                    result,
                    'indeterminate' if execution_started else 'rejected',
                    started,
                    arguments,
                    revision,
                    epoch,
                )
            except Exception as error:
                execution_started = lease.started
                diagnostic = exception_diagnostics(error)
                result = ToolResult.fail(
                    getattr(error, 'kind', 'executor_failed'),
                    f'Tool executor failed before a determinate result: {diagnostic[0]["type"]}: {diagnostic[0]["message"]}',
                    details={'exception': diagnostic, 'stage': 'execution', 'execution_started': execution_started},
                )
                return operation_outcome(
                    call,
                    result,
                    'indeterminate' if execution_started and effect in {'workspace_write', 'process'} else 'rejected',
                    started,
                    arguments,
                    *self._state(),
                )

            if cancellation is not None:
                report = getattr(cancellation, 'cleanup', {'state': 'unknown'})
                if not execution_started:
                    report = {'state': 'clean', 'reason': 'not_started'}
                if lease.cleanup is not None and lease.cleanup.get('state') != 'clean':
                    report = {'state': 'unknown', 'command': report, 'backend': lease.cleanup}
                # A stopped process can leave partial files. This is cancellation,
                # not rollback, and does not make its entire caller indeterminate.
                if effect == 'process' and report.get('state') == 'transferred':
                    return operation_outcome(call, ToolResult.ok('Service ownership transferred; the process has not exited.',
                        metadata={'cleanup': report}), 'executed', started, arguments, *self._state())
                confirmed = report.get('state') in {'clean', 'transferred'}
                if confirmed and getattr(cancellation, 'details', {}).get('submitted') is False:
                    execution_started = False
                unconfirmed = execution_started and not confirmed and (
                    effect == 'process' or report.get('scope') == 'owned-process-tree')
                result = ToolResult.fail('INDETERMINATE' if unconfirmed else 'execution_cancelled',
                    'Operation cancelled; partial effects may remain. Inspect before retrying.',
                    details={**getattr(cancellation, 'details', {}),
                             'exception': exception_diagnostics(cancellation), 'stage': 'execution',
                             'execution_started': execution_started},
                    metadata={'cleanup': report, 'effects_may_remain': execution_started})
                return operation_outcome(call, result,
                    'indeterminate' if unconfirmed else
                    'cancelled' if not execution_started or effect == 'read_only' or effect == 'process' and confirmed
                    else 'indeterminate', started, arguments, *self._state())

            async def finalize():
                observation = await handler.observe(lease, result)
                settled = observation.result
                if effect == 'workspace_write' and settled.success:
                    await self._hook('AfterFileEdit', effective_call, arguments)
                if not background:
                    await self._hook('PostToolUse', effective_call, arguments, result=settled)
                if result_transformer is not None:
                    settled = await result_transformer(settled)
                handler.remember(cache_key, effective_call, settled)
                return operation_outcome(
                    call,
                    settled,
                    ('indeterminate' if settled.error and settled.error.code == 'INDETERMINATE'
                     else 'rejected' if observation.not_started else 'executed'),
                    started,
                    arguments,
                    *self._state(),
                    workspace_change=observation.change,
                )

            def abort_lease():
                try:
                    return abort()
                finally:
                    lease.release()

            return DispatchedExecution(effective_call, result, finalize, abort_lease, failed, copy_context(), lease)

        def skip(reason):
            return self._outcome(call, ToolResult.fail(reason, 'The tool did not execute before the batch stopped.'),
                                 'cancelled', started, arguments, *self._state())

        def abort(*, persist=None):
            return self._outcome(call, ToolResult.fail('execution_cancelled',
                'Execution was interrupted; effects of an admitted write or process may be unknown.'),
                'indeterminate' if effect in {'workspace_write', 'process'} else 'cancelled',
                started, arguments, *self._state(), persist=not background if persist is None else persist)

        def failed(error, *, persist=None):
            return self._outcome(call, ToolResult.fail('INDETERMINATE',
                f'Tool settlement failed after execution: {type(error).__name__}. Inspect before retrying.',
                details={'exception': exception_diagnostics(error), 'stage': 'settlement', 'execution_started': True}),
                'indeterminate', started, arguments, *self._state(), persist=not background if persist is None else persist)

        async def admit():
            try:
                lease = await handler.reserve(approved)
            except asyncio.CancelledError:
                return skip('not_executed_after_interruption')
            try:
                if not valid():
                    outcome = denied()
                else:
                    outcome = await operation(lease)
            except BaseException:
                lease.release()
                raise
            if isinstance(outcome, ExecutionOutcome):
                lease.release()
            return outcome

        def valid():
            return (self.registry.implementation(call.name) is implementation
                    and self.registry.effect(call.name) == effect
                    and getattr(implementation, 'effect', None) == effect
                    and arguments == approved_arguments)

        def denied():
            return operation_outcome(call, ToolResult.fail('permission_denied', 'Tool changed after approval.'),
                                     'rejected', started, arguments, *self._state())

        async def dispatch():
            if not valid():
                return denied()
            if not background:
                return await admit()
            await self._journal_started(effective_call)

            async def run_job():
                return await self.finish(await admit())

            result = handler.start_job(effective_call, run_job)
            async def finish_start():
                await self._hook('PostToolUse', effective_call, arguments, result=result)
                return self._outcome(call, result, 'executed', started, arguments, *self._state())
            return DispatchedExecution(effective_call, result, finish_start,
                lambda: abort(persist=True), lambda error: failed(error, persist=True), copy_context())

        return PreparedExecution(effective_call, dispatch, skip, abort, copy_context())

    def record_result(
        self,
        call: ToolCall,
        result: ToolResult,
        *,
        status: ExecutionStatus,
        arguments: Mapping[str, Any] | None = None,
    ) -> ExecutionOutcome:
        '''Record a non-executed or cached result at the same boundary.

        Semantic loop guards may decide that a requested operation must not
        run (for example a malformed batch tail or a cached read).  They must
        still produce the same durable execution record as the real path.
        '''
        started = monotonic()
        effective_arguments = dict(arguments or call.arguments)
        revision, epoch = self._state()
        from forge_core.observability.events import current
        from contextlib import nullcontext
        recorder=current()
        with recorder.tool(call) if recorder else nullcontext():
            return self._outcome(call,result,status,started,effective_arguments,revision,epoch)

    async def _hook(
        self,
        name: str,
        call: ToolCall,
        arguments: Mapping[str, Any],
        *,
        result: ToolResult | None = None,
    ) -> HookOutcome:
        if self.hook_runner is None:
            return HookOutcome(arguments=dict(arguments))
        payload = {}
        if result is not None:
            payload = {
                'success': result.success,
                'summary': result.summary,
                'error_code': result.error.code if result.error else None,
            }
        outcome = await self.hook_runner(
            HookEvent(
                name=name,  # type: ignore[arg-type]
                tool_name=call.name,
                tool_call_id=call.id,
                arguments=dict(arguments),
                paths=self.handlers[self.registry.effect(call.name)].paths(call),
                payload=payload,
            )
        )
        if self.hook_context_sink is not None:
            self.hook_context_sink(outcome)
        return outcome

    async def _journal_started(self, call: ToolCall) -> None:
        if self.session_journal is not None:
            self.session_journal.record_tool_started(call.id,call.name,self.registry.audit_arguments(call.name,call.arguments),
                                                    provenance=self.registry.provenance(call.name))
        from forge_core.observability.events import current
        recorder=current()
        if recorder:
            verification = self.registry.result_kind(call.name) == 'verification'
            if verification:
                await recorder.before_verification()
            recorder.tool_started(call, workspace_revision=self._state()[0],
                                  environment_epoch=self._state()[1], verification=verification)

    def _outcome(
        self,
        call: ToolCall,
        result: ToolResult,
        status: ExecutionStatus,
        started: float,
        arguments: dict[str, Any],
        revision: int,
        epoch: int,
        *,
        workspace_change: Any = None,
        persist: bool = True,
    ) -> ExecutionOutcome:
        result = replace(result, metadata={
            **result.metadata,
            'execution_status': status,
            'workspace_revision': revision,
            'environment_epoch': epoch,
        })
        record = execution_record_from_result(
            replace(call, arguments=arguments),
            result,
            status=status,
            duration_seconds=max(0.0, monotonic() - started),
            workspace_revision=revision,
            environment_epoch=epoch,
        )
        if not persist:
            return ExecutionOutcome(result, record, arguments, workspace_change)
        if self.session_journal is not None:
            self.session_journal.record_tool_completed(
                call.id,
                call.name,
                result.success,
                provenance=self.registry.provenance(call.name),
                status=status,
                error_code=record.error_code,
                workspace_revision=record.workspace_revision,
                environment_epoch=record.environment_epoch,
                duration_seconds=record.duration_seconds,
                exit_code=result.metadata.get('exit_code'),
                result=asdict(result),
            )
        from forge_core.observability.events import current
        recorder=current()
        if recorder:
            recorder.evidence_state(revision,epoch)
            recorder.tool_finished(ToolCall(call.index,call.id,call.name,arguments),result,status)
        return ExecutionOutcome(result, record, arguments, workspace_change)
