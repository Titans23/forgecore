"""Default turn lifecycle for a host with no repository or command services."""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from copy import copy

from forge_core.runtime.ports import CompletionDecision, ContextDelta, TurnContext
from forge_core.events.conversation import CompletionReport


class NeutralPolicy:
    tracker = None
    changed_paths = ()
    repairs_remaining = 0
    deadline_note = ''

    def __init__(self, checks=None):
        self.checks = checks if checks is not None else {}

    def for_turn(self, ctx: TurnContext):
        policy = copy(self)
        policy.ctx = ctx
        policy.state = ctx.state
        policy.declared_status = None
        policy.delivery_repair_reasons = set()
        return policy

    def enter(self, ctx):
        return nullcontext()

    def begin(self, prompt):
        pass

    async def enrich(self, ctx):
        return ContextDelta()

    def filter_tools(self, definitions):
        return definitions

    def system(self, default):
        return default

    def request_parts(self, common, names, deadline):
        return common, (deadline,)

    def steer(self, directive):
        pass

    def batch_error(self, calls):
        return None

    async def prepare(self, executor, call, checkpoint_id):
        return await executor.prepare(call)

    async def observe(self, call, outcome):
        return ()

    async def cancel(self, *, retain=False):
        pass

    def project_streams(self, call):
        return False

    def pending_operation(self):
        return None

    async def completion_requirements(self):
        return ()

    def offer_repair(self, reasons):
        return False

    async def _completion_reasons(self) -> tuple[str, ...]:
        import inspect
        reasons = list(await self.completion_requirements())
        for name, callback in self.checks.items():
            try:
                result = callback()
                if inspect.isawaitable(result):
                    result = await asyncio.wait_for(result, 120)
                if not isinstance(result, (list, tuple)) or not all(isinstance(x, str) for x in result):
                    raise ValueError('Completion check must return a sequence of reasons')
                reasons.extend(f'{name}: {item}' for item in result)
            except Exception as error:
                reasons.append(f'{name}: check failed ({type(error).__name__})')
        return tuple(reasons)

    async def assess(self, ctx):
        pending = self.pending_operation()
        if pending:
            return CompletionDecision('continue', 'pending_operation', feedback=pending)
        reasons = await self._completion_reasons()
        if reasons:
            self.declared_status = 'completed'
            if self.offer_repair(reasons):
                return CompletionDecision('continue', 'repair_requested')
            return CompletionDecision('partial', 'acceptance_unmet', reasons)
        return CompletionDecision('completed', 'completed')

    async def complete(self, ctx, status, reason, reasons):
        report = CompletionReport(
            run_status='completed' if status in {'completed', 'partial', 'blocked'} else 'failed',
            agent_assessment=self.declared_status or status, acceptance_status='not_configured',
            verification_status='unverified', unmet_requirements=reasons,
            usage_complete=ctx.state.unknown_usage_requests == 0,
        )
        return CompletionDecision(status, reason, reasons, report=report)
