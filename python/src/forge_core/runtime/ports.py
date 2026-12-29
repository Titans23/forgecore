"""Explicit, per-call authorization and resource ownership across task boundaries."""
from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from pathlib import Path

from forge_core.permissions.policy import Authorizer, PermissionDecision, PermissionRequest
from forge_core.events.conversation import CompletionReport
from forge_core.events.model import ToolCall
from forge_core.runtime.turn_state import TurnState
from forge_core.tool_types import ToolResult
from forge_core.tools.registry import ToolEffect, ToolRegistry


@dataclass(frozen=True, slots=True)
class EffectPlan:
    call: ToolCall
    execution: ToolCall
    request: PermissionRequest
    background: bool = False
    mode: str | None = None

    def __post_init__(self):
        if (self.execution.index, self.execution.id, self.execution.name) != (
                self.call.index, self.call.id, self.call.name):
            raise ValueError("Execution and approval must identify the same call")


@dataclass(frozen=True, slots=True)
class ApprovedCall:
    plan: EffectPlan
    effect: ToolEffect
    decision: PermissionDecision
    checkpoint_id: str | None = None

    def __post_init__(self):
        if (self.decision.action != "allow" or self.decision.request != self.plan.request
                or self.plan.request.hard_deny or self.plan.request.tool_name != self.plan.call.name):
            raise ValueError("Missing or mismatched approval")


@dataclass(slots=True)
class EffectLease:
    approved: ApprovedCall
    release_resource: Callable[[], None] | None = None
    on_start: Callable[[], Awaitable[None]] | None = None
    started: bool = False
    paths: tuple[str, ...] = ()
    cleanup: dict | None = None

    async def start(self):
        if self.started:
            raise RuntimeError("An admitted tool cannot be dispatched twice")
        if self.on_start:
            await self.on_start()
        self.started = True

    def release(self):
        release, self.release_resource = self.release_resource, None
        if release:
            release()


@dataclass(frozen=True, slots=True)
class Observation:
    result: ToolResult
    change: Any = None
    not_started: bool = False


class EffectHandler(Protocol):
    tracker: Any
    checkpoint_errors: tuple[type[Exception], ...]

    def paths(self, call: ToolCall) -> tuple[str, ...]: ...
    def state(self) -> tuple[int, int]: ...
    def plan(self, call: ToolCall, effect: ToolEffect) -> EffectPlan | ToolResult: ...
    async def lookup(self, approved: ApprovedCall) -> tuple[str | None, ToolResult | None]: ...
    async def reserve(self, approved: ApprovedCall) -> EffectLease: ...
    async def execute(self, lease: EffectLease) -> ToolResult: ...
    async def observe(self, lease: EffectLease, result: ToolResult) -> Observation: ...
    def remember(self, key: str | None, call: ToolCall, result: ToolResult) -> None: ...
    def start_job(self, call: ToolCall, run: Callable) -> ToolResult: ...


def select_effect(registry: ToolRegistry, call: ToolCall, handlers: Mapping[str, EffectHandler]):
    effect = registry.effect(call.name)
    if effect not in ("read_only", "workspace_write", "process"):
        return None
    return handlers.get(effect)


class RegistryEffects:
    """In-process callbacks explicitly admitted by the host. No ambient authority."""
    tracker = None
    checkpoint_errors = ()

    def __init__(self, registry):
        self.registry = registry

    def paths(self, call):
        return ()

    def state(self):
        return 0, 0

    def plan(self, call, effect):
        request = self.registry.permission_request(call.name, call.arguments)
        if request is None or not request.capability:
            return ToolResult.fail("permission_denied", "No trusted capability mapping.")
        return EffectPlan(call, call, request)

    async def lookup(self, approved):
        return None, None

    async def reserve(self, approved):
        return EffectLease(approved)

    async def execute(self, lease):
        call = lease.approved.plan.execution
        await lease.start()
        return await self.registry.execute(call.name, call.arguments)

    async def observe(self, lease, result):
        return Observation(result)

    def remember(self, key, call, result):
        pass

    def start_job(self, call, run):
        raise RuntimeError("Background execution is unavailable")


@dataclass(slots=True)
class TurnContext:
    """Only the active turn and its owned callbacks cross the policy boundary."""
    state: TurnState
    messages: list[dict]
    deadline: float | None = None
    feedback: Callable[[str], None] | None = None
    terminal: tuple[str, str, str, tuple[str, ...]] | None = None


@dataclass(frozen=True, slots=True)
class ContextDelta:
    checkpoint_id: str | None = None


@dataclass(frozen=True, slots=True)
class CompletionDecision:
    status: str
    reason: str
    reasons: tuple[str, ...] = ()
    feedback: str | None = None
    report: CompletionReport | None = None


class TurnPolicy(Protocol):
    deadline_note: str
    changed_paths: tuple[str, ...]
    repairs_remaining: int

    def begin(self, prompt: str) -> None: ...
    def filter_tools(self, definitions: list[dict] | None) -> list[dict] | None: ...
    def system(self, default: str) -> str: ...
    def request_parts(self, common: str, names: list[str], deadline: str) -> tuple[str, tuple[str, ...]]: ...
    def steer(self, directive: str) -> None: ...
    def batch_error(self, calls: list[ToolCall]) -> str | None: ...
    async def prepare(self, executor, call: ToolCall, checkpoint_id: str | None): ...
    async def observe(self, call: ToolCall, outcome): ...
    async def cancel(self, *, retain: bool = False) -> None: ...
    def for_turn(self, ctx: TurnContext) -> TurnPolicy: ...
    def enter(self, ctx: TurnContext) -> AbstractAsyncContextManager: ...
    async def enrich(self, ctx: TurnContext) -> ContextDelta: ...
    async def assess(self, ctx: TurnContext) -> CompletionDecision: ...
    async def complete(self, ctx: TurnContext, status: str, reason: str,
                       reasons: tuple[str, ...]) -> CompletionDecision: ...


class EventRecorder(Protocol):
    def record(self, event) -> None: ...
    def record_request(self, kind: str, attributes: dict) -> None: ...


@dataclass(frozen=True, slots=True)
class RuntimeParts:
    registry: ToolRegistry
    authorizer: Authorizer | None = None
    turn_policy: TurnPolicy | None = None
    handlers: Mapping[str, EffectHandler] | None = None
    hooks: Any = None
    child_factory: ChildFactory | None = None
    recorder: EventRecorder | None = None
    caller_deadline: float | None = None
    artifact_dir: Path | None = None
    conversation_factory: Callable | None = None


class SessionComposition(Protocol):
    def assemble(self, scope: Path, state, journal, client) -> RuntimeParts: ...


@dataclass(frozen=True, slots=True)
class ChildRequest:
    definition: Any
    role: str
    parent_turn_id: str
    tools: frozenset[str]
    data_root: Path
    deadline: float | None


class ChildSession(Protocol):
    conversation: Any
    session_id: str

    async def run(self, prompt): ...
    async def close(self) -> dict | None: ...


class ChildFactory(Protocol):
    async def open(self, request: ChildRequest) -> ChildSession: ...
