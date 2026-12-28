'''Typed configuration and runtime values for lifecycle hooks.'''

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

HookEventName = Literal[
    'SessionStart',
    'BeforeModelCall',
    'PreToolUse',
    'PostToolUse',
    'BeforeFileEdit',
    'AfterFileEdit',
    'BeforeCompact',
    'AfterVerification',
    'SessionEnd',
]


@dataclass(frozen=True, slots=True)
class HookEvent:
    '''One lifecycle event delivered to matching hooks.'''

    name: HookEventName
    session_id: str | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None
    arguments: dict[str, Any] | None = None
    paths: tuple[str, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HookExecution:
    '''Sanitized audit record for one hook command.'''

    hook_id: str
    event: HookEventName
    decision: Literal['allow', 'deny', 'error']
    duration_seconds: float
    exit_code: int | None
    timed_out: bool
    arguments_modified: bool = False
    context_injected: bool = False
    reason: str = ''
    output_preview: str = ''

    def as_dict(self) -> dict[str, Any]:
        return {
            'hook_id': self.hook_id,
            'event': self.event,
            'decision': self.decision,
            'duration_seconds': self.duration_seconds,
            'exit_code': self.exit_code,
            'timed_out': self.timed_out,
            'arguments_modified': self.arguments_modified,
            'context_injected': self.context_injected,
            'reason': self.reason,
            'output_preview': self.output_preview,
        }


@dataclass(frozen=True, slots=True)
class HookOutcome:
    '''Combined result of all hooks matched for one event.'''

    allowed: bool = True
    arguments: dict[str, Any] | None = None
    additional_context: tuple[str, ...] = ()
    reason: str = ''
    executions: tuple[HookExecution, ...] = ()
