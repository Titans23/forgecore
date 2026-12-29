"""Turn-level events, results and persisted evidence. Only TurnCompleted ends a turn."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Literal
from uuid import uuid4

from forge_core.tool_types import ToolResult
from .model import ModelStreamEvent, TokenUsage, ToolCall


@dataclass(frozen=True, slots=True)
class VerificationEvidence:
    '''One verify result tied to an exact workspace and environment state.'''

    command: str
    cwd: str
    exit_code: int
    duration_seconds: float
    timed_out: bool
    workspace_revision: int
    diagnostic: str = ''
    # Environment changes (for example dependency installation) can invalidate
    # a successful command even when no tracked file changed.  Keep this at
    # the end with a default so old JSONL sessions and positional callers stay
    # readable.
    environment_epoch: int = 0
    coverage: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    stdin_sha256: str = ''
    evidence_valid: bool = True
    evidence_issues: tuple[str, ...] = ()
    check_signature: str = ''
    requirement_ids: tuple[str, ...] = ()
    asserted_requirement_ids: tuple[str, ...] = ()
    verification_id: str = ''
    output_checks: tuple[dict[str, Any], ...] = ()
    supersedes: tuple[str, ...] = ()
    revision_reason: str = ''
    task_id: str = ''
    turn_id: str = ''
    freshness: Literal['current', 'unknown'] = 'current'
    check_id: str = ''
    check_spec: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> VerificationEvidence:
        '''Read persisted observations without granting current validity.'''
        data = {item.name: value[item.name] for item in fields(cls) if item.name in value}
        for name in ('coverage', 'limitations', 'evidence_issues', 'requirement_ids',
                     'asserted_requirement_ids', 'output_checks', 'supersedes'):
            if name in data:
                data[name] = tuple(data[name])
        data['freshness'] = 'unknown'
        return cls(**data)

    @property
    def success(self) -> bool:
        return not self.timed_out and self.exit_code == 0 and self.evidence_valid


@dataclass(frozen=True, slots=True)
class CompletionReport:
    run_status: str
    agent_assessment: str
    acceptance_status: str
    verification_status: str
    passed_checks: tuple[str, ...] = ()
    failed_checks: tuple[str, ...] = ()
    historical_checks: tuple[str, ...] = ()
    unmet_requirements: tuple[str, ...] = ()
    usage_complete: bool = True
    workspace_tracking_complete: bool | None = None

    def summary(self) -> str:
        return (f'Verification: {self.verification_status}; '
                f'{len(self.passed_checks)} passed, {len(self.failed_checks)} failed, '
                f'{len(self.historical_checks)} historical/expired. '
                f'Caller acceptance: {self.acceptance_status}.'
                + ('' if self.usage_complete else ' Token usage is incomplete.'))


TaskStatus = Literal['completed', 'partial', 'blocked', 'stuck', 'failed']


@dataclass(frozen=True, slots=True)
class TurnResult:
    '''Displayable response, evidence, and usage for one conversation turn.'''

    text: str
    usage: TokenUsage
    last_request_usage: TokenUsage | None = None
    model_calls: int = 1
    tool_calls: tuple[ToolCall, ...] = ()
    status: TaskStatus = 'completed'
    changed_paths: tuple[str, ...] = ()
    verification: VerificationEvidence | None = None
    verification_history: tuple[VerificationEvidence, ...] = ()
    completion_reasons: tuple[str, ...] = ()
    stop_reason: str = field(default='', compare=False)
    statistics: dict[str, int | float] = field(default_factory=dict, compare=False)
    completion_report: CompletionReport | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class ModelCallStarted:
    '''One model request started inside the current user turn.'''

    iteration: int


@dataclass(frozen=True, slots=True)
class ModelCallCompleted:
    '''One model request completed successfully.'''

    iteration: int


@dataclass(frozen=True, slots=True)
class ModelCallFailed:
    '''One model request ended without a usable response.'''

    iteration: int
    reason: str
    retryable: bool


@dataclass(frozen=True, slots=True)
class ToolExecutionStarted:
    '''The runtime started executing one completed model tool request.'''

    tool_call: ToolCall


@dataclass(frozen=True, slots=True)
class ToolExecutionQueued:
    tool_call: ToolCall


@dataclass(frozen=True, slots=True)
class ToolExecutionReady:
    '''The tool body settled; ordered hooks/state settlement may still be pending.'''

    tool_call: ToolCall


@dataclass(frozen=True, slots=True)
class ToolExecutionCompleted:
    '''The runtime finished one tool request with a structured result.'''

    tool_call: ToolCall
    result: ToolResult


@dataclass(frozen=True, slots=True)
class WorkspaceChanged:
    '''A tool changed repository content during the current turn.'''

    revision: int
    paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VerificationCompleted:
    '''A verify tool produced evidence for one workspace revision.'''

    evidence: VerificationEvidence


@dataclass(frozen=True, slots=True)
class CompletionBlocked:
    '''The runtime rejected a premature model completion.'''

    attempt: int
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TurnCompleted:
    '''Final validated result for one streamed conversation turn.'''

    result: TurnResult
    event_id: str = field(default_factory=lambda: uuid4().hex, compare=False)


type ConversationEvent = (
    ModelStreamEvent
    | ModelCallStarted
    | ModelCallCompleted
    | ModelCallFailed
    | ToolExecutionStarted
    | ToolExecutionCompleted
    | ToolExecutionReady
    | ToolExecutionQueued
    | WorkspaceChanged
    | VerificationCompleted
    | CompletionBlocked
    | TurnCompleted
)
