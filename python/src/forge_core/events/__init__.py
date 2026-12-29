"""Public model and turn event identities. Wire and journal versions remain separate."""
from dataclasses import asdict

from forge_core.observability.sanitize import sanitize
from forge_core.protocol import event_bundle as event_bundle, validate_event as validate_event
from .model import (
    TokenUsage as TokenUsage,
    ToolCall as ToolCall,
    ModelTextDelta as ModelTextDelta,
    ModelReasoningDelta as ModelReasoningDelta,
    ModelStreamCompleted as ModelStreamCompleted,
    ModelToolCallStarted as ModelToolCallStarted,
    ModelToolCallArgumentsDelta as ModelToolCallArgumentsDelta,
    ModelToolCallCompleted as ModelToolCallCompleted,
    ModelUsageUpdate as ModelUsageUpdate,
    ModelResponseCompleted as ModelResponseCompleted,
    ModelProviderState as ModelProviderState,
    ModelRetryScheduled as ModelRetryScheduled,
    ModelStreamEvent as ModelStreamEvent,
)
from .conversation import (
    VerificationEvidence as VerificationEvidence,
    CompletionReport as CompletionReport,
    TaskStatus as TaskStatus,
    TurnResult as TurnResult,
    ModelCallStarted as ModelCallStarted,
    ModelCallCompleted as ModelCallCompleted,
    ModelCallFailed as ModelCallFailed,
    ToolExecutionStarted as ToolExecutionStarted,
    ToolExecutionQueued as ToolExecutionQueued,
    ToolExecutionReady as ToolExecutionReady,
    ToolExecutionCompleted as ToolExecutionCompleted,
    WorkspaceChanged as WorkspaceChanged,
    VerificationCompleted as VerificationCompleted,
    CompletionBlocked as CompletionBlocked,
    TurnCompleted as TurnCompleted,
    ConversationEvent as ConversationEvent,
)

_EVENT_TYPES = (
    ModelTextDelta,
    ModelReasoningDelta,
    ModelProviderState,
    ModelToolCallStarted,
    ModelToolCallArgumentsDelta,
    ModelToolCallCompleted,
    ModelUsageUpdate,
    ModelResponseCompleted,
    ModelStreamCompleted,
    ModelRetryScheduled,
    ModelCallStarted,
    ModelCallCompleted,
    ModelCallFailed,
    ToolExecutionStarted,
    ToolExecutionQueued,
    ToolExecutionReady,
    ToolExecutionCompleted,
    WorkspaceChanged,
    VerificationCompleted,
    CompletionBlocked,
    TurnCompleted,
)


def event_dict(event):
    """Versioned, JSON-compatible event; opaque provider continuations stay private."""
    if isinstance(event, ModelProviderState):
        return {'schema_version': 'forge.harness.event.v1', 'type': 'ModelProviderState',
            'payload': {'provider': event.provider}}
    if not isinstance(event, _EVENT_TYPES):
        raise TypeError('Expected a Harness event')
    return {'schema_version': 'forge.harness.event.v1', 'type': type(event).__name__,
        'payload': sanitize(asdict(event))}
