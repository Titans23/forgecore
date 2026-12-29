"""Public model and turn event identities. Wire and journal versions remain separate."""
from dataclasses import asdict

from forge_core.observability.sanitize import sanitize
from forge_core.protocol import event_bundle as event_bundle, validate_event as validate_event
from forge_core.runtime.state import (
    ModelStreamEvent as ModelStreamEvent, ConversationEvent as ConversationEvent,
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
