"""Synchronous client factory contract and explicit host transport configuration."""
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Protocol, runtime_checkable

from forge_core.events.model import ModelStreamEvent
from .capabilities import ModelCapabilities
from .api import (
    ModelTarget as ModelTarget,
    Requirements as Requirements,
    ModelRequest as ModelRequest,
    ModelPlan as ModelPlan,
    ModelStrategy as ModelStrategy,
)


@runtime_checkable
class ModelClient(Protocol):
    '''Minimal async interface used by the shared runtime.'''

    provider: str

    def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
    ) -> AsyncIterator[ModelStreamEvent]:
        '''Stream text and exact provider usage updates.'''
        ...


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Resolved by the host only. Never serialize this object in a plan or event."""
    provider: str
    model_id: str
    api_key: str = field(repr=False)
    base_url: str
    context_window: int | None = 262144
    max_tokens: int = 65536
    request_timeout_seconds: float = 120.0
    input_modalities: tuple[str, ...] | None = None
    reasoning_effort: str | None = None
    chat_token_field: str = 'max_completion_tokens'

    def __post_init__(self):
        from urllib.parse import urlsplit
        url = urlsplit(self.base_url)
        if (not self.model_id or not self.api_key or not url.hostname or url.scheme not in ('http', 'https')
                or url.username is not None or url.password is not None or url.query or url.fragment
                or self.max_tokens < 1 or self.context_window is not None and self.context_window < 1
                or self.request_timeout_seconds <= 0 or not isfinite(self.request_timeout_seconds)
                or self.chat_token_field not in ('max_tokens', 'max_completion_tokens')):
            raise ValueError('Invalid provider configuration')


@dataclass(frozen=True, slots=True)
class Binding:
    """A host grant. The exact target is the key in the gateway's grant table."""
    factory: Callable[[], ModelClient] = field(repr=False)
    capabilities: ModelCapabilities
    owned: bool = True
