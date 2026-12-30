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
        try:
            url = urlsplit(self.base_url)
            port = url.port
        except (ValueError, TypeError, AttributeError):
            raise ValueError('Invalid provider configuration') from None
        if (not all(isinstance(x, str) and x.strip() for x in (self.provider, self.model_id, self.api_key, self.base_url))
                or not url.hostname or port == 0 or url.scheme not in ('http', 'https')
                or any(c.isspace() for c in self.base_url)
                or self.input_modalities is not None and (not self.input_modalities or
                    any(x not in ('text', 'image') for x in self.input_modalities))
                or url.username is not None or url.password is not None or '?' in self.base_url or '#' in self.base_url
                or type(self.max_tokens) is not int or self.max_tokens < 1
                or self.context_window is not None and (type(self.context_window) is not int or self.context_window < 1)
                or type(self.request_timeout_seconds) not in (int, float)
                or self.request_timeout_seconds <= 0 or not isfinite(self.request_timeout_seconds)
                or self.chat_token_field not in ('max_tokens', 'max_completion_tokens')):
            raise ValueError('Invalid provider configuration')

    @classmethod
    def from_profile(cls, profile):
        """Validate the transport subset without disclosing or retaining host policy."""
        from dataclasses import fields
        if isinstance(profile, cls):
            return profile
        return cls(**{f.name: getattr(profile, f.name) for f in fields(cls)})


@dataclass(frozen=True, slots=True)
class Binding:
    """A host grant. The exact target is the key in the gateway's grant table."""
    factory: Callable[[], ModelClient] = field(repr=False)
    capabilities: ModelCapabilities
    owned: bool = True
