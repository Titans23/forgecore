"""Portable routing decisions and host-supplied transport configuration."""
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol

from forge_core.runtime.capabilities import ModelCapabilities
from forge_core.runtime.state import ModelClient as ModelClient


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
class ModelTarget:
    provider: str
    model: str
    credential_ref: str

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.provider, self.model, self.credential_ref)):
            raise ValueError('Expected a provider, model and host reference')


@dataclass(frozen=True, slots=True)
class Requirements:
    tools: bool = False
    images: bool = False
    context_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.context_tokens, self.output_tokens)):
            raise ValueError('Invalid token requirement')


@dataclass(frozen=True, slots=True)
class ModelRequest:
    role: str
    selected: str = 'default'
    requirements: Requirements = Requirements()
    forbidden: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ModelPlan:
    candidates: tuple[ModelTarget, ...]
    requirements: Requirements = Requirements()
    fallback_on: frozenset[str] = frozenset()
    max_retries: int = 2
    timeout_seconds: float | None = None

    def __post_init__(self):
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError('max_retries must be a nonnegative integer')
        if self.timeout_seconds is not None and (not isfinite(self.timeout_seconds) or self.timeout_seconds <= 0):
            raise ValueError('Invalid operation timeout')
        object.__setattr__(self, 'candidates', tuple(self.candidates))
        object.__setattr__(self, 'fallback_on', frozenset(self.fallback_on))
        if not all(isinstance(t, ModelTarget) for t in self.candidates):
            raise ValueError('Expected only model targets')
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError('Repeated model candidate')


class ModelStrategy(Protocol):
    def __call__(self, request: ModelRequest) -> ModelPlan: ...


@dataclass(frozen=True, slots=True)
class Binding:
    """A host grant. The exact target is the key in the gateway's grant table."""
    factory: Callable[[], ModelClient] = field(repr=False)
    capabilities: ModelCapabilities
    owned: bool = True
