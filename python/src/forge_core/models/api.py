"""Credential-free request, policy and execution plan contracts."""
from dataclasses import dataclass
from math import isfinite
from typing import Protocol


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
