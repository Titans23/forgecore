'''Deterministic permission modes, rules, approvals, and audit decisions.'''

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
import hashlib
import json
from typing import Awaitable, Callable, Literal, Protocol

from collections.abc import Iterable


PermissionMode = Literal['ask', 'never', 'plan', 'supervised', 'auto']
PermissionAction = Literal['allow', 'ask', 'deny']
PermissionScope = Literal['user', 'project', 'session']
ApprovalChoice = Literal[
    'allow_once',
    'allow_session',
    'allow_project',
    'deny',
]


@dataclass(frozen=True, slots=True)
class PermissionRequest:
    tool_name: str
    capability: str
    risk: Literal['low', 'medium', 'high', 'critical']
    targets: tuple[str, ...] = ()
    reason: str = ''
    preview: str = ''
    hard_deny: bool = False
    arguments_hash: str = ''
    sandbox_mode: str = ''

    @property
    def signature(self) -> str:
        target = self.targets[0] if len(self.targets) == 1 else '*'
        return f'{self.capability}:{target}'


@dataclass(frozen=True, slots=True)
class PermissionRule:
    action: PermissionAction
    capability: str = '*'
    target: str = '*'
    scope: PermissionScope = 'session'

    def __post_init__(self) -> None:
        if self.action not in {'allow', 'ask', 'deny'}:
            raise ValueError(f'Invalid permission action: {self.action}')
        if self.scope not in {'user', 'project', 'session'}:
            raise ValueError(f'Invalid permission scope: {self.scope}')

    def matches(self, request: PermissionRequest) -> bool:
        if not fnmatch(request.capability, self.capability):
            return False
        targets = request.targets or ('',)
        # A deny/ask applies if any target requires it; an allow grants only
        # the targets it covers, never unrelated files in the same batch.
        matches = (fnmatch(target, self.target) for target in targets)
        return all(matches) if self.action == 'allow' else any(matches)

    @property
    def specificity(self) -> tuple[int, int]:
        fixed = len(self.target.replace('*', '').replace('?', ''))
        capability = len(self.capability.replace('*', ''))
        return fixed, capability


@dataclass(frozen=True, slots=True)
class ApprovalResponse:
    choice: ApprovalChoice
    reason: str = ''

    def __post_init__(self):
        if self.choice not in {'allow_once', 'allow_session', 'allow_project', 'deny'}:
            raise ValueError('Unknown approval choice')


@dataclass(frozen=True, slots=True)
class PermissionDecision:
    action: Literal['allow', 'deny']
    request: PermissionRequest
    reason: str
    source: str


ApprovalHandler = Callable[
    [PermissionRequest],
    Awaitable[ApprovalResponse],
]


class Authorizer(Protocol):
    async def authorize(self, request: PermissionRequest) -> PermissionDecision: ...


class SessionPolicy:
    """Explicit host capabilities and session-only rules; no files or implicit grants."""

    def __init__(self, *, capabilities: Iterable[str] = (), rules: Iterable[PermissionRule] = ()):
        self.capabilities = frozenset(capabilities)
        self.rules = tuple(rules)
        if any(rule.scope != 'session' for rule in self.rules):
            raise ValueError('Only explicit session rules are supported')

    async def authorize(self, request: PermissionRequest) -> PermissionDecision:
        if request.hard_deny:
            return PermissionDecision('deny', request, request.reason, 'hard_deny')
        if not request.capability or request.capability not in self.capabilities or request.sandbox_mode:
            return PermissionDecision('deny', request, 'Capability unavailable in this session', 'capability')
        matching = [rule for rule in self.rules if rule.matches(request)]
        if not matching or any(rule.action != 'allow' for rule in matching):
            return PermissionDecision('deny', request, 'No unopposed grant covering every target', 'session')
        return PermissionDecision('allow', request, 'Explicit session grant', 'session')
