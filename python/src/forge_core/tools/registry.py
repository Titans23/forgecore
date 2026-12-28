"""A deterministic tool catalogue. Authorization and settlement belong to the caller."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal

from forge_core.tool_types import ToolContract, ToolResult

ToolEffect = Literal['read_only', 'workspace_write', 'process']


class ToolRegistry:
    def __init__(self, tools: Iterable[ToolContract] = (), *, hidden_tools: Iterable[str] = ()) -> None:
        self._tools: dict[str, ToolContract] = {}
        self._effects: dict[str, ToolEffect] = {}
        self._hidden_tools = frozenset(hidden_tools)
        for tool in tools:
            self.register(tool)

    def register(self, tool: ToolContract) -> None:
        name = tool.name
        if name in self._tools:
            raise ValueError(f'Duplicate tool name: {name}')
        effect = getattr(tool, 'effect', None)
        if effect not in ('read_only', 'workspace_write', 'process'):
            raise ValueError(f'Unsupported tool effect for {name}')
        self._tools[name] = tool
        self._effects[name] = effect

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)
        self._effects.pop(name, None)

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [
            tool.definition
            for name, tool in self._tools.items()
            if name not in self._hidden_tools
        ]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def definition(self, name: str) -> dict[str, Any] | None:
        '''Return one registered schema, including a phase-hidden fallback.'''
        tool = self._tools.get(name)
        return None if tool is None else tool.definition

    def effect(self, name: str) -> ToolEffect | None:
        return self._effects.get(name)

    def is_concurrency_safe(self, name: str, arguments: Mapping[str, Any]) -> bool:
        tool = self._tools.get(name)
        classifier = getattr(tool, 'is_concurrency_safe', None)
        if name in self._hidden_tools or not callable(classifier):
            return False
        try:
            return self.validate(name, arguments) is None and classifier(arguments) is True
        except Exception:
            return False

    def implementation(self, name: str) -> ToolContract | None:
        '''Return one internal tool implementation without exposing new schema.'''
        return self._tools.get(name)

    def result_kind(self, name: str) -> str:
        return 'ordinary'

    @property
    def has_background_tools(self) -> bool:
        return False

    @property
    def has_submission(self) -> bool:
        return False

    def provenance(self, name: str) -> dict[str, Any]:
        tool = self._tools.get(name)
        return {} if tool is None else tool.provenance

    def permission_request(
        self,
        name: str,
        arguments: Mapping[str, Any],
    ) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            return None
        return tool.permission_request(arguments)

    def audit_arguments(
        self,
        name: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        tool = self._tools.get(name)
        return dict(arguments) if tool is None else tool.audit_arguments(arguments)

    def _check_effect(self, name: str, tool: ToolContract) -> ToolResult | None:
        if tool is not self._tools.get(name) or getattr(tool, 'effect', None) != self._effects.get(name):
            return ToolResult.fail('invalid_tool_effect', f'Tool registration changed: {name}')
        return None

    async def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        invalid = self.validate(name, arguments)
        if invalid is not None:
            return invalid
        assert tool is not None
        changed = self._check_effect(name, tool)
        if changed is not None:
            return changed
        return await tool.run(arguments)

    def validate(
        self,
        name: str,
        arguments: Mapping[str, Any],
    ) -> ToolResult | None:
        '''Validate a request without executing it.

        The runtime uses this before hooks and authorization so a hook cannot
        turn an invalid request into an opaque permission side effect.  The
        concrete tool still validates again at its execution boundary.
        '''
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult.fail(
                'unknown_tool',
                f'Unknown tool: {name}',
                details={'available_tools': list(self._tools)},
            )
        changed = self._check_effect(name, tool)
        return changed if changed is not None else tool.validate(arguments)
