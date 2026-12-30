"""Declarative agent compositions; importing them starts no runtime."""
from dataclasses import dataclass, field, asdict
from typing import Literal
import re

CORE_SYSTEM_PROMPT = 'You are a helpful assistant.'


@dataclass(frozen=True, slots=True)
class PluginSpec:
    source: str
    trusted: bool = False
    config: dict = field(default_factory=dict)
    requires: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.source, str) or not self.source:
            raise ValueError('Plugin source is required')
        if not isinstance(self.requires, tuple) or not all(isinstance(r, str) and r for r in self.requires):
            raise ValueError('Plugin dependencies must be a tuple of names')
        if type(self.trusted) is not bool or not isinstance(self.config, dict):
            raise ValueError('Plugin trust must be boolean and config must be an object')


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Common serializable fields. Hosts may specialize defaults and composition checks."""
    name: str = 'core'
    base: str = 'core'
    system_prompt: str | None = None
    tools: tuple[str, ...] | None = None
    plugins: tuple[PluginSpec, ...] = ()
    role_models: dict[str, str] = field(default_factory=dict)
    completion: Literal['normal', 'strict'] = 'normal'
    context_options: dict = field(default_factory=dict)
    max_parallel_tools: int = 10
    sandbox_provider: str | None = None
    features: tuple[str, ...] | None = None

    def __post_init__(self):
        if type(self.max_parallel_tools) is not int or self.max_parallel_tools < 1:
            raise ValueError('max_parallel_tools must be a positive integer')
        if self.tools is not None and (not isinstance(self.tools, tuple) or
                not all(isinstance(tool, str) and tool for tool in self.tools) or len(set(self.tools)) != len(self.tools)):
            raise ValueError('Tools must be a tuple of distinct names')
        if not isinstance(self.plugins, tuple) or not all(isinstance(p, PluginSpec) for p in self.plugins):
            raise ValueError('Plugins must be a tuple of plugin specifications')
        if not isinstance(self.name, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}', self.name):
            raise ValueError('Agent name must be a simple identifier')
        if self.base == 'core' and self.system_prompt is None:
            object.__setattr__(self, 'system_prompt', CORE_SYSTEM_PROMPT)
        if not isinstance(self.role_models, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in self.role_models.items()):
            raise ValueError('Role models must map role names to aliases')
        if not isinstance(self.context_options, dict):
            raise ValueError('Context options must be an object')

    @classmethod
    def core(cls, name='core', *, system_prompt=CORE_SYSTEM_PROMPT):
        return cls(name=name, base='core', system_prompt=system_prompt)

    def as_dict(self):
        return asdict(self)

    @property
    def enabled_features(self) -> frozenset[str]:
        return frozenset()

    @classmethod
    def from_dict(cls, value):
        data = dict(value)
        data['plugins'] = tuple(PluginSpec(**{**p, 'requires': tuple(p.get('requires', ()))})
                                for p in data.get('plugins', ()))
        if data.get('tools') is not None:
            data['tools'] = tuple(data['tools'])
        if data.get('features') is not None:
            data['features'] = tuple(data['features'])
        return cls(**data)


@dataclass(frozen=True, slots=True)
class AgentDefinition(AgentConfig):
    """Standalone SDK defaults. Domain fields remain readable for compatibility."""
    def __post_init__(self):
        AgentConfig.__post_init__(self)
        if self.base != 'core' or self.features or self.completion != 'normal' or self.sandbox_provider is not None:
            raise ValueError('A neutral agent requires core defaults and no application features')
