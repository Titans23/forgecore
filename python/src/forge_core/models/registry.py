"""Host-scoped factories. No imports of optional dependencies at discovery time."""
from forge_core.models.capabilities import ModelCapabilities
from .client import Binding
from .errors import ProviderError

BUILTINS = ('anthropic', 'openai_responses', 'openai_chat', 'deepseek', 'gemini')


class ProviderRegistry:
    def __init__(self, plugins=None):
        self._factories = {}
        self._plugins = plugins if plugins is not None else {}
        self._caps = {}
        for name, factory in self._plugins.items():
            self._validate(name, factory)

    def _validate(self, name, factory):
        if not isinstance(name, str) or not name.strip() or name in BUILTINS or not callable(factory):
            raise ValueError(f'Duplicate or invalid provider: {name}')

    def register(self, name, factory, *, capabilities=None):
        self._validate(name, factory)
        if name in self.names:
            raise ValueError(f'Duplicate provider: {name}')
        self._factories[name] = factory
        if capabilities is not None:
            self._caps[name] = capabilities

    def unregister(self, name):
        self._factories.pop(name)
        self._caps.pop(name, None)

    @property
    def names(self):
        return (*BUILTINS, *self._factories, *self._plugins)

    def capabilities(self, config):
        if config.provider not in self.names:
            raise ProviderError('unknown_provider', 'Provider is not registered')
        if config.provider in self._caps:
            return self._caps[config.provider]
        return ModelCapabilities(image_transport=config.provider in BUILTINS and config.provider != 'deepseek',
                                 model_input_modalities=config.input_modalities,
                                 context_window=config.context_window, max_output_tokens=config.max_tokens)

    def bind(self, config, *, max_tokens=None):
        from dataclasses import replace
        capabilities = self.capabilities(config)
        if max_tokens is not None:
            if type(max_tokens) is not int or max_tokens < 1:
                raise ValueError('max_tokens must be positive')
            capabilities = replace(capabilities, max_output_tokens=max_tokens)
        return Binding(lambda: self.create(config, max_tokens=max_tokens, max_retries=0), capabilities)

    def create(self, config, *, max_tokens=None, max_retries=2):
        """Low-level transport factory. A gateway binding always requests zero retries."""
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError('max_retries must be a nonnegative integer')
        provider = config.provider
        if provider not in BUILTINS:
            factory = self._factories.get(provider, self._plugins.get(provider))
            if factory is None:
                raise ProviderError('unknown_provider', 'Provider is not registered')
            return factory(config, max_tokens=max_tokens, max_retries=max_retries)
        extra = provider if provider in ('gemini', 'anthropic') else 'openai'
        try:
            if provider == 'anthropic':
                from .providers.anthropic import AnthropicModelClient
                return AnthropicModelClient.from_config(config, max_tokens=max_tokens, max_retries=max_retries)
            if provider == 'gemini':
                from .providers.gemini import GeminiModelClient
                return GeminiModelClient(config, max_tokens=max_tokens, max_attempts=max_retries + 1)
            from .providers.openai import NativeModelClient
            return NativeModelClient(config, max_tokens=max_tokens, max_attempts=max_retries + 1)
        except ModuleNotFoundError as exc:
            raise ProviderError('provider_dependency_missing',
                                f'Missing provider dependency, install forge-core[{extra}]') from exc
