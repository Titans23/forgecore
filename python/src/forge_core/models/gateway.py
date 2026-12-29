"""In-process execution of authorized plans and the single transport retry loop."""
import asyncio
from contextlib import aclosing, nullcontext

from forge_core.runtime.model_observation import request_observer, request_target
from forge_core.runtime.state import (
    ModelCallError, ModelProtocolError, ModelProviderState, ModelResponseCompleted, ModelRetryScheduled, ModelUsageUpdate,
)
from .client import ModelTarget
from .retry import retry_delay


class ProviderError(ModelCallError):
    def __init__(self, reason, message):
        super().__init__(reason, message, retryable=False)


def _images(items):
    return isinstance(items, list) and any(isinstance(item, dict) and (
        item.get('type') == 'image' or _images(item.get('content'))) for item in items)


def _compatible(caps, req, images, tools):
    window = req.context_tokens + req.output_tokens
    return ((not (images or req.images) or caps.accepts_images)
            and (not (tools or req.tools) or caps.supports_tools)
            and (not window or caps.context_window is not None and window <= caps.context_window)
            and (not req.output_tokens or caps.max_output_tokens is not None
                 and req.output_tokens <= caps.max_output_tokens))


def _begin(target):
    observer = request_observer.get()
    if observer:
        token = request_target.set((target.provider, target.model))
        try:
            observer()
        finally:
            request_target.reset(token)


class ProviderClient:
    """Compatibility stream for direct adapter users, sharing the gateway's retry loop."""
    observes_requests = True
    health = None

    def stream(self, messages, tools=None, system=None):
        target = ModelTarget(self.provider, self.model, 'direct')
        return _attempts(((target, lambda: self),), messages, tools, system,
                         self.max_attempts - 1, frozenset(), None)


async def _attempts(routes, messages, tools, system, retries, fallback_on, limiter):
    ordinal = 0
    for index, (target, create) in enumerate(routes):
        client = create()
        native = isinstance(client, ProviderClient)
        # An alternate model never inherits the first model's private continuation.
        history = []
        for msg in messages:
            state = msg.get('provider_state')
            if state and (index or state.get('provider') != target.provider
                          or state.get('data', {}).get('model', target.model) != target.model):
                msg = {k: v for k, v in msg.items() if k != 'provider_state'}
            history.append(msg)
        args = client.request_arguments(history, tools, system) if native else None
        health = client.health if native else None
        timeout = getattr(client, 'request_timeout_seconds', None)
        # An already observed custom transport owns its own retry policy.
        delegated = not native and getattr(client, 'observes_requests', False)
        for attempt in range(1, retries + 2):
            emitted = completed = False
            async with limiter.permit() if limiter else nullcontext():
                if health:
                    health.before_request()
                ordinal += 1
                try:
                    if not delegated:
                        _begin(target)
                    source = client._stream_once(args) if native else client.stream(
                        messages=history, tools=tools, system=system)
                    async with aclosing(source) as stream:
                        while True:
                            try:
                                async with asyncio.timeout(timeout):
                                    event = await anext(stream)
                            except StopAsyncIteration:
                                break
                            if completed:
                                raise ModelProtocolError('Event after response terminal')
                            completed = isinstance(event, ModelResponseCompleted)
                            if not isinstance(event, (ModelUsageUpdate, ModelRetryScheduled)):
                                emitted = True
                            if native and isinstance(event, ModelProviderState):
                                event = ModelProviderState(event.provider, {**event.data, 'model': target.model})
                            yield event
                    if not completed:
                        raise ModelProtocolError('Missing successful terminal', reason='stream_termination_missing')
                    if health:
                        health.succeeded()
                    return
                except Exception as exc:
                    if isinstance(exc, ModelCallError):
                        # Errors from an application adapter are already normalized.
                        failure = exc
                    elif isinstance(exc, TimeoutError):
                        failure = ModelCallError('stream_interrupted' if emitted else 'timeout',
                            'The provider stream produced no event before the request timeout.',
                            retryable=not emitted)
                    elif native:
                        failure = client._failure(exc, emitted)
                    else:
                        raise
                    if failure is None:
                        raise
                    if health and (failure.retryable or failure.reason == 'stream_interrupted'):
                        health.failed()
                    if emitted and failure.retryable:
                        raise ModelCallError(failure.reason, str(failure), retryable=False,
                                             diagnostics=failure.diagnostics) from exc
                    transient = failure.retryable and not emitted and not delegated
                    switch = (transient and index + 1 < len(routes) and failure.reason in fallback_on)
                    delay = retry_delay(attempt, exc) if transient and (attempt <= retries or switch) else None
                    if delay is None:
                        if failure is exc:
                            raise
                        raise failure from exc
                finally:
                    if health:
                        health.probe_inflight = False
            # Backoff consumes neither a concurrency slot nor an extra model call.
            yield ModelRetryScheduled(ordinal + 1, failure.reason, delay)
            await asyncio.sleep(delay)
            if switch:
                break


class ModelGateway:
    """A session owns its clients. The host can share a limiter across sessions."""
    observes_requests = True

    def __init__(self, plan, grants, *, limiter=None):
        self._plan, self._grants = plan, dict(grants)
        self._limiter, self._clients = limiter, {}
        self._closed = False
        self._primary = self._eligible(False, False)[0]
        self.provider, self.model = self._primary.provider, self._primary.model
        self.capabilities = self._grants[self._primary].capabilities
        self.context_window = self.capabilities.context_window
        self.max_tokens = self.capabilities.max_output_tokens

    def _eligible(self, images, tools):
        result = []
        for target in self._plan.candidates:
            grant = self._grants.get(target)
            if grant is None:
                raise ProviderError('model_not_authorized', 'No host grant for this candidate')
            if _compatible(grant.capabilities, self._plan.requirements, images, tools):
                result.append(target)
                if not self._plan.fallback_on:
                    break
            elif 'incompatible' not in self._plan.fallback_on:
                break
        if not result:
            raise ProviderError('no_compatible_model', 'No authorized model meets the request requirements')
        return result

    def _get(self, target):
        if self._closed:
            raise ProviderError('gateway_closed', 'Model gateway is closed')
        if target not in self._clients:
            self._clients[target] = self._grants[target].factory()
        client = self._clients[target]
        if (getattr(client, 'provider', target.provider) != target.provider
                or getattr(client, 'model', target.model) != target.model):
            raise ProviderError('model_mismatch', 'Host factory returned a different model')
        return client

    async def stream(self, messages, tools=None, system=None):
        targets = self._eligible(_images(messages), bool(tools))
        routes = [(t, lambda t=t: self._get(t)) for t in targets]
        if targets[0] != self._plan.candidates[0]:
            messages = [{k: v for k, v in m.items() if k != 'provider_state'} for m in messages]
        timeout = self._plan.timeout_seconds
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout else None
        async with aclosing(_attempts(routes, messages, tools, system, self._plan.max_retries,
                                      self._plan.fallback_on, self._limiter)) as source:
            while True:
                try:
                    # Do not cancel the caller while it renders or persists an event.
                    if deadline is not None and loop.time() >= deadline:
                        raise TimeoutError
                    async with asyncio.timeout_at(deadline):
                        event = await anext(source)
                except StopAsyncIteration:
                    return
                except TimeoutError as exc:
                    raise ModelCallError('timeout', 'Model operation timed out', retryable=False) from exc
                yield event

    async def aclose(self):
        if self._closed:
            return
        self._closed = True
        from forge_core.runtime.startup import ModelStartup
        owner = ModelStartup(None)
        owner.clients.extend(c for t, c in self._clients.items() if self._grants[t].owned)
        self._clients.clear()
        errors = await owner.close()
        if errors:
            raise RuntimeError(f'Failed to close model clients: {errors}')
