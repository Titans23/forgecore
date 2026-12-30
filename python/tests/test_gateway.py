"""Offline routing, admission, retry and ownership at the public model boundary."""
import asyncio
from contextlib import aclosing
from dataclasses import replace
import json
import pytest

from forge_core.events import (
    ModelTextDelta, ModelReasoningDelta, ModelToolCallStarted, ModelResponseCompleted, ModelUsageUpdate,
    ModelRetryScheduled, ModelProviderState, ModelCallFailed, event_dict,
)
from forge_core.models import (
    Binding, ModelCapabilities, ModelGateway, ModelPlan, ModelTarget, ProviderConfig,
    ProviderError, ProviderRegistry, RequestLimiter, Requirements, ModelCallError,
)
from forge_core.runtime.model_observation import ObservedModelClient
from forge_core.runtime.request_snapshot import RequestSnapshot
from forge_core.runtime.state import TokenUsage
from forge_core.runtime.turn_state import TurnState

FIRST = ModelTarget('local', 'small', 'primary')
SECOND = ModelTarget('other', 'large', 'alternate')
CAPS = ModelCapabilities(image_transport=True, context_window=4096, max_output_tokens=512)
DONE = ModelResponseCompleted('end_turn')


class Script:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.sent = []
        self.cleaned = self.closed = 0

    async def stream(self, **request):
        self.sent.append(request)
        try:
            for event in self.outputs.pop(0):
                if isinstance(event, Exception):
                    raise event
                if isinstance(event, asyncio.Event):
                    await event.wait()
                else:
                    yield event
        finally:
            self.cleaned += 1

    async def aclose(self):
        self.closed += 1


def collect(client, messages=None, tools=None):
    async def consume():
        return [event async for event in client.stream(messages=messages or [], tools=tools)]
    return asyncio.run(consume())


def test_grants_capabilities_and_default_deny():
    bad = Binding(lambda: pytest.fail('constructed incompatible model'),
                  replace(CAPS, image_transport=False, supports_tools=False))
    alt = Script([DONE])
    good = Binding(lambda: alt, CAPS)
    with pytest.raises(ProviderError, match='host grant'):
        ModelGateway(ModelPlan((FIRST,)), {SECOND: good})
    for req in [Requirements(images=True), Requirements(tools=True),
                Requirements(context_tokens=4095, output_tokens=2), Requirements(output_tokens=513)]:
        with pytest.raises(ProviderError) as exc:
            ModelGateway(ModelPlan((FIRST, SECOND), req), {FIRST: bad, SECOND: good})
        assert exc.value.reason == 'no_compatible_model'
    plan = ModelPlan((FIRST, SECOND), fallback_on=frozenset({'incompatible'}))
    gateway = ModelGateway(plan, {FIRST: bad, SECOND: good})
    assert collect(gateway, [{'content': [{'type': 'tool_result', 'content': [{'type': 'image'}]}],
                             'provider_state': {'data': 'opaque'}}]) == [DONE]
    assert 'provider_state' not in alt.sent[0]['messages'][0]
    assert not alt.closed
    asyncio.run(gateway.aclose())
    assert alt.closed == 1


@pytest.mark.parametrize('fallback', [False, True])
def test_attempts_account_for_usage_once_and_do_not_transfer_private_history(monkeypatch, fallback):
    monkeypatch.setattr('forge_core.models.gateway.retry_delay', lambda *_: 0)
    failed = [ModelUsageUpdate(TokenUsage(2, 1)), ModelCallError('rate_limit', 'wait', retryable=True)]
    success = [ModelUsageUpdate(TokenUsage(5, 4), returned_model='actual'), ModelTextDelta('ok'), DONE]
    a, b = Script(failed, success), Script(success)
    grants = {FIRST: Binding(lambda: a, CAPS), SECOND: Binding(lambda: b, CAPS, owned=False)}
    plan = ModelPlan((FIRST, SECOND), max_retries=1, fallback_on=frozenset({'rate_limit'}) if fallback else frozenset())
    gateway = ModelGateway(plan, grants)
    trace, parent = [], TurnState()
    state = TurnState(parent=parent, request_event_sink=lambda kind, data: trace.append((kind, data)))
    events = collect(ObservedModelClient(gateway, state), [{'role': 'assistant', 'content': 'x', 'provider_state': {'data': 'opaque'}}])
    assert sum(isinstance(e, ModelRetryScheduled) for e in events) == 1
    assert parent.model_calls == state.model_calls == 2
    assert parent.usage == state.usage == TokenUsage(7, 5)
    one, two = [v for k, v in trace if k == 'model_request_finished']
    assert one['invocation_id'] == two['invocation_id'] and (one['attempt_no'], two['attempt_no']) == (1, 2)
    assert one['outcome'] == 'retrying' and two['returned_model'] == 'actual'
    assert two['requested_model'] == ('large' if fallback else 'small')
    assert two['provider'] == ('other' if fallback else 'local')
    assert len(b.sent) == int(fallback)
    if fallback:
        assert 'opaque' not in repr(b.sent)
    asyncio.run(gateway.aclose())
    asyncio.run(gateway.aclose())
    assert a.closed == 1 and b.closed == 0


@pytest.mark.parametrize('event', [ModelTextDelta('a'), ModelReasoningDelta('b'),
                                   ModelToolCallStarted(0, 'id', 'tool'), ModelProviderState('p', {})])
def test_no_switch_or_retry_after_output(event):
    a = Script([event, ModelCallError('timeout', 'late', retryable=True)])
    plan = ModelPlan((FIRST, SECOND), fallback_on=frozenset({'timeout'}))
    g = ModelGateway(plan, {FIRST: Binding(lambda: a, CAPS), SECOND: Binding(lambda: pytest.fail('fallback'), CAPS)})
    with pytest.raises(ModelCallError):
        collect(g)
    assert a.cleaned == len(a.sent) == 1
    asyncio.run(g.aclose())


def test_queue_backoff_stream_cancellation_and_followup(monkeypatch):
    monkeypatch.setattr('forge_core.models.gateway.retry_delay', lambda *_: 120)
    async def run():
        limiter = RequestLimiter(concurrency=1)
        def gateway(script):
            return ModelGateway(ModelPlan((FIRST,)), {FIRST: Binding(lambda: script, CAPS)}, limiter=limiter)
        a = Script([ModelTextDelta('first'), asyncio.Event()])
        b = Script([ModelCallError('rate_limit', 'busy', retryable=True)], [DONE])
        x, y = gateway(a), gateway(b)
        async with aclosing(x.stream([])) as stream:
            assert (await anext(stream)).text == 'first'
            waiting = asyncio.create_task(anext(y.stream([])))
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert not b.sent
            active = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await active
        assert a.cleaned == 1
        async with aclosing(y.stream([])) as backoff:
            assert isinstance(await anext(backoff), ModelRetryScheduled)
            pending = asyncio.create_task(anext(backoff))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        assert len(b.sent) == 1 and [e async for e in y.stream([])] == [DONE]
        await x.aclose()
        await y.aclose()
        assert a.closed == b.closed == 1
    asyncio.run(asyncio.wait_for(run(), 3))


def test_admission_order_rate_and_scoped_deadline():
    async def run():
        times, clock = [], [0.]
        async def sleep(delay):
            clock[0] += delay
        gate = RequestLimiter(concurrency=1, requests_per_second=2, clock=lambda: clock[0], sleep=sleep)
        async def operation(i):
            async with gate.permit():
                times.append((i, clock[0]))
                await asyncio.sleep(0)
        async with gate.permit():
            tasks = [asyncio.create_task(operation(i)) for i in range(3)]
            blocked = Script([DONE])
            timed = ModelGateway(ModelPlan((FIRST,), timeout_seconds=.05),
                                 {FIRST: Binding(lambda: blocked, CAPS)}, limiter=gate)
            with pytest.raises(ModelCallError) as error:
                await anext(timed.stream([]))
            assert error.value.reason == 'timeout' and not blocked.sent and not times
            await timed.aclose()
            async with RequestLimiter(concurrency=1).permit():
                assert not times
        await asyncio.gather(*tasks)
        assert times == [(0, .5), (1, 1.), (2, 1.5)]
    asyncio.run(asyncio.wait_for(run(), 3))


def test_private_host_registry_lifetime_and_missing_extras():
    config = ProviderConfig('local', 'small', 'private-value', 'https://test.invalid')
    assert 'private-value' not in repr(config)
    plugins = {'local': lambda cfg, **kwargs: Script([DONE])}
    registry, other = ProviderRegistry(plugins), ProviderRegistry()
    assert len(other.names) == 5 and 'local' not in other.names
    assert collect(registry.create(config)) == [DONE]
    with pytest.raises(ValueError):
        registry.register('local', Script)
    plugins.clear()
    with pytest.raises(ProviderError) as error:
        registry.create(config)
    assert error.value.reason == 'unknown_provider'
    import importlib.util
    for name in registry.names:
        dep = {'anthropic': 'anthropic', 'gemini': 'httpx'}.get(name, 'openai')
        if importlib.util.find_spec(dep) is None:
            with pytest.raises(ProviderError) as error:
                registry.create(replace(config, provider=name))
            assert error.value.reason == 'provider_dependency_missing'


def test_event_identity_and_portable_values():
    from forge_core import events, api
    from forge_core.runtime import state
    assert events.event_dict is api.event_dict
    for name in ['ModelStreamEvent', 'ConversationEvent', 'ModelTextDelta', 'WorkspaceChanged',
                 'VerificationCompleted', 'TurnCompleted', 'ToolExecutionCompleted']:
        assert getattr(events, name) is getattr(state, name)
    request = RequestSnapshot.capture(messages=[{'role': 'user', 'content': '7 squared'}],
                                      tools=[], system=None, client=Script())
    records = [request.as_dict(), event_dict(ModelTextDelta('49')), event_dict(ModelProviderState('local', {'key': 'hidden'})),
               event_dict(ModelCallFailed(1, 'connection_error', True)),
               event_dict(ModelCallFailed(1, 'request_cancelled', False))]
    payload = json.dumps(records, allow_nan=False)
    assert json.loads(payload) == records and RequestSnapshot.restore(json.loads(payload)[0]) == request
    assert 'hidden' not in payload and '0x' not in payload
    with pytest.raises(TypeError):
        event_dict(ProviderConfig('local', 'x', 'key', 'https://test.invalid'))


def test_public_owners_and_legacy_imports():
    from forge_core import events
    from forge_core.events import model, conversation
    from forge_core.models import api, client, capabilities, errors
    from forge_core.models.providers import chat_stream, deepseek
    from forge_core.runtime import state, chat_stream as legacy_chat, capabilities as legacy_caps

    for owner, name in ((model, 'ModelTextDelta'), (model, 'ModelStreamEvent'),
                        (conversation, 'TurnCompleted'), (conversation, 'ConversationEvent')):
        value = getattr(owner, name)
        assert value is getattr(events, name) is getattr(state, name)
        assert value.__module__ == owner.__name__
    assert state.ModelClient is client.ModelClient
    assert state.ModelClient.__module__ == client.__name__
    assert client.ModelPlan is api.ModelPlan and api.ModelPlan.__module__ == api.__name__
    assert state.ModelProtocolError is errors.ModelProtocolError
    assert legacy_caps.ModelCapabilities is capabilities.ModelCapabilities
    assert legacy_chat.chat_messages is chat_stream.chat_messages
    history = [{'role': 'assistant', 'content': 'ok', 'provider_state': {
        'provider': 'deepseek', 'data': {'reasoning_content': 'private'}}}]
    assert chat_stream.chat_messages(history)[0]['reasoning_content'] == 'private'
    assert 'reasoning_content' not in chat_stream.chat_messages(history, deepseek=False)[0]
    assert deepseek.request_options(17, 'high') == {'max_tokens': 17, 'extra_body': {'reasoning_effort': 'high'}}


def test_default_factory_passes_each_request_through_the_gateway_once(monkeypatch):
    from forge_core.models import create_model_client
    config = ProviderConfig('local', 'small', 'fixture', 'https://offline.invalid')
    made, entered = [], []
    script = Script([ModelCallError('rate_limit', 'busy', retryable=True)],
                    [ModelUsageUpdate(TokenUsage(3, 2)), ModelTextDelta('hi'), DONE])
    registry = ProviderRegistry()
    def create(config, **opts):
        made.append(opts)
        return script
    registry.register('local', create, capabilities=CAPS)
    real = ModelGateway.stream
    def watch(self, *args, **kwargs):
        entered.append(self)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(ModelGateway, 'stream', watch)
    monkeypatch.setattr('forge_core.models.gateway.retry_delay', lambda *_: 0)
    client = create_model_client(config, registry=registry, max_tokens=300, max_retries=1)
    assert made == [dict(max_tokens=300, max_retries=0)]
    assert not script.sent and client.max_tokens == 300 and client.prepare() is client
    state = TurnState()
    events = collect(ObservedModelClient(client, state))
    assert entered == [client] and client.plan.max_retries == 1
    assert len(script.sent) == state.model_calls == 2 and state.usage == TokenUsage(3, 2)
    assert sum(isinstance(e, ModelRetryScheduled) for e in events) == 1
    asyncio.run(client.aclose())
    assert script.closed == 1
    with pytest.raises(ProviderError, match='closed'):
        client.prepare()


def test_authorization_precedes_construction_and_backup_is_lazy():
    from forge_core.models import gateway_for_plan
    config = ProviderConfig('local', 'small', 'fixture', 'https://offline.invalid')
    registry = ProviderRegistry()
    script = Script([DONE])
    registry.register('local', lambda *a, **k: script, capabilities=CAPS)
    registry.register('other', lambda *a, **k: pytest.fail('unused transport'), capabilities=CAPS)
    plan = ModelPlan((FIRST, SECOND), fallback_on=frozenset({'timeout'}))
    with pytest.raises(ProviderError, match='authorized'):
        gateway_for_plan(plan, {'primary': config, 'alternate': config}, registry=registry)
    gateway = gateway_for_plan(plan, {'primary': config, 'alternate': replace(
        config, provider='other', model_id='large')}, registry=registry).prepare()
    assert collect(gateway) == [DONE]
    asyncio.run(gateway.aclose())
    assert script.closed == 1


def test_transport_catalog_and_host_validation():
    from forge_core.models import PROVIDERS, ProviderRegistry, ProviderConfig, capabilities_for
    from types import SimpleNamespace
    assert tuple(PROVIDERS) == ProviderRegistry().names
    with pytest.raises(TypeError):
        PROVIDERS['other'] = PROVIDERS['gemini']
    for name, spec in PROVIDERS.items():
        profile = ProviderConfig(name, 'model', 'fixture', spec.endpoint)
        assert ProviderRegistry().capabilities(profile).accepts_images == spec.images
        assert capabilities_for(SimpleNamespace(provider=name)).accepts_images == spec.images
    for url in ('https://example.invalid/?q=secret', 'http://host:99999', 'https://user@host/path', 'http://host/#x'):
        with pytest.raises(ValueError, match='provider configuration'):
            ProviderConfig('local', 'model', 'unused', url)


def test_session_binds_authorized_plan_before_first_request(tmp_path):
    from forge_core.api import HarnessSession, SessionOptions
    from forge_core.models import ModelPlan, ModelTarget, ProviderConfig, ProviderRegistry, ProviderError
    from forge_core.events import ModelTextDelta, ModelResponseCompleted

    made = []
    class Offline:
        def __init__(self, config, **options):
            assert options['max_retries'] == 0
            self.provider = config.provider
            self.model = config.model_id
            made.append(self.model)

        async def stream(self, **kwargs):
            yield ModelTextDelta('ok')
            yield ModelResponseCompleted('end_turn')

    async def run():
        reg = ProviderRegistry()
        reg.register('test', Offline, capabilities=ModelCapabilities(context_window=262144))
        targets = tuple(ModelTarget('test', n, n) for n in ('a', 'b'))
        profiles = {n: ProviderConfig('test', n, 'fixture', 'https://offline.invalid') for n in ('a', 'b')}
        plan = ModelPlan(targets, fallback_on=frozenset({'timeout'}))
        opts = SessionOptions(data_root=tmp_path)
        with pytest.raises(ProviderError):
            await HarnessSession.open(opts, registry=reg, model_plan=plan, profiles={'a': profiles['a']})
        assert not made
        async with await HarnessSession.open(opts, registry=reg, model_plan=plan, profiles=profiles) as h:
            assert h.conversation.client.plan == plan
            assert (await h.run('hello')).text == 'ok'
            assert made == ['a']
    asyncio.run(run())


def test_smaller_fallback_rejected_for_actual_history():
    from forge_core.models.routing import eligible_targets
    from forge_core.models import ModelPlan, ModelTarget, Binding
    targets = tuple(ModelTarget('offline', key, key) for key in ('a', 'b'))
    grants = {t: Binding(lambda: None, ModelCapabilities(context_window=size))
              for t, size in zip(targets, [16384, 512])}
    plan = ModelPlan(targets, fallback_on=frozenset({'timeout'}))
    assert eligible_targets(plan, grants, input_tokens=600) == [targets[0]]
