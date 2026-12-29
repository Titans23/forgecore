"""Run explicitly with one installed extra. SDKs use in-memory HTTP transports only."""
import asyncio
from contextlib import aclosing
import json
import os
import sys

import httpx
import pytest

from forge_core.models import ProviderConfig, ProviderRegistry, ModelCallError, ModelProtocolError
from forge_core.events import ModelResponseCompleted, ModelTextDelta, ModelUsageUpdate


EXTRA = os.environ['FORGE_TEST_EXTRA']
PROVIDERS = {'openai': ['openai_chat', 'deepseek', 'openai_responses'],
             'gemini': ['gemini'], 'anthropic': ['anthropic']}[EXTRA]


def frames(provider):
    if provider == 'anthropic':
        return [
            dict(type='message_start', message=dict(id='m', type='message', role='assistant', model='test',
                 content=[], usage=dict(input_tokens=7, output_tokens=0))),
            dict(type='content_block_start', index=0, content_block=dict(type='text', text='')),
            dict(type='content_block_delta', index=0, delta=dict(type='text_delta', text='ok')),
            dict(type='content_block_stop', index=0),
            dict(type='message_delta', delta=dict(stop_reason='end_turn'), usage=dict(output_tokens=2)),
            dict(type='message_stop')]
    if provider == 'gemini':
        return [dict(candidates=[dict(content=dict(parts=[dict(text='ok')]))]),
                dict(candidates=[dict(finishReason='STOP')],
                     usageMetadata=dict(promptTokenCount=7, candidatesTokenCount=2))]
    if provider == 'openai_responses':
        return [dict(type='response.output_text.delta', delta='ok', output_index=0),
                dict(type='response.completed', response=dict(id='m', model='test', status='completed',
                     output=[], usage=dict(input_tokens=7, output_tokens=2, total_tokens=9)))]
    return [dict(id='m', model='test', choices=[dict(index=0, delta=dict(content='ok'))]),
            dict(id='m', model='test', choices=[dict(index=0, delta={}, finish_reason='stop')],
                 usage=dict(prompt_tokens=7, completion_tokens=2, total_tokens=9))]


def transport(config, http):
    if config.provider == 'gemini':
        from forge_core.models.providers.gemini import GeminiModelClient
        return GeminiModelClient(config, client=http)
    args = dict(api_key=config.api_key, base_url=config.base_url, http_client=http)
    if config.provider == 'anthropic':
        from anthropic import AsyncAnthropic
        from forge_core.models.providers.anthropic import AnthropicModelClient
        return AnthropicModelClient.from_config(config, client=AsyncAnthropic(**args))
    from openai import AsyncOpenAI
    from forge_core.models.providers.openai import NativeModelClient
    return NativeModelClient(config, client=AsyncOpenAI(**args))


async def exercise(provider, mode):
    config = ProviderConfig(provider, 'test', 'fixture-key', 'https://offline.invalid/v1')
    registry = ProviderRegistry()
    from forge_core.models import ModelGateway, create_model_client
    instance = create_model_client(config, registry=registry)
    assert isinstance(instance, ModelGateway) and instance.provider == provider
    await instance.aclose()
    requests, closed = [], []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunks = frames(provider)
            for frame in chunks if mode == 'success' else chunks[:-1]:
                event = 'event: ' + frame['type'] + '\n' if provider == 'anthropic' else ''
                yield (event + 'data: ' + json.dumps(frame) + '\n\n').encode()
            if mode == 'interrupt':
                raise httpx.ReadError('interrupted')

        async def aclose(self):
            closed.append(True)

    def handler(request):
        requests.append(json.loads(request.content))
        if mode == 'auth':
            return httpx.Response(401, json={'error': {'message': 'Denied fixture-key'}})
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, stream=Body())

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = transport(config, http)
    events = []
    try:
        async with aclosing(client.stream([dict(role='user', content='hello')])) as stream:
            async for event in stream:
                events.append(event)
                if mode == 'early' and isinstance(event, ModelTextDelta):
                    break
    finally:
        await client.aclose()
        assert http.is_closed and len(requests) == 1
        assert bool(closed) == (mode != 'auth')
    return events, requests


@pytest.mark.parametrize('provider', PROVIDERS)
@pytest.mark.parametrize('mode', ['success', 'auth', 'truncated', 'interrupt', 'early'])
def test_transport(provider, mode):
    if mode in ('auth', 'truncated', 'interrupt'):
        with pytest.raises(ModelProtocolError if mode == 'truncated' else ModelCallError) as error:
            asyncio.run(exercise(provider, mode))
        assert 'fixture-key' not in str(error.value)
        if mode != 'truncated':
            assert not error.value.retryable
        return
    events, _ = asyncio.run(exercise(provider, mode))
    assert [e.text for e in events if isinstance(e, ModelTextDelta)] == ['ok']
    assert isinstance(events[-1], ModelResponseCompleted) == (mode == 'success')
    if mode == 'success':
        usage = [e for e in events if isinstance(e, ModelUsageUpdate)][-1]
        assert (usage.usage.total_input_tokens, usage.usage.output_tokens) == (7, 2)
        assert usage.usage_is_final
    for other in {'anthropic', 'openai'} - {EXTRA}:
        assert other not in sys.modules
