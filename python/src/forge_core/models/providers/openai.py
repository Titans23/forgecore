'''Native Responses and DeepSeek adapters behind the common event boundary.

The runtime owns dispatch. Even fully parsed calls are emitted only after the
provider has supplied an explicit successful terminal event.
'''

import json
import httpx

from forge_core.models.errors import provider_failure
from forge_core.models.gateway import ProviderClient

from openai import AsyncOpenAI, APIConnectionError, APIStatusError, APITimeoutError

from forge_core.models.client import ProviderConfig
from forge_core.models.errors import ModelCallError, ModelProtocolError, ModelOutputTruncatedError
from forge_core.events.model import (
    ModelTextDelta, ModelReasoningDelta, ModelToolCallStarted, ModelToolCallArgumentsDelta,
    ModelToolCallCompleted, ModelUsageUpdate, ModelResponseCompleted, ModelProviderState, ToolCall,
)


def _parts(message):
    value = message.get('content', '')
    return [{'type': 'text', 'text': value}] if isinstance(value, str) else value


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


from forge_core.models.providers.chat_stream import chat_messages as chat_messages


def responses_input(messages):
    output = []
    for message in messages:
        state = message.get('provider_state', {})
        if state.get('provider') == 'openai_responses':
            output.extend(state.get('data', {}).get('reasoning', []))
        for part in _parts(message):
            kind = part.get('type')
            if kind == 'text':
                output.append({'role': message['role'], 'content': part.get('text', '')})
            elif kind == 'image':
                source = part['source']
                output.append({'role': message['role'], 'content': [{'type': 'input_image',
                    'image_url': 'data:' + source['media_type'] + ';base64,' + source['data']}]})
            elif kind == 'tool_use':
                output.append({'type': 'function_call', 'call_id': part['id'],
                               'name': part['name'], 'arguments': json.dumps(part['input'], ensure_ascii=False)})
            elif kind == 'tool_result':
                result = part.get('content', '')
                if isinstance(result, list):
                    result = [({'type': 'input_image', 'image_url':
                                'data:' + p['source']['media_type'] + ';base64,' + p['source']['data']}
                               if p['type'] == 'image' else {'type': 'input_text', 'text': p['text']}) for p in result]
                output.append({'type': 'function_call_output', 'call_id': part['tool_use_id'],
                               'output': result if isinstance(result, list) else _text(result)})
            else:
                raise ModelProtocolError(f'Unsupported message part for Responses: {kind}')
    return output


def _call(index, identity, name, arguments):
    try:
        from forge_core.protocol import strict_loads
        parsed = strict_loads(arguments)
        if not isinstance(parsed, dict):
            raise ValueError('Tool arguments must be an object')
        return ToolCall(index, identity, name, parsed)
    except (TypeError, ValueError) as error:
        raise ModelProtocolError('Incomplete or invalid tool arguments', reason='incomplete_tool_call',
                                 tool_name=name) from error


class NativeModelClient(ProviderClient):

    @property
    def capabilities(self):
        from forge_core.models.capabilities import ModelCapabilities
        return ModelCapabilities(image_transport=self.provider in {'openai_responses', 'openai_chat'},
            model_input_modalities=self.input_modalities,
            context_window=self.context_window, max_output_tokens=self.max_tokens)

    def __init__(self, config: ProviderConfig, *, max_tokens=None, client=None, max_attempts=3):
        if config.provider not in {'deepseek', 'openai_responses', 'openai_chat'}:
            raise ValueError('NativeModelClient requires a native OpenAI/DeepSeek profile')
        if max_attempts < 1:
            raise ValueError('max_attempts must be positive')
        self.provider, self.model = config.provider, config.model_id
        self.context_window = config.context_window
        self.max_tokens = max_tokens or config.max_tokens
        self.reasoning_effort = config.reasoning_effort
        self.chat_token_field = config.chat_token_field
        self.input_modalities = config.input_modalities
        self.max_attempts = max_attempts
        self.request_timeout_seconds = config.request_timeout_seconds
        from forge_core.models.health import profile_health
        self.health = profile_health(config)
        from forge_core.runtime.model_observation import observe_wire_request
        if client is not None and hasattr(client, 'with_options'):
            client = client.with_options(max_retries=0)
        self._client = client or AsyncOpenAI(api_key=config.api_key, base_url=config.base_url,
            timeout=config.request_timeout_seconds, max_retries=0,
            http_client=httpx.AsyncClient(follow_redirects=False, event_hooks={'request': [observe_wire_request]}))

    def request_arguments(self, messages, tools, system):
        from forge_core.context.manager import context_stats, request_output_tokens
        output_tokens = request_output_tokens(context_stats(
            messages, system_prompt=system or '', tools=tools,
            context_window_tokens=self.context_window, reserved_output_tokens=self.max_tokens,
        ))
        if output_tokens <= 0:
            raise ModelCallError('context_length_exceeded', 'No room for model output after input accounting.', retryable=False)
        definitions = [{'name': item['name'], 'description': item.get('description', ''),
                        'parameters': item['input_schema']} for item in tools or ()]
        if self.provider in {'deepseek', 'openai_chat'}:
            args = dict(model=self.model, messages=chat_messages(messages, system, deepseek=self.provider == 'deepseek'),
                        stream=True, stream_options={'include_usage': True})
            if self.provider == 'deepseek':
                from .deepseek import request_options
                args.update(request_options(output_tokens, self.reasoning_effort))
            else:
                args[self.chat_token_field] = output_tokens
                if self.reasoning_effort:
                    args['extra_body'] = {'reasoning_effort': self.reasoning_effort}
            if definitions:
                args['tools'] = [{'type': 'function', 'function': item} for item in definitions]
        else:
            args = dict(model=self.model, input=responses_input(messages), stream=True, store=False,
                        max_output_tokens=output_tokens, include=['reasoning.encrypted_content'])
            if system:
                args['instructions'] = system
            if definitions:
                # Local validation remains authoritative. Strict schema restrictions
                # must not silently change optional tool parameters into required ones.
                args['tools'] = [{'type': 'function', 'strict': False, **item} for item in definitions]
            if self.reasoning_effort:
                args['reasoning'] = {'effort': self.reasoning_effort}
        return args

    async def aclose(self):
        await self._client.close()

    def _stream_once(self, arguments):
        if self.provider in {'deepseek', 'openai_chat'}:
            return self._chat(arguments)
        return self._responses(arguments)

    def _failure(self, error, emitted):
        if not isinstance(error, (APIConnectionError, APIStatusError, httpx.TransportError)):
            return None
        status = getattr(error, 'status_code', None)
        retryable = status is None or status in {408, 409, 429} or status >= 500
        reason = ('timeout' if isinstance(error, (APITimeoutError, httpx.TimeoutException)) else 'connection_error'
                  if status is None else 'rate_limit' if status == 429 else 'server_error'
                  if status >= 500 else 'request_rejected')
        if status in (400, 413):
            body = getattr(error, 'body', None)
            detail = json.dumps(body, default=str).lower() if body else str(error).lower()
            if any(marker in detail for marker in ('context_length_exceeded', 'context_window_exceeded',
                    'maximum context length', 'context window', 'prompt is too long', 'too many tokens')):
                reason = 'context_overflow'
        return provider_failure(error, reason, f'{self.provider} request failed ({status or reason})',
            retryable=retryable and not emitted, api_key=getattr(self._client, 'api_key', None))

    async def _chat(self, arguments):
        from forge_core.models.providers.chat_stream import chat_response
        from contextlib import aclosing
        async with aclosing(chat_response(self._client, arguments, provider=self.provider)) as stream:
            async for event in stream:
                yield event

    async def _responses(self, arguments):
        final = None
        stream = await self._client.responses.create(**arguments)
        try:
            async for event in stream:
                if final is not None:
                    raise ModelProtocolError('Event after Responses terminal')
                response = getattr(event, 'response', None)
                usage = getattr(response, 'usage', None)
                if usage is not None:
                    from forge_core.observability.usage import usage_dict,token_usage
                    raw=usage_dict(usage)
                    yield ModelUsageUpdate(token_usage(self.provider,raw),raw_usage=raw,
                        provider_request_id=getattr(response,'id',None),returned_model=getattr(response,'model',None),
                        usage_is_final=event.type in ('response.completed','response.incomplete','response.failed'))
                if event.type == 'response.output_text.delta':
                    yield ModelTextDelta(event.delta, getattr(event, 'output_index', 0))
                elif event.type == 'response.reasoning_summary_text.delta':
                    yield ModelReasoningDelta(event.delta, getattr(event, 'output_index', 0))
                elif event.type == 'response.output_item.added' and event.item.type == 'function_call':
                    yield ModelToolCallStarted(event.output_index, event.item.call_id, event.item.name)
                elif event.type == 'response.function_call_arguments.delta':
                    yield ModelToolCallArgumentsDelta(event.output_index, event.delta)
                elif event.type == 'response.completed':
                    final = event.response
                elif event.type == 'response.incomplete':
                    raise ModelOutputTruncatedError()
                elif event.type in {'response.failed', 'error'}:
                    raise ModelCallError('response_failed', 'Responses request failed', retryable=False)
        finally:
            await stream.close()
        if final is None or final.status != 'completed':
            raise ModelProtocolError('Missing completed response', reason='stream_termination_missing')
        calls, reasoning = [], []
        for index, item in enumerate(final.output):
            if item.type == 'function_call':
                calls.append(_call(index, item.call_id, item.name, item.arguments))
            elif item.type == 'reasoning':
                reasoning.append(item.model_dump(exclude_none=True))
        if len({call.id for call in calls}) != len(calls):
            raise ModelProtocolError('Duplicate tool call identity')
        yield ModelProviderState(self.provider, {'reasoning': reasoning})
        for call in calls:
            yield ModelToolCallCompleted(call)
        yield ModelResponseCompleted('tool_use' if calls else 'end_turn')
