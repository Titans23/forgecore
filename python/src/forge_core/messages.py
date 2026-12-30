"""Bounded model input, independent of SDKs, tools, storage and interfaces."""
from __future__ import annotations

import base64
import binascii
from copy import deepcopy
from dataclasses import replace
import json
from typing import Any, Literal, TypedDict

from forge_core.events.model import ToolCall
from forge_core.tool_types import ToolResult

MAX_IMAGE_BYTES = 512 * 1024
MAX_TEXT_BYTES = 256 * 1024
MAX_INPUT_BYTES = 4 * 1024 * 1024
MAX_IMAGES = 8


class TextBlock(TypedDict):
    type: Literal['text']
    text: str


class ImageSource(TypedDict):
    type: Literal['base64']
    media_type: str
    data: str


class ImageBlock(TypedDict):
    type: Literal['image']
    source: ImageSource


UserInput = str | list[TextBlock | ImageBlock]


def image_block(data: bytes, media_type: str | None = None) -> ImageBlock:
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError('Image exceeds 512 KiB; crop or resize it first.')
    detected = ('image/png' if data.startswith(b'\x89PNG\r\n\x1a\n') else
                'image/jpeg' if data.startswith(b'\xff\xd8\xff') else
                'image/gif' if data[:6] in (b'GIF87a', b'GIF89a') else
                'image/webp' if data[:4] == b'RIFF' and data[8:12] == b'WEBP' else None)
    if detected is None or media_type is not None and media_type != detected:
        raise ValueError('Expected matching PNG, JPEG, GIF or WebP image bytes.')
    return {'type': 'image', 'source': {'type': 'base64', 'media_type': detected,
                                      'data': base64.b64encode(data).decode('ascii')}}


def normalize_input(value: UserInput) -> UserInput:
    """Validate and detach inputs before persisting or starting a model request."""
    if isinstance(value, str):
        if not value.strip():
            raise ValueError('prompt must not be empty; provide text or an image')
        if len(value.encode('utf-8')) > MAX_TEXT_BYTES:
            raise ValueError('Text input exceeds 256 KiB')
        return value
    if not isinstance(value, list) or not value or len(value) > 64:
        raise ValueError('Input must be text or 1–64 text/image blocks')
    size = text_size = image_count = 0
    meaningful = False
    for block in value:
        if not isinstance(block, dict) or 'type' not in block:
            raise ValueError('Invalid input block')
        if block['type'] == 'text' and set(block) == {'type', 'text'} and isinstance(block['text'], str):
            text_size += len(block['text'].encode('utf-8'))
            meaningful |= bool(block['text'].strip())
        elif block['type'] == 'image' and set(block) == {'type', 'source'}:
            source = block['source']
            if not isinstance(source, dict) or set(source) != {'type', 'media_type', 'data'} or source['type'] != 'base64':
                raise ValueError('Invalid image source')
            encoded = source['data']
            if not isinstance(encoded, str) or len(encoded) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
                raise ValueError('Image exceeds 512 KiB')
            try:
                data = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as error:
                raise ValueError('Invalid image base64') from error
            image_block(data, source['media_type'])
            size += len(data)
            image_count += 1
            meaningful = True
        else:
            raise ValueError('Only text and base64 image input is supported')
    if text_size > MAX_TEXT_BYTES or size + text_size > MAX_INPUT_BYTES or image_count > MAX_IMAGES:
        raise ValueError('Input exceeds text, image count or total attachment budget')
    if not meaningful:
        raise ValueError('prompt must not be empty; provide text or an image')
    return deepcopy(value)


def input_text(value: UserInput) -> str:
    if isinstance(value, str):
        return value
    text = '\n'.join(block['text'] for block in value if block['type'] == 'text')
    return text if text.strip() else '[User supplied image input]'


def build_assistant_message(
    text: str,
    tool_calls: list[ToolCall],
) -> dict[str, Any]:
    '''Build model-visible assistant history from a completed response.'''
    if not tool_calls:
        return {'role': 'assistant', 'content': text}

    content: list[dict[str, Any]] = []
    if text:
        content.append({'type': 'text', 'text': text})
    content.extend(
        {
            'type': 'tool_use',
            'id': call.id,
            'name': call.name,
            'input': call.arguments,
        }
        for call in sorted(tool_calls, key=lambda call: call.index)
    )
    return {'role': 'assistant', 'content': content}


def build_tool_result_message(
    tool_results: list[tuple[ToolCall, ToolResult]], *, project_streams=None,
) -> dict[str, Any]:
    '''Build one user message containing ordered Anthropic tool results.'''
    content: list[dict[str, Any]] = []
    for tool_call, result in tool_results:
        body: str | list[Any]
        # Legacy direct callers supply execution metadata. In a real turn the
        # registered implementation decides, never an untrusted tool name.
        preview = (project_streams(tool_call) if project_streams is not None
                   else 'exit_code' in result.metadata)
        if preview and result.content:
            # The execution record and SDK keep raw streams. The model already
            # sees their labelled preview in content, including truncation hints.
            metadata = dict(result.metadata)
            for stream in ('stdout', 'stderr'):
                value = metadata.get(stream)
                if isinstance(value, str) and value.rstrip() and f'{stream}:\n{value.rstrip()}' in result.content:
                    del metadata[stream]
            result = replace(result, metadata=metadata)
        blocks = result.metadata.get('content_blocks') or ([result.metadata['image']] if 'image' in result.metadata else [])
        if blocks:
            description = replace(result, metadata={k: v for k, v in result.metadata.items() if k not in {'image', 'content_blocks'}})
            body = [{'type': 'text', 'text': serialize_tool_result(description)}, *normalize_input(blocks)]
        else:
            body = serialize_tool_result(result)
        content.append(
            {
                'type': 'tool_result',
                'tool_use_id': tool_call.id,
                'content': body,
                'is_error': not result.success,
            }
        )
    return {'role': 'user', 'content': content}


def serialize_tool_result(result: ToolResult) -> str:
    '''Serialize the stable ToolResult contract for model consumption.'''
    error = None
    if result.error is not None:
        error = {
            'code': result.error.code,
            'message': result.error.message,
            'details': result.error.details,
        }
    return json.dumps(
        {
            'success': result.success,
            'summary': result.summary,
            'content': result.content,
            'error': error,
            'metadata': result.metadata,
        },
        ensure_ascii=False,
        default=str,
    )


def portable_history(messages):
    """Project completed tool history as visible text, retaining all image blocks.

    Foreign provider signatures are not portable. The original structured history
    remains in the Journal; this projection is explicitly recorded on selection.
    """
    result = []
    for message in messages:
        content = message.get('content', '')
        if isinstance(content, str):
            result.append({'role': message['role'], 'content': content})
            continue
        blocks = []
        for block in content:
            if block['type'] in {'text', 'image'}:
                blocks.append(deepcopy(block))
            elif block['type'] == 'tool_use':
                blocks.append({'type': 'text', 'text': '[Earlier tool call] ' + json.dumps(block, ensure_ascii=False)})
            elif block['type'] == 'tool_result':
                value = block.get('content', '')
                blocks.append({'type': 'text', 'text': '[Earlier tool result ' + block['tool_use_id'] + '] '})
                blocks.extend(deepcopy(value) if isinstance(value, list) else [{'type': 'text', 'text': value}])
            else:
                raise ValueError(f'Cannot port historical message block: {block["type"]}')
        result.append({'role': message['role'], 'content': blocks})
    return result
