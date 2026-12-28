'''Deterministic, zero-model-cost conversation compaction.'''

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from collections import Counter
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
from contextlib import aclosing
from typing import Any

from forge_core.runtime.state import (
    ModelTextDelta,
    ModelToolCallCompleted,
    ModelUsageUpdate,
    TokenUsage,
)


@dataclass(frozen=True, slots=True)
class CompactionConfig:
    '''Limits for cheap and full-history context compaction.'''

    tool_result_inline_limit: int = 8_192
    tool_result_head_characters: int = 4_096
    tool_result_tail_characters: int = 1_024
    # Message count is not a context budget.  A fixed 24-message cutoff used
    # to discard the only diagnostic explaining a failed attempt.  Automatic
    # compaction is now driven by model-window accounting in ContextManager;
    # zero disables this legacy count-based snip.
    message_limit: int = 0
    keep_first_messages: int = 0
    keep_recent_messages: int = 16
    keep_file_evidence_units: int = 4
    file_evidence_character_budget: int = 100_000
    auto_compact_characters: int = 120_000
    reserve_tokens: int = 49_152
    keep_recent_tokens: int = 20_000
    compaction_retries: int = 1
    max_summary_failures: int = 3

    def pressure_threshold(self, context_window: int) -> int:
        '''Pi reserves response space once, independently of the output ceiling.'''
        threshold = context_window - self.reserve_tokens
        if threshold <= 0 or self.keep_recent_tokens >= threshold:
            raise ValueError('Context window must leave room for the response reserve '
                             'and retained tail; increase the window or reduce these budgets.')
        return threshold


@dataclass(frozen=True, slots=True)
class CheapCompactionResult:
    messages: list[dict[str, Any]]
    artifacts: tuple[str, ...] = ()
    removed_messages: int = 0
    shortened_tool_results: int = 0


@dataclass(frozen=True, slots=True)
class TaskSummary:
    '''Structured state that must survive full-history compaction.'''

    goal: str
    constraints: tuple[str, ...] = ()
    findings: tuple[str, ...] = ()
    modified_files: tuple[str, ...] = ()
    failed_attempts: tuple[str, ...] = ()
    verification: tuple[str, ...] = ()
    open_questions: tuple[str, ...] = ()
    next_action: str = ''

    @classmethod
    def from_json(cls, text: str) -> TaskSummary:
        payload = extract_json_object(text)
        data = json.loads(payload)
        if not isinstance(data, dict) or not str(data.get('goal', '')).strip():
            raise ValueError('Summary JSON must contain a non-empty goal.')

        def strings(name: str) -> tuple[str, ...]:
            value = data.get(name, [])
            if not isinstance(value, list):
                raise ValueError(f'Summary field {name} must be a list.')
            return tuple(str(item) for item in value if str(item).strip())

        return cls(
            goal=str(data['goal']).strip(),
            constraints=strings('constraints'),
            findings=strings('findings'),
            modified_files=strings('modified_files'),
            failed_attempts=strings('failed_attempts'),
            verification=strings('verification'),
            open_questions=strings('open_questions'),
            next_action=str(data.get('next_action', '')).strip(),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            'goal': self.goal,
            'constraints': list(self.constraints),
            'findings': list(self.findings),
            'modified_files': list(self.modified_files),
            'failed_attempts': list(self.failed_attempts),
            'verification': list(self.verification),
            'open_questions': list(self.open_questions),
            'next_action': self.next_action,
        }


@dataclass(frozen=True, slots=True)
class FullCompactionResult:
    messages: list[dict[str, Any]]
    summary: TaskSummary
    usage: TokenUsage


@dataclass(frozen=True, slots=True)
class SummaryPrompt:
    instructions: str = (
        'Summarize this conversation as one JSON object. '
        'Return JSON only, with fields goal, constraints, findings, '
        'failed_attempts, verification, open_questions, and next_action. '
        'Every field except goal and next_action is a list of strings. '
        'Preserve user restrictions and failed approaches.\n\n'
    )
    system: str = 'Summarize the conversation. Do not call tools or invent facts. Return valid JSON only.'


async def summarize_history(
    client: Any,
    messages: list[dict[str, Any]],
    *,
    retained_messages: list[dict[str, Any]],
    scope_hints: tuple[str, ...] = (),
    task_goal: str = '',
    template: SummaryPrompt = SummaryPrompt(),
) -> FullCompactionResult:
    '''Ask the configured model only for a structured continuity summary.'''
    # Summarize canonical history, not opaque signatures or a duplicate native
    # replay array. Retained messages keep their original state unchanged.
    transcript = json.dumps(describe_images([
        {key: value for key, value in message.items() if key != 'provider_state'}
        for message in messages
    ]), ensure_ascii=False, default=str)
    prompt = (
        template.instructions
        + f'AUTHORITATIVE ACTIVE GOAL:\n{task_goal or "not provided"}\n'
        f'ORGANIZATIONAL SCOPE HINTS (not authorization):\n'
        f'{json.dumps(scope_hints, ensure_ascii=False)}\n\n'
        f'HISTORY:\n{transcript}'
    )
    text_parts: list[str] = []
    usage: TokenUsage | None = None
    async with aclosing(client.stream(
        messages=[{'role': 'user', 'content': prompt}],
        tools=None,
        system=template.system,
    )) as stream:
        async for event in stream:
            if isinstance(event, ModelTextDelta):
                text_parts.append(event.text)
            elif isinstance(event, ModelUsageUpdate):
                usage = event.usage
            elif isinstance(event, ModelToolCallCompleted):
                raise ValueError('Summary request unexpectedly called a tool.')
    if usage is None:
        raise ValueError('Summary response did not contain token usage.')
    summary = TaskSummary.from_json(''.join(text_parts))
    if task_goal:
        scope_constraints = tuple(
            f'Organizational scope hint: {scope}' for scope in scope_hints
        )
        summary = TaskSummary(
            goal=task_goal,
            constraints=tuple(
                dict.fromkeys((*summary.constraints, *scope_constraints))
            ),
            findings=summary.findings,
            modified_files=summary.modified_files,
            failed_attempts=summary.failed_attempts,
            verification=summary.verification,
            open_questions=summary.open_questions,
            next_action=summary.next_action,
        )
    summary_text = json.dumps(
        summary.as_dict(),
        ensure_ascii=False,
        indent=2,
    )
    compacted = [
        {
            'role': 'user',
            'content': (
                '[ForgeCode structured task summary]\n' + summary_text
            ),
        },
        {
            'role': 'assistant',
            'content': 'I will continue from the structured task summary.',
        },
        *retained_messages,
    ]
    return FullCompactionResult(compacted, summary, usage)


def extract_json_object(text: str) -> str:
    '''Extract one JSON object from plain or fenced model output.'''
    start = text.find('{')
    end = text.rfind('}')
    if start < 0 or end < start:
        raise ValueError('Summary response did not contain a JSON object.')
    return text[start:end + 1]


def cheap_compact(
    messages: list[dict[str, Any]],
    artifact_dir: Path | None,
    config: CompactionConfig | None = None,
    *,
    scope_hints: tuple[str, ...] = (),
    evidence_selector: Callable | None = None,
) -> CheapCompactionResult:
    '''Apply cheap compaction without mutating committed conversation history.'''
    resolved = config or CompactionConfig()
    compacted = deepcopy(messages)
    artifacts = persist_large_tool_results(
        compacted,
        artifact_dir,
        resolved,
    )
    before = len(compacted)
    compacted = snip_middle_messages(
        compacted,
        resolved,
        scope_hints=scope_hints,
        evidence_selector=evidence_selector,
    )
    removed = before - len(compacted)
    return CheapCompactionResult(
        messages=compacted,
        artifacts=tuple(artifacts),
        removed_messages=max(0, removed),
        shortened_tool_results=len(artifacts),
    )


def persist_large_tool_results(
    messages: list[dict[str, Any]],
    artifact_dir: Path | None,
    config: CompactionConfig,
) -> list[str]:
    '''Archive full results and prune text middles without removing rich blocks.'''
    if artifact_dir is None:
        return []
    written: list[str] = []
    for block in iter_tool_result_blocks(messages):
        content = block.get('content')
        if isinstance(content, str):
            texts = [{'type': 'text', 'text': content}]
        elif isinstance(content, list):
            texts = content
        else:
            continue
        total = sum(len(item.get('text', '')) for item in texts
                    if isinstance(item, dict) and item.get('type') == 'text')
        if total <= config.tool_result_inline_limit:
            continue
        preview = prune_tool_content(texts, config)
        # A custom threshold smaller than the preview budget must never expand a result.
        if preview == texts:
            continue
        original = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        digest = hashlib.sha256(original.encode('utf-8')).hexdigest()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / f'{digest}.txt'
        if path.is_symlink():
            raise ValueError('Artifact links are not permitted.')
        if not path.exists():
            with path.open('x', encoding='utf-8') as output:
                output.write(original)
        # Keep the existing constrained recovery handle outside the text slice.
        reference = (
            '[ForgeCode stored a large tool result]\n'
            f'sha256: {digest}\ncharacters: {total}\n'
            'Only the head and tail are shown below.\n'
        )
        if isinstance(content, str):
            block['content'] = reference + ''.join(item['text'] for item in preview)
        else:
            block['content'] = [{'type': 'text', 'text': reference}, *preview]
        written.append(path.as_posix())
    return written


def prune_tool_content(
    blocks: list[dict[str, Any]],
    config: CompactionConfig,
) -> list[dict[str, Any]]:
    '''Use DSH's Unicode-code-point head/middle/tail policy across text blocks.'''
    total = sum(len(block.get('text', '')) for block in blocks if block.get('type') == 'text')
    head = config.tool_result_head_characters
    tail = config.tool_result_tail_characters
    marker = '\n\n[... tool result middle pruned ...]\n\n'
    if total <= config.tool_result_inline_limit or total <= head + tail + len(marker):
        return blocks
    removed_end = total - tail
    consumed = 0
    inserted = False
    result = []
    for block in blocks:
        if block.get('type') != 'text':
            result.append(block)
            continue
        text = block['text']
        end = consumed + len(text)
        head_end = min(len(text), max(0, head - consumed))
        tail_start = min(len(text), max(0, removed_end - consumed))
        middle = ''
        if consumed < removed_end and end > head and not inserted:
            middle, inserted = marker, True
        kept = text[:head_end] + middle + text[tail_start:]
        if kept:
            result.append({**block, 'text': kept})
        consumed = end
    return result


def snip_middle_messages(
    messages: list[dict[str, Any]],
    config: CompactionConfig,
    *,
    scope_hints: tuple[str, ...] = (),
    evidence_selector: Callable | None = None,
) -> list[dict[str, Any]]:
    '''Remove middle history while treating tool-use/result pairs atomically.'''
    if config.message_limit <= 0 or len(messages) <= config.message_limit:
        return messages
    units = atomic_message_units(messages)
    if any(has_unfinished_call(unit) for unit in units):
        return messages
    anchor_units = [unit for unit in units if is_durable_anchor(unit)]
    anchor_ids = {id(unit) for unit in anchor_units}
    first = take_units_from_start(units, config.keep_first_messages)
    recent = take_units_from_end(units, config.keep_recent_messages)
    first_ids = {id(unit) for unit in first} | anchor_ids
    recent = [unit for unit in recent if id(unit) not in first_ids]
    selected_ids = first_ids | {id(unit) for unit in recent}
    if evidence_selector is not None:
        evidence = evidence_selector(
            units,
            excluded_ids=selected_ids,
            maximum=config.keep_file_evidence_units,
            character_budget=config.file_evidence_character_budget,
            scope_hints=scope_hints,
        )
        selected_ids.update(id(unit) for unit in evidence)
    selected = [unit for unit in units if id(unit) in selected_ids]
    kept_count = sum(len(unit) for unit in selected)
    removed = len(messages) - kept_count
    if removed <= 0:
        return messages
    marker = {
        'role': 'user',
        'content': f'[ForgeCode omitted {removed} middle messages.]',
    }
    prefix_ids = {id(unit) for unit in first}
    suffix = [unit for unit in selected if id(unit) not in prefix_ids]
    return [
        *(message for unit in first for message in unit),
        marker,
        *(message for unit in suffix for message in unit),
    ]


def is_durable_anchor(unit: list[dict[str, Any]]) -> bool:
    '''Identify structured summaries that ordinary pruning must never remove.'''
    return any(
        message.get('role') == 'user'
        and isinstance(message.get('content'), str)
        and message['content'].startswith((
            '[ForgeCode structured task summary]', '[ForgeCode original user instructions]',
        ))
        for message in unit
    )


def describe_images(value, *, budget=False):
    """Text summaries omit binary data; budget estimates reserve 2048 tokens/image."""
    if isinstance(value, list):
        return [describe_images(item, budget=budget) for item in value]
    if isinstance(value, dict):
        if value.get('type') == 'image':
            return {'type': 'text', 'text': (' ' * 8192 if budget else
                    '[Image omitted from text summary; use view_image on the original path to inspect it again.]')}
        return {key: describe_images(item, budget=budget) for key, item in value.items()}
    return value


def iter_tool_result_blocks(
    messages: list[dict[str, Any]],
):
    for message in messages:
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get('type') == 'tool_result':
                yield block


def atomic_message_units(
    messages: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    '''Group each assistant tool-use message with its following result message.'''
    units: list[list[dict[str, Any]]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if (
            has_block_type(message, 'tool_use')
            and index + 1 < len(messages)
            and has_block_type(messages[index + 1], 'tool_result')
        ):
            units.append([message, messages[index + 1]])
            index += 2
            continue
        units.append([message])
        index += 1
    return units


def has_unfinished_call(unit: list[dict[str, Any]]) -> bool:
    calls = []
    results = []
    for message in unit:
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get('type') == 'tool_use':
                calls.append(block.get('id'))
            elif block.get('type') == 'tool_result':
                results.append(block.get('tool_use_id'))
    return (any(not isinstance(key, str) or not key for key in calls + results)
            or Counter(calls) != Counter(results))


def has_block_type(message: dict[str, Any], block_type: str) -> bool:
    content = message.get('content')
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get('type') == block_type
        for block in content
    )


def take_units_from_start(
    units: list[list[dict[str, Any]]],
    message_budget: int,
) -> list[list[dict[str, Any]]]:
    if message_budget <= 0:
        return []
    selected: list[list[dict[str, Any]]] = []
    count = 0
    for unit in units:
        if selected and count >= message_budget:
            break
        selected.append(unit)
        count += len(unit)
    return selected


def take_units_from_end(
    units: list[list[dict[str, Any]]],
    message_budget: int,
) -> list[list[dict[str, Any]]]:
    if message_budget <= 0:
        return []
    selected: list[list[dict[str, Any]]] = []
    count = 0
    for unit in reversed(units):
        if selected and count >= message_budget:
            break
        selected.append(unit)
        count += len(unit)
    selected.reverse()
    return selected
