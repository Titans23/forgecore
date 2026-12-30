"""Reject ungranted or incompatible targets before opening a transport."""
from .errors import ProviderError


def contains_images(items):
    return isinstance(items, list) and any(isinstance(item, dict) and (
        item.get('type') == 'image' or contains_images(item.get('content'))) for item in items)


def _compatible(caps, req, images, tools, input_tokens):
    window = req.context_tokens + req.output_tokens
    if input_tokens and caps.context_window is not None:
        window = max(window, input_tokens + max(1, req.output_tokens))
    return ((not (images or req.images) or caps.accepts_images)
            and (not (tools or req.tools) or caps.supports_tools)
            and (not window or caps.context_window is not None and window <= caps.context_window)
            and (not req.output_tokens or caps.max_output_tokens is not None
                 and req.output_tokens <= caps.max_output_tokens))


def eligible_targets(plan, grants, *, images=False, tools=False, input_tokens=0):
    result = []
    for target in plan.candidates:
        grant = grants.get(target)
        if grant is None:
            raise ProviderError('model_not_authorized', 'No host grant for this candidate')
        if _compatible(grant.capabilities, plan.requirements, images, tools, input_tokens):
            result.append(target)
            if not plan.fallback_on:
                break
        elif 'incompatible' not in plan.fallback_on:
            break
    if not result:
        raise ProviderError('no_compatible_model', 'No authorized model meets the request requirements')
    return result
