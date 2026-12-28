"""Redact application-independent metadata before logging it."""
import re
from typing import Any


_SENSITIVE_KEYS = {
    'api_key',
    'authorization',
    'password',
    'secret',
    'access_token',
    'auth_token',
    'refresh_token',
}
_SENSITIVE_ASSIGNMENT = re.compile(
    r'(?i)\b(api[_-]?key|authorization|password|secret|token)'
    r'(\s*[:=]\s*)([^\s,;]+)'
)
_BEARER_TOKEN = re.compile(r'(?i)\b(Bearer\s+)[^\s,;]+')


def sanitize(value: Any) -> Any:
    '''Redact sensitive fields and keep trajectory values JSON-compatible.'''
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            normalized = str(key).casefold()
            if (
                normalized in _SENSITIVE_KEYS
                or normalized.endswith('_api_key')
                or normalized.endswith('_password')
                or normalized.endswith('_secret')
            ):
                sanitized[str(key)] = '[REDACTED]'
            else:
                sanitized[str(key)] = sanitize(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def redact_text(value: str) -> str:
    return _SENSITIVE_ASSIGNMENT.sub(r'\1\2[REDACTED]', _BEARER_TOKEN.sub(r'\1[REDACTED]', value))


def exception_diagnostics(error: BaseException) -> list[dict[str, str]]:
    '''Bounded, redacted cause chain; never serialize traceback locals or requests.'''
    chain, seen = [], set()
    while error is not None and id(error) not in seen and len(chain) < 4:
        seen.add(id(error))
        message = redact_text(str(error))
        chain.append({'type': type(error).__name__,
                      'message': ''.join(c if c.isprintable() else ' ' for c in message)[:1024]})
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return chain
