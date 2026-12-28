"""Observation configuration and metadata redaction without storage or transport."""
from dataclasses import dataclass
import ipaddress
import re
from urllib.parse import urlsplit

from forge_core.observability.usage import PriceBook


@dataclass(frozen=True)
class ObservationOptions:
    capture_mode: str = 'metadata'
    prices: PriceBook | None = None
    endpoint: str | None = None
    metadata_export_confirmed: bool = False
    queue_items: int = 256
    queue_bytes: int = 4194304
    request_timeout: float = 2
    max_attempts: int = 5

    def __post_init__(self):
        if self.capture_mode not in ('metadata','controlled_debug') or self.prices is not None and not isinstance(self.prices,PriceBook):
            raise ValueError('Invalid observation configuration')
        if not 1<=self.queue_items<=10000 or not 1024<=self.queue_bytes<=67108864 or not 0<self.request_timeout<=30 or not 1<=self.max_attempts<=10:
            raise ValueError('Observation limits are outside supported bounds')
        if self.endpoint:
            parsed=urlsplit(self.endpoint)
            try: loopback=ipaddress.ip_address(parsed.hostname).is_loopback
            except ValueError: loopback=parsed.hostname=='localhost'
            if not self.metadata_export_confirmed or parsed.scheme not in ('http','https') or parsed.scheme=='http' and not loopback or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError('OTLP requires explicit metadata consent and HTTPS or a loopback collector')
            if parsed.path!='/v1/traces':
                raise ValueError('OTLP endpoint must name /v1/traces')


SENSITIVE=re.compile(r'authorization|api[_-]?key|access[_-]?token|password|secret',re.I)
BEARER=re.compile(r'(?i)\b(?:authorization\s*[:=]\s*)?Bearer\s+[^\s,;]+')
ASSIGNMENT=re.compile(r'(?i)(\b(?:api[_-]?key|password|access[_-]?token|secret)\s*[:=]\s*)[^\s,;]+')


def redact(value,secrets=()):
    if isinstance(value,str):
        for secret in sorted((s for s in secrets if s),key=len,reverse=True):
            value=value.replace(secret,'[REDACTED]')
        return ASSIGNMENT.sub(r'\1[REDACTED]',BEARER.sub('Bearer [REDACTED]',value))
    if isinstance(value,dict):
        return {key:'[REDACTED]' if SENSITIVE.search(key) else redact(item,secrets) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [redact(item,secrets) for item in value]
    return value
