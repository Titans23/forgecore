"""Disjoint provider token components and exact, frozen-reference accounting."""
from copy import deepcopy
from decimal import Decimal, localcontext
import re

from forge_core.observability.events import digest

SAFE_INTEGER=2**53-1
RATE=re.compile(r'^(0|[1-9][0-9]*)(\.[0-9]*[1-9])?$')


def _count(value):
    if type(value) is not int or not 0<=value<=SAFE_INTEGER:
        raise ValueError('Usage requires nonnegative safe integers')
    return value


def usage_dict(usage):
    """Preserve SDK usage objects, excluding unset partial-stream fields."""
    if usage is None or isinstance(usage,(str,int,float,bool)):
        return usage
    if isinstance(usage,(list,tuple)):
        return [usage_dict(item) for item in usage]
    if hasattr(usage,'model_dump'):
        usage=usage.model_dump(exclude_none=True)
    elif not isinstance(usage,dict):
        usage=vars(usage)
    return {key:usage_dict(value) for key,value in usage.items() if value is not None}


def normalize_usage(provider,raw):
    if raw is None:
        return None
    component=raw.get('schema')=='forge.usage.components.v1'
    cache_write=cache_read=0
    if provider=='anthropic' or component:
        ordinary=_count(raw['input_tokens'])
        output=_count(raw['output_tokens'])
        cache_write=_count(raw.get('cache_creation_input_tokens',0))
        cache_read=_count(raw.get('cache_read_input_tokens',0))
        total=_count(ordinary+cache_write+cache_read)
    elif provider in ('openai_responses','openai','openai_chat','deepseek'):
        chat='prompt_tokens' in raw
        total=_count(raw['prompt_tokens' if chat else 'input_tokens'])
        output=_count(raw['completion_tokens' if chat else 'output_tokens'])
        details=raw.get('prompt_tokens_details' if chat else 'input_tokens_details') or {}
        cache_read=_count(raw.get('prompt_cache_hit_tokens',details.get('cached_tokens',0)))
        cache_write=_count(details.get('cache_write_tokens',0))
        ordinary=_count(total-cache_read-cache_write)
        if 'prompt_cache_miss_tokens' in raw and _count(raw['prompt_cache_miss_tokens'])!=ordinary+cache_write:
            raise ValueError('Cache hit/miss counts disagree with input total')
    elif provider == 'gemini':
        total = _count(raw['promptTokenCount'])
        output = _count(raw['candidatesTokenCount']) + _count(raw.get('thoughtsTokenCount', 0))
        cache_read = _count(raw.get('cachedContentTokenCount', 0))
        ordinary = _count(total - cache_read)
    else:
        raise ValueError('Provider usage semantics are unknown')
    components={'input_tokens':ordinary,'output_tokens':output,'cache_read_tokens':cache_read,'cache_write_tokens':cache_write}
    ttl=raw.get('cache_creation')
    if ttl and any(ttl.get(k,0) for k in ('ephemeral_5m_input_tokens','ephemeral_1h_input_tokens')):
        short=_count(ttl.get('ephemeral_5m_input_tokens',0))
        long=_count(ttl.get('ephemeral_1h_input_tokens',0))
        if short+long!=cache_write:
            raise ValueError('Cache TTL split disagrees with cache creation total')
        components.pop('cache_write_tokens')
        components.update(cache_write_5m_tokens=short,cache_write_1h_tokens=long)
    return {'input_tokens':total,'output_tokens':output,'uncached_input_tokens':ordinary,
        'cache_write_tokens':cache_write,'cache_read_tokens':cache_read,'components':components,
        'normalizer_version':'forge.usage.disjoint.v1'}


def token_usage(provider,raw):
    from forge_core.events.model import TokenUsage
    value=normalize_usage(provider,raw)
    return TokenUsage(value['uncached_input_tokens'],value['output_tokens'],value['cache_write_tokens'],value['cache_read_tokens'])


def decimal_text(value):
    text=format(value,'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


class PriceBook:
    """Caller-supplied immutable reference; no guessed or live mutable prices."""
    def __init__(self,value):
        self._value=deepcopy(value)
        if set(value)!={'revision','currency','source','rates'} or value['currency']!='USD':
            raise ValueError('Pricing requires a USD revision, source and exact model rates')
        if any(not isinstance(value[k],str) or not 1<=len(value[k])<=512 for k in ('revision','source')):
            raise ValueError('Pricing provenance is missing')
        if not isinstance(value['rates'],list) or len(value['rates'])>10000:
            raise ValueError('Pricing rate limit exceeded')
        seen=set()
        allowed={'input_tokens','output_tokens','cache_read_tokens','cache_write_tokens','cache_write_5m_tokens','cache_write_1h_tokens'}
        for row in value['rates']:
            if set(row)!={'provider','model','per_million'} or any(not isinstance(row[k],str) or not 1<=len(row[k])<=256 for k in ('provider','model')):
                raise ValueError('Invalid exact pricing identity')
            key=(row['provider'],row['model'])
            if key in seen:
                raise ValueError('Duplicate pricing identity')
            seen.add(key)
            if not isinstance(row['per_million'],dict) or set(row['per_million'])-allowed:
                raise ValueError('Unknown pricing component')
            for rate in row['per_million'].values():
                if not isinstance(rate,str) or len(rate)>20 or not RATE.fullmatch(rate) or Decimal(rate)>1000000:
                    raise ValueError('Prices require bounded canonical decimal strings')
        self.sha256=digest(self._value)

    def as_dict(self):
        return deepcopy(self._value)

    def lookup(self,provider,model):
        for row in self._value['rates']:
            if (row['provider'],row['model'])==(provider,model):
                return deepcopy(row['per_million'])
        return None


def calculate_cost(usage,rates):
    if usage is None or rates is None:
        return None
    with localcontext() as context:
        context.prec=80
        cost=Decimal(0)
        for component,count in usage['components'].items():
            if not count:
                continue
            if component not in rates:
                return None
            cost+=Decimal(count)*Decimal(rates[component])/Decimal(1000000)
        return decimal_text(cost)


validate_count = _count
