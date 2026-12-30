"""Strict protocol decoding and validation. No services or model clients are loaded."""

from copy import deepcopy
from importlib.resources import files
from hashlib import sha256
import json
import math

from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource


MAX_FRAME_BYTES = 1024 * 1024
MAX_DEPTH = 32
MAX_SAFE_INTEGER = 2**53 - 1


class ContractError(ValueError):
    def __init__(self, message: str, *, kind: str = 'INVALID_PARAMS', code: int = -32602,
                 details: dict | None = None):
        super().__init__(message)
        self.kind = kind
        self.code = code
        self.details = details or {}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError('Duplicate JSON key', code=-32700)
        result[key] = value
    return result


def _check_tree(value, depth=0):
    if isinstance(value, (dict, list)):
        if depth >= MAX_DEPTH:
            raise ContractError('JSON nesting exceeds 32 containers')
        for child in (value.items() if isinstance(value, dict) else enumerate(value)):
            if isinstance(value, dict):
                if not isinstance(child[0], str):
                    raise ContractError('JSON object keys must be strings')
                _check_tree(child[0], depth + 1)
            _check_tree(child[1], depth + 1)
    elif isinstance(value, str):
        try:
            value.encode('utf-8', errors='strict')
        except UnicodeEncodeError as error:
            raise ContractError('Unpaired Unicode surrogate') from error
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            raise ContractError('JSON number must be finite')
        if value == int(value) and abs(value) > MAX_SAFE_INTEGER:
            raise ContractError('JSON integer exceeds interoperable range')
    elif value is not None and not isinstance(value, bool):
        raise ContractError('Unsupported JSON value')


def strict_loads(raw: str | bytes, *, max_bytes=MAX_FRAME_BYTES):
    try:
        encoded = raw.encode('utf-8', errors='strict') if isinstance(raw, str) else raw
        if len(encoded) > max_bytes:
            raise ContractError('JSON exceeds the byte limit')
        text = encoded.decode('utf-8', errors='strict')
        # Bound nesting before the platform parser can recurse. Quoted brackets do not count.
        depth, quoted, escaped = 0, False, False
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif char == '\\':
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in '[{':
                depth += 1
                if depth > MAX_DEPTH:
                    raise ContractError('JSON nesting exceeds 32 containers')
            elif char in ']}':
                depth -= 1
        def constant(_):
            raise ContractError('Non-standard JSON number', code=-32700)
        value = json.loads(text, object_pairs_hook=_pairs, parse_constant=constant)
        _check_tree(value)
        return value
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ContractError('Invalid UTF-8 JSON', code=-32700) from error


def canonical_hash(value) -> str:
    """SHA-256 of codepoint-sorted UTF-8 JSON; configuration decimals use strings."""
    _check_tree(value)
    def normalize(item):
        if isinstance(item, float):
            if not item.is_integer():
                raise ContractError('Canonical configuration decimals must use normalized strings')
            return int(item)
        if isinstance(item, dict):
            return {key: normalize(child) for key, child in item.items()}
        if isinstance(item, list):
            return [normalize(child) for child in item]
        return item
    raw = json.dumps(normalize(value), sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return sha256(raw.encode('utf-8')).hexdigest()


_BUNDLE = json.loads(files("forge_core").joinpath("_events.json").read_bytes())
EVENTS = _BUNDLE["events"]
_SCHEMAS = _BUNDLE["schemas"]


def event_bundle():
    """Return a detached projection for downstream contract generation."""
    return deepcopy(_BUNDLE)


_REGISTRY = Registry().with_resources((schema['$id'], Resource.from_contents(schema)) for schema in _SCHEMAS.values())
_VALIDATORS = {}


def _absolute_references(schema):
    """Only expand catalog wrappers whose descendants have no relative scope."""
    if isinstance(schema, dict):
        if any(key in schema for key in ('$id', '$anchor', '$dynamicAnchor', '$dynamicRef')):
            return False
        if '$ref' in schema and not schema['$ref'].startswith('urn:forgecode:contracts:'):
            return False
        return all(_absolute_references(child) for child in schema.values())
    if isinstance(schema, list):
        return all(_absolute_references(child) for child in schema)
    return True


def _compiled_schema(key):
    schema = _SCHEMAS[key]
    if key.startswith('event.'):
        name = key.removeprefix('event.')
        reference = 'urn:forgecode:contracts:v1:event-payloads#/$defs/' + name
        payload = _SCHEMAS['event-payloads']['$defs'].get(name)
        if set(schema) == {'$id', '$schema', '$ref'} and schema['$ref'] == reference and payload and _absolute_references(payload):
            schema = {**payload, '$id': schema['$id'], '$schema': schema['$schema']}
    if key != 'event-envelope' and not key.startswith('event.'):
        return schema
    # These scalar constraints accept null in Draft 2020-12; preserve every
    # pattern, length and nonzero-ID exclusion while eliminating anyOf errors.
    schema = deepcopy(schema)
    for name, rule in schema.get('properties', {}).items():
        branches = rule.get('anyOf', [])
        if set(rule) == {'anyOf'} and len(branches) == 2:
            text, null = branches
            exclusion = text.get('not')
            string_exclusion = exclusion is None or isinstance(exclusion, dict) and set(exclusion) == {'const'} and isinstance(exclusion['const'], str)
            if null == {'type': 'null'} and text.get('type') == 'string' and string_exclusion and set(text) <= {'type', 'pattern', 'minLength', 'maxLength', 'not'}:
                schema['properties'][name] = {**text, 'type': ['string', 'null']}
    return schema


def _validate_contract(name: str, value):
    """Validate an already checked JSON tree; callers must check the full value first."""
    key = name.removeprefix('schemas/').removesuffix('.schema.json')
    if key not in _VALIDATORS:
        if key not in _SCHEMAS:
            raise ContractError('Unknown contract schema')
        _VALIDATORS[key] = Draft202012Validator(_compiled_schema(key), registry=_REGISTRY, format_checker=FormatChecker())
    error = next(_VALIDATORS[key].iter_errors(value), None)
    if error:
        # Do not include payload values, secrets, or jsonschema's full instance in errors.
        raise ContractError(f'Contract {key}: {error.validator} failed at /' + '/'.join(map(str, error.absolute_path)))
    return value


def validate_event(value):
    _check_tree(value)
    _validate_contract('event-envelope', value)
    event = EVENTS.get(value['event_type'])
    if event is None:
        raise ContractError('Unknown event type')
    _validate_contract(event['payload_schema'], value['attributes'])
    return value


# Stable host-facing contract helpers. Callers receive a detached schema.
check_tree = _check_tree
absolute_references = _absolute_references


def compiled_schema(key):
    return deepcopy(_compiled_schema(key))
