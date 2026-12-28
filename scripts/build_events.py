"""Validate the closed event catalogue and package a deterministic JSON resource."""

import argparse
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "contracts/events-v1.json"
RESOURCE = ROOT / "python/src/forge_core/_events.json"


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate contract key")
    return obj


def references(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"$ref", "$dynamicRef"}:
                yield child
            else:
                yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)


def validate_bundle(bundle):
    if set(bundle) != {"schema_version", "events", "schemas"} or bundle["schema_version"] != "forge.events.v1":
        raise ValueError("Unexpected event catalogue format")
    schemas = bundle["schemas"]
    ids = {schema["$id"]: key for key, schema in schemas.items()}
    if len(ids) != len(schemas):
        raise ValueError("Duplicate schema ID")
    registry = Registry().with_resources(
        (uri, Resource.from_contents(schemas[key])) for uri, key in ids.items()
    )
    pending = {"event-envelope"}
    for name, event in bundle["events"].items():
        key = event["payload_schema"]
        if key != "event." + name or key not in schemas:
            raise ValueError(f"Missing or mismatched event payload: {name}")
        pending.add(key)
    checked = set()
    while pending:
        key = pending.pop()
        checked.add(key)
        schema = schemas[key]
        Draft202012Validator.check_schema(schema)
        resolver = registry.resolver(schema["$id"])
        for ref in references(schema):
            try:
                resolver.lookup(ref)
                target = ids[ref.partition("#")[0]] if not ref.startswith("#") else key
            except (Unresolvable, KeyError) as exc:
                raise ValueError(f"Unresolved schema reference in {key}: {ref}") from exc
            if target not in checked:
                pending.add(target)
    if checked != schemas.keys():
        raise ValueError(f"Unexpected unreachable schemas: {sorted(schemas.keys() - checked)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    bundle = json.loads(SOURCE.read_bytes(), object_pairs_hook=unique)
    validate_bundle(bundle)
    raw = (json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False) + "\n").encode("utf-8")
    if args.check:
        if not RESOURCE.is_file() or RESOURCE.read_bytes() != raw:
            raise SystemExit(f"Stale event resource: {RESOURCE}")
    else:
        RESOURCE.write_bytes(raw)
    print(f"{len(bundle['events'])} events, {len(bundle['schemas'])} schemas")


if __name__ == "__main__":
    main()
