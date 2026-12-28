"""A fixed synthetic v2 chain with a real external payload and reused call ID."""

from hashlib import sha256
import json
from pathlib import Path

import pytest


@pytest.fixture
def sample():
    return json.loads((Path(__file__).parent / "fixtures/journal-v2.json").read_bytes())


def test_fixture_retains_parent_edges_tool_pair_and_pending_id(sample):
    rows = sample["records"]
    assert len(rows) == 17 and all(row["schema_version"] == 2 for row in rows)
    assert len({row["session_id"] for row in rows}) == 1
    assert [row["sequence"] for row in rows] == list(range(1, len(rows) + 1))
    assert [row["parent_uuid"] for row in rows] == [None, *(row["uuid"] for row in rows[:-1])]
    first, second = [row["turn_id"] for row in rows if row["type"] == "turn_started"]
    assert first != second
    assert [(row["turn_id"], row["type"]) for row in rows if row.get("tool_call_id") == "same"] == [
        (first, "tool_started"), (second, "tool_requested"),
        (second, "tool_started"), (second, "tool_completed"),
    ]
    ref, = [row["payload_ref"] for row in rows if "payload_ref" in row]
    assert sha256(sample["artifact_utf8"].encode()).hexdigest() == ref["sha256"]
    assert rows[-1]["payload"]["id"] == sample["pending_id"]
