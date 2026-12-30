"""The bootstrap wheel contains only the public package and distribution metadata."""

from collections import Counter
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "python/pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
DIST_INFO = f"forge_core-{VERSION}.dist-info"


PACKAGE_FILES = {
    "forge_core/models/api.py",
    "forge_core/models/capabilities.py",
    "forge_core/models/routing.py",
    "forge_core/models/providers/chat_stream.py",
    "forge_core/models/providers/deepseek.py",
    "forge_core/events/model.py",
    "forge_core/events/conversation.py",
    "forge_core/models/registry.py",
    "forge_core/models/rate_limit.py",
    "forge_core/models/health.py",
    "forge_core/models/errors.py",
    "forge_core/models/retry.py",
    "forge_core/models/gateway.py",
    "forge_core/models/providers/__init__.py",
    "forge_core/models/providers/openai.py",
    "forge_core/models/providers/anthropic.py",
    "forge_core/models/providers/gemini.py",
    "forge_core/events/__init__.py",
    "forge_core/runtime/children.py",
    "forge_core/api.py",
    "forge_core/runtime/factory.py",
    "forge_core/runtime/agent_loop.py",
    "forge_core/runtime/deadline.py",
    "forge_core/runtime/runner.py",
    "forge_core/runtime/policy.py",
    "forge_core/runtime/executor.py",
    "forge_core/runtime/tool_batch.py",
    "forge_core/runtime/ports.py",
    "forge_core/observability/recorder.py",
    "forge_core/observability/context_snapshots.py",
    "forge_core/sessions/trajectory.py",
    "forge_core/context/__init__.py",
    "forge_core/context/manager.py",
    "forge_core/context/compactor.py",
    "forge_core/models/__init__.py",
    "forge_core/models/client.py",
    "forge_core/runtime/startup.py",
    "forge_core/runtime/request_snapshot.py",
    "forge_core/runtime/model_observation.py",
    "forge_core/runtime/turn_state.py",
    "forge_core/runtime/chat_stream.py",
    "forge_core/runtime/capabilities.py",
    "forge_core/agents.py",
    "forge_core/hooks.py",
    "forge_core/plugins.py",
    "forge_core/observability/sanitize.py",
    "forge_core/permissions/__init__.py",
    "forge_core/permissions/policy.py",
    "forge_core/permissions/context.py",
    "forge_core/tools/__init__.py",
    "forge_core/tools/registry.py",
    "forge_core/storage_paths.py", "forge_core/identifiers.py",
    "forge_core/sessions/store.py", "forge_core/sessions/locking.py", "forge_core/sessions/inbox.py",
    "forge_core/sessions/__init__.py", "forge_core/sessions/codec.py", "forge_core/sessions/errors.py",
    "forge_core/observability/usage.py", "forge_core/observability/options.py",
    "forge_core/protocol.py", "forge_core/_events.json", "forge_core/py.typed",
    "forge_core/__init__.py", "forge_core/messages.py", "forge_core/tool_types.py",
    "forge_core/runtime/__init__.py", "forge_core/runtime/state.py",
    "forge_core/observability/__init__.py", "forge_core/observability/events.py",
}


def expected_members() -> set[str]:
    return PACKAGE_FILES | {
        f"{DIST_INFO}/METADATA",
        f"{DIST_INFO}/WHEEL",
        f"{DIST_INFO}/RECORD",
        f"{DIST_INFO}/licenses/LICENSE",
        f"{DIST_INFO}/licenses/THIRD_PARTY_NOTICES.md",
    }


def check_members(names: list[str]) -> None:
    counts = Counter(names)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    missing = sorted(expected_members() - counts.keys())
    # ZIP writers may include explicit entries for parent directories.
    directories = {name.rpartition("/")[0] + "/" for name in expected_members()}
    unexpected = sorted(counts.keys() - expected_members() - directories)
    if duplicates or missing or unexpected:
        raise ValueError(
            f"wheel contents: duplicate={duplicates}, missing={missing}, unexpected={unexpected}"
        )
