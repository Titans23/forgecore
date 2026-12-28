"""The bootstrap wheel contains only the public package and distribution metadata."""

from collections import Counter
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "python/pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
DIST_INFO = f"forge_core-{VERSION}.dist-info"


def expected_members() -> set[str]:
    return {
        "forge_core/__init__.py",
        f"{DIST_INFO}/METADATA",
        f"{DIST_INFO}/WHEEL",
        f"{DIST_INFO}/RECORD",
        f"{DIST_INFO}/licenses/LICENSE",
    }


def check_members(names: list[str]) -> None:
    counts = Counter(names)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    missing = sorted(expected_members() - counts.keys())
    # ZIP writers may include explicit entries for the three parent directories.
    directories = {"forge_core/", f"{DIST_INFO}/", f"{DIST_INFO}/licenses/"}
    unexpected = sorted(counts.keys() - expected_members() - directories)
    if duplicates or missing or unexpected:
        raise ValueError(
            f"wheel contents: duplicate={duplicates}, missing={missing}, unexpected={unexpected}"
        )
