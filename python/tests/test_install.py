"""Failures must be detected before running code from a candidate wheel."""

import base64
import hashlib
import json
from zipfile import ZipFile

import pytest

import check_install
from wheel_contents import DIST_INFO, PACKAGE_FILES, PROJECT, ROOT, VERSION


@pytest.fixture
def candidate(tmp_path):
    wheel = tmp_path / check_install.FILENAME
    with ZipFile(wheel, "w") as archive:
        for module in PACKAGE_FILES:
            archive.write(ROOT / "python/src" / module, module)
        archive.write(ROOT / "LICENSE", f"{DIST_INFO}/licenses/LICENSE")
        deps = "".join(f"Requires-Dist: {item}\n" for item in PROJECT["dependencies"])
        archive.writestr(f"{DIST_INFO}/METADATA", f"Name: forge-core\nVersion: {VERSION}\n{deps}")
        archive.writestr(f"{DIST_INFO}/WHEEL", "Wheel-Version: 1.0\n")
    with ZipFile(wheel, "a") as archive:
        lines = []
        for name in archive.namelist():
            data = archive.read(name)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            lines.append(f"{name},sha256={digest},{len(data)}")
        lines.append(f"{DIST_INFO}/RECORD,,")
        archive.writestr(f"{DIST_INFO}/RECORD", "\n".join(lines) + "\n")
    manifest = check_install.describe(wheel, "a" * 40)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return wheel


def test_matching_artifact(candidate):
    assert check_install.verify(candidate.parent, "a" * 40) == candidate


def test_missing_event_resource(candidate):
    with ZipFile(candidate) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    del entries["forge_core/_events.json"]
    with ZipFile(candidate, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="_events.json"):
        check_install.describe(candidate, "a" * 40)


def test_wrong_checkout(candidate):
    with pytest.raises(ValueError, match="commit"):
        check_install.verify(candidate.parent, "b" * 40)


def test_build_job_digest_is_independent_of_manifest(candidate):
    with pytest.raises(ValueError, match="build job"):
        check_install.verify(candidate.parent, "a" * 40, "0" * 64)


def test_ambiguous_directory(candidate):
    (candidate.parent / "extra.whl").touch()
    with pytest.raises(ValueError, match="exactly one"):
        check_install.verify(candidate.parent, "a" * 40)


def test_changed_bytes(candidate):
    with candidate.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="sha256"):
        check_install.verify(candidate.parent, "a" * 40)


def test_unexpected_package_rejected_before_manifest(candidate):
    with ZipFile(candidate, "a") as archive:
        archive.writestr("forge/cli.py", "")
    with pytest.raises(ValueError, match="forge/cli.py"):
        check_install.describe(candidate, "a" * 40)


@pytest.mark.parametrize("field", ["filename", "version", "name", "repository"])
def test_manifest_must_identify_build(candidate, field):
    path = candidate.parent / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[field] = "wrong"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        check_install.verify(candidate.parent, "a" * 40)


@pytest.mark.parametrize("case", ["empty", "wrong_digest", "repeated"])
def test_record_must_cover_exact_bytes(candidate, case):
    record = f"{DIST_INFO}/RECORD"
    with ZipFile(candidate) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    raw = entries[record]
    entries[record] = {"empty": b"", "wrong_digest": raw.replace(b"sha256=", b"sha256=X", 1),
                       "repeated": raw + raw}[case]
    with ZipFile(candidate, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="RECORD"):
        check_install.describe(candidate, "a" * 40)
