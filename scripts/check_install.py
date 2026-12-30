"""Build one local candidate or verify the same artifact in an isolated environment."""

import argparse
import base64
import csv
import io
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import venv
from zipfile import ZipFile

from wheel_contents import DIST_INFO, PACKAGE_FILES, PROJECT, ROOT, VERSION, check_members


FILENAME = f"forge_core-{VERSION}-py3-none-any.whl"
REPOSITORY = "https://github.com/Titans23/forgecore"


def source_commit() -> str:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, timeout=20).strip()

    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Commit the candidate changes before recording a source commit")
    return git("rev-parse", "HEAD")


def check_record(archive):
    record = f"{DIST_INFO}/RECORD"
    expected = {p for p in archive.namelist() if not p.endswith("/")}
    seen = set()
    for row in csv.reader(io.StringIO(archive.read(record).decode("utf-8"))):
        if len(row) != 3 or row[0] not in expected or row[0] in seen:
            raise ValueError("Invalid or duplicate RECORD entry")
        name, digest, size = row
        seen.add(name)
        if name == record:
            if digest or size:
                raise ValueError("Unexpected RECORD self-hash")
            continue
        data = archive.read(name)
        encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        if digest != "sha256=" + encoded or size != str(len(data)):
            raise ValueError(f"RECORD mismatch: {name}")
    if seen != expected:
        raise ValueError(f"Incomplete RECORD: {sorted(expected - seen)}")


def check_metadata(metadata):
    extras = PROJECT["optional-dependencies"]
    expected = [*PROJECT["dependencies"], *(
        f"{spec} ; extra == '{name}'" for name, specs in extras.items() for spec in specs
    )]
    if (metadata.get_all("Name") != ["forge-core"] or
            metadata.get_all("Version") != [VERSION] or
            sorted(metadata.get_all("Provides-Extra", [])) != sorted(extras) or
            sorted(metadata.get_all("Requires-Dist", [])) != sorted(expected)):
        raise ValueError("Unexpected distribution metadata or runtime dependencies")


def describe(wheel: Path, commit: str) -> dict[str, str]:
    if wheel.name != FILENAME or wheel.is_symlink():
        raise ValueError(f"Expected a regular file named {FILENAME}")
    with ZipFile(wheel) as archive:
        check_members(archive.namelist())
        check_record(archive)
        metadata = BytesParser().parsebytes(archive.read(f"{DIST_INFO}/METADATA"))
        check_metadata(metadata)
        if archive.read(f"{DIST_INFO}/licenses/LICENSE") != (ROOT / "LICENSE").read_bytes():
            raise ValueError("License mismatch")
        notice = "THIRD_PARTY_NOTICES.md"
        if archive.read(f"{DIST_INFO}/licenses/{notice}") != (ROOT / "python" / notice).read_bytes():
            raise ValueError("Third-party notice mismatch")
        for module in PACKAGE_FILES:
            if archive.read(module) != (ROOT / "python/src" / module).read_bytes():
                raise ValueError(f"Source mismatch: {module}")
    return {
        "name": "forge-core",
        "version": VERSION,
        "repository": REPOSITORY,
        "commit": commit,
        "filename": wheel.name,
        "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def build(directory: Path, commit: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError(f"Choose an empty artifact directory: {directory}")
    subprocess.run(["uv", "build", "--wheel", "--out-dir", directory, "python"],
                   cwd=ROOT, check=True, timeout=180)
    if source_commit() != commit:
        raise ValueError("Checkout changed during build")
    data = describe(directory / FILENAME, commit)
    data["uv"] = subprocess.check_output(["uv", "--version"], text=True, timeout=15).strip()
    with (directory / "manifest.json").open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
    print(json.dumps(data))


def verify(directory: Path, commit: str, expected_sha256: str | None = None) -> Path:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    wheel = directory / FILENAME
    if list(directory.glob("*.whl")) != [wheel]:
        raise ValueError(f"Expected exactly one wheel: {FILENAME}")
    actual = describe(wheel, commit)
    if expected_sha256 is not None and actual["sha256"] != expected_sha256:
        raise ValueError("Wheel sha256 differs from the build job")
    for key, value in actual.items():
        if key not in ("python", "platform") and manifest.get(key) != value:
            raise ValueError(f"Candidate mismatch: {key}")
    print(json.dumps(actual))
    return wheel


def check_install(wheel: Path, deps=None, *, negative_checks=False) -> None:
    with tempfile.TemporaryDirectory(prefix="core-install-") as tmp:
        outside = Path(tmp).resolve()
        if outside.is_relative_to(ROOT):
            raise ValueError("Use a temporary directory outside the checkout")
        env = outside / "venv"
        venv.EnvBuilder(with_pip=True).create(env)
        exe = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        python = env / exe
        sandbox = {k: v for k, v in os.environ.items()
                   if k.upper() in {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT"}}
        sandbox.update(HOME=tmp, USERPROFILE=tmp, TEMP=tmp, TMP=tmp, TMPDIR=tmp, PYTHONPATH="",
                       PATH=str(Path(os.environ.get("SYSTEMROOT", "/")) / "System32"),
                       FORGE_DATA_DIR=str(outside / "data"), PIP_CONFIG_FILE=os.devnull)
        pip = [python, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check"]
        requirements = outside / "dependencies.txt"
        subprocess.run(["uv", "export", "--project", "python", "--locked", "--offline", "--no-dev",
                        "--no-emit-project", "--output-file", requirements],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL, timeout=60)
        if deps is None:
            deps = outside / "wheels"
            subprocess.run([*pip, "download", "--require-hashes", "--only-binary=:all:", "-r",
                            requirements, "-d", deps], cwd=outside, check=True, timeout=180)
        deps = Path(deps).resolve()
        for path in deps.iterdir():
            if path.suffix != ".whl" or not path.is_file() or path.is_symlink():
                raise ValueError("Use a third-party-only wheel directory")
            with ZipFile(path) as archive:
                names = archive.namelist()
                metadata, = [n for n in names if n.endswith(".dist-info/METADATA")]
                identity = BytesParser().parsebytes(archive.read(metadata))["Name"]
                if (identity.lower().replace("_", "-").replace(".", "-") in {"forge-code", "forge-core"}
                        or any(n.split("/")[0] in {"forge", "forge_core"} for n in names)):
                    raise ValueError("Product wheel found in dependencies")
        install = ["install", "--no-index", "--only-binary=:all:", "--no-cache-dir", "--find-links", deps]
        def run(command, **kwargs):
            return subprocess.run(command, cwd=outside, check=True, env=sandbox, timeout=160, **kwargs)
        run([*pip, *install, "--require-hashes", "-r", requirements])
        run([*pip, *install, wheel.resolve()])
        run([*pip, "check"])
        probe = ROOT / "scripts/installed_probe.py"
        run([python, "-I", "-B", "-X", "utf8", probe, wheel.resolve(), VERSION])
        if negative_checks:
            for case, expected in (("missing", "_events.json"), ("mixed", "Unexpected application")):
                target = outside / case
                venv.EnvBuilder(with_pip=False).create(target)
                child = target / exe
                run([*pip, "--python", child, *install, wheel.resolve()])
                directory = Path(run([child, "-I", "-B", "-c",
                    "from sysconfig import get_path;print(get_path('purelib'))"],
                    capture_output=True, text=True).stdout.strip()).resolve()
                if not directory.is_relative_to(target):
                    raise ValueError("Negative test escaped its disposable environment")
                if case == "missing":
                    (directory / "forge_core/_events.json").unlink()
                else:
                    (directory / "forge").mkdir()
                    (directory / "forge/__init__.py").write_text("", encoding="utf-8")
                failed = subprocess.run([child, "-I", "-B", probe, wheel.resolve(), VERSION],
                                        cwd=outside, env=sandbox, capture_output=True, text=True, timeout=40)
                if not failed.returncode or expected not in failed.stderr:
                    raise ValueError(f"Unexpected negative result for {case}: {failed.stderr}")
                print(f"Refused {case}: {expected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", type=Path, metavar="DIR", help="create the wheel and manifest only")
    mode.add_argument("--verify", type=Path, metavar="DIR", help="install a verified candidate without building")
    parser.add_argument("--sha256", help="digest sent separately by the build job")
    parser.add_argument("--deps", type=Path, help="prepared directory of third-party wheels")
    parser.add_argument("--negative-checks", action="store_true")
    args = parser.parse_args()
    if args.sha256 is not None and not args.verify:
        parser.error("--sha256 requires --verify")
    commit = source_commit()
    if args.build:
        build(args.build.resolve(), commit)
        return
    directory = args.verify.resolve() if args.verify else ROOT / "dist" / commit
    if not args.verify and not directory.exists():
        build(directory, commit)
    check_install(verify(directory, commit, args.sha256), args.deps, negative_checks=args.negative_checks)


if __name__ == "__main__":
    main()
