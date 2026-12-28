"""Build one local candidate or verify the same artifact in an isolated environment."""

import argparse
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


def describe(wheel: Path, commit: str) -> dict[str, str]:
    if wheel.name != FILENAME or wheel.is_symlink():
        raise ValueError(f"Expected a regular file named {FILENAME}")
    with ZipFile(wheel) as archive:
        check_members(archive.namelist())
        metadata = BytesParser().parsebytes(archive.read(f"{DIST_INFO}/METADATA"))
        if (metadata.get_all("Name") != ["forge-core"] or
                metadata.get_all("Version") != [VERSION] or
                sorted(metadata.get_all("Requires-Dist", [])) != sorted(PROJECT["dependencies"])):
            raise ValueError("Unexpected distribution metadata or runtime dependencies")
        if archive.read(f"{DIST_INFO}/licenses/LICENSE") != (ROOT / "LICENSE").read_bytes():
            raise ValueError("License mismatch")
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


def check_install(wheel: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="core-install-") as tmp:
        outside = Path(tmp).resolve()
        if outside.is_relative_to(ROOT):
            raise ValueError("Use a temporary directory outside the checkout")
        env = outside / "venv"
        venv.EnvBuilder(with_pip=True).create(env)
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*args):
            subprocess.run([python, "-I", "-B", *args], cwd=outside, check=True,
                           env=dict(os.environ, PIP_CONFIG_FILE=os.devnull), timeout=90)

        pip = ("-m", "pip", "--isolated", "--disable-pip-version-check")
        # Install only locked third-party wheels. The project itself must come from the candidate.
        requirements = outside / "dependencies.txt"
        subprocess.run(["uv", "export", "--project", "python", "--locked", "--no-dev",
                        "--no-emit-project", "--format", "requirements.txt", "--output-file", requirements],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL, timeout=60)
        subprocess.run(["uv", "pip", "install", "--python", python, "--only-binary", ":all:",
                        "--require-hashes", "-r", requirements], cwd=outside, check=True, timeout=150)
        run(*pip, "install", "--no-index", "--no-cache-dir", wheel.resolve())
        run(*pip, "check")
        run("-c", """
from importlib import metadata, util
from pathlib import Path
import sys
import forge_core
from forge_core.protocol import event_bundle
from forge_core.runtime.state import ToolCall
from forge_core.sessions.store import SessionStore

store = SessionStore(Path.cwd() / "scope", data_root=Path.cwd() / "data")
journal = store.create(model="offline")
journal.record_user_message({"role": "user", "content": "hello"}, None)
assert store.open(journal.session_id)[0].messages[0]["content"] == "hello"
assert event_bundle()["events"]["context.prepared"]["payload_schema"] == "event.context.prepared"
assert ToolCall(0, "c", "read", {}).id == "c"
assert Path(forge_core.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert metadata.version("forge-core") == forge_core.__version__ == sys.argv[1]
assert util.find_spec("forge") is None
import asyncio
from forge_core.runtime.agent_loop import Conversation
from forge_core.runtime.state import ModelTextDelta, ModelResponseCompleted, TurnCompleted

class LocalModel:
    async def stream(self, **kwargs):
        yield ModelTextDelta("ok")
        yield ModelResponseCompleted("end_turn")

async def exercise():
    chat = Conversation(LocalModel())
    try:
        result, = [e.result async for e in chat.stream("hello") if isinstance(e, TurnCompleted)]
        assert result.text == "ok" and result.model_calls == 1
        assert result.completion_report.verification_status == "unverified"
    finally:
        await chat.runtime_close()

from forge_core.api import HarnessSession, SessionOptions

async def exercise_sdk():
    options = SessionOptions(data_root=Path.cwd() / "sdk-data")
    async with await HarnessSession.open(options, model_client_factory=LocalModel) as session:
        assert session.backend is None
        assert (await session.run("hello")).text == "ok"
        identity = session.session_id
    async with await HarnessSession.open(options, model_client_factory=LocalModel,
                                         resume_identifier=identity) as session:
        assert len(session.conversation.messages) == 2

asyncio.run(exercise())
asyncio.run(exercise_sdk())
print("Standalone install passed", forge_core.__version__)
""", VERSION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", type=Path, metavar="DIR", help="create the wheel and manifest only")
    mode.add_argument("--verify", type=Path, metavar="DIR", help="install a verified candidate without building")
    parser.add_argument("--sha256", help="digest sent separately by the build job")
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
    check_install(verify(directory, commit, args.sha256))


if __name__ == "__main__":
    main()
