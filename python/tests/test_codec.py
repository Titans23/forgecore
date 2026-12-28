import subprocess
import sys

import pytest

from forge_core.sessions.codec import NeutralCodec
from forge_core.sessions.errors import SessionError, UnsupportedDomainError


def test_neutral_codec_does_not_promote_or_silently_drop_domain_tasks():
    codec = NeutralCodec()
    assert codec.encode(None) is codec.decode(None) is codec.replay(None, None) is None
    task = {"id": "unrecognized"}
    for call in (lambda: codec.encode(task), lambda: codec.decode(task),
                 lambda: codec.decode({}), lambda: codec.replay(task, None)):
        with pytest.raises(UnsupportedDomainError) as failure:
            call()
        assert isinstance(failure.value, SessionError)


def test_codec_imports_without_application(tmp_path):
    program = """
import sys
class Guard:
    def find_spec(self, name, *args):
        if name.split('.')[0] == 'forge':
            raise AssertionError(name)
sys.meta_path.insert(0, Guard())
from forge_core.sessions.codec import NeutralCodec
assert NeutralCodec().decode(None) is None
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", program], cwd=tmp_path, check=True, timeout=30)
