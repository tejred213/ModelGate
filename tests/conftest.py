from __future__ import annotations

import importlib.util
import json
import os
import socket
from pathlib import Path

import pytest
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLES = ROOT / "examples"
FAST_BOOT = "200"  # bootstrap resamples in tests: enough for stable CIs, keeps the suite fast
FIXED_EPOCH = "1767225600"  # 2026-01-01T00:00:00Z
# Pin created_at for the whole session (module/session fixtures run before function ones).
os.environ["SOURCE_DATE_EPOCH"] = FIXED_EPOCH


@pytest.fixture(autouse=True, scope="session")
def _no_network():
    """The whole suite must run offline: any attempt to open a network connection fails."""
    real_connect = socket.socket.connect

    def guarded(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError(f"tests must not use the network (tried {address!r})")
        return real_connect(self, address)

    socket.socket.connect = guarded
    yield
    socket.socket.connect = real_connect


@pytest.fixture(autouse=True)
def _fixed_time(monkeypatch):
    """Pin created_at so artifacts are byte-identical across runs."""
    monkeypatch.setenv("SOURCE_DATE_EPOCH", FIXED_EPOCH)


@pytest.fixture(scope="session")
def sample_data():
    spec = importlib.util.spec_from_file_location("sample_data", EXAMPLES / "sample_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def demo_data(tmp_path_factory, sample_data) -> Path:
    """All demo fixtures, generated once per test session into a temp dir."""
    out = tmp_path_factory.mktemp("demo") / "data"
    sample_data.main(["--out", str(out)])
    return out


def cli(*args: str, expect: int | None = 0):
    from modelgate.cli import app

    result = CliRunner().invoke(app, [str(a) for a in args])
    if expect is not None and result.exit_code != expect:
        raise AssertionError(
            f"modelgate {' '.join(map(str, args))} exited {result.exit_code} "
            f"(expected {expect})\n{result.output}\n{result.exception!r}"
        )
    return result


def load(path: Path):
    return json.loads(Path(path).read_text())


def write_jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path
