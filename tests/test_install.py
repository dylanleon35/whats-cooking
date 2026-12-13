"""Tests for the interactive installer (scripts/install.py), with Kaggle faked."""

import importlib.util
import os
import stat
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "install.py"


@pytest.fixture
def install(monkeypatch, tmp_path):
    """A fresh copy of the installer module, with its data folder in tmp_path."""
    spec = importlib.util.spec_from_file_location("install", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DATA", tmp_path / "data")
    return module


def fake_kaggle(module, monkeypatch, output: str) -> list:
    """Make every Kaggle download fail with `output`; return the list of calls."""
    calls = []

    def run_quietly(*args):
        calls.append(args)
        if len(calls) > 20:
            raise AssertionError("the installer keeps calling Kaggle")
        return 1, output

    monkeypatch.setattr(module, "run_quietly", run_quietly)
    return calls


def test_rules_not_accepted_does_not_retry_forever_unattended(install, monkeypatch):
    install.ASSUME_DEFAULTS = True
    calls = fake_kaggle(install, monkeypatch, "403 Client Error: Forbidden")
    assert install.download_data() is False
    assert len(calls) == 1


def test_rules_not_accepted_stops_when_input_runs_out(install, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: (_ for _ in ()).throw(EOFError))
    calls = fake_kaggle(install, monkeypatch, "403 Client Error: Forbidden")
    assert install.download_data() is False
    assert len(calls) == 1


@pytest.mark.parametrize(
    "message",
    [
        "Authentication required to call the Kaggle API.",
        "OSError: Could not find kaggle.json. Make sure it's located in ~/.kaggle.",
        "You must authenticate before you can call the Kaggle API.",
        "401 Client Error: Unauthorized",
    ],
)
def test_not_signed_in_offers_the_sign_in_menu(install, monkeypatch, message):
    install.ASSUME_DEFAULTS = True
    fake_kaggle(install, monkeypatch, message)
    offered = []
    monkeypatch.setattr(install, "log_in_to_kaggle", lambda: offered.append(True) or False)
    assert install.download_data() is False
    assert offered


@pytest.mark.skipif(os.name == "nt", reason="file modes are a macOS/Linux matter")
def test_secret_files_are_private_from_the_start(install, tmp_path, monkeypatch):
    target = tmp_path / ".kaggle" / "access_token"
    target.parent.mkdir()
    target.write_text("old")
    target.chmod(0o644)  # left readable by an earlier tool
    seen = []
    real_fdopen = os.fdopen

    def fdopen(fd, *args, **kwargs):
        seen.append(stat.S_IMODE(os.fstat(fd).st_mode))
        return real_fdopen(fd, *args, **kwargs)

    monkeypatch.setattr(install.os, "fdopen", fdopen)
    install.write_private(target, b"secret\n")
    assert target.read_bytes() == b"secret\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    new = tmp_path / "new" / "kaggle.json"
    install.write_private(new, b"{}")
    assert stat.S_IMODE(new.stat().st_mode) == 0o600
    assert seen[1] == 0o600  # a new file never exists with wider access
