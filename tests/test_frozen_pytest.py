"""Offline checks for base-only test inputs and incomplete verification."""

import subprocess

import pytest
from app.services import frozen_pytest as gate


def test_missing_or_skipped_passes_and_new_failures_block_delivery():
    before = gate.Snapshot({"kept", "lost"}, {"known": "old"}, [], {})
    after = gate.Snapshot({"kept"}, {"known": "old", "new": "assert 1 == 2"}, [], {})
    report = gate.compare(before, after)
    assert report["regressions"] == ["lost", "new"]
    assert report["preserved_passes"] == 1
    assert report["outcome"] == "failed"
    assert "missing or skipped" in report["evidence"]["lost"]
    assert report["evidence"]["new"] == "assert 1 == 2"


def test_custom_test_filename_config_and_deleted_source(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    def commit():
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    source = tmp_path / "sample.py"
    test = tmp_path / "checks.py"
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\npython_files = checks.py\n", encoding="utf8")
    test.write_text(
        "from pathlib import Path\ndef test_present(): assert Path('sample.py').is_file()\n",
        encoding="utf8",
    )
    source.write_text("value = 1\n", encoding="utf8")
    base = commit()
    before = gate.snapshot(str(tmp_path), base, None, [], None)
    source.unlink()
    test.write_text("def test_present(): pass\n", encoding="utf8")
    config.write_text("[pytest]\npython_files = missing.py\n", encoding="utf8")
    candidate = commit()
    after = gate.snapshot(str(tmp_path), base, candidate, [], None, test_files=before.test_files)
    assert after.files == ["sample.py"]
    assert gate.compare(before, after)["regressions"] == ["checks.py::test_present"]
    assert git("status", "--porcelain") == ""


def test_expired_budget_is_incomplete(tmp_path):
    with pytest.raises(gate.Incomplete, match="deadline"):
        gate.snapshot(str(tmp_path), "HEAD", None, [], 0)
