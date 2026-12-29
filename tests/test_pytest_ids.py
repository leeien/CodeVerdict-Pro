import subprocess

import pytest
from app.services.pytest_ids import shifted_failures

OLD = "test_env.py::test_env[env0-a=${b}-True-expected0]"
NEW = "test_env.py::test_env[env1-a=${b}-True-expected1]"
ROW = '({"b": "x"}, "a=${b}", True, {"a": "x"})'
INSERT = '({}, "a=", True, {"a": ""})'
SOURCE = """import pytest

@pytest.mark.parametrize("env,data,expand,expected", [ROWS])
def test_env(env, data, expand, expected):
    assert env == expected
"""


def commit(path, source):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=path, text=True).strip()

    (path / "test_env.py").write_text(source, encoding="utf8")
    git("add", "test_env.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "test")
    return git("rev-parse", "HEAD")


@pytest.mark.parametrize(("original", "replacement", "match"), [
    ("", "", True),
    ('"b": "x"', '"b": "z"', False),
    ('"a": "x"', '"a": "z"', False),
    ("==", "!=", False),
    (INSERT, ROW, False),
    (ROW, "build_case()", False),
    ("])", "], ids=str)", False),
])
def test_shifted_failures(tmp_path, original, replacement, match):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    base = commit(tmp_path, SOURCE.replace("ROWS", ROW))
    changed = SOURCE.replace("ROWS", INSERT + ", " + ROW).replace(original, replacement)
    tip = commit(tmp_path, changed)
    # A newly inserted failure must remain a regression even when the old row shifted.
    failures = {NEW, "test_env.py::test_env[env0-a=-True-expected0]"}
    matches = shifted_failures(str(tmp_path), base, tip, {OLD}, failures)
    assert matches == ({NEW: OLD} if match else {})
    assert not shifted_failures(str(tmp_path), base, tip, {OLD}, failures | {OLD})
