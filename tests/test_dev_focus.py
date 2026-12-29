import os
import sys

import pytest
from app.services import git_ops, orchestrator, prompts


def test_dev_reuses_pytest_without_provisioning(tmp_path, monkeypatch):
    (tmp_path / "example.py").write_text("x = 1")
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    monkeypatch.setattr(git_ops, "test_python", lambda _: pytest.fail("unexpected installation"))
    cmd = git_ops.test_command(str(tmp_path))
    assert sys.executable in cmd and "-m pytest" in cmd
    path = tmp_path / ".agent-venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    path.parent.mkdir(parents=True)
    path.touch()
    cached = git_ops.test_command(str(tmp_path))
    assert str(path) in cached
    if os.name == "nt":
        assert cached.startswith("& '")


def test_dev_and_revision_share_focused_checks():
    command = "python -m pytest -q"
    initial = prompts.dev("k", "title", "description", [], test_cmd=command, plan="PLAN")
    revision = prompts.revise("k", "title", [], "review", "qa", test_cmd=command, plan="PLAN")
    for prompt in (initial, revision):
        assert prompt.index(command) < prompt.index("PLAN")
        assert "only focused checks" in prompt
        assert "Do not create a venv" in prompt
        assert "QA owns the full suite" in prompt
        assert "<file.py::test_name>" in prompt
    assert "Do not run the full suite" in prompts._test_block()



def test_windows_handoff_only_runs_named_changed_tests(monkeypatch):
    prompt = prompts._test_block("& 'C:/Program Files/python.exe' -m pytest -q")
    assert "DEV_PYTEST:" in prompt and "Do not run pytest yourself" in prompt
    monkeypatch.setattr(git_ops, "diff_names", lambda *a, **kw: ["tests/test_unit.py"])
    monkeypatch.setattr(orchestrator.agent_runner, "log", lambda *a: None)
    calls = []

    def suite(path, files, timeout, **kwargs):
        calls.append((files, kwargs["pytest_node"], kwargs["pytest_python"]))
        return git_ops.TestSuiteResult(True, "1 passed")

    monkeypatch.setattr(git_ops, "run_test_suite", suite)
    target = "tests/test_unit.py::test_ok"
    lines = [target, target, target + " --flag", "tests/test_other.py::test_other", "../test.py::test_x"]
    response = {"text": "\n".join("DEV_PYTEST: " + line for line in lines)}
    orchestrator._focused_dev_tests(".", "base", "cached", response, 1, None)
    assert calls == [(["tests/test_unit.py"], target, "cached")]
