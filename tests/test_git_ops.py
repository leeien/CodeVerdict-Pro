"""Regression coverage for the repository test runner."""

import subprocess
import sys

import pytest
from app.services import git_ops


def test_runs_pytest_suite_declared_in_pyproject(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["testing"]\n', encoding="utf-8",
    )
    tests = tmp_path / "testing"
    tests.mkdir()
    (tests / "test_example.py").write_text(
        "def test_example():\n    assert True\n", encoding="utf-8",
    )
    monkeypatch.setattr(git_ops, "test_python", lambda path: sys.executable)

    passed, output = git_ops.run_tests(str(tmp_path))

    assert passed is True, output
    assert "1 passed" in output


def test_missing_pytest_is_inconclusive_and_has_no_failure_baseline(tmp_path, monkeypatch):
    (tmp_path / "test_example.py").touch()
    monkeypatch.setattr(git_ops, "test_python", lambda _: sys.executable)

    def missing_pytest(args, **kwargs):
        assert args[1:3] == ["-m", "pytest"]
        return subprocess.CompletedProcess(args, 1, "", f"{sys.executable}: No module named pytest")

    monkeypatch.setattr(git_ops.subprocess, "run", missing_pytest)
    passed, output = git_ops.run_tests(str(tmp_path))
    assert passed is None
    assert "No module named pytest" in output
    assert git_ops.failing_tests(str(tmp_path)) is None


def test_pytest_assertion_is_a_failure(tmp_path, monkeypatch):
    (tmp_path / "test_example.py").write_text(
        "def test_example():\n    assert False\n", encoding="utf-8",
    )
    monkeypatch.setattr(git_ops, "test_python", lambda _: sys.executable)
    passed, output = git_ops.run_tests(str(tmp_path))
    assert passed is False, output
    assert git_ops.failing_tests(str(tmp_path)) == {"test_example.py::test_example"}


@pytest.mark.parametrize(
    "marker, entrypoint, test_file, selector, report",
    [
        ("django/__init__.py", "tests/runtests.py", "tests/dbshell/test_example.py",
         "dbshell.test_example", "Ran 1 test in 0.01s\n\nOK"),
        ("sympy/__init__.py", "bin/test", "sympy/utilities/tests/test_example.py",
         "sympy/utilities/tests/test_example.py", "=== tests finished: 1 passed, in 0.01 seconds ==="),
    ],
)
def test_native_python_runner_uses_its_own_test_selector(
    tmp_path, monkeypatch, marker, entrypoint, test_file, selector, report,
):
    for rel in (marker, entrypoint, test_file):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / entrypoint).write_text(
        f"import sys\nassert sys.argv[-1] == {selector!r}\nprint({report!r})\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(git_ops, "test_python", lambda _: sys.executable)
    assert entrypoint in git_ops.test_command(str(tmp_path))
    passed, output = git_ops.run_tests(str(tmp_path), [test_file])
    assert passed is True, output


def test_full_suite_keeps_failure_ids_outside_the_display_excerpt(tmp_path, monkeypatch):
    (tmp_path / "test_example.py").touch()
    monkeypatch.setattr(git_ops, "test_python", lambda _: sys.executable)
    calls = []

    def completed(argv, **_):
        calls.append(argv)
        output = (
            "FAILED test_example.py::test_known\n"
            + "warning message\n" * 250
            + "FAILED test_other.py::test_new\n2 failed in 1.0s\n"
        )
        return subprocess.CompletedProcess(argv, 1, output, "")

    monkeypatch.setattr(git_ops.subprocess, "run", completed)
    result = git_ops.run_test_suite(str(tmp_path))

    assert len(calls) == 1
    assert result.passed is False
    assert result.failing_ids == {"test_example.py::test_known", "test_other.py::test_new"}
    assert "test_known" not in result.output


@pytest.mark.parametrize("config,section", [("setup.cfg", "tool:pytest"), ("tox.ini", "pytest")])
def test_nested_pytest_configuration_is_shared(tmp_path, monkeypatch, config, section):
    (tmp_path / config).write_text(f"[{section}]\ntestpaths = package/tests\naddopts = -q\n", encoding="utf-8")
    tests = tmp_path / "package" / "tests"
    tests.mkdir(parents=True)
    (tests / "test_example.py").write_text("def test_example():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "test_python", lambda _: str(tmp_path / "python"))

    assert "-m pytest" in git_ops.test_command(str(tmp_path))
    monkeypatch.setattr(git_ops, "test_python", lambda _: sys.executable)
    assert git_ops.failing_tests(str(tmp_path)) == set()
    result = git_ops.run_test_suite(str(tmp_path))
    assert result.passed is True and result.reason == "passed"


def test_explicit_targets_do_not_require_root_pytest_markers(tmp_path, monkeypatch):
    package = tmp_path / "package"
    package.mkdir()
    (package / "test_nested.py").write_text("def test_nested():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "test_python", lambda _: sys.executable)

    assert git_ops.run_test_suite(str(tmp_path), ["package/test_nested.py"]).passed is True
    result = git_ops.run_test_suite(str(tmp_path), ["missing.py"])
    assert result.reason == "invalid_targets"


def test_no_tests_and_timeout_are_distinct(tmp_path, monkeypatch):
    (tmp_path / "test_example.py").touch()
    monkeypatch.setattr(git_ops, "test_python", lambda _: sys.executable)

    result = git_ops.run_test_suite(str(tmp_path))
    assert result.passed is None and result.reason == "no_tests"

    def timed_out(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(git_ops.subprocess, "run", timed_out)
    result = git_ops.run_test_suite(str(tmp_path), timeout=1)
    assert result.passed is None and result.reason == "timeout"


def test_gh_pr_create_accepts_existing_pr_but_rejects_error_output(monkeypatch):
    def cli(outputs):
        pending = iter(outputs)
        monkeypatch.setattr(git_ops, "_run", lambda *args, **kwargs: next(pending))

    cli(["See https://docs.github.com/help",
         '{"url":"https://github.com/org/repo/pull/23","state":"OPEN",'
         '"baseRefName":"main","headRefName":"change"}'])
    assert git_ops.gh_pr_create(".", "Example", "body", base="main", branch="change").endswith("/pull/23")

    for stale in ("", '{"url":"https://github.com/org/repo/pull/23","state":"CLOSED",'
                   '"baseRefName":"main","headRefName":"change"}'):
        cli(["See https://docs.github.com/help", stale])
        with pytest.raises(RuntimeError, match="Could not create or find"):
            git_ops.gh_pr_create(".", "Example", "body", base="main", branch="change")


def test_gradle_no_source_is_unverified():
    runner = git_ops.lang.detect_runner_by_kind("gradle")
    assert git_ops._suite_result(runner, 0, "> Task :test NO-SOURCE\nBUILD SUCCESSFUL") is None
    assert git_ops._suite_result(runner, 0, "5 tests completed\nBUILD SUCCESSFUL") is True


def test_push_uses_the_verified_commit(monkeypatch):
    sha = "a" * 40
    monkeypatch.setattr(git_ops, "rev_parse", lambda *args: sha)
    monkeypatch.setattr(git_ops, "_token_push_url", lambda *args: None)
    calls = []
    monkeypatch.setattr(git_ops, "_run", lambda args, **kwargs: calls.append(args))
    git_ops.push(".", "agent/scope-1", verified_sha=sha)
    assert f"{sha}:refs/heads/agent/scope-1" in calls[0]


def test_gradle_counts_only_fresh_executed_tests(tmp_path, monkeypatch):
    runner = git_ops.lang.detect_runner_by_kind("gradle")
    monkeypatch.setattr(git_ops, "ensure_test_env", lambda _: runner)
    report = tmp_path / "build/test-results/test/TEST-example.xml"
    report.parent.mkdir(parents=True)
    report.write_text("<testsuite><testcase name='old'/></testsuite>", encoding="utf-8")

    def finished(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, "BUILD SUCCESSFUL", "")

    monkeypatch.setattr(git_ops.subprocess, "run", finished)
    assert git_ops.run_test_suite(str(tmp_path)).passed is None

    def tested(args, **kwargs):
        report.write_text(
            "<testsuite><testcase name='new'/><testcase name='pending'><skipped/></testcase></testsuite>",
            encoding="utf-8",
        )
        return finished(args, **kwargs)

    monkeypatch.setattr(git_ops.subprocess, "run", tested)
    assert git_ops.run_test_suite(str(tmp_path)).passed is True


def test_gradle_detects_failures_even_when_the_command_exits_zero(tmp_path, monkeypatch):
    runner = git_ops.lang.detect_runner_by_kind("gradle")
    monkeypatch.setattr(git_ops, "ensure_test_env", lambda _: runner)
    report = tmp_path / "build/test-results/test/TEST-example.xml"
    report.parent.mkdir(parents=True)

    def tested(args, **kwargs):
        report.write_text(
            "<testsuite><testcase name='broken'><failure/></testcase></testsuite>",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args, 0, "BUILD SUCCESSFUL", "")

    monkeypatch.setattr(git_ops.subprocess, "run", tested)
    assert git_ops.run_test_suite(str(tmp_path)).passed is False


def test_gradle_accepts_execution_when_another_module_has_no_source(tmp_path, monkeypatch):
    runner = git_ops.lang.detect_runner_by_kind("gradle")
    monkeypatch.setattr(git_ops, "ensure_test_env", lambda _: runner)

    def tested(args, **kwargs):
        output = "> Task :empty:test NO-SOURCE\n2 tests completed\nBUILD SUCCESSFUL"
        return subprocess.CompletedProcess(args, 0, output, "")

    monkeypatch.setattr(git_ops.subprocess, "run", tested)
    assert git_ops.run_test_suite(str(tmp_path)).passed is True


def test_diff_names_can_include_both_paths_of_a_rename(tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=tmp_path, capture_output=True, check=True,
        )

    git("init", "-q")
    (tmp_path / "test_legacy.py").write_text("def test_legacy(): pass\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "base")
    git("mv", "test_legacy.py", "ported.py")
    git("commit", "-qm", "candidate")

    assert set(git_ops.diff_names(str(tmp_path), "HEAD~1", "HEAD", detect_renames=False)) == {
        "test_legacy.py", "ported.py",
    }


def test_environment_preparation_cannot_start_a_test_past_its_deadline(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from app.services import llm

    clock = [0.0]
    runner = git_ops.lang.detect_runner_by_kind("python")
    (tmp_path / "test_example.py").write_text("def test_example(): pass\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "ensure_test_env", lambda _: runner)
    monkeypatch.setattr(llm, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def prepare(_):
        clock[0] = 5.0
        return sys.executable

    monkeypatch.setattr(git_ops, "test_python", prepare)
    process = Mock()
    monkeypatch.setattr(git_ops.subprocess, "run", process)
    result = git_ops.run_test_suite(str(tmp_path), timeout=60, deadline=5)
    assert result.passed is None and result.reason == "timeout"
    process.assert_not_called()


def test_retest_keeps_spaces_and_hyphens_in_pytest_node_ids(tmp_path, monkeypatch):
    case = tmp_path / "test_example.py"
    template = (
        "import pytest\n"
        '@pytest.mark.parametrize("value", [pytest.param(1, id="long label - edge")])\n'
        "def test_value(value):\n    assert value == {}\n"
    )
    case.write_text(template.format(0), encoding="utf-8")
    monkeypatch.setattr(git_ops, "test_python", lambda _: sys.executable)
    result = git_ops.run_test_suite(str(tmp_path))
    node = "test_example.py::test_value[long label - edge]"
    assert result.failing_ids == {node}

    case.write_text(template.format(1), encoding="utf-8")
    retest = git_ops.run_test_suite(str(tmp_path), [case.name], pytest_node=node,
                                   pytest_python=result.pytest_python)
    assert retest.passed is True

def test_baseline_records_passed_pytest_nodes_without_counting_skips(tmp_path, monkeypatch):
    (tmp_path / "test_baseline.py").write_text(
        "import pytest\n\n"
        "def test_passes():\n    assert True\n\n"
        "def test_fails():\n    assert False\n\n"
        "def test_skipped():\n    pytest.skip('not run')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(git_ops, "test_python", lambda _: sys.executable)
    passed_ids = set()

    assert git_ops.failing_tests(str(tmp_path), passed_ids=passed_ids) == {"test_baseline.py::test_fails"}
    assert passed_ids == {"test_baseline.py::test_passes"}
