import os
import py_compile
import subprocess
import sys
from unittest.mock import Mock

import pytest
from app.core import CoreError, tasks
from app.models import AgentRun, Repo, ScopeSession, Task
from app.services import fast_path
from app.services import orchestrator as orch
from sqlmodel import select

CRITERION = (
    "Fix behavior in \x60sample.py::target\x60 using \x60test_approved.py::test_behavior\x60."
)


@pytest.fixture
def acceptance(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    tests = tmp_path / "approved"
    tests.mkdir()
    test = tests / "test_approved.py"
    test.write_text(
        "from sample import target\n\ndef test_behavior():\n    assert target() == 1\n",
        encoding="utf8",
    )
    (repo / "sample.py").write_text("def target(): return 0\n", encoding="utf8")
    monkeypatch.setattr(fast_path.search, "definitions", Mock(return_value=["sample.py"]))
    return repo, test


def test_exact_approved_bytes_reproduce_and_verify(acceptance):
    repo, test = acceptance
    contract = fast_path.resolve(str(repo), CRITERION, str(test.parent))
    assert contract
    assert fast_path.probe(str(repo), sys.executable, contract, None) is False
    test.write_text("def test_behavior(): assert False\n", encoding="utf8")
    # Reproduce a timestamp-based pyc collision even on slow runners.
    source = repo / "sample.py"
    stamp = source.stat().st_mtime_ns
    py_compile.compile(str(source), doraise=True,
                       invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    source.write_text("def target(): return 1\n", encoding="utf8")
    os.utime(source, ns=(stamp, stamp))
    assert fast_path.probe(str(repo), sys.executable, contract, None) is True


def test_only_explicit_localized_contract_qualifies(acceptance):
    repo, test = acceptance
    path = str(repo)
    directory = str(test.parent)
    assert fast_path.resolve(path, CRITERION, "") is None
    assert fast_path.resolve(path, "Fix behavior", directory) is None
    assert (
        fast_path.resolve(path, CRITERION + " \x60test_other.py::test_other\x60", directory) is None
    )
    assert fast_path.resolve(path, CRITERION.replace("sample.py", "auth.py"), directory) is None
    fast_path.search.definitions.return_value = ["sample.py", "other.py"]
    assert fast_path.resolve(path, CRITERION, directory) is None


@pytest.mark.parametrize(
    "second, eligible", [("tests/test_sample.py", True), ("conftest.py", False)]
)
def test_patch_stays_in_approved_source_and_an_ordinary_test(
    acceptance, monkeypatch, second, eligible
):
    repo, test = acceptance
    extra = repo / second
    extra.parent.mkdir(exist_ok=True)
    extra.touch()
    contract = fast_path.resolve(str(repo), CRITERION, str(test.parent))
    monkeypatch.setattr(fast_path.git_ops, "diff_names", Mock(return_value=["sample.py", second]))
    monkeypatch.setattr(fast_path.git_ops, "diff_stat", Mock(return_value=(8, 2)))
    assert fast_path.candidate_ok(str(repo), "base", "candidate", contract, None) is eligible


@pytest.mark.parametrize(
    "scenario",
    ["already_passes", "candidate_fails", "review_rejects", "confirmed_multiple", "changed_test",
     "weakened_assertion", "external_failure"],
)
def test_formal_run_preserves_fast_path_delivery_gates(db, acceptance, monkeypatch, scenario):
    checkout, approved_test = acceptance
    source = checkout / "sample.py"

    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if scenario == "already_passes":
        source.write_text("def target(): return 1\n", encoding="utf8")
    public = checkout / "tests"
    public.mkdir()
    (public / "test_public.py").write_text(
        "from sample import target\n\ndef test_int():\n    assert isinstance(target(), int)\n",
        encoding="utf8",
    )
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    repo = Repo(name="fixture", org="test", git_url=checkout.as_posix())
    db.add(repo)
    db.flush()
    scope = ScopeSession(repo_id=repo.id, title="Fix behavior", status="scoped")
    db.add(scope)
    db.flush()
    regular = scenario in {"weakened_assertion", "external_failure"}
    explicit = regular or scenario in {"confirmed_multiple", "changed_test"}
    original_criteria = (
        ["Return the expected value", "Preserve the public return type"]
        if explicit
        else [CRITERION]
    )
    task = Task(
        key="T-1",
        repo_id=repo.id,
        session_id=scope.id,
        scope_revision=0,
        title=scope.title,
        approved=not explicit,
        status="scoped",
        acceptance_criteria=original_criteria,
    )
    db.add(task)
    db.commit()

    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(orch.settings, "fast_path_enabled", not regular)
    monkeypatch.setattr(orch.settings, "fast_path_acceptance_dir", str(approved_test.parent))
    monkeypatch.setattr(orch.settings, "qa_pytest_baseline_path", "")
    monkeypatch.setattr(orch.settings, "max_revision_rounds", int(regular))
    monkeypatch.setattr(orch.git_ops, "ensure_clone", lambda _: str(checkout))
    monkeypatch.setattr(orch.git_ops, "workdir", lambda _: checkout)
    monkeypatch.setattr(
        orch.git_ops, "checkout_branch", lambda _, branch: git("switch", "-qc", branch)
    )
    monkeypatch.setattr(orch.git_ops, "test_python", lambda _: sys.executable)
    monkeypatch.setattr(orch, "_test_cmd", lambda _: "")
    monkeypatch.setattr(orch, "_kb_context", lambda *_: "")
    monkeypatch.setattr(orch, "_impact_brief", lambda *_, **__: "")
    monkeypatch.setattr(orch.jury, "enabled", lambda: False)
    monkeypatch.setattr(orch, "_prs_enabled", lambda: False)
    monkeypatch.setattr(orch.write_back, "record_delivery", Mock())
    if explicit:
        with pytest.raises(CoreError):
            tasks.confirm_executable_acceptance(
                db, task.id, "../sample.py", "target", "test_approved.py::test_behavior"
            )
        with pytest.raises(CoreError):
            tasks.confirm_executable_acceptance(
                db, task.id, "sample.py", "target", "test_approved.py::test_missing"
            )
        tasks.confirm_executable_acceptance(
            db, task.id, "sample.py", "target", "test_approved.py::test_behavior"
        )
        db.refresh(task)
        assert task.acceptance_criteria == original_criteria
        assert scope.scope_revision == 0
        assert task.executable_acceptance["node"] == "test_approved.py::test_behavior"
        monkeypatch.setattr(tasks.jira, "is_configured", lambda: False)
        tasks.approve(db, task.id)
        with pytest.raises(CoreError):
            tasks.confirm_executable_acceptance(
                db, task.id, "sample.py", "target", "test_approved.py::test_behavior"
            )
        if scenario == "changed_test":
            approved_test.write_text("def test_behavior(): pass\n", encoding="utf8")
    plan = Mock(return_value={})
    monkeypatch.setattr(orch, "_refresh_and_plan", plan)
    result = {"text": "VERDICT: PASS", "error": None, "tokens_in": 0, "tokens_out": 0, "cost": 0}
    qa = Mock(return_value=result)
    monkeypatch.setattr(orch, "_qa_agent", qa)
    verdict = "CHANGES REQUESTED" if scenario == "review_rejects" else "APPROVED"
    review = Mock(return_value=({**result, "text": f"VERDICT: {verdict}"}, "stub"))
    monkeypatch.setattr(orch, "_review_agent", review)

    def dev(*args, **kwargs):
        work = args[2]
        assert bool(work.get("local_acceptance")) == (not regular and scenario != "already_passes")
        if regular:
            # The agent can edit both tests and the external file after approval.
            # Only approved bytes and the base commit may determine the verdict.
            approved_test.write_text("def test_behavior(): pass\n", encoding="utf8")
            (public / "test_public.py").write_text("def test_int(): pass\n", encoding="utf8")
            value = "1.0" if scenario == "weakened_assertion" else "2"
            source.write_text(f"def target(): return {value}\n", encoding="utf8")
            return result, "stub"
        value = 2 if scenario == "candidate_fails" else 1
        source.write_text(f"def target(): return {value}\n", encoding="utf8")
        if scenario == "already_passes":
            source.write_text(
                source.read_text(encoding="utf8") + "# Conventional edit\n", encoding="utf8"
            )
        return result, "stub"

    def revise(*args, **kwargs):
        assert "Frozen pytest failed" in args[5]
        expected = "test_int" if scenario == "weakened_assertion" else "test_behavior"
        assert expected in args[5] and "assert" in args[5]
        source.write_text("def target(): return 1\n", encoding="utf8")
        git("restore", "--source", base, "--", "tests/test_public.py")
        return result, "stub"

    revision = Mock(side_effect=revise)
    monkeypatch.setattr(orch, "_dev_revise", revision)
    development = Mock(side_effect=dev)
    monkeypatch.setattr(orch, "_dev_agent", development)
    delivered = orch.run_scope(scope.id)
    db.refresh(task)
    db.refresh(scope)
    assert delivered == (regular or scenario in {"already_passes", "confirmed_multiple"}), (
        task.review_summary, task.qa_summary
    )
    if scenario == "changed_test":
        development.assert_not_called()
        plan.assert_not_called()
        assert task.status == "blocked"
        assert "Confirmed executable acceptance changed" in task.review_summary
        return
    evidence = task.review_findings["verification"]
    assert evidence["base_sha"] == base
    assert evidence["candidate_sha"] == git("rev-parse", "HEAD")
    runs = db.exec(select(AgentRun).where(AgentRun.task_id == task.id)).all()
    if regular:
        first, final = evidence["frozen_pytest"]
        node = ("tests/test_public.py::test_int" if scenario == "weakened_assertion"
                else "test_approved.py::test_behavior")
        assert first["regressions"] == [node]
        assert first["source_files"] == ["sample.py"]
        assert final["regressions"] == []
        assert final["acceptance"] == {"test_approved.py::test_behavior": "passed"}
        assert final["candidate_sha"] == task.review_findings["verified_sha"]
        revision.assert_called_once()
        qa.assert_called_once()
        review.assert_called_once()
        assert scope.status == "delivered"
    elif scenario == "already_passes":
        plan.assert_called_once()
        qa.assert_called_once()
        review.assert_called_once()
        assert evidence["review_route"] == "single"
        assert scope.status == "delivered"
        assert any(run.agent_type == "pr" for run in runs)
    elif scenario == "confirmed_multiple":
        plan.assert_not_called()
        qa.assert_not_called()
        review.assert_called_once()
        assert review.call_args.args[2] == original_criteria
        assert evidence["acceptance_evidence"]["criteria"] == original_criteria
        assert evidence["review_route"] == "fast_path_single"
        assert scope.status == "delivered"
    else:
        plan.assert_not_called()
        qa.assert_not_called()
        assert task.status == "blocked"
        assert scope.status == "failed"
        assert "verified_sha" not in task.review_findings
        assert all(run.agent_type != "pr" for run in runs)
        if scenario == "candidate_fails":
            review.assert_not_called()
            assert "Independent acceptance did not pass" in task.qa_summary
        else:
            review.assert_called_once()
            assert review.call_args.kwargs["diff_only"] is True
            assert evidence["review_route"] == "fast_path_single"
            assert evidence["review_verdict"] == "CHANGES REQUESTED"
