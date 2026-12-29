"""The verdict-parsing helpers that drive the revise loop.

These decide whether the pipeline loops back to Dev, so their exact semantics
matter: CONCERNS must not trigger a revision, an errored-with-no-text agent call
is INCONCLUSIVE (not a pass), and a lost Claude CLI must be detected so the
pipeline can fall back.
"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from app.models import Repo, ScopeSession, Task, TaskStatus
from app.services import orchestrator as orch
from sqlmodel import Session


@pytest.mark.parametrize("verdict", ["APPROVED", "CHANGES REQUESTED"])
def test_review_prompts_use_the_delivery_verdict_format(verdict):
    line = f"VERDICT: {verdict}"
    assert line in orch.prompts.review("T-1", ["Fix the repro"], "diff")
    assert line in orch.prompts.REVIEW_SYSTEM
    assert orch.delivery_verdicts.review_verdict(f"Review findings\n\n{line}") == verdict


class TestQaFailed:
    def test_explicit_fail_triggers_revision(self):
        assert orch._qa_failed("VERDICT: FAIL — tests do not pass")

    def test_pass_does_not(self):
        assert not orch._qa_failed("VERDICT: PASS")

    def test_concerns_does_not_trigger(self):
        # CONCERNS is deliberately weaker than FAIL — it must not loop.
        assert not orch._qa_failed("VERDICT: CONCERNS — minor style nits")

    def test_fail_must_be_near_the_verdict(self):
        # The word "fail" elsewhere in prose must not be read as a FAIL verdict.
        assert not orch._qa_failed(
            "The feature prevents the login from failing. VERDICT: PASS"
        )

    @pytest.mark.parametrize("text", [
        "VERDICT: CONCERNS - test failure suspected, no repro",
        "Expected reply: VERDICT: FAIL",
        "VERDICT: FAIL\nVERDICT: PASS",
    ])
    def test_mentions_or_conflicts_do_not_trigger_revision(self, text):
        assert not orch._qa_failed(text)

    @pytest.mark.parametrize("text", [
        "## 1. VERDICT: FAIL",
        "1. **VERDICT:** FAIL",
    ])
    def test_markdown_verdict_triggers_revision(self, text):
        assert orch._qa_failed(text)

    def test_empty(self):
        assert not orch._qa_failed("")
        assert not orch._qa_failed(None)


class TestReviewChangesRequested:
    def test_detected_case_insensitive(self):
        assert orch._review_changes_requested("changes requested: fix the null check")
        assert orch._review_changes_requested("CHANGES REQUESTED")

    def test_approved_is_not_a_change_request(self):
        assert not orch._review_changes_requested("APPROVED — ships as-is")

    def test_empty(self):
        assert not orch._review_changes_requested("")

    def test_inconclusive_is_not_approval(self):
        assert orch._inconclusive_verdict("VERDICT: INCONCLUSIVE — provider unavailable")
        assert not orch._inconclusive_verdict("VERDICT: APPROVED")


class TestInconclusive:
    def test_error_with_no_text_is_inconclusive(self):
        assert orch._inconclusive({"error": "timeout", "text": ""})

    def test_error_but_has_verdict_is_not_inconclusive(self):
        assert not orch._inconclusive({"error": "timeout", "text": "VERDICT: PASS"})

    def test_clean_result_is_not_inconclusive(self):
        assert not orch._inconclusive({"text": "VERDICT: APPROVED"})


class TestBackendUnavailable:
    def test_missing_backend_is_unavailable(self, monkeypatch):
        # Backend can't run on this machine → unavailable regardless of error text.
        monkeypatch.setattr(orch.agent_backends, "is_available", lambda _b: False)
        assert orch._backend_unavailable("claude-code", "anything")

    def test_auth_error_with_backend_present_is_unavailable(self, monkeypatch):
        monkeypatch.setattr(orch.agent_backends, "is_available", lambda _b: True)
        assert orch._backend_unavailable("claude-code", "Invalid API key — please run login")

    def test_ordinary_error_with_backend_present_is_not_unavailable(self, monkeypatch):
        # Backend runs and the error is a real code problem → keep the strong model.
        monkeypatch.setattr(orch.agent_backends, "is_available", lambda _b: True)
        assert not orch._backend_unavailable("claude-code", "syntax error in generated patch")


class TestIsTransient:
    def test_rate_limit_and_overload_are_transient(self):
        assert orch._is_transient("HTTP 429 rate limit exceeded")
        assert orch._is_transient("Error 529: overloaded")

    def test_code_error_is_not_transient(self):
        assert not orch._is_transient("patch does not apply")


class TestDiffStats:
    DIFF = (
        "diff --git a/rich/ansi.py b/rich/ansi.py\n"
        "--- a/rich/ansi.py\n"
        "+++ b/rich/ansi.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-old = 1\n"
        "+new = 1\n"
        " context\n"
        "diff --git a/tests/test_ansi.py b/tests/test_ansi.py\n"
        "--- a/tests/test_ansi.py\n"
        "+++ b/tests/test_ansi.py\n"
        "@@ -0,0 +1,3 @@\n"
        "+def test_new():\n"
        "+    assert new == 1\n"
        "+    assert True\n"
    )



@pytest.mark.parametrize("reply, verdict", [
    ("VERDICT: CONCERNS - evidence for the edge case is inconclusive.", "CONCERNS"),
    ("Public tests passed, but there may be issues.", "INCONCLUSIVE"),
    ("VERDICT: PASS\nVERDICT: FAIL", "INCONCLUSIVE"),
])
def test_qa_agent_requires_an_unambiguous_verdict(monkeypatch, reply, verdict):
    def chat(system, *args, **kwargs):
        assert "verified acceptance-criterion violation" in system
        assert "coverage gaps or unconfirmed risks" in system
        return {"text": reply, "error": None}

    monkeypatch.setattr(orch.llm, "chat", chat)
    result = orch._qa_agent("KEY", "Title", ["Scope clarification exits 0"],
                            "", "Public suite passed", lambda *args: None)

    assert orch._qa_verdict(result["text"]) == verdict
    if verdict == "INCONCLUSIVE":
        assert result["raw_text"] == reply


def test_qa_skips_retry_when_full_attempt_will_not_fit(monkeypatch):
    calls = []

    def chat(*args, timeout=180, **kwargs):
        calls.append(timeout)
        return {"text": "", "error": "timeout"}

    monkeypatch.setattr(orch.llm, "chat", chat)
    monkeypatch.setattr(orch.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(orch.time, "sleep", lambda seconds: None)

    result = orch._qa_agent("KEY", "Title", [], "", "", lambda *args: None,
                            deadline=130.0)

    assert calls == [30]
    assert orch._inconclusive_verdict(result["text"])


def test_native_qa_selects_changed_test_files(tmp_path, monkeypatch):
    for marker, entrypoint, tests, source in (
        ("django/__init__.py", "tests/runtests.py", "tests/dbshell/test_postgresql.py", "django/db/client.py"),
        ("sympy/__init__.py", "bin/test", "sympy/utilities/tests/test_iterables.py", "sympy/utilities/iterables.py"),
    ):
        repo = tmp_path / marker.split("/")[0]
        for name in (marker, entrypoint, tests, source):
            file = repo / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        removed = tests.replace(".py", "_removed.py")
        monkeypatch.setattr(orch.git_ops, "diff_names", Mock(return_value=[source, tests, removed]))
        assert orch._scoped_test_paths(str(repo), "agent/scope-1") == [tests]
        monkeypatch.setattr(orch.git_ops, "diff_names", Mock(return_value=[source, removed]))
        assert orch._scoped_test_paths(str(repo), "agent/scope-1") is None



@pytest.mark.parametrize("missing_side", ["baseline", "candidate"])
def test_pytest_selection_falls_back_if_changed_test_exists_on_one_side(
    tmp_path, monkeypatch, missing_side,
):
    clean = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    paths = ["test_shared.py", "test_changed.py"]
    for checkout in (clean, candidate):
        checkout.mkdir()
        (checkout / paths[0]).touch()
        if checkout.name != missing_side:
            (checkout / paths[1]).touch()
    monkeypatch.setattr(orch.git_ops, "diff_names", lambda *_, **__: paths)

    assert orch._scoped_test_paths(str(candidate), "agent/scope-1", str(clean)) is None


@pytest.mark.parametrize("preexisting_failure", [False, True])
@pytest.mark.parametrize("paired_pytest", [False, True])
@pytest.mark.parametrize("evidence", [
    "missing", "verified", "candidate_skip", "changed_test", "renamed_test", "mixed_baseline",
    "late_baseline_failure", "ambiguous",
])
def test_fast_path_requires_a_verified_acceptance_test(
    db, tmp_path, monkeypatch, preexisting_failure, paired_pytest, evidence,
):
    repo = Repo(name="rich", org="test", git_url="https://example.com/test/rich.git")
    db.add(repo)
    db.flush()
    scope = ScopeSession(repo_id=repo.id, title="Fix ANSI decoder", status="scoped")
    db.add(scope)
    db.flush()
    task = Task(
        key="T-1", repo_id=repo.id, session_id=scope.id, title="Fix ANSI decoder",
        status=TaskStatus.scoped.value, approved=True,
        acceptance_criteria=["Decode the ANSI line correctly" +
                             (" (`test_example.py::test_example`)" if evidence != "missing" else "") +
                             (" (`test_other.py::test_other`)" if evidence == "ambiguous" else "")],
        affected_files=[], target_symbols=[],
    )
    db.add(task)
    db.commit()

    files = ["rich/ansi.py"]
    symbols = ["rich/ansi.py::decode_line"]

    node = "test_example.py::test_example"
    dev_started = False
    has_unique_node = evidence not in {"missing", "ambiguous"}

    def fake_dev(_path, _key, work, *_args):
        nonlocal dev_started
        assert work["affected_files"] == files
        assert work["target_symbols"] == symbols
        prepared = preexisting_failure and has_unique_node and evidence != "late_baseline_failure"
        if paired_pytest and has_unique_node:
            assert tests.call_count == 1
            assert tests.call_args.args[0] == str(base_path)
            assert tests.call_args.kwargs["pytest_node"] == node
            if evidence == "late_baseline_failure":
                (base_path / "test_example.py").write_text(
                    "def test_example():\n    assert False\n", encoding="utf-8",
                )
        elif paired_pytest:
            tests.assert_not_called()
        else:
            baseline.assert_called_once()
        assert ("Baseline reproduction" in work["description"]) == prepared
        dev_started = True
        return {"tokens_in": 0, "tokens_out": 0, "cost": 0, "error": None}, "stub"

    # This fixture supplies synthetic commit IDs without a Git object database.
    monkeypatch.setattr(orch.frozen_pytest, "snapshot", Mock(
        return_value=orch.frozen_pytest.Snapshot({"test_stub"}, {}, [], {}),
    ))
    monkeypatch.setattr(orch.git_ops, "ensure_clone", lambda _: str(tmp_path))
    monkeypatch.setattr(orch.git_ops, "checkout_branch", Mock())
    baseline_ids = {node} if preexisting_failure and evidence != "late_baseline_failure" else set()
    if evidence == "mixed_baseline":
        baseline_ids.add("test_other.py::test_other")
    baseline = Mock(return_value=baseline_ids)
    monkeypatch.setattr(orch.git_ops, "failing_tests", baseline)
    candidate_code = "def test_example():\n    assert True\n"
    if evidence == "candidate_skip":
        candidate_code = "import pytest\ndef test_example():\n    pytest.skip()\ndef test_other():\n    assert True\n"
    (tmp_path / "test_example.py").write_text(candidate_code, encoding="utf-8")
    changed = [*files, "test_example.py"] if evidence in {"missing", "changed_test"} else files
    def diff_names(*args, detect_renames=True, **kwargs):
        if evidence == "renamed_test" and not detect_renames:
            return [*changed, "tests/test_legacy.py"]
        return changed

    monkeypatch.setattr(orch.git_ops, "diff_names", diff_names)
    monkeypatch.setattr(orch.git_ops, "diff_stat", lambda *_, **__: (1, 1))
    def resolve_head(path, *_args):
        return ("b" if dev_started and path == str(tmp_path) else "a") * 40

    monkeypatch.setattr(orch.git_ops, "rev_parse", resolve_head)
    monkeypatch.setattr(orch.git_ops, "is_clean_worktree", lambda _: True)
    base_path = tmp_path / ".clean"
    if paired_pytest:
        base_path.mkdir()
        assertion = "False" if preexisting_failure and evidence != "late_baseline_failure" else "True"
        (base_path / "test_example.py").write_text(
            f"def test_example():\n    assert {assertion}\n", encoding="utf-8",
        )
        if evidence == "mixed_baseline":
            (base_path / "test_other.py").write_text("def test_other():\n    assert False\n", encoding="utf-8")
        monkeypatch.setattr(orch.settings, "qa_pytest_baseline_path", str(base_path))
    python = Mock(return_value=sys.executable)
    monkeypatch.setattr(orch.git_ops, "test_python", python)
    monkeypatch.setattr(orch.git_ops, "add_commit", Mock(return_value=True))
    monkeypatch.setattr(orch.git_ops, "diff", Mock(return_value=TestDiffStats.DIFF))
    tests = Mock(wraps=orch.git_ops.run_test_suite)
    monkeypatch.setattr(orch.git_ops, "run_test_suite", tests)
    monkeypatch.setattr(orch, "_refresh_and_plan", Mock(return_value={
        "steps": [{"files": files, "symbols": symbols}],
    }))
    monkeypatch.setattr(orch, "_kb_context", lambda *_: "")
    monkeypatch.setattr(orch, "_test_cmd", lambda _: "")
    monkeypatch.setattr(orch, "_dev_agent", fake_dev)
    monkeypatch.setattr(orch, "_impact_brief", lambda *_: "")
    result = {"text": "VERDICT: PASS", "tokens_in": 0, "tokens_out": 0, "cost": 0, "error": None}
    qa = Mock(return_value=result)
    monkeypatch.setattr(orch, "_qa_agent", qa)
    monkeypatch.setattr(orch.jury, "enabled", lambda: False)
    review = Mock(return_value=({**result, "text": "VERDICT: APPROVED"}, "stub"))
    monkeypatch.setattr(orch, "_review_agent", review)
    monkeypatch.setattr(orch, "_prs_enabled", lambda: False)
    monkeypatch.setattr(orch.write_back, "record_delivery", Mock())

    orch._run_scope_locked(scope.id)

    if paired_pytest:
        baseline.assert_not_called()
        assert tests.call_args_list[0].args[0] == str(base_path)
    else:
        baseline.assert_called_once()
    db.refresh(task)
    db.refresh(scope)
    assert task.affected_files == files
    assert task.target_symbols == symbols
    fast = preexisting_failure and evidence == "verified"
    assert qa.call_count == int(not fast)
    review.assert_called_once()
    assert ("FAST PATH" in task.qa_summary) == fast
    if fast:
        assert review.call_args.kwargs["diff_only"] is True
        assert task.review_findings["verification"]["review_route"] == "fast_path_single"
        assert tests.call_args.kwargs["pytest_node"] == "test_example.py::test_example"
        assert [call.args for call in python.call_args_list].count((str(tmp_path),)) == 1
    assert scope.status == "delivered"
    assert task.review_findings["verified_sha"] == "b" * 40
    if fast:
        assert task.review_findings["acceptance_evidence"] == {
            "criterion": task.acceptance_criteria[0],
            "test_node": node,
            "baseline": {"commit": "a" * 40, "outcome": "failed"},
            "candidate": {"commit": "b" * 40, "outcome": "passed"},
            "repository_suite": "passed",
        }
    else:
        assert "acceptance_evidence" not in task.review_findings


@pytest.mark.parametrize("scenario", [
    "unverified", "test_failure", "unchanged", "exhausted", "changed_candidate", "pr_error",
    "no_changes_demo", "no_changes_live", "budget_expired_before_dev",
    "same_patch", "persistent_test", "fixed_test", "skipped_regression", "revision_budget", "original_request",
    "reverted_revision", "relocked_in_qa", "direct_regression", "unproven_regression", "flaky_regression",
    "changed_regression_test", "rejected_after_fix",
])
def test_unverified_or_unpublished_scope_does_not_report_delivery(db, tmp_path, monkeypatch, scenario):
    repo = Repo(name="sample", org="test", git_url="https://example.com/sample.git")
    db.add(repo)
    db.flush()
    scope = ScopeSession(repo_id=repo.id, title="Fix sample", status="scoped",
                         requirement_summary="Locked description of the output contract",
                         locked_request="Original exception wording after the title")
    db.add(scope)
    db.flush()
    task = Task(key="T-1", repo_id=repo.id, session_id=scope.id, title="Fix sample",
                status=TaskStatus.scoped.value, approved=True)
    db.add(task)
    db.commit()

    result = {"text": "VERDICT: PASS", "tokens_in": 0, "tokens_out": 0, "cost": 0, "error": None}
    changed = ("VERDICT: CHANGES REQUESTED" if scenario in {"unchanged", "exhausted", "same_patch", "revision_budget", "reverted_revision"}
               else "VERDICT: APPROVED")
    regression_cases = {"direct_regression", "unproven_regression", "flaky_regression",
                        "changed_regression_test", "rejected_after_fix"}
    revision = scenario in regression_cases or scenario in {"unchanged", "same_patch", "persistent_test", "fixed_test",
                            "skipped_regression", "revision_budget", "reverted_revision"}
    monkeypatch.setattr(orch.settings, "max_revision_rounds", 1 if revision else 0)
    monkeypatch.setattr(orch.jury, "enabled", lambda: False)
    # This fixture supplies synthetic commit IDs without a Git object database.
    monkeypatch.setattr(orch.frozen_pytest, "snapshot", Mock(
        return_value=orch.frozen_pytest.Snapshot({"test_stub"}, {}, [], {}),
    ))
    monkeypatch.setattr(orch.git_ops, "ensure_clone", lambda _: str(tmp_path))
    monkeypatch.setattr(orch.git_ops, "checkout_branch", Mock())
    monkeypatch.setattr(orch.git_ops, "rev_parse", lambda *_: "a" * 40)
    monkeypatch.setattr(orch.git_ops, "is_clean_worktree", lambda _: True)
    clock = [0.0]
    baseline = Mock(return_value=set())
    if scenario == "budget_expired_before_dev":
        def run_baseline(path, timeout=600, *, deadline=None, passed_ids=None):
            clock[0] = 6.0
            return set()

        baseline.side_effect = run_baseline
        monkeypatch.setattr(orch.settings, "pipeline_budget_seconds", 5)
        fake_time = SimpleNamespace(monotonic=lambda: clock[0])
        monkeypatch.setattr(orch, "time", fake_time)
        monkeypatch.setattr(orch.llm, "time", fake_time)
    if scenario == "revision_budget":
        monkeypatch.setattr(orch.settings, "pipeline_budget_seconds", 10)
        fake_time = SimpleNamespace(monotonic=lambda: clock[0])
        monkeypatch.setattr(orch, "time", fake_time)
        monkeypatch.setattr(orch.llm, "time", fake_time)
    test_id = "test_sample.py::test_contract"
    if scenario in regression_cases - {"unproven_regression"}:
        def run_baseline(path, *, passed_ids=None, **kwargs):
            if passed_ids is not None:
                passed_ids.add(test_id)
            return set()

        baseline.side_effect = run_baseline
    monkeypatch.setattr(orch.git_ops, "failing_tests", baseline)
    changed_files = ["test_sample.py"] if scenario == "changed_regression_test" else ["sample.py"]
    monkeypatch.setattr(orch.git_ops, "diff_names", lambda *a, **kw: changed_files)
    empty = scenario.startswith("no_changes")
    change_on_revision = revision and scenario != "unchanged"
    commits = Mock(side_effect=[not empty, change_on_revision])
    monkeypatch.setattr(orch.git_ops, "add_commit", commits)
    monkeypatch.setattr(orch.git_ops, "diff", lambda *a, **kw:
                        "" if empty or (scenario == "reverted_revision" and commits.call_count > 1)
                        else TestDiffStats.DIFF + (
                            "\n+revised" if commits.call_count > 1
                            and scenario in ({"persistent_test", "fixed_test", "skipped_regression"} | regression_cases)
                            else ""
                        ))
    def run_suite(path, *args, pytest_node=None, **kwargs):
        if scenario in regression_cases and pytest_node and commits.call_count == 1:
            if scenario == "flaky_regression":
                return orch.git_ops.TestSuiteResult(True, "1 passed")
            return orch.git_ops.TestSuiteResult(False, "AssertionError: contract violation", {test_id})
        if scenario in ({"persistent_test", "fixed_test", "skipped_regression"} | regression_cases):
            if scenario == "skipped_regression" and pytest_node:
                return orch.git_ops.TestSuiteResult(None, "1 skipped", reason="no_tests")
            failed = commits.call_count == 1 or scenario == "persistent_test"
            return orch.git_ops.TestSuiteResult(not failed, "test output",
                                               {test_id} if failed else None, pytest_python=sys.executable)
        return orch.git_ops.TestSuiteResult({"unverified": None, "test_failure": False}.get(scenario, True), "test output")

    (tmp_path / "test_sample.py").write_text("def test_contract(): pass\n", encoding="utf-8")
    tests = Mock(side_effect=run_suite)
    monkeypatch.setattr(orch.git_ops, "run_test_suite", tests)
    plan = Mock(return_value={})
    monkeypatch.setattr(orch, "_refresh_and_plan", plan)
    monkeypatch.setattr(orch, "_kb_context", lambda *a: "")
    monkeypatch.setattr(orch, "_test_cmd", lambda _: "")
    dev = Mock(return_value=(result, "stub"))
    monkeypatch.setattr(orch, "_dev_agent", dev)
    revise = Mock(return_value=(result, "stub"))
    monkeypatch.setattr(orch, "_dev_revise", revise)
    monkeypatch.setattr(orch, "_impact_brief", lambda *a: "")
    def check_qa(*args, **kwargs):
        if scenario == "relocked_in_qa":
            from app.core import scoping
            from app.services.knowledge import gaps

            monkeypatch.setattr(gaps, "record", lambda *args: None)
            monkeypatch.setattr(scoping.git_ops, "tree_for", lambda url: [])
            monkeypatch.setattr(scoping.pm_agent, "scope_turn", lambda *args: {
                "ready": True, "message": "Updated", "tokens_in": 0, "tokens_out": 0,
                "scope": {"summary": "A different contract", "acceptance_criteria": ["Return a dict"]},
            })
            with Session(orch.engine) as other:
                scoping.scope_turn(other, scope.id, "Return a dict")
        return result.copy()

    qa = Mock(side_effect=check_qa)
    monkeypatch.setattr(orch, "_qa_agent", qa)

    def review(*args, **kwargs):
        if scenario == "changed_candidate":
            monkeypatch.setattr(orch.git_ops, "rev_parse", lambda *_: "b" * 40)
        verdict = "VERDICT: CHANGES REQUESTED" if scenario == "rejected_after_fix" else changed
        return {**result, "text": verdict}, "stub"

    reviewer = Mock(side_effect=review)
    monkeypatch.setattr(orch, "_review_agent", reviewer)
    demo = {"no_changes_demo", "original_request", "fixed_test"} | regression_cases
    monkeypatch.setattr(orch, "_prs_enabled", lambda: scenario not in demo)
    push = Mock()
    publish = Mock(side_effect=RuntimeError("offline"))
    write_back = Mock()
    monkeypatch.setattr(orch.git_ops, "push", push)
    monkeypatch.setattr(orch.git_ops, "gh_pr_create", publish)
    monkeypatch.setattr(orch.write_back, "record_delivery", write_back)

    orch._run_scope_locked(scope.id)

    db.refresh(scope)
    db.refresh(task)
    if empty:
        assert scope.status == task.status == "no_changes"
        assert not (task.review_findings or {}).get("verified_sha")
        from app.core import scoping

        assert [ticket.id for ticket in scoping.approved_subtasks(db, scope.id)] == [task.id]
        qa.assert_not_called()
        push.assert_not_called()
        publish.assert_not_called()
        write_back.assert_not_called()
        return
    if scenario == "reverted_revision":
        assert qa.call_count == reviewer.call_count == 1
        assert task.review_findings["previous_candidate_sha"] == "a" * 40
        assert "verified_sha" not in task.review_findings
    if scenario == "same_patch":
        assert qa.call_count == reviewer.call_count == 1
        assert "patch did not change" in task.review_summary.lower()
    if scenario == "revision_budget":
        revise.assert_not_called()
        assert "verification" in task.review_summary.lower()
    if scenario == "persistent_test":
        assert reviewer.call_count == 1
        assert tests.call_args.kwargs["pytest_node"] == test_id
        assert test_id in task.review_summary
    if scenario == "skipped_regression":
        assert reviewer.call_count == 1
        assert test_id in task.review_summary
    if scenario == "fixed_test":
        assert reviewer.call_count == 2
        assert tests.call_args_list[1].kwargs["pytest_node"] == test_id
        assert scope.status == "delivered"
        return
    if scenario in regression_cases:
        assert scope.status == ("failed" if scenario == "rejected_after_fix" else "delivered")
        if scenario == "rejected_after_fix":
            assert task.status == "blocked" and "verified_sha" not in task.review_findings
            write_back.assert_not_called()
        revise.assert_called_once()
        assert test_id in revise.call_args.args[5]
        if scenario in {"direct_regression", "rejected_after_fix"}:
            assert qa.call_count == reviewer.call_count == 1
            assert "AssertionError: contract violation" in revise.call_args.args[5]
            assert [c.kwargs.get("pytest_node") for c in tests.call_args_list] == [None, test_id, test_id, None]
        else:
            assert qa.call_count == reviewer.call_count == 2
        return
    if scenario == "original_request":
        assert plan.call_args.args[4]["original_request"] == "Original exception wording after the title"
        assert "Locked description of the output contract" in dev.call_args.args[2]["requirements"]
        assert "Original exception wording after the title" in qa.call_args.kwargs["requirements"]
        assert scope.status == "delivered"
        return
    if scenario == "budget_expired_before_dev":
        baseline.assert_called_once_with(str(tmp_path), timeout=5, deadline=5, passed_ids=set())
        dev.assert_not_called()
        qa.assert_not_called()
        assert "budget exhausted" in task.review_summary.lower()
    if scenario == "relocked_in_qa":
        assert scope.status == "scoped"
        assert scope.requirement_summary == "A different contract"
        assert task.status == "blocked"
        assert "scope changed" in task.review_summary.lower()
        push.assert_not_called()
        publish.assert_not_called()
        return
    assert scope.status == "failed"
    assert task.status == (TaskStatus.pr.value if scenario == "pr_error" else TaskStatus.blocked.value)
    assert publish.call_count == (1 if scenario == "pr_error" else 0)
    assert push.call_count == publish.call_count
    write_back.assert_not_called()
    if scenario == "pr_error":
        from app.core import tasks as core_tasks
        from app.models import User

        monkeypatch.setattr(core_tasks.settings, "demo_mode", False)
        publish.side_effect = None
        publish.return_value = "https://example.com/test/sample/pull/1"
        from app.core import CoreError
        user = User(username="tester", password_hash="unused")
        monkeypatch.setattr(orch.git_ops, "rev_parse", lambda *_: "b" * 40)
        with pytest.raises(CoreError, match="changed"):
            core_tasks.create_pr(db, task.id, user)
        assert publish.call_count == 1
        assert task.review_findings["verified_sha"] == "a" * 40
        assert push.call_args.kwargs["verified_sha"] == "a" * 40

        monkeypatch.setattr(orch.git_ops, "rev_parse", lambda *_: "a" * 40)
        retry = core_tasks.create_pr(db, task.id, user)
        db.refresh(scope)
        assert retry["url"] == publish.return_value
        assert publish.call_count == 2
        assert push.call_args.kwargs["verified_sha"] == "a" * 40
        assert scope.status == "delivered"
        write_back.assert_not_called()


def test_agent_dispatch_uses_remaining_scope_budget(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(orch.llm, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    backend = Mock(return_value={"error": None})
    monkeypatch.setattr(orch.agent_backends, "run", backend)
    on_event = Mock()

    orch._run_agent_with_budget("stub", "/repo", "fix", on_event, model="test", deadline=5)
    backend.assert_called_once_with("stub", "/repo", "fix", on_event, model="test", timeout=5)
    clock[0] = 5.0
    expired = orch._run_agent_with_budget("stub", "/repo", "fix", on_event, model="test", deadline=5)
    assert expired["error"] == "Scope time budget exhausted"
    backend.assert_called_once()


def test_revision_feedback_keeps_only_blockers_and_their_evidence():
    decision = {
        "blocking": [{"title": "Wrong exception", "criterion_ids": ["AC-abcdef1234", "AC-1111111111"],
                      "location": "api.py:22", "evidence": "test_api.py::test_invalid"}],
        "observations": [{"title": "Rename the helper"}],
    }
    review, qa = orch._revision_feedback(
        decision, "Full prose", "VERDICT: PASS", {"test_api.py::test_invalid"},
        ["[stated] AC-abcdef1234 Reject invalid input."],
    )
    assert "AC-abcdef1234" in review and "AC-1111111111" not in review
    assert "test_api.py::test_invalid" in review and "test_api.py::test_invalid" in qa
    assert "Rename the helper" not in review and "VERDICT: PASS" not in qa


def test_http_model_fallback_cannot_restart_after_scope_deadline(monkeypatch):
    from app.services import openai_agent

    clock = [100.0]
    fake_time = SimpleNamespace(monotonic=lambda: clock[0])
    monkeypatch.setattr(openai_agent, "time", fake_time)
    monkeypatch.setattr(orch.llm, "time", fake_time)
    monkeypatch.setattr(openai_agent, "_EXHAUSTED", set())
    monkeypatch.setattr(openai_agent, "_candidate_pool", lambda *_: [("one", "m"), ("two", "m")])

    def request(*args, **kwargs):
        clock[0] += 5
        return {"error": "429 rate limited"}

    attempt = Mock(side_effect=request)
    monkeypatch.setattr(openai_agent, "_chat_once", attempt)
    result = openai_agent.chat("review", deadline=105)
    assert result["error"] == "Scope time budget exhausted"
    attempt.assert_called_once()
    assert attempt.call_args.kwargs["timeout"] == 5

@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize(("case", "expected_route", "expected_release"), [
    ("correct", "single", True),
    ("bad_patch", "single", False),
    ("uncertain", "single_then_jury", True),
    ("test_edit", "jury", False),
    ("unknown_impact", "jury", False),
    ("missing_acceptance", "jury", False),
    ("qa_concerns", "jury", False),
])
def test_review_policies_on_the_same_offline_candidates(
    db, tmp_path, monkeypatch, adaptive, case, expected_route, expected_release,
):
    from app.models import AgentRun
    from sqlmodel import select

    repo = Repo(name="fixture", org="test", git_url="https://example.com/test/fixture.git")
    db.add(repo)
    db.flush()
    scope = ScopeSession(repo_id=repo.id, title="Fix fixture", status="scoped")
    db.add(scope)
    db.flush()
    node = "test_example.py::test_value"
    criterion = "Return expected value (" + chr(96) + node + chr(96) + ")"
    task = Task(key="T-1", repo_id=repo.id, session_id=scope.id, title="Fix fixture",
                status="scoped", approved=True, acceptance_criteria=[criterion])
    db.add(task)
    db.commit()
    (tmp_path / "test_example.py").write_text("def test_value(): pass\n", encoding="utf-8")
    base, candidate = "a" * 40, "b" * 40
    commits = Mock(return_value=True)
    monkeypatch.setattr(orch.settings, "fast_path_enabled", False)
    monkeypatch.setattr(orch.settings, "jury_adaptive_enabled", adaptive)
    monkeypatch.setattr(orch.settings, "max_revision_rounds", 0)
    # This fixture supplies synthetic commit IDs without a Git object database.
    monkeypatch.setattr(orch.frozen_pytest, "snapshot", Mock(
        return_value=orch.frozen_pytest.Snapshot({"test_stub"}, {}, [], {}),
    ))
    monkeypatch.setattr(orch.git_ops, "ensure_clone", lambda _: str(tmp_path))
    monkeypatch.setattr(orch.git_ops, "checkout_branch", Mock())
    monkeypatch.setattr(orch.git_ops, "rev_parse", lambda *_: candidate if commits.called else base)
    monkeypatch.setattr(orch.git_ops, "is_clean_worktree", lambda _: True)
    monkeypatch.setattr(orch.git_ops, "add_commit", commits)
    monkeypatch.setattr(orch.git_ops, "failing_tests", Mock(
        return_value=set() if case == "missing_acceptance" else {node},
    ))
    files = ["app/sample.py"]
    changed = [*files, "test_example.py"] if case == "test_edit" else files
    plan = {"steps": [{"id": "step-1", "edit_kind": "modify", "intent": "Return expected value",
                       "files": files, "symbols": ["app/sample.py::value"]}]}
    monkeypatch.setattr(orch.git_ops, "diff_names", Mock(return_value=changed))
    monkeypatch.setattr(orch.git_ops, "diff_stat", Mock(return_value=(6, 2)))
    monkeypatch.setattr(orch.git_ops, "diff", Mock(return_value=TestDiffStats.DIFF))
    monkeypatch.setattr(orch.git_ops, "run_test_suite", Mock(
        return_value=orch.git_ops.TestSuiteResult(True, "1 passed", pytest_python=sys.executable),
    ))
    monkeypatch.setattr(orch, "_clean_pytest_baseline", Mock(return_value=None))
    monkeypatch.setattr(orch, "_refresh_and_plan", Mock(return_value=plan))
    monkeypatch.setattr(orch, "_kb_context", Mock(return_value=""))
    monkeypatch.setattr(orch, "_test_cmd", Mock(return_value=""))
    monkeypatch.setattr(orch, "_impact_brief", Mock(return_value="impact"))
    monkeypatch.setattr(orch.graph, "impact", Mock(return_value={} if case == "unknown_impact" else {
        "changed_files": changed,
        "impacted_symbols": [{"file": "app/sample.py"}],
    }))
    result = {"text": "VERDICT: PASS", "error": None, "tokens_in": 0, "tokens_out": 0, "cost": 0}
    monkeypatch.setattr(orch, "_dev_agent", Mock(return_value=(result, "stub")))
    monkeypatch.setattr(orch, "_qa_agent", Mock(return_value={
        **result, "text": "VERDICT: CONCERNS" if case == "qa_concerns" else "VERDICT: PASS",
    }))
    single_verdict = {"uncertain": "INCONCLUSIVE", "bad_patch": "CHANGES REQUESTED"}.get(case, "APPROVED")
    jury_verdict = "APPROVED" if expected_release else "CHANGES REQUESTED"
    single = Mock(return_value=({**result, "text": f"VERDICT: {single_verdict}", "tokens_in": 10}, "stub"))
    panel = Mock(return_value=(
        {**result, "text": f"VERDICT: {jury_verdict}", "tokens_in": 80}, "jury",
        {"verdict": jury_verdict, "blocking": []},
    ))
    monkeypatch.setattr(orch.jury, "enabled", lambda: True)
    monkeypatch.setattr(orch, "_jury_review", panel)
    monkeypatch.setattr(orch, "_review_agent", single)
    monkeypatch.setattr(orch, "_prs_enabled", lambda: False)
    monkeypatch.setattr(orch.write_back, "record_delivery", Mock())

    assert orch._run_scope_locked(scope.id) == expected_release
    route = expected_route if adaptive else "jury"
    assert single.call_count == int(route in {"single", "single_then_jury"})
    assert panel.call_count == int(route != "single")
    db.refresh(task)
    review_runs = db.exec(select(AgentRun).where(AgentRun.task_id == task.id,
                                                 AgentRun.agent_type == "review")).all()
    assert sum(item.tokens_input for item in review_runs) == 10 * single.call_count + 80 * panel.call_count
    evidence = task.review_findings["verification"]
    assert evidence["candidate_sha"] == candidate
    assert evidence["review_route"] == route
    assert evidence["test_outcome"] == "passed"
    if expected_release:
        assert task.review_findings["verified_sha"] == candidate
        assert evidence["acceptance_evidence"]["test_node"] == node
    else:
        assert task.status == "blocked" and "verified_sha" not in task.review_findings
