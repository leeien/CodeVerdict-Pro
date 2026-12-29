"""Delivery-state safety gates.

These tests cover the boundaries that must remain true even when the model
responses and pipeline are otherwise mocked: an unverified or incomplete
delivery cannot become merged, and an interrupted run remains visible as blocked.
"""

import pytest
from app.core import tasks
from app.core.errors import CoreError
from app.models import Repo, ScopeSession, Task, TaskStatus
from app.services import orchestrator
from sqlmodel import Session


def _task(db: Session, *, status: str = TaskStatus.pr.value,
          qa: str = "VERDICT: PASS", review: str = "VERDICT: APPROVED",
          findings: dict | None = None) -> Task:
    repo = Repo(name="repo", org="org", git_url="https://example.com/org/repo.git")
    db.add(repo)
    db.commit()
    task = Task(key="T-1", repo_id=repo.id, title="change", status=status,
                branch="agent/scope-1", qa_summary=qa, review_summary=review,
                review_findings=findings or {})
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


def test_merge_requires_pr_lane_and_explicit_approval(db, monkeypatch):
    monkeypatch.setattr(tasks.settings, "demo_mode", True)
    task = _task(db, status=TaskStatus.scoped.value)
    with pytest.raises(CoreError):
        tasks.merge(db, task.id)

    task.status = TaskStatus.pr.value
    task.review_summary = "VERDICT: INCONCLUSIVE — reviewer unavailable"
    db.add(task)
    db.commit()
    with pytest.raises(CoreError):
        tasks.merge(db, task.id)


def test_merge_allows_an_explicitly_approved_demo_delivery(db, monkeypatch):
    monkeypatch.setattr(tasks.settings, "demo_mode", True)
    task = _task(db)
    out = tasks.merge(db, task.id)
    assert out["ok"] is True
    db.refresh(task)
    assert task.status == TaskStatus.done.value


def test_merge_checks_every_sibling_gate(db, monkeypatch):
    monkeypatch.setattr(tasks.settings, "demo_mode", True)
    task = _task(db)
    sibling = Task(key="T-2", repo_id=task.repo_id, session_id=None, title="other",
                   status=TaskStatus.pr.value, branch=task.branch,
                   qa_summary="VERDICT: INCONCLUSIVE", review_summary="VERDICT: APPROVED")
    # A shared branch makes this a delivery sibling even without a session only
    # when the session relationship exists; create it explicitly for the test.
    session = ScopeSession(repo_id=task.repo_id, title="scope", status="scoped")
    db.add(session)
    db.commit()
    task.session_id = session.id
    sibling.session_id = session.id
    db.add(task)
    db.add(sibling)
    db.commit()

    with pytest.raises(CoreError):
        tasks.merge(db, task.id)


def test_generic_task_update_cannot_skip_delivery_gates(db):
    task = _task(db, status=TaskStatus.scoped.value)

    with pytest.raises(CoreError):
        tasks.update(db, task.id, {"status": TaskStatus.done.value})

    db.refresh(task)
    assert task.status == TaskStatus.scoped.value


def test_interrupted_scope_is_persisted_as_blocked(db):
    repo = Repo(name="repo", org="org", git_url="https://example.com/org/repo.git")
    db.add(repo)
    db.commit()
    session = ScopeSession(repo_id=repo.id, title="scope", status="scoped")
    db.add(session)
    db.commit()
    task = Task(key="T-1", repo_id=repo.id, session_id=session.id, title="change",
                status=TaskStatus.in_dev.value, approved=True, current_agent="dev")
    db.add(task)
    db.commit()

    draft = Task(key="T-2", repo_id=repo.id, session_id=session.id, title="Draft", status="scoped")
    published = Task(key="T-3", repo_id=repo.id, session_id=session.id, title="Published", status="pr")
    db.add(draft)
    db.add(published)
    db.commit()

    orchestrator._mark_scope_blocked(session.id, "test interruption", task_ids=[task.id], revision=0)
    db.refresh(draft)
    db.refresh(published)
    assert draft.status == "scoped"
    assert published.status == "pr"
    db.refresh(task)
    db.refresh(session)
    assert task.status == TaskStatus.blocked.value
    assert task.current_agent is None
    assert "test interruption" in task.review_summary
    assert session.status == "failed"


class TestDevFailureStopsTheScope:
    """A Dev failure stopped the run only when it had ALSO written nothing:

        if res["error"] and not committed:   # stop

    An agent killed part-way through has usually written something — the live
    quota cutoff that prompted this ran 865s and 1.2M input tokens before it
    died, so `committed` was True and the `and` let the pipeline walk into QA
    to judge a half-finished change. The jury cannot tell a truncated edit set
    from a complete one by reading the diff."""

    def test_a_partial_commit_does_not_earn_a_qa_pass(self, monkeypatch):
        """The regression itself: errored Dev + files committed must still stop
        before QA."""
        from app.services import orchestrator

        assert orchestrator._should_stop_after_dev({"error": "session limit"}, committed=True)

    def test_an_errored_dev_that_wrote_nothing_still_stops(self):
        from app.services import orchestrator

        assert orchestrator._should_stop_after_dev({"error": "boom"}, committed=False)

    def test_a_clean_dev_run_proceeds(self):
        from app.services import orchestrator

        assert not orchestrator._should_stop_after_dev({"error": None}, committed=True)

    def test_a_successful_dev_that_changed_nothing_still_proceeds(self):
        """No error and no diff is a legitimate outcome (already-satisfied
        criteria); QA is what decides whether that is acceptable."""
        from app.services import orchestrator

        assert not orchestrator._should_stop_after_dev({"error": ""}, committed=False)


class TestTestOutcomeIsHonest:
    """`passed is None` covered three different situations that all printed
    "no suite/deps": no tests exist, the runner could not start, and the suite
    ran but timed out. On gitea the third is the common one — `go test ./...`
    compiles 3,024 files against a 600s limit — and calling it "no suite"
    invites the wrong conclusion, that there was nothing for QA to check."""

    def test_a_timeout_is_not_reported_as_a_missing_suite(self):
        from app.services import orchestrator

        out = orchestrator._test_outcome(
            None, "Could not run tests: Command '['go', 'test', './...']' "
                  "timed out after 600 seconds")
        assert "TIMED OUT" in out
        assert "no suite" not in out

    def test_a_genuinely_absent_suite_still_says_so(self):
        from app.services import orchestrator

        assert orchestrator._test_outcome(None, "No recognized test suite found.") \
            == "no suite/deps"

    def test_pass_and_fail_are_unchanged(self):
        from app.services import orchestrator

        assert orchestrator._test_outcome(True, "ok") == "passed"
        assert orchestrator._test_outcome(False, "--- FAIL: TestX") == "failures"

    def test_a_runner_that_could_not_start_is_distinguished(self):
        from app.services import orchestrator

        out = orchestrator._test_outcome(None, "Could not run tests: [Errno 2] no go")
        assert "could not run" in out and "no suite" not in out


@pytest.mark.parametrize(("qa", "review", "findings"), [
    ("**VERDICT:** PASS", "**VERDICT:** APPROVED", {}),
    ("VERDICT: CONCERNS", "VERDICT: APPROVED", {}),
    ("VERDICT: PASS — FAST PATH", "Model QA and Review skipped after deterministic acceptance verification.",
     {"fast_path": True, "verified_sha": "a" * 40, "base_sha": "b" * 40,
      "acceptance_test": "test_example.py::test_value"}),
])
def test_completion_uses_pipeline_acceptance_rules(db, monkeypatch, qa, review, findings):
    monkeypatch.setattr(tasks.settings, "demo_mode", True)
    task = _task(db, qa=qa, review=review, findings=findings)
    assert tasks.merge(db, task.id)["ok"] is True
    assert db.get(Task, task.id).status == "done"


def test_stale_manual_pr_and_merge_refuse_before_publishing(db, monkeypatch):
    from app.models import User

    monkeypatch.setattr(tasks.settings, "demo_mode", False)
    ticket = _task(db, findings={"verified_sha": "a" * 40})
    scope = ScopeSession(repo_id=ticket.repo_id, title="Updated scope", scope_revision=1)
    db.add(scope)
    db.flush()
    ticket.session_id = scope.id
    ticket.scope_revision = 0
    db.commit()

    def unexpected(*args, **kwargs):
        pytest.fail("Stale ticket reached Git publication")

    monkeypatch.setattr(tasks.git_ops, "push", unexpected)
    user = User(username="tester", password_hash="unused")
    with pytest.raises(CoreError, match="scope changed"):
        tasks.create_pr(db, ticket.id, user)
    with pytest.raises(CoreError, match="scope changed"):
        tasks.merge(db, ticket.id)


def test_scope_edit_refused_while_a_publication_holds_the_version(db, monkeypatch):
    from app.core import scope_state, scoping

    ticket = _task(db)
    scope = ScopeSession(repo_id=ticket.repo_id, title="Current scope")
    db.add(scope)
    db.commit()
    sid = scope.id

    def unexpected(*args, **kwargs):
        pytest.fail("PM started during scope publication")

    monkeypatch.setattr(scoping.pm_agent, "scope_turn", unexpected)
    with scope_state.publication(db, sid, 0), Session(orchestrator.engine) as other:
        with pytest.raises(CoreError, match="publication"):
            scoping.scope_turn(other, sid, "Change the requirements")
        with pytest.raises(CoreError, match="publication"), scope_state.publication(other, sid, 0):
            pytest.fail("A second publisher acquired the same scope")

    db.refresh(scope)
    assert scope.publishing_until == 0


def test_changes_cannot_open_unstarted_drafts(db):
    first = _task(db, status=TaskStatus.scoped.value)
    scope = ScopeSession(repo_id=first.repo_id, title="Draft scope")
    db.add(scope)
    db.flush()
    first.session_id = scope.id
    first.branch = None
    second = Task(key="T-2", repo_id=first.repo_id, session_id=scope.id,
                  title="Other draft", status=TaskStatus.scoped.value)
    db.add(second)
    db.commit()

    with pytest.raises(CoreError, match="approved"):
        tasks.request_changes(db, first.id, "Retry")

    db.refresh(first)
    db.refresh(second)
    assert not first.approved and not second.approved

    first.approved = True
    db.commit()
    with pytest.raises(CoreError, match="Run this ticket"):
        tasks.request_changes(db, first.id, "Retry")
    assert not second.approved


@pytest.mark.parametrize("branch", [None, "agent/scope-1"])
def test_changes_reopens_only_approved_tickets_in_the_attempted_batch(db, branch):
    ticket = _task(db, status=TaskStatus.blocked.value)
    scope = ScopeSession(repo_id=ticket.repo_id, title="Retry")
    db.add(scope)
    db.flush()
    ticket.session_id = scope.id
    ticket.approved = True
    ticket.branch = branch
    other = Task(key="T-2", repo_id=ticket.repo_id, session_id=scope.id, branch=branch,
                 title="Other draft", status=TaskStatus.scoped.value)
    db.add(other)
    db.commit()

    assert tasks.request_changes(db, ticket.id, "Retry")["tasks"] == [ticket.key]
    db.refresh(other)
    assert ticket.status == "scoped" and ticket.approved
    assert not other.approved


def test_interrupted_claim_can_be_recovered_without_disturbing_live_worker(db):
    from app.core import scope_state, scoping
    from app.models import AgentRun

    ticket = _task(db, status=TaskStatus.scoped.value)
    scope = ScopeSession(repo_id=ticket.repo_id, title="Retry scope")
    db.add(scope)
    db.flush()
    ticket.session_id = scope.id
    ticket.approved = True
    ticket.branch = None
    db.commit()
    sid, tid = scope.id, ticket.id

    with scope_state.run_lock(db, sid) as acquired:
        assert acquired
        assert orchestrator._claim_scope_run(sid)
        active = AgentRun(task_id=tid, agent_type="dev", status="running")
        db.add(active)
        db.commit()
        active_id = active.id
        with Session(orchestrator.engine) as other:
            assert scope_state.recover_interrupted(other, sid) == []
            assert other.get(Task, tid).status == "in_dev"

    assert tasks.request_changes(db, tid)["tasks"] == [ticket.key]
    db.refresh(ticket)
    assert ticket.status == "scoped"
    assert db.get(ScopeSession, sid).status == "scoped"
    active = db.get(AgentRun, active_id, populate_existing=True)
    assert active.status == "failed" and active.finished_at
    assert scoping.approved_subtasks(db, sid) == [ticket]


def test_request_changes_clears_scope_delivery_status(db):
    ticket = _task(db)
    scope = ScopeSession(repo_id=ticket.repo_id, title="Delivered scope", status="delivered")
    db.add(scope)
    db.flush()
    ticket.session_id = scope.id
    ticket.approved = True
    ticket.pr_url = "https://example.invalid/org/repo/pull/1"
    db.commit()

    tasks.request_changes(db, ticket.id, "Retry")

    db.refresh(scope)
    assert scope.status == "scoped"
    assert ticket.status == "scoped" and not ticket.pr_url


def test_recovery_does_not_make_newer_scope_retry_an_old_ticket(db):
    from app.core import scoping

    old = _task(db, status=TaskStatus.review.value)
    scope = ScopeSession(repo_id=old.repo_id, title="New scope", status="scoped", scope_revision=2)
    db.add(scope)
    db.flush()
    old.session_id = scope.id
    old.scope_revision = 1
    old.approved = True
    current = Task(key="T-2", repo_id=old.repo_id, session_id=scope.id, scope_revision=2,
                   title="Current ticket", status="scoped", approved=True)
    db.add(current)
    db.commit()

    scoping.check_interrupted_run(db, scope.id)

    assert old.status == "blocked"
    assert scope.status == "scoped"
    assert scoping.approved_subtasks(db, scope.id) == [current]

@pytest.mark.parametrize("action", ["run_then_retry", "retry", "already_open", "merge"])
def test_publication_can_resume_after_process_dies(db, monkeypatch, action):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from app.core import scoping
    from app.models import AgentRun, User

    sha = "a" * 40
    task = _task(db, findings={"verified_sha": sha})
    scope = ScopeSession(repo_id=task.repo_id, title="Interrupted publication", status="scoped")
    db.add(scope)
    db.flush()
    task.session_id = scope.id
    task.approved = True
    run = AgentRun(task_id=task.id, agent_type="pr", status="running")
    db.add(run)
    db.commit()
    tid, sid, rid = task.id, scope.id, run.id

    child = """
import os
import sys
from sqlmodel import Session
from app.core.scope_state import publication
from app.database import engine

with Session(engine) as db, publication(db, int(sys.argv[1]), 0):
    os._exit(7)
"""
    backend = Path(orchestrator.__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(backend))
    url = "https://example.invalid/org/repo/pull/42"
    if action in {"already_open", "merge"}:
        task.pr_url = url
        db.commit()
    result = subprocess.run([sys.executable, "-c", child, str(sid)], env=env, timeout=20)
    assert result.returncode == 7
    db.refresh(scope)
    assert scope.publishing_until > 0

    if action == "run_then_retry":
        with pytest.raises(CoreError, match=r"/pr T-1"):
            scoping.check_interrupted_run(db, sid)
        db.refresh(run)
        assert run.status == "failed" and run.finished_at
        db.refresh(task)
        assert task.status == "pr" and task.review_findings["verified_sha"] == sha
    elif action == "retry":
        # An unrelated edit can clear the stale lease before /pr sees it.
        from app.core import scope_state

        scope_state.guard_edit(db, sid, 0)
        db.commit()

    monkeypatch.setattr(tasks.settings, "demo_mode", False)
    monkeypatch.setattr(tasks.git_ops, "rev_parse", lambda *args: sha)
    monkeypatch.setattr(tasks.git_ops, "diff", lambda *args, **kwargs: "verified diff")
    monkeypatch.setattr(tasks.git_ops, "push", lambda *args, **kwargs: None)
    monkeypatch.setattr(tasks.git_ops, "gh_pr_create", lambda *args, **kwargs: url)
    user = User(username="tester", password_hash="unused")

    def unexpected_push(*args, **kwargs):
        pytest.fail("An already opened PR was pushed a second time")

    if action in {"already_open", "merge"}:
        monkeypatch.setattr(tasks.git_ops, "push", unexpected_push)
    if action == "merge":
        assert tasks.merge(db, tid)["tasks"] == ["T-1"]
    else:
        result = tasks.create_pr(db, tid, user)
        assert result["url"] == url and result["created"] == (action != "already_open")
    db.refresh(scope)
    db.refresh(task)
    db.refresh(run)
    assert scope.status == "delivered" and scope.publishing_until == 0
    assert task.review_findings["verified_sha"] == sha
    assert task.status == ("done" if action == "merge" else "pr")
    assert run.id == rid and run.finished_at
    assert run.status == ("completed" if action in {"already_open", "merge"} else "failed")


@pytest.mark.parametrize("legacy", [False, True])
def test_changes_reopens_the_full_interrupted_batch_before_branch_assignment(db, legacy):
    from app.core import scoping
    from app.models import utcnow

    first = _task(db, status=TaskStatus.scoped.value)
    scope = ScopeSession(repo_id=first.repo_id, title="Retry scope", status="scoped")
    db.add(scope)
    db.flush()
    first.session_id = scope.id
    first.approved = True
    first.branch = None
    second = Task(key="T-2", repo_id=first.repo_id, session_id=scope.id, title="Second",
                  status="scoped", approved=True)
    draft = Task(key="T-3", repo_id=first.repo_id, session_id=scope.id, title="Draft", status="scoped")
    unrelated = Task(key="T-4", repo_id=first.repo_id, session_id=scope.id, title="Other failed task",
                     status="blocked", approved=True)
    db.add_all([second, draft, unrelated])
    db.commit()
    sid, first_id, second_id = scope.id, first.id, second.id
    if legacy:
        interrupted_at = utcnow()
        for ticket in (first, second):
            ticket.status = "blocked"
            ticket.updated_at = interrupted_at
            ticket.review_summary = "Pipeline interrupted. Use /changes with the ticket key to retry."
        scope.status = "failed"
        db.commit()
    else:
        claimed = orchestrator._claim_scope_run(sid)
        assert claimed.task_ids == [first_id, second_id]
        with pytest.raises(CoreError, match=r"/changes T-1"):
            scoping.check_interrupted_run(db, sid)

    assert set(tasks.request_changes(db, second_id)["tasks"]) == {"T-1", "T-2"}
    assert [ticket.key for ticket in scoping.approved_subtasks(db, sid)] == ["T-1", "T-2"]
    db.refresh(draft)
    db.refresh(unrelated)
    assert not draft.approved and unrelated.status == "blocked"
