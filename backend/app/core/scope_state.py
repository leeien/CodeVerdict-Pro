"""Serialize scope changes with the publication decision for the same revision."""

import errno
import os
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import gettempdir
from time import time
from uuid import uuid4

from sqlalchemy import func, update
from sqlmodel import Session, select

from ..models import AgentRun, AgentType, RunStatus, ScopeSession, Task, TaskStatus, utcnow
from .errors import conflict

# Fallback bound for deployments where the database coordinates separate hosts.
_PUBLISH_LEASE_SECONDS = 3600
_INTERRUPTED = "Pipeline interrupted. Use /changes with the ticket key to retry."


def ready_tasks(db: Session, scope: ScopeSession) -> list[Task]:
    return list(db.exec(select(Task).where(
        Task.session_id == scope.id,
        Task.approved.is_(True),
        func.coalesce(Task.scope_revision, 0) == scope.scope_revision,
        Task.status.in_((TaskStatus.scoped.value, TaskStatus.backlog.value, TaskStatus.no_changes.value)),
    ).order_by(Task.key)).all())


def require_current_ticket(db: Session, ticket: Task) -> ScopeSession | None:
    if ticket.session_id is None:
        return None
    scope = db.get(ScopeSession, ticket.session_id, populate_existing=True)
    if scope is None or (ticket.scope_revision or 0) != scope.scope_revision:
        raise conflict("The scope changed after this ticket was drafted. Draft a new ticket.")
    return scope


def _publication_lock(db: Session, session_id: int):
    if db.get_bind().url.get_backend_name() == "sqlite":
        return _scope_lock(db, session_id, purpose="publication")
    return nullcontext(True)


def _claim_publication_row(db: Session, session_id: int, revision: int, expires: float) -> bool:
    statement = update(ScopeSession).where(
        ScopeSession.id == session_id, ScopeSession.scope_revision == revision,
    )
    # A SQLite caller holding the OS lock owns publication, even if a previous
    # process left a lease in the row. Other databases still arbitrate by lease.
    if db.get_bind().url.get_backend_name() != "sqlite":
        statement = statement.where(ScopeSession.publishing_until <= time())
    result = db.execute(statement.values(publishing_until=expires).execution_options(synchronize_session=False))
    return result.rowcount == 1


def guard_edit(db: Session, session_id: int, revision: int) -> None:
    """Claim the scope row for this short transaction, keeping its revision intact."""
    with _publication_lock(db, session_id) as acquired:
        if not acquired or not _claim_publication_row(db, session_id, revision, expires=0):
            db.rollback()
            raise conflict("The scope changed or publication is in progress. Try again on the current scope.")


@contextmanager
def publication(db: Session, session_id: int, revision: int):
    """Protect external publication without holding a database write transaction."""
    with _publication_lock(db, session_id) as acquired:
        expires = time() + _PUBLISH_LEASE_SECONDS
        if not acquired or not _claim_publication_row(db, session_id, revision, expires):
            db.rollback()
            raise conflict("The scope changed or publication is already in progress.")
        db.commit()
        try:
            yield
        finally:
            db.rollback()
            db.execute(update(ScopeSession).where(
                ScopeSession.id == session_id, ScopeSession.publishing_until == expires,
            ).values(publishing_until=0).execution_options(synchronize_session=False))
            db.commit()


def run_lock(db: Session, session_id: int):
    return _scope_lock(db, session_id)


@contextmanager
def _scope_lock(db: Session, session_id: int, *, purpose: str = "run"):
    """Hold a local OS lock for a Scope. The OS releases it if the worker dies."""
    bind = db.get_bind()
    url = bind.url
    if url.get_backend_name() == "sqlite" and url.database not in (None, "", ":memory:"):
        database = Path(url.database).resolve()
        directory = database.parent / ".codeverdict-runs"
        identity = os.path.normcase(str(database))
    else:
        directory = Path(gettempdir()) / "codeverdict-runs"
        identity = f"{os.getpid()}:{id(bind)}" if url.get_backend_name() == "sqlite" else str(url)
    directory.mkdir(parents=True, exist_ok=True)
    lock_id = f"{identity}:{session_id}"
    if purpose != "run":
        lock_id = f"{lock_id}:{purpose}"
    key = sha256(lock_id.encode()).hexdigest()
    with (directory / f"{key}.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            yield False
            return
        # Closing the file releases the lock. Keep its path stable for waiters.
        yield True


def interrupted_batch(db: Session, task: Task) -> list[Task]:
    """Find the claimed tickets even if the run died before recording a branch."""
    if task.session_id is None or task.status != TaskStatus.blocked.value:
        return []
    batch = (task.review_findings or {}).get("interrupted_batch")
    if not batch and task.review_summary != _INTERRUPTED:
        return []
    siblings = db.exec(select(Task).where(
        Task.session_id == task.session_id,
        Task.approved.is_(True),
        Task.status == TaskStatus.blocked.value,
        func.coalesce(Task.scope_revision, 0) == (task.scope_revision or 0),
    ).order_by(Task.key).execution_options(populate_existing=True)).all()
    if batch:
        return [sibling for sibling in siblings
                if (sibling.review_findings or {}).get("interrupted_batch") == batch]
    # Older recoveries used a shared timestamp and message for the entire batch.
    return [sibling for sibling in siblings if sibling.review_summary == _INTERRUPTED
            and sibling.updated_at == task.updated_at
            and not (sibling.review_findings or {}).get("interrupted_batch")]


_ACTIVE_RUN_STATES = (RunStatus.queued.value, RunStatus.running.value)


def _interrupted_publication_tickets(db: Session, scope: ScopeSession) -> list[Task]:
    if scope.status not in ("scoped", "failed"):
        return []
    query = select(Task).where(
        Task.session_id == scope.id,
        Task.approved.is_(True),
        Task.status == TaskStatus.pr.value,
        func.coalesce(Task.scope_revision, 0) == scope.scope_revision,
    )
    if not scope.publishing_until:
        # Another guarded edit may have cleared the lease before recovery.
        unfinished = select(AgentRun.id).where(
            AgentRun.task_id == Task.id,
            AgentRun.agent_type == AgentType.pr.value,
            AgentRun.status.in_(_ACTIVE_RUN_STATES),
        ).exists()
        query = query.where(unfinished)
    tickets = db.exec(query.order_by(Task.key).execution_options(populate_existing=True)).all()
    return [task for task in tickets if (task.review_findings or {}).get("verified_sha")]


def recover_interrupted(db: Session, session_id: int) -> list[Task]:
    """Record abandoned work while holding the same lock as the worker."""
    # The CLI's SQLite database and local worker share the same lock directory.
    if db.get_bind().url.get_backend_name() != "sqlite":
        return []
    with run_lock(db, session_id) as acquired:
        if not acquired:
            return []
        scope = db.get(ScopeSession, session_id, populate_existing=True)
        if scope is None:
            return []
        tasks = list(db.exec(select(Task).where(
            Task.session_id == session_id,
            Task.status.in_((TaskStatus.in_dev.value, TaskStatus.qa.value, TaskStatus.review.value)),
        ).order_by(Task.key).execution_options(populate_existing=True)).all())
        current = [task for task in tasks if (task.scope_revision or 0) == scope.scope_revision]
        publishing = _interrupted_publication_tickets(db, scope)
        if not tasks and not publishing:
            return []
        guard_edit(db, session_id, scope.scope_revision)
        now = utcnow()
        if publishing:
            scope.status = "delivered" if all(task.pr_url for task in publishing) else "failed"
        if current:
            scope.status = "failed"
            batch = uuid4().hex
            for task in current:
                task.review_findings = {**(task.review_findings or {}), "interrupted_batch": batch}
        for task in tasks:
            task.status = TaskStatus.blocked.value
            task.current_agent = None
            task.review_summary = _INTERRUPTED
            task.updated_at = now
        publishing_by_id = {task.id: task for task in publishing}
        runs = db.exec(select(AgentRun).where(
            AgentRun.task_id.in_([*(task.id for task in tasks), *publishing_by_id]),
            AgentRun.status.in_(_ACTIVE_RUN_STATES),
        )).all()
        for run in runs:
            run.finished_at = now
            ticket = publishing_by_id.get(run.task_id)
            if ticket is not None and run.agent_type == AgentType.pr.value and ticket.pr_url:
                run.status = RunStatus.completed.value
                run.error = None
            else:
                run.status = RunStatus.failed.value
                run.error = ("Publication interrupted. The verified commit is still available."
                             if ticket is not None else _INTERRUPTED)
        interrupted = current or [task for task in publishing if not task.pr_url]
        db.commit()
        return interrupted
