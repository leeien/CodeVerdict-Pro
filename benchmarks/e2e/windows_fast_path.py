"""Run a Rich benchmark with local search and a single Codex review."""

import argparse
import ast
import json
import os
import subprocess
import time
from pathlib import Path

from run import BASE, git, grade, snapshot, validate, worker

TASK = "windows"
PRODUCTION_CASES = {
    "windows": (
        "Fix Windows CRLF ANSI decoding",
        "Preserve text and ANSI styling when decoding Windows CRLF lines",
        "rich/ansi.py::AnsiDecoder",
        "from rich.text import Text",
    ),
    "hex": (
        "Support CSS three-digit hex colors",
        "Expand mixed-case #RGB in Color.parse and Style.parse and reject malformed hex",
        "rich/color.py::Color",
        "import pytest\nfrom rich.color import Color, ColorParseError\nfrom rich.style import Style",
    ),
    "width": (
        "Clamp negative measurement widths",
        "Clamp Measurement.with_maximum negative widths to zero while preserving existing behavior",
        "rich/measure.py::Measurement",
        "from rich.measure import Measurement",
    ),
}


def execute(origin, request):
    from app.config import settings
    from app.services import agent_backends, delivery_verdicts, git_ops, search

    if settings.openai_api_key:
        raise RuntimeError("This comparison requires the previous Codex account-default route")
    start = time.monotonic()
    deadline = start + settings.pipeline_budget_seconds
    folder = Path.cwd()
    row = {
        "arm": "fast-path",
        "task": TASK,
        "stage": "locate",
        "approved": False,
        "resolved": False,
        "base_sha": BASE,
        "stage_seconds": {},
    }

    def finish(stage, since):
        row["stage_seconds"][stage] = round(time.monotonic() - since, 3)

    def budget(reserve=0):
        return max(0, int(deadline - time.monotonic()) - reserve)

    def event(level, message):
        print(level, message, flush=True)

    checkout = Path(git_ops.ensure_clone(str(origin)))
    if git_ops.rev_parse(str(checkout)) != BASE:
        raise RuntimeError("Unexpected Rich base commit")
    git(checkout, "switch", "-c", "benchmark/windows-crlf")
    files = search.definitions(str(checkout), "AnsiDecoder", hint_path="rich/ansi.py")
    if not files:
        raise RuntimeError("AnsiDecoder could not be located")
    finish("locate", start)
    row["located_files"] = files

    since = time.monotonic()
    row["stage"] = "dev"
    remaining = budget(reserve=180)
    if not remaining:
        return row
    dev = agent_backends.run(
        "codex",
        str(checkout),
        f"{request}\n\nLocal symbol search found AnsiDecoder in {', '.join(files)}. "
        "Inspect that path and the existing ANSI tests. Make a focused change and run targeted tests.",
        event,
        timeout=remaining,
    )
    finish("dev", since)
    if dev["error"]:
        row["error"] = dev["error"]
        return row
    if not git_ops.add_commit(str(checkout), "Fix Windows CRLF ANSI decoding"):
        row["error"] = "No candidate commit produced"
        return row
    candidate = git_ops.rev_parse(str(checkout))
    row["candidate_sha"] = candidate

    since = time.monotonic()
    row["stage"] = "test"
    patch = folder / "candidate.diff"
    patch.write_bytes(git(checkout, "diff", "--binary", BASE, candidate))
    row.update(grade(folder.parents[1] / "base", folder, [TASK], patch))
    finish("test", since)
    if not row["correct"]:
        return row

    since = time.monotonic()
    row["stage"] = "review"
    remaining = budget(reserve=10)
    if not remaining:
        return row
    review = agent_backends.chat(
        "codex",
        "Independently review the supplied patch against the original request. Check behavior, "
        "regressions, and the assertions. The acceptance outcome is evidence. Report concrete "
        "blocking issues only. End with exactly one explicit line: VERDICT: APPROVED, "
        "VERDICT: CHANGES REQUESTED, or VERDICT: INCONCLUSIVE.",
        f"Request:\n{request}\n\nIndependent acceptance passed, with "
        f"{row['public_passed']} original tests passing and no new failures.\n\n"
        f"Diff:\n{patch.read_text(encoding='utf8', errors='replace')}",
        timeout=remaining,
    )
    finish("review", since)
    row["review_verdict"] = delivery_verdicts.review_verdict(review["text"])
    (folder / "review.txt").write_text(review["text"], encoding="utf8")
    if review["error"]:
        row["error"] = review["error"]
        return row
    if row["review_verdict"] != "APPROVED":
        return row

    since = time.monotonic()
    row["stage"] = "delivery"
    if git_ops.rev_parse(str(checkout)) != candidate or not git_ops.is_clean_worktree(
        str(checkout)
    ):
        row["error"] = "Candidate changed after independent verification"
        return row
    row.update(
        approved=True,
        resolved=True,
        verified_sha=candidate,
        branch="benchmark/windows-crlf",
        stage="complete",
    )
    finish("delivery", since)
    return row


def execute_production(origin, request, task_name=TASK):
    """Supply a reviewed benchmark ticket, then run the real CLI delivery path."""
    from app.cli import main as cli
    from app.cli.context import Context
    from app.config import settings
    from app.core import tasks
    from app.database import engine, init_db
    from app.models import AgentRun, Repo, ScopeSession, Task
    from sqlmodel import Session, select

    if settings.openai_api_key:
        raise RuntimeError("This comparison requires the previous Codex account-default route")
    title, behavior, symbol, _ = PRODUCTION_CASES[task_name]
    criterion = f"{behavior} in `{symbol}`. Pass `test_{task_name}.py::test_{task_name}`."
    init_db()
    with Session(engine) as db:
        repo = Repo(name="Rich", org="Textualize", git_url=origin.as_posix(), kb_status="ready")
        db.add(repo)
        db.flush()
        scope = ScopeSession(
            repo_id=repo.id,
            title=title,
            locked_request=request,
            requirement_summary=criterion,
            acceptance_criteria=[criterion],
            status="scoped",
        )
        db.add(scope)
        db.flush()
        task = Task(
            key="R-1",
            repo_id=repo.id,
            session_id=scope.id,
            scope_revision=0,
            title=scope.title,
            description=request,
            acceptance_criteria=[criterion],
            status="scoped",
        )
        db.add(task)
        db.commit()
        task = tasks.approve(db, task.id)
        task_id = task.id
        context = Context()
        context.select_repo(repo)
        context.select_scope(scope)

    code = cli(["run"])
    with Session(engine) as db:
        task = db.get(Task, task_id)
        scope = db.get(ScopeSession, task.session_id)
        findings = task.review_findings or {}
        evidence = findings.get("verification", {})
        runs = db.exec(select(AgentRun).where(AgentRun.task_id == task.id)).all()
        candidate = findings.get("verified_sha")
        branch = task.branch
        summary = task.review_summary
        stage = task.status
        delivered = code == 0 and scope.status == "delivered"
        timings = [
            {"stage": run.agent_type, "seconds": (run.duration_ms or 0) / 1000, "model": run.model}
            for run in runs
        ]

    row = {
        "arm": "production-fast-path",
        "task": task_name,
        "task_status": stage,
        "delivered": delivered,
        "resolved": False,
        "verified_sha": candidate,
        "branch": branch,
        "verification": evidence,
        "runs": timings,
        "review_summary": summary,
    }
    if delivered and candidate:
        folder = Path.cwd()
        source = folder / "repos" / origin.name
        patch = folder / "candidate.diff"
        patch.write_bytes(git(source, "diff", "--binary", BASE, candidate))
        row.update(grade(folder.parents[1] / "base", folder, [task_name], patch))
        row["resolved"] = (
            row["correct"]
            and evidence.get("base_sha") == BASE
            and evidence.get("review_route") == "fast_path_single"
            and evidence.get("localization") == "local_symbol"
            and evidence.get("review_verdict") == "APPROVED"
            and any(
                run["stage"] == "dev" and run["model"] == "codex account-default" for run in timings
            )
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Local public Rich checkout")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--task", choices=PRODUCTION_CASES, default=TASK)
    parser.add_argument(
        "--production",
        action="store_true",
        help="Use an approved ticket and the real CodeVerdict run command",
    )
    args = parser.parse_args()
    if args.timeout <= 180:
        parser.error("Allow more than 180 seconds for development and verification")
    if args.task != TASK and not args.production:
        parser.error("The new Rich cases require --production")
    task_name = args.task
    args.provider = "codex"
    args.model = "account-default"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot(args.repo.resolve(), out)
    baseline = validate(out / "base", out, [task_name])
    origin = out / "rich"
    git(out, "clone", "--no-local", "--no-checkout", str(args.repo.resolve()), str(origin))
    git(origin, "checkout", "-B", "main", BASE)

    arm = "production-fast-path" if args.production else "fast-path"
    folder = out / task_name / arm
    folder.mkdir(parents=True)
    os.environ["PYTHONUNBUFFERED"] = "1"
    if args.production:
        acceptance = out / "approved-tests"
        acceptance.mkdir()
        source = Path(__file__).with_name("acceptance.py").read_text(encoding="utf8")
        test = next(
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name == f"test_{task_name}"
        )
        (acceptance / f"test_{task_name}.py").write_text(
            PRODUCTION_CASES[task_name][3] + "\n\n" + ast.get_source_segment(source, test) + "\n",
            encoding="utf8",
        )
        os.environ.update(
            FAST_PATH_ENABLED="true",
            FAST_PATH_ACCEPTANCE_DIR=str(acceptance),
            REVIEW_PROVIDER="codex",
            REVIEW_MODEL="account-default",
            JURY_ENABLED="false",
            GRAPH_ENABLED="false",
            KB_WRITE_BACK="false",
            UV_OFFLINE="1",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
    print(f"Starting {task_name} fast path", flush=True)
    start = time.monotonic()
    try:
        result = worker(folder, arm, origin, task_name, args)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        result = {"resolved": False, "error": str(exc)}
    elapsed = round(time.monotonic() - start, 3)
    result.update(
        seconds=elapsed,
        goal_seconds=1200,
        timeout_seconds=args.timeout,
        met_20_minute_goal=result["resolved"] and elapsed <= 1200,
        provider=args.provider,
        requested_model=args.model,
        baseline=baseline,
    )
    (out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2), flush=True)
    return int(not result["resolved"])


if __name__ == "__main__":
    raise SystemExit(main())
