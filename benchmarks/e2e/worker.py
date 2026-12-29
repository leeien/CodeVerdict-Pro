"""One fresh process per arm. The caller supplies an isolated database and workspace."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.cli import main
from app.config import settings
from app.database import engine
from app.models import AgentRun, Repo, ScopeSession, Task
from app.services import agent_backends, git_ops, orchestrator, providers
from sqlmodel import Session, select


def pipeline(origin, request):
    commands = [
        ["ingest", origin.as_posix(), "--wait"],
        ["scope", request],
        ["draft", "--json"],
        ["approve", "all"],
        ["run"],
    ]
    for args in commands:
        if main(args):
            break
    else:
        args = ["complete"]
    with Session(engine) as db:
        repo = db.exec(select(Repo)).one()
        scope = db.exec(select(ScopeSession)).first()
        runs = db.exec(select(AgentRun)).all()
        tickets = db.exec(select(Task)).all()
        findings = (tickets[0].review_findings or {}) if tickets else {}
        evidence = findings.get("verification", {})
        labels = [run.model for run in runs if run.agent_type == "dev"]
        expected = orchestrator._agent_label(settings.dev_provider, settings.dev_model)
        complete = args[0] == "complete" and scope and scope.status == "delivered"
        cost = repo.kb_cost_usd + sum(run.cost_usd for run in runs)
        if scope:
            cost += scope.pm_cost_usd
        unknown = any(run.usage_unknown for run in runs) or not scope or not scope.pm_cost_usd
        return {
            "stage": args[0],
            "approved": bool(complete and findings.get("verified_sha")),
            "verified_sha": findings.get("verified_sha"),
            "candidate_sha": evidence.get("candidate_sha"),
            "base_sha": evidence.get("base_sha"),
            "rejected": not complete
            and (
                evidence.get("review_verdict") == "CHANGES REQUESTED"
                or evidence.get("qa_verdict") == "FAIL"
            ),
            "route": evidence.get("review_route"),
            "models": labels,
            "fallback": any(label != expected for label in labels),
            "cost_usd": None if unknown or not labels else cost,
            "stages": {
                name: [providers.stage_provider(name), providers.stage_model(name)]
                for name in ("pm", "planner", "qa", "review")
            },
        }


def direct(origin, request):
    path = git_ops.ensure_clone(str(origin))
    backend = providers.agent_backend(settings.dev_provider)
    result = agent_backends.run(
        backend,
        path,
        request,
        lambda level, msg: print(level, msg),
        model=settings.dev_model,
        timeout=settings.pipeline_budget_seconds,
    )
    return {
        "stage": "dev_error" if result["error"] else "complete",
        "approved": not result["error"],
        "cost_usd": result["cost"],
        "models": [orchestrator._agent_label(settings.dev_provider, settings.dev_model)],
    }


if __name__ == "__main__":
    arm, source, prompt, *options = sys.argv[1:]
    if not settings.demo_mode or settings.open_real_pr or settings.jira_base_url:
        raise RuntimeError("Evaluation requires offline publication settings")
    if arm == "fast-path":
        from windows_fast_path import execute
    elif arm == "production-fast-path":
        from windows_fast_path import execute_production as execute
    else:
        execute = {"pipeline": pipeline, "direct": direct}[arm]
    result = execute(Path(source), prompt, *options)
    Path("result.json").write_text(json.dumps(result), encoding="utf8")
