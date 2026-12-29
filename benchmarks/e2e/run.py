"""Compare a direct coding agent and CodeVerdict against independent Rich tests."""

import argparse
import json
import os
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from cases import ARCHIVE, BASE, DATA, TASKS, request

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable
CHECKLIST_SCENARIOS = ("inline", "continuation", "reference")
CHECKLIST_FIXTURES = {
    "same-line-only": (True, False, False),
    "continuation-fix": (True, True, False),
    "verified-fix": (True, True, True),
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], timeout=90)


def snapshot(repo, out):
    archive = out / "base.zip"
    git(repo, "archive", "--format=zip", "-o", str(archive), BASE)
    with zipfile.ZipFile(archive) as source:
        source.extractall(out / "base")


def grade(base, folder, tasks, patch=None):
    """Rebuild from the pinned tree, restoring the original tests and configuration."""
    root = folder / "judge"
    shutil.copytree(base, root)
    if patch:
        git(root, "init", "-q")
        git(root, "apply", "--include=rich/*", "--whitespace=nowarn", str(patch))
    shutil.copyfile(HERE / "acceptance.py", root / "acceptance.py")
    selectors = [f"acceptance.py::test_{t}" for t in tasks]
    report = folder / "pytest.xml"
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="", PYTHONUTF8="1")
    env.pop("PYTHONPATH", None)
    with (folder / "pytest.log").open("wb") as log:
        code = subprocess.call(
            [
                PYTHON,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                f"--junitxml={report}",
                "tests",
                *selectors,
            ],
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
    if code not in (0, 1) or not report.exists():
        raise RuntimeError(f"pytest infrastructure error, see {folder / 'pytest.log'}")
    checks = {}
    checklist = {}
    failures = []
    passed = []
    for item in ElementTree.parse(report).iter("testcase"):
        name = item.get("name")
        if item.find("error") is not None:
            raise RuntimeError(f"pytest setup error in {name}")
        failed = item.find("failure") is not None
        if item.get("classname") == "acceptance":
            if item.find("skipped") is None:
                test_name, _, scenario = name.removeprefix("test_").partition("[")
                if test_name == "checklist":
                    failure = item.find("failure")
                    if failure is not None and not failure.get("message", "").startswith(
                        "Failed: Checklist rendering mismatch:"
                    ):
                        raise RuntimeError(
                            f"Unexpected Checklist test failure in {name}. See {folder / 'pytest.log'}"
                        )
                    checklist[scenario.removesuffix("]")] = not failed
                else:
                    checks[test_name] = not failed
        elif item.find("skipped") is None:
            target = failures if failed else passed
            target.append(f"{item.get('classname')}::{name}")
    if "checklist" in tasks:
        if set(checklist) != set(CHECKLIST_SCENARIOS):
            raise RuntimeError("Incomplete Checklist scenario execution")
        checks["checklist"] = all(checklist.values())
    acceptance = {"checks": checks}
    if checklist:
        acceptance["checklist_scenarios"] = checklist
    if set(checks) != set(tasks) or not passed:
        raise RuntimeError("Incomplete test execution")
    if patch is None:
        (folder / "passed.json").write_text(json.dumps(passed), encoding="utf8")
        return {**acceptance, "baseline_failures": failures, "public_passed": len(passed)}
    prior = json.loads((base.parent / "passed.json").read_text(encoding="utf8"))
    validation = json.loads((base.parent / "validation.json").read_text(encoding="utf8"))
    regressions = (set(failures) - set(validation["baseline_failures"])) | (
        set(prior) - set(passed)
    )
    has_tests = any(
        line.startswith("+++ b/tests/") and line.endswith(".py")
        for line in patch.read_text(encoding="utf8", errors="replace").splitlines()
    )
    return {
        **acceptance,
        "regressions": sorted(regressions),
        "public_passed": len(passed),
        "test_file_changed": has_tests,
        "correct": all(checks.values()) and not regressions and has_tests,
    }


def validate(base, out, tasks):
    result = grade(base, out, tasks)
    if any(result["checks"].values()):
        raise RuntimeError(f"Expected red hidden tests: {result}")
    (out / "validation.json").write_text(json.dumps(result), encoding="utf8")
    print("Base validated", result, flush=True)
    return result


def replay(base, out, tasks):
    results = {}
    for task, letter in ARCHIVE.items():
        if task not in tasks:
            continue
        for arm, name in [
            ("direct", f"exp3-baseline-{letter}.diff"),
            ("pipeline", f"exp3-pipeline-{letter}-fileinject.diff"),
        ]:
            result = grade(base, out / task / arm, [task], DATA / name)
            print(task, arm, result, flush=True)
            results[f"{task}/{arm}"] = result
    return results


def replay_checklist(base, out):
    """Check that each fixed patch passes and fails the intended scenarios."""
    results = {}
    for name, states in CHECKLIST_FIXTURES.items():
        expected = dict(zip(CHECKLIST_SCENARIOS, states, strict=True))
        patch = HERE / "fixtures" / "checklist" / f"{name}.diff"
        result = grade(base, out / name, ["checklist"], patch)
        result["expected_scenarios"] = expected
        result["matches_expected"] = (
            result["checklist_scenarios"] == expected
            and not result["regressions"]
            and result["test_file_changed"]
        )
        print(name, result, flush=True)
        results[name] = result
    return results


def worker(folder, arm, origin, task, args):
    env = dict(
        os.environ,
        DATABASE_URL=f"sqlite:///{(folder / 'run.db').as_posix()}",
        KNOWLEDGE_DIR=str(folder / "kb"),
        QDRANT_PATH=str(folder / "vectors"),
        REPOS_DIR=str(folder / "repos"),
        DEMO_MODE="true",
        OPEN_REAL_PR="false",
        JIRA_BASE_URL="",
        JIRA_API_TOKEN="",
        JIRA_PROJECT_KEY="",
        JIRA_EMAIL="",
        ADMIN_PASSWORD=secrets.token_urlsafe(32),
        DEV_PROVIDER=args.provider,
        DEV_MODEL=args.model,
        PYTHONUTF8="1",
        PIPELINE_BUDGET_SECONDS=str(args.timeout),
        QA_PYTEST_BASELINE_PATH="",
        PYTHONDONTWRITEBYTECODE="1",
    )
    command = [PYTHON, str(HERE / "worker.py"), arm, str(origin), request(task)]
    if arm == "production-fast-path":
        command.append(task)
    with (folder / "worker.log").open("wb") as log:
        proc = subprocess.Popen(
            command,
            cwd=folder,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
        )
        try:
            code = proc.wait(timeout=args.timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], check=False)
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
    if code:
        raise RuntimeError(f"Worker exited {code}, see worker.log")
    return json.loads((folder / "result.json").read_text(encoding="utf8"))


def attempt(out, task, arm, args):
    folder = out / task / arm
    folder.mkdir(parents=True)
    row = {"task": task, "arm": arm, "resolved": False, "cost_usd": None, "accepted_bad": None}
    start = time.monotonic()
    try:
        row.update(worker(folder, arm, out / "rich", task, args))
        row["seconds"] = round(time.monotonic() - start, 3)
        if row.get("fallback") or not (row["approved"] or row.get("rejected")):
            return row
        repo = folder / "repos" / "rich"
        if arm == "pipeline":
            tip = row["candidate_sha"]
            if row["base_sha"] != BASE or not tip:
                raise RuntimeError("Missing candidate or mismatched base")
            if row["approved"] and tip != row["verified_sha"]:
                raise RuntimeError("Candidate differs from verified commit")
        else:
            git(repo, "add", "-A")
            tip = git(repo, "write-tree").decode().strip()
        patch = folder / "candidate.diff"
        patch.write_bytes(git(repo, "diff", "--binary", BASE, tip))
        if not patch.stat().st_size:
            row["stage"] = "no_changes"
            return row
        result = grade(out / "base", folder, [task], patch)
        row.update(result)
        row["resolved"] = row["approved"] and row["correct"]
        if arm == "pipeline":
            row["accepted_bad"] = row["approved"] and not row["correct"]
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        row["error"] = str(exc)
    finally:
        row.setdefault("seconds", round(time.monotonic() - start, 3))
    return row


def summarize(rows):
    solved = sum(row["resolved"] for row in rows)
    judged = [row for row in rows if row["accepted_bad"] is not None]
    bad = sum(not row["correct"] for row in judged)
    false_accepts = sum(row["accepted_bad"] for row in judged)
    costs = [row["cost_usd"] for row in rows]
    return {
        "attempts": len(rows),
        "resolved": solved,
        "resolve_rate": solved / len(rows),
        "graded_decisions": len(judged),
        "bad_candidates": bad,
        "false_accepts": false_accepts,
        "false_acceptance_rate": false_accepts / bad if bad else None,
        "cost_per_resolve_usd": sum(costs) / solved if solved and None not in costs else None,
        "median_seconds": statistics.median(row["seconds"] for row in rows),
        "errors": sum("error" in row for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "checklist-regression", "live"])
    parser.add_argument(
        "--repo", type=Path, default=Path.home() / ".codeverdict/workspace/Textualize__rich"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory outside the repository"
    )
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--provider", choices=["codex", "claude-cli"], default="codex")
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("Use a positive timeout")
    if args.mode == "live" and not args.model:
        parser.error("Specify --model for live runs")
    if args.provider == "claude-cli" and args.model not in (None, "sonnet", "opus", "haiku"):
        parser.error("Claude requires sonnet, opus or haiku")
    if args.mode == "checklist-regression" and any(task != "checklist" for task in args.task or []):
        parser.error("checklist-regression only supports the checklist task")
    tasks = (
        ["checklist"]
        if args.mode == "checklist-regression"
        else list(dict.fromkeys(args.task or TASKS))
    )
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot(args.repo.resolve(), out)
    base = out / "base"
    report = {"mode": args.mode, "base": BASE, "validation": validate(base, out, tasks)}
    path = out / "report.json"
    if args.mode == "checklist-regression":
        report["checklist_replay"] = replay_checklist(base, out)
        path.write_text(json.dumps(report, indent=2), encoding="utf8")
        return int(any(not r["matches_expected"] for r in report["checklist_replay"].values()))
    if args.mode == "check":
        report["historical_replay"] = replay(base, out, tasks)
        path.write_text(json.dumps(report, indent=2), encoding="utf8")
        return int(any(not r["correct"] for r in report["historical_replay"].values()))
    origin = out / "rich"
    git(out, "clone", "--no-local", "--no-checkout", str(args.repo.resolve()), str(origin))
    git(origin, "checkout", "-B", "main", BASE)
    report.update(
        provider=args.provider,
        requested_model=args.model,
        timeout=args.timeout,
        rows=[],
        summary={},
    )
    for task in tasks:
        for arm in ["direct", "pipeline"]:
            print(task, arm, flush=True)
            row = attempt(out, task, arm, args)
            report["rows"].append(row)
            summary = summarize([r for r in report["rows"] if r["arm"] == arm])
            report["summary"][arm] = summary
            path.write_text(json.dumps(report, indent=2), encoding="utf8")
            print(summary, flush=True)
    return int(
        any(
            "error" in row or row.get("fallback") or row["stage"] != "complete"
            for row in report["rows"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
