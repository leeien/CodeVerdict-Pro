"""Recheck Python changes against the base commit's tests, outside the Dev checkout."""

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import fast_path, git_ops, lang, llm


class Incomplete(RuntimeError):
    """The repository could not be verified. Never infer success from empty results."""


# Use pytest's node IDs directly, including parameter IDs and setup/teardown failures.
_RUN = """
import json, pathlib, sys, pytest
report = pathlib.Path(sys.argv[1])
results = {}
class Recorder:
    def pytest_runtest_logreport(self, report):
        key = report.nodeid
        if report.failed:
            results[key] = ['failed', str(report.longrepr)[-1800:]]
        elif report.skipped and key not in results:
            results[key] = ['skipped', str(report.longrepr)[-500:]]
        elif report.when == 'call' and key not in results:
            results[key] = ['passed', '']
code = pytest.main(sys.argv[2:], plugins=[Recorder()])
report.write_text(json.dumps(results), encoding='utf8')
sys.exit(code)
"""


def _source(name: str) -> bool:
    p = Path(name.lower())
    return (
        p.suffix in {".py", ".pyi", ".pyx"}
        and p.name not in {"conftest.py", "setup.py", "sitecustomize.py", "usercustomize.py"}
        and not lang.is_test_file(p.as_posix())
        and not set(p.parts[:-1]).intersection(
            {"fixtures", "docs", "examples", "benchmarks", "tests", "test", "__tests__"}
        )
        and not any(part.startswith(".") for part in p.parts)
    )


@dataclass
class Snapshot:
    passed: set[str]
    failures: dict[str, str]
    files: list[str]
    acceptance: dict[str, str]
    test_files: set[str] = field(default_factory=set)


def needs_environment(path: str) -> bool:
    """Choose before Dev starts. A new .agent-venv in the working tree cannot change the runner."""
    return git_ops.existing_pytest_python(path) != sys.executable


def _snapshot(path, base, candidate, contracts, deadline, isolated_env, test_files):
    with tempfile.TemporaryDirectory(prefix="cv-frozen-") as temp:
        root = Path(temp) / "repo"
        env = dict(
            os.environ,
            GIT_NO_REPLACE_OBJECTS="1",
            GIT_LITERAL_PATHSPECS="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUTF8="1",
        )
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            env.pop(key, None)

        def call(cmd, cwd, limit):
            timeout = llm.remaining_timeout(deadline, limit)
            if not timeout:
                raise Incomplete("Frozen pytest deadline exhausted")
            return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, timeout=timeout)

        def git(*args, cwd=root):
            proc = call(["git", *args], cwd, 60)
            if proc.returncode:
                raise Incomplete(proc.stderr.decode(errors="replace")[-800:])
            return proc.stdout

        git(
            "clone",
            "-q",
            "--no-checkout",
            "--no-hardlinks",
            "--",
            str(Path(path).resolve()),
            str(root),
            cwd=temp,
        )
        git("checkout", "--detach", "-q", base)
        # Never reuse the editable install in Dev's checkout.
        python = git_ops.test_python(str(root)) if isolated_env else sys.executable
        files = []
        if candidate:
            names = git("diff", "--no-renames", "--name-only", "-z", base, candidate)
            files = [
                s
                for s in names.decode().split("\0")
                if s and _source(s) and s.casefold() not in test_files
            ]
            for i in range(0, len(files), 80):
                chunk = files[i : i + 80]
                for ref in (base, candidate):
                    entries = git("ls-tree", "-z", ref, "--", *chunk).split(b"\0")
                    if any(e and not e.startswith(b"100") for e in entries):
                        raise Incomplete("Unsupported symlink or directory in production changes")
                git("restore", "--source", candidate, "--worktree", "--", *chunk)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(root / "src"), str(root), env.get("PYTHONPATH", "")]
        )

        def pytest(*targets):
            report = Path(temp) / "results.json"
            report.unlink(missing_ok=True)
            proc = call(
                [
                    python,
                    "-B",
                    "-c",
                    _RUN,
                    str(report),
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "--maxfail=0",
                    *targets,
                ],
                root,
                600,
            )
            rows = json.loads(report.read_text(encoding="utf8")) if report.exists() else {}
            if not rows or proc.returncode != int(any(v[0] == "failed" for v in rows.values())):
                raise Incomplete(
                    "Frozen pytest did not complete: "
                    + (proc.stdout + proc.stderr).decode(errors="replace")[-1000:]
                )
            return rows

        rows = pytest()
        passed = {k for k, v in rows.items() if v[0] == "passed"}
        failures = {k: v[1] for k, v in rows.items() if v[0] == "failed"}
        acceptance = {}
        for contract in contracts:
            file, _, selector = contract.node.partition("::")
            test = Path(temp) / file
            test.write_bytes(contract.test_source)
            result = pytest("--noconftest", "--", f"{test}::{selector}")
            if len(result) != 1:
                raise Incomplete(f"Expected one result for {contract.node}")
            status, trace = next(iter(result.values()))
            if status == "skipped" or (not candidate and status != "failed"):
                raise Incomplete(f"Unverified baseline or skipped acceptance: {contract.node}")
            acceptance[contract.node] = status
            if status == "failed":
                failures[contract.node] = trace
        return Snapshot(
            passed,
            failures,
            files,
            acceptance,
            {node.partition("::")[0].casefold() for node in rows},
        )


def snapshot(
    path: str,
    base: str,
    candidate: str | None,
    contracts: list[fast_path.Contract],
    deadline: float | None,
    isolated_env: bool = False,
    test_files: set[str] | None = None,
) -> Snapshot:
    try:
        return _snapshot(
            path, base, candidate, contracts, deadline, isolated_env, test_files or set()
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise Incomplete(str(exc)) from exc


def compare(before: Snapshot, after: Snapshot) -> dict:
    lost = before.passed - after.passed
    new = (after.failures.keys() - before.failures.keys()) | lost
    new.update(k for k, v in after.acceptance.items() if v != "passed")
    return {
        "baseline_passes": len(before.passed),
        "baseline_failures": sorted(before.failures.keys() - before.acceptance.keys()),
        "source_files": after.files,
        "outcome": "failed" if new else "no_new_failures",
        "preserved_passes": len(before.passed & after.passed),
        "acceptance": after.acceptance,
        "regressions": sorted(new),
        "evidence": {
            k: after.failures.get(k, "Previously passed, now missing or skipped")
            for k in sorted(new)[:5]
        },
    }
