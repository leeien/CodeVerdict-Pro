"""Replay the two recorded D4 candidates with the production pytest gate."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODE = "tests/test_utils.py::test_to_cli_string"
CHECK = "test_d4.py::test_acceptance"


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, timeout=90
    ).strip()


def run(repo):
    from app.services import fast_path, frozen_pytest

    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf8"))
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Fixture hash mismatch: {name}")

    base = manifest["base"]
    git(repo, "cat-file", "-e", base + "^{commit}")
    contract = fast_path.Contract(
        "src/dotenv/__init__.py",
        "get_cli_string",
        CHECK,
        (HERE / "acceptance.txt").read_bytes(),
    )
    # Narrow discovery to the upstream module that holds D4. Explicit external
    # selectors still run, and snapshot() requires the baseline assertion to fail.
    os.environ.update(
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="-o python_files=test_utils.py",
        PYTHONPATH="src",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
    )
    deadline = time.monotonic() + 180
    with tempfile.TemporaryDirectory(prefix="cv-d4-") as tmp:
        work = Path(tmp) / "source"
        git(
            tmp,
            "clone",
            "--quiet",
            "--no-checkout",
            "--no-hardlinks",
            "--",
            str(repo),
            str(work),
        )
        git(work, "checkout", "-q", "--detach", base)
        before = frozen_pytest.snapshot(str(work), base, None, [contract], deadline)
        if before.passed != {NODE} or before.acceptance != {CHECK: "failed"}:
            raise SystemExit("Unexpected upstream or acceptance baseline")
        print("BASE      upstream PASS    acceptance FAIL")
        for label, expected in (("initial", [NODE]), ("repaired", [])):
            git(work, "switch", "-qc", "demo-" + label, base)
            git(work, "apply", "--index", str(HERE / (label + ".patch")))
            tree = git(work, "write-tree")
            if tree != manifest["trees"][label]:
                raise SystemExit(f"Unexpected tree for {label}")
            git(
                work,
                "-c",
                "user.name=Local demo",
                "-c",
                "user.email=demo@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                label,
            )
            candidate = git(work, "rev-parse", "HEAD")
            subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", NODE],
                cwd=work,
                check=True,
                timeout=60,
                stdout=subprocess.PIPE,
                text=True,
            )
            after = frozen_pytest.snapshot(
                str(work),
                base,
                candidate,
                [contract],
                deadline,
                test_files=before.test_files,
            )
            verdict = frozen_pytest.compare(before, after)
            if (
                after.acceptance != {CHECK: "passed"}
                or verdict["regressions"] != expected
            ):
                raise SystemExit(json.dumps(verdict, indent=2))
            print(
                f"{label.upper():9} branch PASS      acceptance PASS    "
                f"frozen {'BLOCK' if expected else 'PASS'}"
            )
            if expected:
                print(NODE)
                print(verdict["evidence"][NODE])
    print("Replay verified. No agent, push or pull request.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", required=True, type=Path, help="Existing local python-dotenv clone"
    )
    path = parser.parse_args().repo.resolve(strict=True)
    if not (path / ".git").exists():
        parser.error("Expected the root of a local python-dotenv checkout")
    run(path)
