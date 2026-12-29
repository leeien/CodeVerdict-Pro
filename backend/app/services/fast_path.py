"""Eligibility and independent pytest evidence for the lightweight delivery route."""

import ast
import hashlib
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

from . import git_ops, lang, llm, search

MAX_FILES = 2
MAX_LINES = 120
NODE = re.compile(r"\x60((?:[\w.-]+/)*test_[\w.-]+\.py::(?:Test\w+::)?test_\w+)\x60")
SYMBOL = re.compile(r"\x60((?:[\w.-]+/)*[\w.-]+\.py)::([A-Za-z_]\w*)\x60")
RISKY = {
    "api",
    "auth",
    "authentication",
    "authorization",
    "config",
    "crypto",
    "database",
    "migrations",
    "permissions",
    "security",
    "settings",
}


@dataclass(frozen=True)
class Contract:
    file: str
    symbol: str
    node: str
    test_source: bytes

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.test_source).hexdigest()


def resolve(path: str, criterion: str, acceptance_dir: str) -> Contract | None:
    """Resolve one approved source pin and load one operator-managed test."""
    symbols = [
        (file, symbol)
        for file, symbol in SYMBOL.findall(criterion)
        if not Path(file).name.startswith("test_")
    ]
    nodes = NODE.findall(criterion)
    if len(symbols) != 1 or len(nodes) != 1:
        return None
    file, symbol = symbols[0]
    return resolve_fields(path, file, symbol, nodes[0], acceptance_dir)


def resolve_fields(
    path: str, file: str, symbol: str, node: str, acceptance_dir: str
) -> Contract | None:
    """Validate an explicit source pin and load the configured operator test."""
    if (
        not acceptance_dir
        or not SYMBOL.fullmatch(f"`{file}::{symbol}`")
        or not NODE.fullmatch(f"`{node}`")
    ):
        return None
    if any(part in {".", ".."} for part in file.split("/")):
        return None
    test_name = node.partition("::")[0]
    if lang.is_test_file(file) or RISKY.intersection(re.findall(r"[a-z]+", file.lower())):
        return None
    if "/" in test_name:
        return None
    root = Path(path).resolve()
    try:
        source = (root / file).resolve(strict=True)
        if not source.is_relative_to(root) or not source.is_file():
            return None
        directory = Path(acceptance_dir).expanduser().resolve(strict=True)
        test = (directory / test_name).resolve(strict=True)
        if test.parent != directory or test.is_relative_to(root) or not test.is_file():
            return None
        if search.definitions(path, symbol, max_files=2, hint_path=file) != [file]:
            return None
        data = test.read_bytes()
        selector = node.split("::")[1:]
        candidates = ast.parse(data).body
        if len(selector) == 2:
            candidates = [
                item
                for cls in candidates
                if isinstance(cls, ast.ClassDef) and cls.name == selector[0]
                for item in cls.body
            ]
        if any(
            isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == selector[-1]
            for item in candidates
        ):
            return Contract(file, symbol, node, data)
    except (OSError, RuntimeError, SyntaxError, ValueError, subprocess.TimeoutExpired):
        return None
    return None


def probe(path: str, python: str, contract: Contract, deadline: float | None) -> bool | None:
    """Run a fresh copy of the approved test and require exactly one result."""
    timeout = llm.remaining_timeout(deadline, 60)
    if not timeout:
        return None
    name, _, selector = contract.node.partition("::")
    try:
        with tempfile.TemporaryDirectory(prefix="cv-acceptance-") as temporary:
            root = Path(temporary)
            (root / name).write_bytes(contract.test_source)
            report = root / "report.xml"
            result = subprocess.run(
                [
                    python,
                    # -B alone still reads existing bytecode. Keep stale repository
                    # caches out of this probe even for same-size, same-second edits.
                    "-B",
                    "-X",
                    f"pycache_prefix={root / 'pycache'}",
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "--noconftest",
                    f"--junitxml={report}",
                    f"{root / name}::{selector}",
                ],
                cwd=path,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            cases = list(ElementTree.parse(report).iter("testcase"))
            if len(cases) != 1 or any(
                cases[0].find(tag) is not None for tag in ("error", "skipped")
            ):
                return None
            failed = cases[0].find("failure") is not None
            if result.returncode == int(failed):
                return not failed
    except (OSError, ElementTree.ParseError, subprocess.TimeoutExpired):
        pass
    return None


def candidate_ok(
    path: str, base: str, candidate: str, contract: Contract, deadline: float | None
) -> bool:
    """Allow the localized source edit and at most one ordinary Python test file."""
    timeout = llm.remaining_timeout(deadline, 30)
    if not timeout:
        return False
    try:
        changed = git_ops.diff_names(
            path, base=base, ref=candidate, detect_renames=False, timeout=timeout
        )
        if (
            contract.file not in changed
            or len(changed) > MAX_FILES
            or any(
                file != contract.file
                and (
                    not file.startswith("tests/")
                    or not Path(file).name.startswith("test_")
                    or not file.endswith(".py")
                    or not (Path(path) / file).is_file()
                )
                for file in changed
            )
        ):
            return False
        if not (Path(path) / contract.file).is_file():
            return False
        timeout = llm.remaining_timeout(deadline, 30)
        return bool(
            timeout
            and 0
            < sum(git_ops.diff_stat(path, base=base, ref=candidate, timeout=timeout))
            <= MAX_LINES
        )
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return False
