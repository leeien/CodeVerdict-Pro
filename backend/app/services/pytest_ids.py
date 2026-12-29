"""Match renumbered pytest cases only when both committed parameter rows are known."""

import ast
import re
import subprocess
from collections import Counter


def _cases(tree: ast.Module, name: str) -> tuple[str, dict[str, str]] | None:
    funcs = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
    if len(funcs) != 1 or len(funcs[0].decorator_list) != 1:
        return None
    func = funcs[0]
    dec = func.decorator_list[0]
    if not (isinstance(dec, ast.Call) and ast.unparse(dec.func) == "pytest.mark.parametrize"
            and len(dec.args) == 2 and not dec.keywords
            and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str)
            and isinstance(dec.args[1], ast.List | ast.Tuple)):
        return None
    names = [s.strip() for s in dec.args[0].value.split(",")]
    cases = {}
    for index, row in enumerate(dec.args[1].elts):
        if not isinstance(row, ast.Tuple) or len(row.elts) != len(names):
            return None
        parts = []
        indexed = False
        for arg, value in zip(names, row.elts, strict=True):
            if isinstance(value, ast.Dict | ast.List | ast.Tuple):
                ast.literal_eval(value)  # Reject dynamic expressions, never import the test.
                parts.append(f"{arg}{index}")
                indexed = True
            elif isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value.encode("unicode_escape").decode("ascii"))
            elif isinstance(value, ast.Constant) and isinstance(value.value, int | type(None)):
                parts.append(str(value.value))
            else:
                return None
        node = "-".join(parts)
        if not indexed or node in cases:
            return None
        cases[node] = ast.dump(row)
    # Compare the function, including argument names, without the parameter table.
    dec.args[1].elts = []
    return ast.dump(func), cases


def shifted_failures(path: str, base: str, tip: str, before: set[str], after: set[str]) -> dict[str, str]:
    """Return candidate -> old node IDs. Uncertain matches stay in the regression set."""
    groups = {}
    missing = before - after
    for node in after - before:
        match = re.fullmatch(r"([^:]+\.py)::(\w+)\[(.*)\]", node)
        if match:
            groups.setdefault(match.group(1, 2), []).append((node, match[3]))
    matches = {}
    for (file, name), nodes in groups.items():
        prefix = f"{file}::{name}["
        if not any(old.startswith(prefix) for old in missing):
            continue
        try:
            tables = []
            for sha in (base, tip):
                src = subprocess.check_output(
                    ["git", "show", f"{sha}:{file}"], cwd=path, stderr=subprocess.DEVNULL, timeout=5,
                )
                tables.append(_cases(ast.parse(src), name))
        except (OSError, subprocess.SubprocessError, SyntaxError, ValueError, RecursionError):
            continue
        old, new = tables
        if not old or not new or old[0] != new[0]:
            continue
        # Restrict the exception to insertions, preserving every original row in order.
        remaining = iter(new[1].values())
        if not all(row in remaining for row in old[1].values()):
            continue
        old_counts, new_counts = Counter(old[1].values()), Counter(new[1].values())
        previous = {row: f"{prefix}{key}]" for key, row in old[1].items()}
        for node, key in nodes:
            row = new[1].get(key)
            if row and old_counts[row] == new_counts[row] == 1 and previous[row] in missing:
                matches[node] = previous[row]
    return matches
