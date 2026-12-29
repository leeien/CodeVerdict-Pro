"""Exercise the offline grader against real pytest failure reports."""

from pathlib import Path

import pytest


def test_checklist_crash_is_not_an_expected_failure(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks/e2e"))
    import run as replay

    base = tmp_path / "base"
    tests = base / "tests"
    tests.mkdir(parents=True)
    (tests / "test_public.py").write_text("def test_public(): pass\n", encoding="utf8")
    monkeypatch.setattr(replay, "HERE", tmp_path)
    (tmp_path / "acceptance.py").write_text(
        """import pytest

@pytest.mark.parametrize("scenario", ["inline", "continuation", "reference"])
def test_checklist(scenario):
    if scenario == "reference":
        raise RuntimeError("Injected evaluator crash")
    pytest.fail("Checklist rendering mismatch: missing marker")
""",
        encoding="utf8",
    )

    with pytest.raises(RuntimeError, match=r"Unexpected Checklist test failure in test_checklist\[reference\]"):
        replay.grade(base, tmp_path / "baseline", ["checklist"])
