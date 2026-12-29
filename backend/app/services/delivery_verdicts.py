"""Acceptance decisions shared by pipeline publication and manual completion."""

import re

_QA = "PASS|APPROVED|FAIL|CONCERNS|INCONCLUSIVE"
_REVIEW = "APPROVED|CHANGES REQUESTED|INCONCLUSIVE"


def _verdict(text: str | None, allowed: str) -> str | None:
    matches = re.findall(
        rf"(?im)^[ \t]*(?:#{{1,6}}[ \t]+)?(?:\d+[.)][ \t]+)?"
        rf"[*_\x60]*VERDICT[*_\x60]*[ \t]*:[ \t*_\x60]*({allowed})\b", text or "",
    )
    values = {value.upper() for value in matches}
    return values.pop() if len(values) == 1 else None


def qa_verdict(text: str | None) -> str | None:
    value = _verdict(text, _QA)
    return "PASS" if value == "APPROVED" else value


def qa_accepted(text: str | None) -> bool:
    return qa_verdict(text) in ("PASS", "CONCERNS")


def review_verdict(text: str | None, findings: dict | None = None) -> str | None:
    findings = findings or {}
    if findings.get("blocked") or findings.get("unresolved_blocking") or findings.get("blocking"):
        return "CHANGES REQUESTED"
    if findings.get("fast_path") is True and all(
        findings.get(key) for key in ("verified_sha", "base_sha", "acceptance_test")
    ):
        return "APPROVED"
    return findings.get("verdict") or _verdict(text, _REVIEW)
