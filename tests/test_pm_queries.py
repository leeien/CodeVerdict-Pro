"""PM retrieval-query formulation (services/pm_agent.py).

The measured localization failures were not retrieval-quality failures — the
index found what it was asked for. They were query failures: the PM restated the
user's symptom, so the search answered in symptom vocabulary. The PM now issues
a mechanism query plus alternate phrasings, and every phrasing is searched.
"""

from __future__ import annotations

from app.services import pm_agent


class TestQueryFanOut:
    def test_alt_queries_ride_along_with_the_primary(self):
        assert pm_agent._queries({
            "retrieval_query": "measure printable cell width ignoring ansi escapes",
            "alt_queries": ["strip ansi sequences", "text width calculation"],
        }) == ["measure printable cell width ignoring ansi escapes",
               "strip ansi sequences", "text width calculation"]

    def test_a_bare_string_alt_query_is_accepted(self):
        assert pm_agent._queries({"retrieval_query": "a", "alt_queries": "b"}) == ["a", "b"]

    def test_duplicates_and_blanks_are_dropped(self):
        assert pm_agent._queries({"retrieval_query": "same query",
                                  "alt_queries": ["SAME QUERY", "  ", "other"]}) \
            == ["same query", "other"]

    def test_at_most_two_alternates_are_searched(self):
        assert len(pm_agent._queries({"retrieval_query": "q",
                                      "alt_queries": ["a", "b", "c", "d"]})) == 3

    def test_missing_alt_queries_still_yields_the_primary(self):
        assert pm_agent._queries({"retrieval_query": "q"}) == ["q"]

    def test_every_phrasing_is_actually_retrieved(self, monkeypatch):
        asked: list[str] = []
        monkeypatch.setattr(pm_agent.knowledge_retriever, "localize",
                            lambda repo, q, **k: asked.append(q) or f"hits for {q}")
        monkeypatch.setattr(pm_agent.knowledge_retriever, "code_hits", lambda repo, q, **k: "")
        monkeypatch.setattr(pm_agent.knowledge_retriever, "notes", lambda repo, q, **k: [])
        blocks = pm_agent._retrieve_more("repo", ["mechanism query", "synonym query"], set())
        assert asked == ["mechanism query", "synonym query"]
        assert len(blocks) == 2

    def test_identical_blocks_across_phrasings_are_not_duplicated(self, monkeypatch):
        monkeypatch.setattr(pm_agent.knowledge_retriever, "localize",
                            lambda repo, q, **k: "the same hits")
        monkeypatch.setattr(pm_agent.knowledge_retriever, "code_hits", lambda repo, q, **k: "")
        monkeypatch.setattr(pm_agent.knowledge_retriever, "notes", lambda repo, q, **k: [])
        assert pm_agent._retrieve_more("repo", ["one", "two"], set()) == ["the same hits"]


class TestPrompt:
    def test_the_pm_is_told_to_query_the_mechanism_not_the_symptom(self):
        assert "MECHANISM" in pm_agent._SYSTEM
        assert "alt_queries" in pm_agent._SYSTEM


def test_claude_chat_propagates_watchdog_timeout(monkeypatch, tmp_path):
    from io import StringIO
    from types import SimpleNamespace

    from app.services import claude_agent

    proc = SimpleNamespace(stdin=StringIO(), stdout=(), returncode=-9)
    proc.kill = lambda: None
    proc.wait = lambda **_: proc.returncode
    monkeypatch.setattr(claude_agent.settings, "repos_dir", str(tmp_path))
    monkeypatch.setattr(claude_agent, "_resolve", lambda: "claude")
    monkeypatch.setattr(claude_agent.subprocess, "Popen", lambda *_, **__: proc)
    monkeypatch.setattr(claude_agent.threading, "Timer", lambda _, callback:
                        SimpleNamespace(start=callback, cancel=lambda: None))

    result = claude_agent.chat("You are a PM.", "Scope the request.", timeout=1)

    assert result["timed_out"] is True
    assert result["error"] == "agent timed out after 1s (watchdog)"


def test_ticket_drafting_resolves_ids_without_rewriting_locked_text(monkeypatch):
    import json
    import re

    criteria = ["[stated] Reject scalar comparison with TypeError.", "[assumed] Preserve existing array behavior."]
    locked = pm_agent._normalize_scope({"summary": "Reject scalar comparison", "acceptance_criteria": criteria})
    reordered = pm_agent._normalize_scope({"acceptance_criteria": list(reversed(criteria))})
    assert set(locked["acceptance_criteria"]) == set(reordered["acceptance_criteria"])

    def respond(system, user, **kwargs):
        ids = re.findall(r"AC-[a-f0-9]{10}", user)
        assert len(set(ids)) == 2
        return {"text": json.dumps({"tickets": [{
            "title": "Fix comparisons", "criterion_ids": list(dict.fromkeys(ids)),
            "acceptance_criteria": ["Silently return False instead"],
            "assumptions": ["The example column name may vary."],
        }]})}

    monkeypatch.setattr(pm_agent.llm, "chat", respond)
    result = pm_agent.draft_tickets("test/sample", locked, "")
    ticket, = result["tickets"]
    assert ticket["acceptance_criteria"] == locked["acceptance_criteria"]
    assert "PM assumptions" in ticket["description"]
    assert "Silently return False" not in ticket["description"]


def test_draft_rejects_missing_criteria_and_accepts_exact_legacy_strings(monkeypatch):
    import json

    criteria = ["Return zero for empty input.", "Preserve the error for invalid input."]
    draft = {"title": "Handle empty input", "acceptance_criteria": criteria[:1]}
    monkeypatch.setattr(pm_agent.llm, "chat", lambda *a, **kw: {
        "text": json.dumps({"tickets": [draft]}),
    })
    assert pm_agent.draft_tickets("test/sample", {"acceptance_criteria": criteria}, "")["tickets"] == []
    draft["acceptance_criteria"] = criteria
    result = pm_agent.draft_tickets("test/sample", {"acceptance_criteria": criteria}, "")
    assert len(result["tickets"][0]["acceptance_criteria"]) == 2
