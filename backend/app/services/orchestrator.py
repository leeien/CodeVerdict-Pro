"""Real agent pipeline: Dev → QA → Review → PR (gh).

Runs on a cloned working copy branch. Dev edits (via whichever agent backend the
stage is pointed at — Claude Code, Codex, Cursor, Aider, Gemini CLI, or an HTTP
coding loop); QA runs tests and an unbiased chat review; Review is a separate
agent pass over the diff (deliberately selectable on a different backend/model
family than Dev); PR pushes the branch and opens a real PR via gh. The task is
left in the `pr` column for a human to merge.
"""

import logging
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import update
from sqlmodel import Session, select

from ..config import settings
from ..core import scope_state
from ..core.errors import CoreError, conflict
from ..database import engine
from ..models import (
    Repo,
    ScopeSession,
    Task,
    TaskStatus,
    utcnow,
)
from . import (
    agent_backends,
    agent_runner,
    delivery_verdicts,
    events,
    fast_path,
    frozen_pytest,
    git_ops,
    jury,
    lang,
    llm,
    openai_agent,
    planner,
    precision,
    prompts,
    providers,
    pytest_ids,
    rag,
    search,
)
from .knowledge import freshness, graph, symbol_map, write_back
from .knowledge import tools as kb_tools

logger = logging.getLogger(__name__)

# Model aliases the Claude CLI understands (vs an OpenAI-compatible model id).
_CLI_ALIASES = {"sonnet", "opus", "haiku", "default"}


def _review_label(provider: str) -> str:
    if providers.agent_backend(provider) == "claude-code":
        m = settings.review_model if settings.review_model in _CLI_ALIASES else settings.claude_model
        return f"claude-cli {m}"
    return providers.label(provider, settings.review_model)


def _agent_label(provider: str, model: str | None) -> str:
    """Run-row label for an agent-backend provider ('auto'/'anthropic' show as
    the claude-cli they resolve to)."""
    if providers.agent_backend(provider) == "claude-code":
        return f"claude-cli {model or settings.claude_model}"
    return providers.label(provider, model or "")


def _agent_model(provider: str, backend: str, configured: str) -> str | None:
    """Model to hand an agent backend: for the Claude CLI only its aliases are
    valid; other backends take the configured model id (or their default)."""
    if backend == "claude-code":
        return configured if configured in _CLI_ALIASES else None
    p = providers.PROVIDERS.get(provider)
    return (configured or "").strip() or (p.default_model if p else "") or None


def _qa_label() -> str:
    return providers.label(settings.qa_provider, settings.qa_model)


def _prs_enabled() -> bool:
    """Real pushes/PRs only when explicitly enabled AND not in demo mode."""
    return settings.open_real_pr and not settings.demo_mode


def _kb_context(repo_url: str, info: dict, on_event=None) -> str:
    """Feed the Dev agent the RIGHT knowledge for this task: a use-case-scoped,
    token-budgeted slice from Deep Analysis (with exact source files), so Claude
    goes straight to the right files instead of grepping the whole repo. Falls
    back to a focused knowledge-base ask when the analysis isn't available."""
    if not repo_url:
        return ""
    query = f"{info.get('title', '')}: {info.get('description', '')}"
    # Precision retrieval first — right knowledge, not more. The plan's verified
    # symbols steer the reranker: a location the Planner already confirmed is the
    # target, not another candidate to weigh.
    try:
        ctx = precision.retrieve(query, use_case="task-breakdown", repo_url=repo_url,
                                 plan_symbols=info.get("target_symbols"))
        if ctx:
            if on_event:
                on_event("info", f"Precision KB: task-scoped slice ({len(ctx)} chars)")
            return ctx
    except Exception:  # noqa: BLE001
        pass
    # Fallback: focused knowledge-base ask.
    try:
        ctx = rag.ask(repo_url, [{"role": "user", "content": (
            f"For implementing '{info['title']}: {info.get('description', '')}', list the specific "
            "repository files and functions that must change and how they currently work. "
            "Be concise and cite exact file paths.")}], timeout=150)
        if on_event and ctx:
            on_event("info", f"KB context ({len(ctx)} chars, knowledge-base fallback)")
        return ctx
    except Exception:  # noqa: BLE001
        return ""


def _pick_dev_model(info: dict) -> str:
    """Cheaper Haiku for pure test-writing subtasks, Sonnet for real code. A
    whole-scope work order always gets the full model (it mixes code + tests)."""
    if info.get("is_scope"):
        return settings.claude_model
    text = f"{info.get('title', '')} {info.get('description', '')}".lower()
    is_test = any(k in text for k in ("test", "coverage", "pytest", "unit test"))
    return settings.claude_test_model if is_test else settings.claude_model


def _cli_dev_model(info: dict) -> str:
    """CLI model for the Dev stage: the operator's ``dev_model`` when it names a CLI
    alias (sonnet/opus/haiku), else the size-picked default (which also honors the
    cheaper test model for test-writing subtasks)."""
    m = (settings.dev_model or "").strip()
    return m if m in _CLI_ALIASES else _pick_dev_model(info)


def _auto_http_target() -> tuple[str, str]:
    """(provider, model) for the 'auto' Dev fallback when the Claude CLI can't run.
    Routes dev_model by name so a legacy gemini-* dev model still reaches Gemini
    (matching the pre-registry auto-fallback behavior)."""
    m = settings.dev_model
    return ("gemini" if (m or "").startswith("gemini") else "openai"), m


_SYM_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")

# Injected file-content budget for the Dev prompt: combined char cap across all
# pinned files, per-file cap, and the overall verified-locations block cap.
# The budget is spent on what the PLAN names, not on everything anyone guessed —
# injection is what beat a cold `claude -p` on the rich benchmark, but the old
# version spent it on the PM's unverified hypothesis.
_FILE_CONTENT_BUDGET = 9000
_FILE_CONTENT_MAX_PER_FILE = 4000
_VERIFIED_BLOCK_MAX = 16000


def _verified_locations(path: str, files: list[str] | None, symbols: list[str] | None) -> str:
    """Harness-computed localization brief for the Dev prompt: exact file:line
    pins for every known symbol plus a symbol outline of every affected file.
    Live data shows the Dev agent otherwise spends ~70% of its tool calls (and
    most of the run's input tokens) on find/ls/whole-file reads rediscovering
    exactly this.

    Three free sources, cross-checked: the code graph (AST-verified, kept
    current by knowledge/freshness.py at run entry) names the DEFINITION site,
    powers the outlines and adds CALLER pins (the blast radius a flat map
    can't see); the symbol map is the no-binary fallback; live ripgrep
    verifies against this exact working copy and adds usage pins. Symbols
    found nowhere get 'did you mean' suggestions instead of sending Dev
    hunting."""
    # The graph is keyed by repo slug == workdir basename (git_ops.slug is
    # idempotent on slugs, so the wrapper resolves it to the same project).
    slug = Path(path).name
    use_graph = graph.available()
    smap = symbol_map.load_slug(slug)
    lines: list[str] = []
    unknown: list[str] = []
    seen: set[str] = set()
    test_files: dict[str, None] = {}  # ordered set of existing tests to surface
    noise = (".md", ".rst", ".txt", ".yml", ".yaml", ".lock", ".cfg", ".toml")
    for sym in (symbols or [])[:12]:
        s = str(sym)
        if "(new" in s:  # tagged by ground_tickets: not found anywhere in the repo
            unknown.append(s.split("(")[0].strip())
            continue
        pinned_file = s.split("::")[0].strip() if "::" in s else ""
        name = s.split("::")[-1].strip()
        idents = _SYM_NAME_RE.findall(name)
        if not idents:
            continue
        ident = max(idents, key=len)
        if ident in seen:
            continue
        seen.add(ident)
        entry: list[str] = []
        # Definition site(s) — graph first (AST-verified, cross-language),
        # symbol map as the no-binary fallback. The highest-value pin.
        graph_hits = graph.lookup(slug, ident, limit=2) if use_graph else []
        map_hits = [] if graph_hits else (smap.lookup(ident) if smap else [])
        if graph_hits:
            defs = "; ".join(
                f"{g['file_path']}:{g['start_line'] or '?'} ({g['label'].lower()})"
                for g in graph_hits)
            entry.append(f"    defined at {defs}")
            if not pinned_file:
                pinned_file = graph_hits[0]["file_path"]
            # Callers from the graph: where behavior changes propagate — the
            # pins that keep Dev from breaking call sites it never opened.
            calls = graph.callers(slug, ident, limit=3)
            if calls:
                entry.append("    called from " + "; ".join(
                    f"{c['file_path']}:{c['start_line'] or '?'} ({c['name']})"
                    for c in calls))
        elif map_hits:
            defs = "; ".join(
                f"{f}:{m['l']} ({m['k']}" + (f" of {m['p']}" if m.get("p") else "") + ")"
                for f, m in map_hits[:2])
            entry.append(f"    defined at {defs}")
            if not pinned_file:  # grep the definition file for precise usage rows
                pinned_file = map_hits[0][0]
        # Search the symbol's own pinned file first (precise), repo-wide only as
        # fallback — and drop docs/config hits, which just distract the agent.
        pat = rf"\b{re.escape(ident)}\b"
        hits = search.lines(path, pat, max_lines=3, pathspec=pinned_file) if pinned_file else ""
        if not hits or hits == "(no matches)":
            hits = search.lines(path, pat, max_lines=10)
        rows = [h for h in hits.splitlines()
                if ":" in h and not h.split(":", 1)[0].endswith(noise)][:3]
        entry.extend(f"    {h[:140]}" for h in rows)
        if entry:
            lines.append(f"  {ident}:\n" + "\n".join(entry))
            # Localize the EXISTING tests exercising this symbol too — Dev should
            # extend the real suite (and run it), not write a parallel one.
            for tf in search.files(path, pat, pathspec="*test*", max_files=3):
                if not tf.endswith(noise):
                    test_files.setdefault(tf)
        elif smap or use_graph:  # nowhere in graph/map or grep — likely a PM invention
            unknown.append(ident)
    # Full contents of the pinned files, budgeted — this is what actually saves
    # Dev a Read tool call. Live runs showed Dev re-reading whole files it was
    # already pointed at (~70% of its input tokens on rediscovery); an outline
    # alone still leaves Dev needing the real text before it can edit.
    content_budget = _FILE_CONTENT_BUDGET if settings.dev_inject_file_contents else 0
    contents: list[str] = []
    for f in (files or [])[:8]:
        text = git_ops.read_file(path, f, max_chars=_FILE_CONTENT_MAX_PER_FILE + 1)
        if text is None:
            lines.append(f"  file {f}: DOES NOT EXIST (create it if needed)")
            continue
        outline = ""
        if use_graph:
            outline = ", ".join(
                f"{o['name']}:{o['start_line'] or '?'}"
                for o in graph.outline(slug, f, limit=25) if o.get("name"))
        if not outline and smap:
            outline = smap.outline(f, max_symbols=25)
        lines.append(f"  file {f}: exists" + (f" — contains: {outline}" if outline else ""))
        if content_budget > 500 and len(contents) < 3:
            snippet = text[:min(_FILE_CONTENT_MAX_PER_FILE, content_budget)]
            note = "\n... (truncated — read the rest yourself if you need it)" if len(text) > len(snippet) else ""
            contents.append(f"--- {f} ---\n{snippet}{note}")
            content_budget -= len(snippet)
    out = ""
    if lines:
        out += ("Verified code locations (code graph + ripgrep against this working copy "
                "just now — these pins are real, go straight to them):\n" + "\n".join(lines))
    if test_files:
        out += ("\n  existing tests exercising these symbols (extend/update THESE and run "
                "them — don't create a parallel suite): " + ", ".join(list(test_files)[:6]))
    if unknown:
        notes = []
        for u in dict.fromkeys(unknown):
            close = smap.suggest(u) if smap else []
            notes.append(u + (f" (similar existing: {', '.join(close)})" if close else ""))
        out += ("\nNot found anywhere in the repo (either new things to create, or PM "
                "inventions to ignore — use judgment): " + ", ".join(notes))
    if contents:
        out += ("\n\nFull current contents of the pinned files (already read for you — do NOT "
                "spend a Read tool call on these; only read a file yourself if it's not shown "
                "here, or a shown file was truncated and you need the rest):\n\n"
                + "\n\n".join(contents))
    return out[:_VERIFIED_BLOCK_MAX]


def _report_dev_efficiency(res: dict, verified: str, on_event) -> None:
    """Log WHY the Dev stage cost what it cost.

    Dev is ~84% of a delivery's tokens, and that spend is not one big prompt —
    it is turns. Each turn re-sends the conversation, so a re-read of a file we
    already injected is paid twice: once to hand it over and again to fetch it.
    The stream reports every tool call, so the re-read count is a fact we can
    log rather than a theory to argue about, and it is the number to watch when
    tuning the injection budget.
    """
    turns = res.get("turns") or 0
    tools = res.get("tools") or {}
    reads = res.get("read_paths") or []
    if not turns and not tools:
        return  # a backend that doesn't report this (fine — no fake numbers)
    # Which reads were of files whose contents the prompt already carried?
    injected = {line[4:-4].strip() for line in verified.splitlines()
                if line.startswith("--- ") and line.endswith(" ---")}
    redundant = [p for p in reads
                 if injected and any(p.endswith(f) or f.endswith(p) for f in injected)]
    summary = ", ".join(f"{n}×{c}" for n, c in sorted(tools.items(), key=lambda kv: -kv[1])[:6])
    on_event("info", f"Dev efficiency: {turns} turn(s) · {summary or 'no tool calls'}")
    if injected:
        on_event(
            "warn" if redundant else "info",
            f"Dev re-read {len(redundant)} of {len(injected)} injected file(s)"
            + (f" — {', '.join(sorted(set(redundant))[:4])}" if redundant else
               " — injection held; no wasted reads"))


def _focused_dev_tests(path: str, base: str, python: str | None, response: dict,
                       rid: int, deadline: float | None) -> None:
    """Windows sandbox handoff. Only test nodes in changed files, never model shell commands."""
    if not python or response.get("error"):
        return
    nodes = dict.fromkeys(re.findall(
        r"(?m)^DEV_PYTEST: ((?:[\w.-]+/)*test_[\w.-]+\.py::(?:Test\w+::)?test_\w+)[ \t]*\r?$",
        response.get("text") or "",
    ))
    if not nodes:
        agent_runner.log(rid, "warn", "No focused pytest selector from Dev; continuing to QA")
        return
    stop = min(deadline or float("inf"), time.monotonic() + 45)
    try:
        limit = llm.remaining_timeout(stop, 5)
        if not limit:
            return
        changed = set(git_ops.diff_names(path, base=base, ref="HEAD", timeout=limit))
        for node in list(nodes)[:3]:
            file = node.partition("::")[0]
            if file not in changed or not lang.is_test_file(file):
                continue
            limit = llm.remaining_timeout(stop, 30)
            if not limit:
                break
            result = git_ops.run_test_suite(
                path, [file], limit, pytest_node=node, pytest_python=python, deadline=stop,
            )
            outcome = _test_outcome(result.passed, result.output)
            agent_runner.log(rid, "success" if result.passed else "warn",
                             f"Dev pytest {node}: {outcome}\n{result.output[-600:]}")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        agent_runner.log(rid, "warn", f"Focused check unavailable: {exc}; continuing to QA")


def _test_cmd(path: str) -> str:
    """Test command the Dev agent should verify with — '' when tests can't
    actually run here (advertising a broken command just misleads the agent).
    Ecosystem-aware: pytest in the per-repo venv, npm test, go test, cargo test,
    mvn/gradlew test, rspec (see lang.detect_runner); building the env is a
    side effect."""
    try:
        return git_ops.test_command(path)
    except Exception:  # noqa: BLE001
        return ""


def _is_transient(err: str) -> bool:
    """Errors worth retrying on the SAME (strong) model: overload, rate limit,
    timeout, flaky network. Distinct from 'Claude genuinely can't run here'."""
    low = (err or "").lower()
    return any(k in low for k in ("429", "rate limit", "overload", "timed out",
                                  "timeout", "529", "500", "connection", "network"))


def _backend_unavailable(backend: str, err: str) -> bool:
    """True only when the agent backend can't run AT ALL on this machine (missing
    binary, no headless mode, or unauthenticated) — the only case where degrading
    to the HTTP coding loop beats failing visibly."""
    if not agent_backends.is_available(backend):
        return True
    low = (err or "").lower()
    return any(k in low for k in ("not runnable", "login", "authent", "api key",
                                  "credit balance", "billing", "unknown agent backend",
                                  "no scriptable", "headless"))


def _install_dev_tools(path: str, on_event) -> str:
    """Give a CLI-backed Dev agent real, callable retrieval tools: drop the
    `.codeverdict/kb` shim into the working copy (git-ignored) so it can query the
    code graph + semantic index through the shell instead of grepping around.

    Backend-agnostic on purpose — every headless coding CLI has a shell, so the
    tools don't depend on one vendor's MCP support. Returns the command to
    advertise, or "" (fail open: the agent works as before)."""
    cmd = kb_tools.install(path, Path(path).name)
    if cmd:
        on_event("info", f"Dev index tools installed: {cmd} "
                         f"({', '.join(kb_tools.TOOL_NAMES)})")
    return cmd


def _refresh_and_plan(session_id: int, rep: int, repo_url: str, path: str, scope: dict,
                      subs: list[dict], *, deadline: float | None = None) -> dict:
    """Prepare the run, then decide HOW this scope gets built.

    Both halves happen here, before the Dev run row opens, and both for the same
    reason: the tree has just been reset to origin's default branch, so this is
    the one moment when the working copy is clean, the code graph can be synced
    to exactly what Dev will edit, and nothing has been changed yet. Keeping them
    out of the Dev run row also keeps Dev's duration and cost measuring Dev
    rather than the preparation done on its behalf.

    Returns the verified plan ({} when planning is off or could not run — the
    pipeline then works from the scope alone, which is exactly the no-planner
    ablation).
    """
    if not settings.planner_enabled:
        freshness.refresh_if_stale(repo_url)
        return {}
    rid, t0 = agent_runner.start_run(rep, "plan")
    agent_runner.set_model(rid, providers.label(
        settings.planner_provider, settings.planner_model))
    freshness.refresh_if_stale(repo_url, on_event=agent_runner.logger_for(rid))
    agent_runner.log(rid, "info", "Planner: reading the repository to decide the approach")
    limits = {"deadline": deadline} if deadline is not None else {}
    res = planner.plan(repo_url, path, scope, subs, on_event=agent_runner.logger_for(rid), **limits)
    plan_obj = res.get("plan") or {}
    if plan_obj:
        agent_runner.log(rid, "info", planner.as_prompt(plan_obj))
    agent_runner.finish_run(rid, rep, t0, tokens_in=res.get("tokens_in", 0),
                            tokens_out=res.get("tokens_out", 0), cost=res.get("cost", 0.0),
                            error=res.get("error") if not plan_obj else None)
    with Session(engine) as db:
        db.execute(update(ScopeSession).where(
            ScopeSession.id == session_id, ScopeSession.scope_revision == scope["scope_revision"],
        ).values(plan=plan_obj))
        db.commit()
    return plan_obj


def _run_agent_with_budget(backend: str, path: str, prompt: str, on_event,
                           *, model: str, deadline: float | None) -> dict:
    timeout = llm.remaining_timeout(deadline, 1800)
    if not timeout:
        return {**agent_backends.new_result(), "error": "Scope time budget exhausted"}
    limits = {"timeout": timeout} if deadline is not None else {}
    return agent_backends.run(backend, path, prompt, on_event, model=model, **limits)


def _dev_agent(path: str, key: str, info: dict, on_event, context: str = "",
               test_cmd: str = "", *, deadline: float | None = None) -> tuple[dict, str]:
    """Run the Dev coding agent. When dev_provider maps to an agent backend
    (Claude CLI, Codex, Cursor, Aider, Gemini CLI, or 'auto'), run that headless
    CLI; a backend that can't run at all on this machine falls back to the HTTP
    coding loop instead of failing the scope. A concrete OpenAI-compatible
    provider runs the SEARCH/REPLACE loop on that provider.
    Returns (result, model_label)."""
    provider = settings.dev_provider
    backend = providers.agent_backend(provider)
    if backend:
        model = _cli_dev_model(info) if backend == "claude-code" \
            else _agent_model(provider, backend, settings.dev_model)
        label = _agent_label(provider, model)
        on_event("info", f"Dev model: {label}")
        if info.get("local_acceptance"):
            tools_cmd = ""
            verified = "Verified local definition: " + ", ".join(info["target_symbols"])
        else:
            tools_cmd = _install_dev_tools(path, on_event)
            verified = _verified_locations(path, info.get("affected_files"),
                                           info.get("target_symbols"))
        prompt = prompts.dev(key, info["title"], info["description"], info["criteria"], context,
                             affected_files=info.get("affected_files"),
                             target_symbols=info.get("target_symbols"),
                             test_cmd=test_cmd, tools_cmd=tools_cmd,
                             plan=planner.as_prompt(info.get("plan") or {}),
                             verified=verified, requirements=info.get("requirements", ""))
        res = _run_agent_with_budget(backend, path, prompt, on_event, model=model, deadline=deadline)
        _report_dev_efficiency(res, verified, on_event)
        if (res["error"] and _is_transient(res["error"])
                and llm.remaining_timeout(deadline, 16) >= 16):
            # Overload/rate-limit/timeout: retry the same backend once. NEVER hand
            # transient failures to the free-tier coder — it produces broken edits
            # (proven in the run logs), which is worse than failing loudly.
            on_event("warn", f"{backend} transient error ({res['error'][:80]}) — retrying once")
            time.sleep(15)
            failed = res
            res = llm.carry_usage(
                _run_agent_with_budget(backend, path, prompt, on_event, model=model, deadline=deadline), failed)
        # Fail open: degrade to the HTTP coder only when the backend can't run at
        # all (not installed / no headless mode / unauthenticated).
        if not res["error"] or not _backend_unavailable(backend, res["error"]):
            return res, label
        on_event("warn", f"{backend} unavailable ({(res['error'] or '')[:50]}…) — "
                         "falling back to the HTTP coding agent")
        fb_provider, fb_model = _auto_http_target()
    else:
        fb_provider, fb_model = provider, settings.dev_model
    description = info.get("requirements", "") + info["description"]
    cr = openai_agent.code(path, key, info["title"], description, info["criteria"],
                           on_event, provider=fb_provider, model=fb_model, context=context,
                           affected_files=info.get("affected_files"),
                           target_symbols=info.get("target_symbols"), deadline=deadline)
    return ({"text": cr["summary"], "tokens_in": cr["tokens_in"], "tokens_out": cr["tokens_out"],
             "cost": cr["cost"], "error": cr["error"]}, providers.label(fb_provider, fb_model))


def _clean_pytest_baseline(path: str) -> str | None:
    if not settings.qa_pytest_baseline_path:
        return None
    baseline = Path(settings.qa_pytest_baseline_path).expanduser().resolve()
    runner = lang.detect_runner(Path(path))
    if runner is None or runner.kind != "python" or baseline == Path(path).resolve():
        return None
    head = git_ops.rev_parse(path)
    if head and git_ops.rev_parse(str(baseline)) == head and git_ops.is_clean_worktree(str(baseline)):
        return str(baseline)
    return None


def _scoped_test_paths(path: str, ref: str, pytest_baseline: str | None = None) -> list[str] | None:
    """Select changed tests, using identical paths on both sides for pytest."""
    root = Path(path)
    try:
        runner = lang.detect_runner(root)
        if runner is None:
            return None
        if runner.kind == "python":
            if pytest_baseline is None:
                return None
        elif runner.kind not in ("go", "django", "sympy"):
            return None
        changed = git_ops.diff_names(path, ref=ref)
        if runner.kind == "go":
            return [rel for rel in changed if rel.endswith(".go")] or None
        tests = [
            rel for rel in changed
            if Path(rel).name.startswith("test_")
            and rel.endswith(".py")
            and lang.is_test_file(rel)
            and (runner.kind != "django" or rel.startswith("tests/"))
        ]
        if runner.kind == "python" and pytest_baseline is not None:
            baseline = Path(pytest_baseline)
            if any(not (baseline / rel).is_file() or not (root / rel).is_file() for rel in tests):
                return None
            return tests or None
        return [rel for rel in tests if (root / rel).is_file()] or None
    except Exception:  # noqa: BLE001 — scoping is an optimisation, never a blocker
        return None


_FAST_PATH_MAX_FILES = 2
_FAST_PATH_MAX_LINES = 120
_ACCEPTANCE_NODE = re.compile(
    r"\x60((?:[\w.-]+/)*test_[\w.-]+\.py::(?:Test\w+::)?test_\w+)\x60"
)


def _prepare_acceptance_test(
    path: str, base: str, criterion: str, baseline_failures: set[str] | None,
    pytest_baseline: str | None, deadline: float | None,
) -> str | None:
    """Bind the approved criterion to a test that fails before Dev edits the repo."""
    nodes = _ACCEPTANCE_NODE.findall(criterion)
    if len(nodes) != 1:
        return None
    node = nodes[0]
    file = node.partition("::")[0]
    baseline_path = pytest_baseline or path
    root = Path(baseline_path).resolve()
    try:
        test = (root / file).resolve()
        if not test.is_relative_to(root) or not test.is_file():
            return None
    except (OSError, RuntimeError):
        return None
    if pytest_baseline:
        # Leave time for Dev when this optional probe runs on a separate baseline.
        timeout = llm.remaining_timeout(deadline, 60) // 2
        if not timeout:
            return None
        probe = git_ops.run_test_suite(
            baseline_path, [file], timeout=timeout, pytest_node=node,
            deadline=time.monotonic() + timeout,
        )
        if probe.passed is not False or probe.failing_ids != {node}:
            return None
    elif node not in (baseline_failures or set()):
        return None
    if git_ops.rev_parse(baseline_path) != base or not git_ops.is_clean_worktree(baseline_path):
        return None
    return node


@dataclass(frozen=True)
class _VerifiedAcceptance:
    test_node: str
    changed_files: frozenset[str]
    changed_lines: int


def _verify_candidate_acceptance(
    path: str, base: str, candidate: str, files: list[str], symbols: list[str],
    node: str | None, baseline_failures: set[str] | None, deadline: float | None,
    pytest_python: str, *, max_files: int, max_lines: int,
) -> _VerifiedAcceptance | None:
    """Recheck the approved failing test against a localized source-only patch."""
    if not node or baseline_failures != {node} or not 1 <= len(files) <= max_files:
        return None
    if not symbols or any("::" not in symbol or "(new" in symbol for symbol in symbols):
        return None
    probe_deadline = time.monotonic() + llm.remaining_timeout(deadline, 30)
    try:
        timeout = llm.remaining_timeout(probe_deadline, 30)
        if not timeout:
            return None
        changed = git_ops.diff_names(path, base=base, ref=candidate, detect_renames=False, timeout=timeout)
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    if not changed or any(
        file not in files or not file.endswith(".py") or Path(file).name == "conftest.py"
        or lang.is_test_file(file) or file == node.partition("::")[0]
        for file in changed
    ):
        return None
    timeout = llm.remaining_timeout(probe_deadline, 30)
    if not timeout:
        return None
    try:
        lines = sum(git_ops.diff_stat(path, base=base, ref=candidate, timeout=timeout))
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    timeout = llm.remaining_timeout(probe_deadline, 30)
    if not timeout or not 0 < lines <= max_lines:
        return None
    probe = git_ops.run_test_suite(
        path, [node.partition("::")[0]], timeout, pytest_node=node, pytest_python=pytest_python,
        deadline=probe_deadline,
    )
    if probe.passed is not True:
        return None
    return _VerifiedAcceptance(node, frozenset(changed), lines)


def _eligible_for_single_review(
    acceptance: _VerifiedAcceptance | None, impact: dict, plan: dict | None, qa: dict,
) -> bool:
    if (acceptance is None or not plan or not plan.get("steps")
            or plan.get("open_questions") or plan.get("uncovered_criteria") or qa.get("error") or delivery_verdicts.qa_verdict(qa.get("text")) != "PASS"):
        return False
    changed_files = acceptance.changed_files
    if changed_files != set(impact.get("changed_files") or ()):
        return False
    symbols = impact.get("impacted_symbols") or []
    if not symbols or any(
        not isinstance(symbol, dict) or symbol.get("file") not in changed_files for symbol in symbols
    ):
        return False
    risky = {"api", "auth", "authentication", "authorization", "config", "crypto", "database",
             "migrations", "permissions", "security", "settings"}
    return all(
        not risky.intersection(re.findall(r"[a-z]+", file.lower()))
        for file in changed_files
    )


def _test_outcome(passed: bool | None, output: str) -> str:
    """How the suite ended, in the log line a human actually reads.

    `passed is None` covers three very different situations that all used to
    print "no suite/deps": the repo genuinely has no tests, the runner could not
    start, and the suite ran but exceeded its timeout. On gitea the third is the
    common one — `go test ./...` compiles 3,024 files — and calling that "no
    suite" invites the exact wrong conclusion, that QA had nothing to check.
    """
    if passed is True:
        return "passed"
    if passed is False:
        return "failures"
    low = (output or "").lower()
    if "timeoutexpired" in low or "timed out" in low:
        return "TIMED OUT (suite exists — QA has no signal from it)"
    if "could not run tests" in low:
        return "could not run (see log — QA has no signal from it)"
    return "no suite/deps"


def _should_stop_after_dev(res: dict, committed: bool) -> bool:
    """Whether a Dev result must halt the scope before QA.

    Any error does, whether or not files were written. `committed` stays in the
    signature because the caller reports it (partial work is discarded on the
    next run) — it is deliberately NOT part of the decision. It used to be, as
    `error and not committed`, which let a quota-killed agent that had already
    edited files hand a truncated change to the jury.
    """
    return bool(res.get("error"))


def _inconclusive(res: dict) -> bool:
    """The agent call produced NO verdict at all (errored with empty text) —
    fundamentally different from a verdict of PASS/FAIL/APPROVED."""
    return bool(res.get("error")) and not (res.get("text") or "").strip()


def _review_once(path: str, key: str, criteria: list, diff: str, on_event,
                 impact: str = "", *, deadline: float | None = None,
                 diff_only: bool = False) -> tuple[dict, str]:
    provider = settings.review_provider  # separate from Dev — unbiased reviewer
    prompt = prompts.review(key, criteria, diff) + (f"\n\n{impact}" if impact else "")
    backend = providers.agent_backend(provider)
    if backend and not diff_only:
        model = _agent_model(provider, backend, settings.review_model)
        res = _run_agent_with_budget(backend, path, prompt, on_event, model=model, deadline=deadline)
        return res, provider
    timeout = llm.remaining_timeout(deadline, 180)
    if not timeout:
        return {**agent_backends.new_result(), "error": "Scope time budget exhausted"}, provider
    r = llm.chat(prompts.REVIEW_SYSTEM, prompt,
                 provider=provider, model=settings.review_model, timeout=timeout, deadline=deadline)
    if r.get("text"):
        on_event("info", r["text"])  # full review — the log panel shows the whole verdict
    return ({"text": r.get("text", ""), "tokens_in": r.get("tokens_in", 0),
             "tokens_out": r.get("tokens_out", 0), "cost": r.get("cost", 0.0),
             "error": r.get("error")}, provider)


def _localization_brief(files: list, symbols: list, plan_obj: dict | None = None) -> str:
    """What the change was SUPPOSED to do and where, handed to the jury to check
    the diff against.

    With a plan, this is the strongest evidence the panel gets: the steps were
    decided against the code graph and every symbol was verified, so a diff that
    landed somewhere else is a real signal — either the Dev agent found something
    the Planner missed (it is told to, and to say so), or it went wrong. Without
    a plan the same block carries the PM's unverified hypothesis, and says so —
    a juror weighing a guess as a fact is how a correct change gets rejected.
    """
    if plan_obj and plan_obj.get("steps"):
        lines = ["The plan this change was supposed to implement (decided against the "
                 "code graph before any code was written; every file::symbol below was "
                 "VERIFIED to exist). Judge the diff against it: work that landed "
                 "elsewhere is worth questioning, though the Dev agent is explicitly "
                 "allowed to overrule a step it found to be wrong — if it did, it should "
                 "have said so in its summary."]
        lines.append(planner.as_prompt(plan_obj))
        if plan_obj.get("open_questions"):
            lines.append("The Planner could NOT confirm these, so do not treat them as "
                         "settled: " + "; ".join(plan_obj["open_questions"]))
        return "\n".join(lines)
    if not files and not symbols:
        return ""
    lines = ["Where the change was expected to land (an UNVERIFIED hypothesis — no "
             "planner ran on this delivery — judge whether the diff's actual location "
             "is the RIGHT one):"]
    if files:
        lines.append("  files: " + ", ".join(str(f) for f in files[:10]))
    if symbols:
        lines.append("  symbols: " + ", ".join(str(s) for s in symbols[:12]))
    return "\n".join(lines)


def _jury_review(task_id: int, path: str, key: str, title: str, criteria: list, diff: str,
                 on_event, impact: str = "", context: str = "", dev_summary: str = "",
                 test_output: str = "", request: str = "", description: str = "",
                 localization: str = "", *, deadline: float | None = None) -> tuple[dict, str, dict]:
    """Review by the jury: N specialized judges in parallel, then a foreperson.

    Each juror is billed to its OWN AgentRun so the Costs page shows what the
    panel actually costs per judge (a jury silently multiplies the review stage's
    bill; hiding that in one row would be dishonest). The run this is called
    from carries the foreperson's usage and the final verdict.

    Returns (result, label, decision)."""
    def _bill(op) -> None:
        rid, t0 = agent_runner.start_run(task_id, "review", subrun=True)
        agent_runner.set_model(rid, f"{op.name} · {providers.label(op.provider, op.model)}")
        agent_runner.log(rid, "warn" if op.error else "info",
                         op.error or (op.summary or f"{op.name}: {op.verdict}"))
        for f in op.findings:
            agent_runner.log(rid, "info",
                             f"[{f['severity']} · {f['confidence']:.0%}] {f['title']}"
                             + (f" — {f['location']}" if f["location"] else ""))
        agent_runner.finish_run(rid, task_id, t0, tokens_in=op.tokens_in,
                                tokens_out=op.tokens_out, cost=op.cost,
                                error=op.error or None, duration_ms=op.duration_ms)

    res = jury.review(key, title, criteria, diff, workdir=path, context=context, impact=impact,
                      dev_summary=dev_summary, test_output=test_output, request=request,
                      description=description, localization=localization,
                      on_event=on_event, on_opinion=_bill, deadline=deadline)
    decision = res["decision"]
    n = len(res["opinions"])
    label = f"jury ({n} judge{'s' if n != 1 else ''}) → " + (
        decision.get("foreperson") or providers.label(
            settings.jury_synthesis_provider or settings.review_provider,
            settings.jury_synthesis_model or settings.review_model))
    return res, label, decision


def _review_agent(path: str, key: str, criteria: list, diff: str, on_event,
                  impact: str = "", *, deadline: float | None = None,
                  diff_only: bool = False) -> tuple[dict, str]:
    """Single-reviewer path (jury disabled), with an explicit INCONCLUSIVE
    outcome: when the reviewer can't run at all (network/provider failure, even
    after in-call retries), retry once, then stamp a loud INCONCLUSIVE verdict
    instead of an empty summary. A blank review_summary reads as 'no issues'
    downstream (board, PR body, write-back) — which is how an unreviewed
    delivery once shipped looking clean."""
    limits = {"deadline": deadline} if deadline is not None else {}
    if diff_only:
        limits["diff_only"] = True
    res, provider = _review_once(path, key, criteria, diff, on_event, impact=impact, **limits)
    if _inconclusive(res) and llm.remaining_timeout(deadline, 21) >= 21:
        on_event("warn", f"Review agent could not run ({(res.get('error') or '')[:80]}) — retrying once")
        time.sleep(20)
        failed = res
        res, provider = _review_once(path, key, criteria, diff, on_event, impact=impact, **limits)
        llm.carry_usage(res, failed)
    if _inconclusive(res):
        res["text"] = (f"VERDICT: INCONCLUSIVE — the review agent could not run "
                       f"({(res.get('error') or 'unknown error')[:160]}). "
                       "This change has NOT been code-reviewed.")
        on_event("error", "Review INCONCLUSIVE — this delivery has NOT been code-reviewed")
    return res, provider


def _impact_brief(repo_url: str, path: str, *, impact: dict | None = None) -> str:
    """Call-graph impact of this branch's committed changes (graph
    detect_changes since origin's default branch): the symbols the change can
    actually affect. Focuses QA/Review on the real blast radius instead of
    re-auditing the whole repo — and away from pre-existing issues elsewhere."""
    if impact is None:
        try:
            impact = graph.impact(repo_url, since=f"origin/{git_ops.default_branch(path)}")
        except Exception:  # noqa: BLE001
            return ""
    syms = (impact or {}).get("impacted_symbols") or []
    if not syms:
        return ""
    # Name each impacted symbol's CALL SITES, not just the symbol. A reviewer
    # reasoning about "does this edit reach the render path or only the
    # measurement path?" is guessing without them — and a juror guessing wrong
    # costs a full Dev+QA+Review round (observed live on rich: a blocking
    # finding claimed a helper was measurement-only when the graph shows both
    # _measure_column and _render calling it).
    rows: list[str] = []
    slug = Path(path).name
    use_graph = graph.available()
    for s in syms[:20]:
        name = s.get("name")
        row = f"  {name} ({str(s.get('label', '')).lower()}, {s.get('file')})"
        calls = graph.callers(slug, str(name), limit=4) if (use_graph and name) else []
        if calls:
            row += "\n      called from: " + "; ".join(
                f"{c['file_path']}:{c['start_line'] or '?'} ({c['name']})" for c in calls)
        rows.append(row)
    return ("Impact analysis from the repository call graph. Use the listed symbols and "
            "call sites to guide verification, and check whether important paths are missing.\n"
            + "\n".join(rows))


def _qa_agent(key: str, title: str, criteria: list, diff: str, test_out: str, on_event,
              impact: str = "", path: str = "", *, deadline: float | None = None,
              requirements: str = "") -> dict:
    """QA with the same explicit INCONCLUSIVE outcome as _review_agent, and the
    same one-shot reachback the jurors get: QA judges correctness against code it
    can only see a diff of, so it may ask the index before deciding."""
    user = prompts.qa_user(key, title, criteria, diff, test_out, requirements) \
        + (f"\n\n{impact}" if impact else "")
    if settings.jury_tool_calls > 0 and path:
        user += "\n" + kb_tools.evidence_block()
    # The case is the cacheable part: the reachback follow-up below re-sends it
    # verbatim, and a revise round re-sends most of it again next attempt.
    def ask(tail: str = "") -> dict:
        timeout = llm.remaining_timeout(deadline, 180)
        if not timeout:
            return {"text": "", "error": "QA time budget exhausted"}
        return llm.chat(prompts.QA_SYSTEM, tail, provider=settings.qa_provider,
                        model=settings.qa_model, cache_prefix=user, timeout=timeout, deadline=deadline)

    qa = ask()
    requests = kb_tools.parse_requests(qa.get("text") or "")
    # An answer that is ONLY lookups is a question, not a verdict — answer it and
    # ask once more. A reply that already reached a verdict stands: paying for a
    # second opinion from the same model on the same evidence buys nothing.
    if requests and settings.jury_tool_calls > 0 and path and _qa_verdict(qa.get("text")) is None:
        answers = kb_tools.run_requests(Path(path).name, path, requests,
                                        limit=settings.jury_tool_calls)
        if answers:
            on_event("info", "QA queried the index: "
                             + ", ".join(f"{n} {a[:40]}" for n, a in requests[:3]))
            # Same prefix, new tail — so this call reads the case back out of the
            # cache the first one just paid to write instead of buying it twice.
            qa = llm.carry_usage(ask(
                f"\n\n{answers}\n\nNow give your verdict. Do not request more lookups."
            ), qa)
    if _inconclusive(qa) and llm.remaining_timeout(deadline, 200) >= 200:
        on_event("warn", f"QA agent could not run ({(qa.get('error') or '')[:80]}) — retrying once")
        time.sleep(20)
        qa = llm.carry_usage(ask(), qa)
    if _qa_verdict(qa.get("text")) is None:
        if qa.get("text"):
            qa["raw_text"] = qa["text"]
        error = qa.get("error") or "the QA agent returned no unambiguous verdict"
        qa["error"] = error
        qa["text"] = f"VERDICT: INCONCLUSIVE ({error[:160]}). QA could not verify this change."
        on_event("error", "QA INCONCLUSIVE: this delivery has not been verified")
    return qa


# Bounded automated back-and-forth: if Review requests changes (or QA fails),
# feed the feedback back to Dev and re-run QA+Review, up to this many rounds.
# Runtime-configurable (Settings → Pipeline); read at loop entry so an edit
# mid-flight applies to the next run, not the one in progress.
def _max_revision_rounds() -> int:
    return max(0, int(settings.max_revision_rounds))


def _review_changes_requested(text: str) -> bool:
    return "CHANGES REQUESTED" in (text or "").upper()


def _inconclusive_verdict(text: str) -> bool:
    return "INCONCLUSIVE" in (text or "").upper()


_qa_verdict = delivery_verdicts.qa_verdict


def _qa_failed(text: str | None) -> bool:
    return _qa_verdict(text) == "FAIL"


def _dev_revise(path: str, key: str, title: str, criteria: list, review_text: str,
                qa_text: str, on_event, context: str = "",
                affected_files: list | None = None, target_symbols: list | None = None,
                diff: str = "", test_cmd: str = "", plan_obj: dict | None = None,
                *, deadline: float | None = None) -> tuple[dict, str]:
    """Revision Dev pass: edit the already-committed change to address feedback.
    Inherits the verified localization (affected_files/target_symbols), the plan,
    and the current branch diff, so the reviser edits the right files instead of
    scraping paths out of review prose (which produced zero-change revisions)."""
    provider = settings.dev_provider
    backend = providers.agent_backend(provider)
    prompt = prompts.revise(key, title, criteria, review_text, qa_text, context, test_cmd=test_cmd,
                            tools_cmd=_install_dev_tools(path, on_event) if backend else "",
                            plan=planner.as_prompt(plan_obj or {}),
                            verified=_verified_locations(path, affected_files, target_symbols))
    if backend:
        if backend == "claude-code":
            model = settings.dev_model if settings.dev_model in _CLI_ALIASES else settings.claude_model
        else:
            model = _agent_model(provider, backend, settings.dev_model)
        label = _agent_label(provider, model)
        on_event("info", f"Dev model: {label} (revision)")
        res = _run_agent_with_budget(backend, path, prompt, on_event, model=model, deadline=deadline)
        if (res["error"] and _is_transient(res["error"])
                and llm.remaining_timeout(deadline, 16) >= 16):
            on_event("warn", f"{backend} transient error ({res['error'][:80]}) — retrying once")
            time.sleep(15)
            failed = res
            res = llm.carry_usage(
                _run_agent_with_budget(backend, path, prompt, on_event, model=model, deadline=deadline), failed)
        if not res["error"] or not _backend_unavailable(backend, res["error"]):
            return res, label
        on_event("warn", f"{backend} unavailable — HTTP coding agent for revision")
        fb_provider, fb_model = _auto_http_target()
    else:
        fb_provider, fb_model = provider, settings.dev_model
    # OpenAI-compatible path: feedback becomes the task; the current diff rides in the context.
    desc = (f"REVISION of an already-committed change (see the current branch diff in the "
            f"repository knowledge below). Address this reviewer feedback:\n{review_text[:4000]}\n\n"
            f"QA findings:\n{qa_text[:2000]}")
    ctx = f"Current branch diff (the change being revised):\n```diff\n{diff[:8000]}\n```\n\n{context}"
    cr = openai_agent.code(path, key, title, desc, criteria, on_event, provider=fb_provider,
                           model=fb_model, context=ctx,
                           affected_files=affected_files, target_symbols=target_symbols, deadline=deadline)
    return ({"text": cr["summary"], "tokens_in": cr["tokens_in"], "tokens_out": cr["tokens_out"],
             "cost": cr["cost"], "error": cr["error"]}, providers.label(fb_provider, fb_model))


def _update(task_id: int, **fields) -> None:
    with Session(engine) as db:
        task = db.get(Task, task_id)
        if task is None:
            return
        for k, v in fields.items():
            setattr(task, k, v)
        task.updated_at = utcnow()
        db.add(task)
        db.commit()
    # Lets an attached terminal client redraw the stage timeline the moment a
    # task moves, rather than noticing on its next poll.
    events.publish("task.updated", task_id=task_id, fields=fields)


def _update_all(ids: list[int], **fields) -> None:
    for i in ids:
        _update(i, **fields)


def _load(task_id: int) -> tuple[dict, str] | None:
    with Session(engine) as db:
        task = db.get(Task, task_id)
        if task is None:
            return None
        repo = db.get(Repo, task.repo_id)
        info = {
            "key": task.key, "title": task.title, "description": task.description or "",
            "criteria": task.acceptance_criteria or [],
            "affected_files": task.affected_files or [],
            "target_symbols": task.target_symbols or [],
        }
        return info, (repo.git_url if repo else "")




def run_scope(session_id: int) -> bool:
    """Run one Scope with exclusive ownership until the worker finishes."""
    with Session(engine) as db, scope_state.run_lock(db, session_id) as acquired:
        if not acquired:
            logger.info("run_scope %s is already active", session_id)
            return False
        session = db.get(ScopeSession, session_id)
        repo = db.get(Repo, session.repo_id) if session else None
        repo_url = repo.git_url if repo else ""
        db.close()
        if not repo_url:
            return _run_scope_locked(session_id)
        with git_ops.repo_lock(repo_url):
            return _run_scope_locked(session_id)


def _mark_scope_blocked(session_id: int, reason: str, *, task_ids: list[int], revision: int,
                        preserve_review: bool = False) -> None:
    """Record the failure on the tickets this run claimed."""
    with Session(engine) as db:
        tasks = db.exec(select(Task).where(Task.session_id == session_id, Task.id.in_(task_ids))).all()
        message = f"PIPELINE BLOCKED — {reason[:1000]}"
        for task in tasks:
            if task.status not in (TaskStatus.pr.value, TaskStatus.done.value):
                task.status = TaskStatus.blocked.value
                task.current_agent = None
                if preserve_review and task.review_summary:
                    task.review_summary = f"{message}\n\n{task.review_summary}"
                else:
                    task.review_summary = message
                task.updated_at = utcnow()
                db.add(task)
        db.execute(update(ScopeSession).where(
            ScopeSession.id == session_id, ScopeSession.scope_revision == revision,
            ScopeSession.status != "delivered",
        ).values(status="failed"))
        db.commit()


class _ScopeBudgetExhausted(RuntimeError):
    pass


def _require_scope_time(deadline: float | None, phase: str, limit: int = 600) -> int:
    timeout = llm.remaining_timeout(deadline, limit)
    if not timeout:
        raise _ScopeBudgetExhausted(f"Scope time budget exhausted before {phase}")
    return timeout


def _mark_scope_no_changes(session_id: int, ids: list[int], revision: int) -> None:
    with Session(engine) as db:
        scope_state.guard_edit(db, session_id, revision)
        tasks = db.exec(select(Task).where(Task.id.in_(ids))).all()
        for task in tasks:
            task.status = TaskStatus.no_changes.value
            task.current_agent = None
            task.qa_summary = ""
            task.review_summary = "No code changes produced. Nothing delivered."
            task.review_findings = {}
            task.updated_at = utcnow()
        session = db.get(ScopeSession, session_id)
        if session is not None:
            session.status = "no_changes"
        db.commit()


@dataclass(frozen=True)
class _ScopeRun:
    session_id: int
    revision: int
    repo_url: str
    title: str
    requirement_summary: str
    request: str
    subtasks: list[dict]

    @property
    def task_ids(self) -> list[int]:
        return [ticket["id"] for ticket in self.subtasks]

    def block(self, reason: str, *, preserve_review: bool = False) -> None:
        _mark_scope_blocked(self.session_id, reason, task_ids=self.task_ids, revision=self.revision,
                            preserve_review=preserve_review)

    def require_current(self) -> None:
        with Session(engine) as db:
            scope = db.get(ScopeSession, self.session_id)
            if scope is None or scope.scope_revision != self.revision:
                raise conflict("The scope changed during this run. Draft tickets for the new scope.")


def _claim_scope_run(session_id: int) -> _ScopeRun | None:
    with Session(engine) as db:
        scope = db.get(ScopeSession, session_id)
        if scope is None:
            return None
        revision = scope.scope_revision
        scope_state.guard_edit(db, session_id, revision)
        tasks = scope_state.ready_tasks(db, scope)
        if not tasks:
            return None
        repo = db.get(Repo, scope.repo_id)
        title = scope.title or f"Scope #{session_id}"
        run = _ScopeRun(
            session_id, revision, repo.git_url if repo else "", title, scope.requirement_summary or title,
            scope.locked_request or "",
            [{"id": t.id, "key": t.key, "title": t.title, "description": t.description or "",
              "criteria": t.acceptance_criteria or [], "affected_files": t.affected_files or [],
              "target_symbols": t.target_symbols or [],
              "executable_acceptance": t.executable_acceptance} for t in tasks],
        )
        scope.status = "scoped"
        for task in tasks:
            task.scope_revision = revision
            task.status = TaskStatus.in_dev.value
            task.review_findings = {}
        db.commit()
        return run


def _run_scope_locked(session_id: int) -> bool:
    try:
        run = _claim_scope_run(session_id)
    except CoreError as exc:
        logger.info("run_scope %s was not started: %s", session_id, exc)
        return False
    if run is None:
        logger.info("run_scope %s: no approved subtasks", session_id)
        return False
    try:
        return bool(_run_scope_locked_impl(run))
    except (_ScopeBudgetExhausted, CoreError) as exc:
        run.block(str(exc), preserve_review=True)
    except Exception as exc:  # noqa: BLE001 — persist failure before the worker exits
        logger.exception("run_scope %s failed unexpectedly", session_id)
        run.block(f"unexpected pipeline error: {exc}")
    return False


_REVISION_VERIFICATION_SECONDS = 30


def _revision_feedback(decision: dict, review: str, qa: str, regressions: set[str],
                       criteria: list[str]) -> tuple[str, str]:
    if decision:
        valid_ids = set(re.findall(r"\bAC-[a-f0-9]{10}\b", "\n".join(criteria)))
        blockers = []
        for finding in decision.get("blocking") or []:
            refs = ", ".join(key for key in finding.get("criterion_ids", []) if key in valid_ids)
            parts = (finding.get("title"), refs, finding.get("location"), finding.get("evidence"),
                     finding.get("why_it_matters"), finding.get("suggestion"))
            blockers.append(" — ".join(filter(None, parts)))
        review = "\n".join(blockers)
    qa = qa if _qa_failed(qa) else ""
    if regressions:
        qa = "Observed failing tests to rerun:\n" + "\n".join(sorted(regressions)) + "\n\n" + qa
    return review, qa


def _reproduce_new_regression(
    path: str, base: str, candidate: str, regressions: set[str], baseline_passed: set[str],
    pytest_python: str | None, deadline: float | None,
) -> git_ops.TestSuiteResult | None:
    """Require a known baseline pass and a repeat failure of the unchanged test."""
    if not pytest_python or len(regressions) != 1 or not regressions <= baseline_passed:
        return None
    node = next(iter(regressions))
    file, separator, selector = node.partition("::")
    if not separator or not selector or not file.endswith(".py"):
        return None
    probe_deadline = time.monotonic() + 30
    if deadline is not None:
        probe_deadline = min(probe_deadline, deadline - _REVISION_VERIFICATION_SECONDS)
    try:
        timeout = llm.remaining_timeout(probe_deadline, 30)
        if not timeout or file in git_ops.diff_names(
            path, base=base, ref=candidate, detect_renames=False, timeout=timeout,
        ):
            return None
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    timeout = llm.remaining_timeout(probe_deadline, 30)
    if not timeout:
        return None
    probe = git_ops.run_test_suite(
        path, [file], timeout, pytest_node=node, pytest_python=pytest_python, deadline=probe_deadline,
    )
    return probe if probe.passed is False and node in (probe.failing_ids or set()) else None


def _run_scope_locked_impl(run: _ScopeRun) -> bool | None:
    """Implement and verify the claimed ticket batch against its locked scope."""
    session_id = run.session_id
    repo_url = run.repo_url
    subs = run.subtasks
    scope_title = run.title
    requirement_summary = run.requirement_summary
    budget = settings.pipeline_budget_seconds
    deadline = time.monotonic() + budget if budget > 0 else None
    limits = {"deadline": deadline} if deadline is not None else {}
    ids = run.task_ids
    all_criteria = list(dict.fromkeys(str(c) for s in subs for c in s["criteria"]))
    adaptive_review = settings.jury_adaptive_enabled and jury.enabled()
    request = run.request
    requirements = prompts.requirements_context(request, requirement_summary)

    try:
        path = git_ops.ensure_clone(repo_url)
        branch = f"agent/scope-{session_id}"
        git_ops.checkout_branch(path, branch)
        base_sha = git_ops.rev_parse(path)
        if not base_sha:
            raise RuntimeError("Could not resolve the base commit")
    except Exception as exc:  # noqa: BLE001
        logger.error("run_scope %s workspace prep failed: %s", session_id, exc)
        run.block(f"workspace preparation failed: {exc}")
        return

    # --- Dev: ONE work order for the whole scope ---
    # Fragmenting a feature into per-ticket Dev runs is what produced "flag
    # registered but never threaded through": no single run ever saw the whole
    # feature. One Dev session gets every subtask + criteria and can wire the
    # change end-to-end; tickets stay as tracking/approval artifacts.
    rep = subs[0]["id"]  # scope-level Dev/QA/Review/PR runs hang off the first subtask
    all_files = list(dict.fromkeys(f for s in subs for f in s["affected_files"]))
    all_symbols = list(dict.fromkeys(y for s in subs for y in s["target_symbols"]))
    desc = "\n\n".join(
        f"Subtask {s['key']}: {s['title']}\n{s['description']}\nAcceptance criteria:\n"
        + ("\n".join(f"- {c}" for c in s["criteria"]) or "- (use your judgment)")
        for s in subs)
    work = {"key": f"scope-{session_id}", "title": scope_title, "description": desc,
            "criteria": all_criteria, "requirements": requirements, "affected_files": all_files,
            "target_symbols": all_symbols, "is_scope": True}

    _update_all(ids, status=TaskStatus.in_dev.value, branch=branch, review_findings={})

    # --- Refresh the knowledge layers, then plan — both before Dev opens ---
    # The plan's localization REPLACES whatever the tickets carried, rather than
    # supplementing it: the PM works from summaries and never opens the code,
    # while the Planner queried the graph and had every symbol it named verified
    # against the real repo. Two sources of "which file" is how a Dev agent ends
    # up editing three.
    plan_obj = {}
    contract = None
    confirmed = subs[0].get("executable_acceptance") if len(subs) == 1 else None
    frozen_contracts = []
    for sub in subs:
        pin = sub.get("executable_acceptance")
        if not pin:
            continue
        approved = fast_path.resolve_fields(path, pin["file"], pin["symbol"], pin["node"],
                                            settings.fast_path_acceptance_dir)
        if approved is None or approved.digest != pin["test_sha256"]:
            run.block("Confirmed executable acceptance changed or could not be resolved. "
                      "Restore the confirmed test or confirm the new evidence on a new draft.")
            return
        frozen_contracts.append(approved)
    if settings.fast_path_enabled and len(subs) == 1:
        if confirmed:
            contract = frozen_contracts[0]
        elif len(all_criteria) == 1:
            contract = fast_path.resolve(path, all_criteria[0], settings.fast_path_acceptance_dir)
        if contract:
            reproduced = fast_path.probe(path, git_ops.test_python(path), contract, deadline)
            if git_ops.rev_parse(path) != base_sha or not git_ops.is_clean_worktree(path):
                run.block("Acceptance test changed the clean baseline")
                return
            if reproduced is not False:
                contract = None
    if contract:
        all_files = [contract.file]
        all_symbols = [f"{contract.file}::{contract.symbol}"]
        localization = {"affected_files": all_files, "target_symbols": all_symbols}
        work.update(localization, local_acceptance=True)
        work["description"] += f"\n\nOperator-approved test {contract.node} reproduced the issue on the baseline."
        _update_all(ids, **localization)
    else:
        _require_scope_time(deadline, "Planner")
        plan_obj = _refresh_and_plan(session_id, rep, repo_url, path, {
            "summary": requirement_summary,
            "scope_revision": run.revision,
            "original_request": request,
            "acceptance_criteria": all_criteria,
        }, subs, **limits)
    if plan_obj:
        plan_files, plan_symbols = planner.targets(plan_obj)
        if plan_files or plan_symbols:
            all_files, all_symbols = plan_files, plan_symbols
            localization = {"affected_files": plan_files, "target_symbols": plan_symbols}
            work.update(localization)
            _update_all(ids, **localization)
    work["plan"] = plan_obj

    run.require_current()
    _require_scope_time(deadline, "Dev preparation")
    rid, t0 = agent_runner.start_run(rep, "dev")
    agent_runner.log(rid, "info", f"Dev agent implementing {len(subs)} subtask(s) on {branch}")
    baseline_passed: set[str] = set()
    try:
        kb = "" if contract else _kb_context(repo_url, work, agent_runner.logger_for(rid))
        if contract:
            agent_runner.log(rid, "info", f"Local acceptance verified; located {all_symbols[0]}")
        _require_scope_time(deadline, "test environment preparation")
        # Collect failing tests on the clean tree before Dev can change it.
        pytest_baseline = _clean_pytest_baseline(path)
        baseline_fail = None
        if not pytest_baseline:
            baseline_timeout = _require_scope_time(deadline, "baseline tests")
            baseline_fail = git_ops.failing_tests(
                path, timeout=baseline_timeout, passed_ids=baseline_passed, **limits,
            )
        # The baseline may have provisioned a pytest interpreter. Reuse it for Dev.
        test_cmd = _test_cmd(path)
        dev_python = (git_ops.existing_pytest_python(path)
                      if test_cmd.startswith("& '") and "-m pytest" in test_cmd else None)
        if test_cmd:
            agent_runner.log(rid, "info", f"Repo test env ready: {test_cmd}")
        acceptance_node = None
        if not contract and len(subs) == 1 and len(all_criteria) == 1:
            acceptance_node = _prepare_acceptance_test(
                path, base_sha, all_criteria[0], baseline_fail, pytest_baseline, deadline,
            )
        if acceptance_node:
            evidence = f"Baseline reproduction: {acceptance_node} failed on commit {base_sha}."
            work["description"] += f"\n\n{evidence}"
            agent_runner.log(rid, "info", evidence)
        frozen_base = None
        isolated_env = False
        frozen_history = []
        if contract and not frozen_contracts:
            frozen_contracts.append(contract)
        runner = lang.detect_runner(Path(path))
        if frozen_contracts or (runner and runner.kind == "python" and git_ops._has_pytest_suite(Path(path))):
            try:
                isolated_env = frozen_pytest.needs_environment(path)
                frozen_base = frozen_pytest.snapshot(
                    path, base_sha, None, frozen_contracts, deadline, isolated_env,
                )
            except frozen_pytest.Incomplete as exc:
                reason = f"Frozen baseline verification incomplete: {exc}"
                agent_runner.finish_run(rid, rep, t0, error=reason)
                run.block(reason)
                return
            agent_runner.log(rid, "info", f"Frozen baseline: {len(frozen_base.passed)} passes, "
                             f"{len(frozen_contracts)} independent checks reproduced")
        _require_scope_time(deadline, "Dev")
        run.require_current()
    except (_ScopeBudgetExhausted, CoreError) as exc:
        agent_runner.finish_run(rid, rep, t0, error=str(exc))
        raise
    baseline_suites: dict[tuple[str, ...], git_ops.TestSuiteResult] = {}
    if baseline_fail:
        agent_runner.log(rid, "warn",
                         f"{len(baseline_fail)} test(s) already fail on clean "
                         f"{git_ops.default_branch(path)} — QA will discount these as pre-existing")
    dev_limits = limits
    if contract and deadline is not None and deadline - time.monotonic() > 180:
        dev_limits = {"deadline": deadline - 120}
    res, dev_label = _dev_agent(path, work["key"], work, agent_runner.logger_for(rid), kb, test_cmd,
                                **dev_limits)
    agent_runner.set_model(rid, dev_label)
    committed = git_ops.add_commit(path, f"scope-{session_id}: {scope_title[:60]}")
    if committed and dev_python:
        _focused_dev_tests(path, base_sha, dev_python, res, rid, deadline)
    agent_runner.log(rid, "success" if committed else "warn",
                     "Committed changes" if committed else "No file changes produced")
    agent_runner.finish_run(rid, rep, t0, tokens_in=res["tokens_in"], tokens_out=res["tokens_out"],
                            cost=res["cost"], error=res["error"])
    _require_scope_time(deadline, "QA")
    run.require_current()
    if _should_stop_after_dev(res, committed):
        # ANY Dev failure stops the scope — not just one that wrote nothing.
        # This used to require `and not committed`, so an agent killed part-way
        # through (a quota cutoff after 865s and 1.2M tokens, observed live) had
        # already written files, `committed` was True, and the `and` let the run
        # walk into QA to judge a half-finished change. A partial edit set from
        # a killed agent is debris, not a deliverable, and the jury cannot tell
        # the difference from the diff alone.
        partial = " (partial changes were committed and will be discarded)" if committed else ""
        message = f"Dev failed: {res['error'][:400]}"
        logger.error("run_scope %s: %s%s — stopping before QA", session_id, message, partial)
        agent_runner.log(rid, "error", f"{message}{partial} — stopping before QA")
        # Recovery: undo the in_dev marker on every subtask so the scope is
        # immediately re-runnable (no manual DB reset needed). checkout_branch
        # resets the branch from origin's default on the next run, so the
        # partial commit above cannot leak into it.
        _update_all(ids, status=TaskStatus.scoped.value, review_summary=message)
        return

    # --- QA + Review with a bounded revise loop: on CHANGES REQUESTED or QA FAIL,
    #     feed the feedback back to Dev, re-commit, and re-run — up to N rounds. ---
    qa_text = ""
    rev_text = ""
    max_rounds = _max_revision_rounds()
    previous_diff = ""
    previous_regressions: set[str] = set()
    previous_pytest = None
    for attempt in range(max_rounds + 1):
        run.require_current()
        candidate_sha = git_ops.rev_parse(path, f"refs/heads/{branch}")
        if (not candidate_sha or git_ops.rev_parse(path) != candidate_sha
                or not git_ops.is_clean_worktree(path)):
            run.block("QA requires a clean working tree at the candidate commit")
            return
        diff = git_ops.diff(path, base=base_sha, ref=candidate_sha, check=True)
        if attempt and diff == previous_diff:
            run.block("Revision patch did not change", preserve_review=True)
            return
        if not diff.strip():
            if attempt:
                run.block("Revision removed the candidate patch", preserve_review=True)
                return
            _mark_scope_no_changes(session_id, ids, run.revision)
            logger.info("run_scope %s ended with no patch", session_id)
            return
        if previous_pytest and len(previous_regressions) == 1:
            node = next(iter(previous_regressions))
            file, separator, selector = node.partition("::")
            if separator and selector and file.endswith(".py"):
                timeout = _require_scope_time(deadline, "regression retest")
                probe = git_ops.run_test_suite(
                    path, [file], timeout, pytest_node=node, pytest_python=previous_pytest, **limits,
                )
                if probe.passed is not True:
                    reason = (f"Revision still fails {node}" if node in (probe.failing_ids or set()) else
                              f"Could not verify previously failing test {node} ({probe.reason or 'unverified'})")
                    run.block(reason, preserve_review=True)
                    return
        test_timeout = _require_scope_time(deadline, "QA tests")

        # QA over the whole scope diff
        _update_all(ids, status=TaskStatus.qa.value)
        rid, t0 = agent_runner.start_run(rep, "qa")
        frozen_failure = ""
        if frozen_base is not None:
            try:
                isolated = frozen_pytest.snapshot(
                    path, base_sha, candidate_sha, frozen_contracts, deadline, isolated_env,
                    frozen_base.test_files,
                )
            except frozen_pytest.Incomplete as exc:
                reason = f"Frozen candidate verification incomplete: {exc}"
                agent_runner.finish_run(rid, rep, t0, error=reason)
                run.block(reason, preserve_review=True)
                return
            report = frozen_pytest.compare(frozen_base, isolated)
            frozen_history.append({"candidate_sha": candidate_sha, **report})
            if report["regressions"]:
                details = "\n".join(f"{node}\n{trace}" for node, trace in report["evidence"].items())
                if "failed" in report["acceptance"].values():
                    details = "Independent acceptance did not pass\n" + details
                frozen_failure = (
                    f"Frozen pytest failed on {candidate_sha} against {base_sha}. "
                    "Only production sources were applied. Restore compatibility in production code. "
                    "Do not weaken or replace the original test assertions.\n" + details
                )
            agent_runner.log(rid, "error" if frozen_failure else "success",
                             frozen_failure or "Frozen pytest: no new failures; all approved checks passed")
        local_attempt = contract is not None and attempt == 0
        test_paths = None if local_attempt else _scoped_test_paths(path, candidate_sha, pytest_baseline)
        comparison_ready = True
        if pytest_baseline:
            if test_paths:
                key = tuple(test_paths)
                if key not in baseline_suites:
                    baseline_suites[key] = git_ops.run_test_suite(
                        pytest_baseline, test_paths, timeout=test_timeout, record_passes=True, **limits,
                    )
                baseline_suite = baseline_suites[key]
                if baseline_suite.passed is None:
                    agent_runner.log(rid, "warn", "Targeted pytest baseline did not complete; using the full suite")
                    test_paths = None
            if not test_paths:
                test_timeout = llm.remaining_timeout(deadline, 600)
                if test_timeout and () not in baseline_suites:
                    baseline_suites[()] = git_ops.run_test_suite(
                        pytest_baseline, timeout=test_timeout, record_passes=True, **limits,
                    )
                baseline_suite = baseline_suites.get(())
            baseline_fail = baseline_suite.failing_ids if baseline_suite else None
            baseline_passed = (baseline_suite.passed_ids or set()) if baseline_suite else set()
            comparison_ready = baseline_suite is not None and (
                baseline_suite.passed is True or bool(baseline_fail)
            )
            agent_runner.log(
                rid, "info" if comparison_ready else "warn",
                f"Clean pytest baseline: {len(baseline_fail or set())} pre-existing failure(s)"
                if comparison_ready else "Clean pytest baseline could not be verified",
            )
            test_timeout = llm.remaining_timeout(deadline, 600)
            if not test_timeout:
                agent_runner.finish_run(rid, rep, t0, error="Scope time budget exhausted during baseline QA")
                run.block("Scope time budget exhausted during baseline QA")
                return
        if test_paths:
            agent_runner.log(rid, "info", "Targeted QA paths: " + ", ".join(test_paths))
        suite = git_ops.run_test_suite(
            path, test_paths, timeout=test_timeout, **limits,
            **({"record_passes": True} if local_attempt else {}),
        )
        passed, test_out = suite.passed, suite.output
        shifted = {}
        if passed is False and baseline_fail:
            now_fail = suite.failing_ids
            if test_paths and not pytest_baseline:
                # The baseline covers the full suite. Preserve the full-suite
                # comparison when QA originally ran only a subset of it.
                remaining = llm.remaining_timeout(deadline, 600)
                now_fail = git_ops.failing_tests(path, timeout=remaining, **limits) if remaining else None
            if now_fail is None or not now_fail:
                banner = ("REGRESSION CHECK: no failing test IDs available for comparison "
                          "with the baseline. The original failure is unresolved.\n\n")
            else:
                if suite.pytest_python and now_fail - baseline_fail:
                    shifted = pytest_ids.shifted_failures(
                        path, base_sha, candidate_sha, baseline_fail, now_fail,
                    )
                    # A known passing node turning red always requires investigation.
                    for node in baseline_passed.intersection(shifted):
                        del shifted[node]
                new_fail = sorted(now_fail - baseline_fail - shifted.keys())
                if new_fail:
                    banner = ("REGRESSION CHECK: this change introduced " f"{len(new_fail)} NEW "
                              "test failure(s) not present before it — judge ONLY these, the rest are "
                              "pre-existing:\n  " + "\n  ".join(new_fail[:25]) + "\n\n")
                else:
                    banner = ("REGRESSION CHECK: all failing tests below also failed on the clean tree. "
                              "This change introduced no new failures.\n\n")
                if shifted:
                    banner += f"Matched {len(shifted)} renumbered pytest case(s) to baseline failures.\n\n"
                passed = not new_fail
            test_out = banner + test_out
        agent_runner.log(rid, "success" if passed else ("warn" if passed is None else "error"),
                         f"Tests: {_test_outcome(passed, test_out)}")
        if test_paths:
            test_out = "Targeted test run for changed files: " + ", ".join(test_paths) + "\n\n" + test_out

        regressions = set()
        if passed is False:
            regressions = (suite.failing_ids or set()) - (baseline_fail or set()) - shifted.keys()
        if frozen_failure:
            passed = False
            test_out = frozen_failure + "\n" + test_out
        repeated = previous_regressions & regressions
        if repeated:
            reason = "Revision still fails: " + ", ".join(sorted(repeated))
            agent_runner.finish_run(rid, rep, t0, error=reason)
            run.block(reason, preserve_review=True)
            return
        if passed is None or not comparison_ready:
            reason = (
                f"Test verification incomplete ({suite.reason or _test_outcome(passed, test_out)})"
                if passed is None else "Clean test baseline could not be verified"
            )
            _update_all(ids, qa_summary=f"VERDICT: INCONCLUSIVE\n{reason}\n\n{test_out}")
            agent_runner.finish_run(rid, rep, t0, error=reason)
            run.block(reason, preserve_review=True)
            return
        wants_fast_path = attempt == 0 and settings.fast_path_enabled
        acceptance_check = None
        if acceptance_node and suite.passed is True and suite.pytest_python and not test_paths:
            acceptance_check = _verify_candidate_acceptance(
                path, base_sha, candidate_sha, all_files, all_symbols, acceptance_node,
                baseline_fail, deadline, suite.pytest_python,
                max_files=3, max_lines=180,
            )
        verification = {
            "base_sha": base_sha,
            "candidate_sha": candidate_sha,
            "scope_revision": run.revision,
            "approved_criteria": all_criteria,
            "test_scope": "targeted" if test_paths else "repository",
            "test_paths": test_paths or [],
            "test_outcome": "passed" if suite.passed and not frozen_failure else "failed",
            "baseline_failures": sorted(baseline_fail) if baseline_fail is not None else None,
            "failing_test_ids": sorted(suite.failing_ids or ()),
            "renumbered_baseline_failures": shifted,
            "frozen_pytest": list(frozen_history),
            "frozen_acceptance_sha256": {item.node: item.digest for item in frozen_contracts},
            "confirmed_regressions": sorted(regressions & baseline_passed),
        }
        evidence_summary = (
            f"Verification of {candidate_sha} against {base_sha}. "
            f"Test scope is {verification['test_scope']} and outcome is {verification['test_outcome']}."
        )
        acceptance_evidence = None
        fast_review = False
        if contract and not frozen_failure and (not suite.pytest_python or fast_path.probe(
            path, suite.pytest_python, contract, deadline,
        ) is not True):
            reason = f"Independent acceptance did not pass: {contract.node}"
            verification["acceptance_evidence"] = {
                "test_node": contract.node, "test_sha256": contract.digest,
                "baseline": {"commit": base_sha, "outcome": "failed"},
                "candidate": {"commit": candidate_sha, "outcome": "unverified"},
            }
            _update_all(ids, qa_summary=f"VERDICT: FAIL\n{reason}",
                        review_findings={"verification": verification})
            agent_runner.finish_run(rid, rep, t0, error=reason)
            run.block(reason, preserve_review=True)
            return
        if (local_attempt and passed is True and baseline_fail is not None and baseline_passed
                and baseline_passed <= (suite.passed_ids or set()) and suite.pytest_python
                and fast_path.candidate_ok(path, base_sha, candidate_sha, contract, deadline)):
            acceptance_evidence = {
                **({"criteria": all_criteria} if confirmed else {"criterion": all_criteria[0]}),
                "test_node": contract.node,
                "test_sha256": contract.digest,
                "baseline": {"commit": base_sha, "outcome": "failed"},
                "candidate": {"commit": candidate_sha, "outcome": "passed"},
                "repository_suite": "no_new_failures",
            }
            verification["acceptance_evidence"] = acceptance_evidence
            verification["localization"] = "local_symbol"
            evidence_summary = (
                f"Verification of {candidate_sha} against {base_sha}. "
                f"Approved external test {contract.node} failed on base and passed on candidate. "
                "The full repository suite preserved all baseline passes and found no new failures."
            )
            fast_review = True
        if acceptance_check is not None and not frozen_failure:
            acceptance = acceptance_check.test_node
            acceptance_evidence = {
                "criterion": all_criteria[0],
                "test_node": acceptance,
                "baseline": {"commit": base_sha, "outcome": "failed"},
                "candidate": {"commit": candidate_sha, "outcome": "passed"},
                "repository_suite": "passed",
            }
            verification["acceptance_evidence"] = acceptance_evidence
            evidence_summary += f" Approved acceptance test {acceptance} failed on base and passed on candidate."
            if (wants_fast_path and len(all_files) <= _FAST_PATH_MAX_FILES
                    and acceptance_check.changed_lines <= _FAST_PATH_MAX_LINES
                    and (deadline is None or time.monotonic() < deadline)):
                fast_review = True

        test_out = f"{evidence_summary}\n\n{test_out}"
        decision = {}
        rev_text = ""
        review_route = "direct_regression"
        if frozen_failure:
            regression_probe = git_ops.TestSuiteResult(False, frozen_failure)
        else:
            regression_probe = _reproduce_new_regression(
                path, base_sha, candidate_sha, regressions, baseline_passed, suite.pytest_python, deadline,
            )
        if fast_review:
            qa_text = f"VERDICT: PASS — FAST PATH\n{evidence_summary}"
            decision = {"acceptance_evidence": acceptance_evidence}
            _update_all(ids, qa_summary=qa_text)
            agent_runner.set_model(rid, "deterministic-gate")
            agent_runner.log(rid, "success", qa_text)
            agent_runner.finish_run(rid, rep, t0)

            run.require_current()
            _require_scope_time(deadline, "Fast path single review")
            _update_all(ids, status=TaskStatus.review.value)
            rid, t0 = agent_runner.start_run(rep, "review")
            review_route = "fast_path_single"
            rev, provider = _review_agent(
                path, work["key"], all_criteria, diff, agent_runner.logger_for(rid),
                impact=f"{requirements}\n\n{test_out}\n\nEnd with VERDICT: APPROVED or "
                       "VERDICT: CHANGES REQUESTED.", diff_only=True, **limits,
            )
            rev_text = rev["text"] if not rev["error"] else "VERDICT: INCONCLUSIVE"
            _update_all(ids, review_summary=rev_text)
            agent_runner.set_model(rid, _review_label(provider))
            agent_runner.finish_run(rid, rep, t0, tokens_in=rev["tokens_in"],
                                    tokens_out=rev["tokens_out"], cost=rev["cost"], error=rev["error"])
        elif regression_probe is not None:
            qa_text = (
                "VERDICT: FAIL\n"
                f"{regression_probe.output}"
            )
            _update_all(ids, qa_summary=qa_text, review_summary="")
            agent_runner.set_model(rid, "deterministic-regression")
            agent_runner.log(rid, "warn", "Verified regression; model QA and Review skipped for this candidate.")
            agent_runner.finish_run(rid, rep, t0)
        else:
            try:
                _require_scope_time(deadline, "QA impact analysis")
                candidate_impact = {}
                if acceptance_check is not None:
                    try:
                        candidate_impact = graph.impact(repo_url, since=base_sha) or {}
                    except Exception:  # noqa: BLE001 — missing impact evidence escalates review
                        pass
                    impact_text = _impact_brief(repo_url, path, impact=candidate_impact)
                else:
                    impact_text = _impact_brief(repo_url, path)
                _require_scope_time(deadline, "model QA")
            except _ScopeBudgetExhausted as exc:
                agent_runner.finish_run(rid, rep, t0, error=str(exc))
                raise
            # Leave half of the time still available to review the change.
            qa_deadline = deadline
            if deadline is not None:
                qa_deadline = (time.monotonic() + deadline) / 2
            qa = _qa_agent(f"scope-{session_id}", scope_title, all_criteria, diff, test_out,
                           agent_runner.logger_for(rid), impact=impact_text, path=path, deadline=qa_deadline,
                           requirements=requirements)
            agent_runner.set_model(rid, _qa_label())
            if qa.get("text"):
                agent_runner.log(rid, "info", qa["text"])  # full QA verdict for the log panel
            qa_text = qa.get("text", "")
            if passed is False:
                commentary = "\n".join(line for line in qa_text.splitlines() if _qa_verdict(line) is None)
                qa_text = (
                    "VERDICT: FAIL\nTest execution reported an unresolved failure.\n\n"
                    f"{test_out}\n\n{commentary}"
                )
            if qa_text:
                _update_all(ids, qa_summary=qa_text)  # errored calls keep the last good verdict
            agent_runner.finish_run(rid, rep, t0, tokens_in=qa.get("tokens_in", 0), tokens_out=qa.get("tokens_out", 0),
                                    cost=qa.get("cost", 0.0), error=qa.get("error"))

            # Review over the whole scope diff — the jury (several specialized judges
            # + a foreperson) unless the operator turned the ensemble off.
            run.require_current()
            _require_scope_time(deadline, "Review")
            _update_all(ids, status=TaskStatus.review.value)
            rid, t0 = agent_runner.start_run(rep, "review")
            use_jury = jury.enabled()
            single_first = use_jury and adaptive_review and _eligible_for_single_review(
                acceptance_check, candidate_impact, plan_obj, qa,
            )
            review_route = "jury" if use_jury else "single"
            if single_first:
                review_route = "single"
                single_deadline = (time.monotonic() + deadline) / 2 if deadline is not None else None
                agent_runner.log(rid, "info", "Single reviewer selected for a test-verified localized change.")
                rev, provider = _review_agent(
                    path, f"scope-{session_id}", all_criteria, diff, agent_runner.logger_for(rid),
                    impact=f"{impact_text}\n\nTest evidence:\n{test_out}", deadline=single_deadline,
                )
                rlabel = _review_label(provider)
                single_verdict = delivery_verdicts.review_verdict(rev.get("text"))
                use_jury = bool(rev.get("error")) or single_verdict not in (
                    "APPROVED", "CHANGES REQUESTED",
                )
                if use_jury:
                    review_route = "single_then_jury"
                    agent_runner.set_model(rid, rlabel)
                    agent_runner.finish_run(rid, rep, t0, tokens_in=rev["tokens_in"],
                                            tokens_out=rev["tokens_out"], cost=rev["cost"],
                                            error=rev.get("error") or "Single review had no conclusive verdict")
                    _require_scope_time(deadline, "Jury escalation")
                    rid, t0 = agent_runner.start_run(rep, "review")
                    agent_runner.log(rid, "info", "Escalated inconclusive single review to the jury.")
            if use_jury:
                rev, rlabel, decision = _jury_review(
                    rep, path, f"scope-{session_id}", scope_title, all_criteria, diff,
                    agent_runner.logger_for(rid), impact=impact_text, context=kb,
                    dev_summary=res.get("text", ""), test_output=test_out,
                    request=request, description=requirements + desc,
                    localization=_localization_brief(all_files, all_symbols, plan_obj), deadline=deadline)
                _update_all(ids, review_findings=decision)
            elif not single_first:
                rev, rprov = _review_agent(path, f"scope-{session_id}", all_criteria, diff,
                                           agent_runner.logger_for(rid),
                                           impact=f"{impact_text}\n\n{evidence_summary}", **limits)
                rlabel = _review_label(rprov)
            agent_runner.set_model(rid, rlabel)
            rev_text = rev.get("text", "")
            if rev_text:
                _update_all(ids, review_summary=rev_text)  # errored calls keep the last good verdict
            agent_runner.finish_run(rid, rep, t0, tokens_in=rev["tokens_in"], tokens_out=rev["tokens_out"],
                                    cost=rev["cost"], error=rev["error"])

        if deadline is not None and time.monotonic() >= deadline:
            run.block("Scope time budget exhausted during QA or review")
            return

        qa_verdict = delivery_verdicts.qa_verdict(qa_text)
        review_verdict = delivery_verdicts.review_verdict(rev_text, decision)
        verification.update(qa_verdict=qa_verdict, review_route=review_route, review_verdict=review_verdict)
        needs_fix = passed is False or qa_verdict == "FAIL" or review_verdict == "CHANGES REQUESTED"
        if passed is not False and (
            qa_verdict in (None, "INCONCLUSIVE") or review_verdict not in ("APPROVED", "CHANGES REQUESTED")
        ):
            reason = ("QA or Review could not produce a trustworthy verdict; no PR may be "
                      "opened until the pipeline is rerun successfully.")
            run.block(reason)
            if jury.enabled() and decision:
                decision["blocked"] = True
            _update_all(ids, review_findings={**decision, "verification": verification})
            agent_runner.log(rid, "error", reason)
            return
        if not needs_fix:
            break
        if attempt >= max_rounds:
            reason = f"Verification still blocks delivery after {max_rounds} revision round(s)"
            if decision:
                decision["blocked"] = True
                decision["unresolved_blocking"] = len(decision.get("blocking") or []) or 1
                decision["rounds_exhausted"] = max_rounds
            _update_all(ids, review_findings={**decision, "verification": verification})
            agent_runner.log(rid, "error", reason)
            run.block(reason, preserve_review=True)
            return

        # --- Revision Dev pass over the whole scope: fix, re-commit, re-diff ---
        run.require_current()
        revision_deadline = deadline - _REVISION_VERIFICATION_SECONDS if deadline is not None else None
        _require_scope_time(revision_deadline, "revision with time reserved for verification")
        revision_limits = {"deadline": revision_deadline} if revision_deadline is not None else {}
        previous_diff, previous_regressions, previous_pytest = diff, regressions, suite.pytest_python
        review_feedback, qa_feedback = _revision_feedback(decision, rev_text, qa_text, regressions, all_criteria)
        if frozen_failure:
            evidence_summary = "Frozen verification blocked this candidate."
        qa_feedback = f"{qa_feedback}\n\n{evidence_summary}".strip()
        round_no = attempt + 1
        _update_all(ids, status=TaskStatus.in_dev.value, review_findings={
            **decision, "previous_candidate_sha": candidate_sha, "verification": verification,
        })
        rid, t0 = agent_runner.start_run(rep, "dev")
        revision_reason = "fix verified regression" if regression_probe is not None else "address review + QA feedback"
        agent_runner.log(rid, "info", f"Revision round {round_no}/{max_rounds}: {revision_reason}")
        kb = _kb_context(repo_url, {"title": scope_title, "description": ""}, agent_runner.logger_for(rid))
        # The reviser inherits the scope's localization plus the current branch diff.
        res, dev_label = _dev_revise(path, f"scope-{session_id}", scope_title, all_criteria,
                                     review_feedback, qa_feedback, agent_runner.logger_for(rid), kb,
                                     affected_files=all_files, target_symbols=all_symbols,
                                     diff=diff, test_cmd=test_cmd, plan_obj=plan_obj, **revision_limits)
        agent_runner.set_model(rid, dev_label)
        committed = git_ops.add_commit(path, f"scope-{session_id}: {revision_reason} (round {round_no})")
        if committed and dev_python:
            _focused_dev_tests(path, base_sha, dev_python, res, rid, deadline)
        agent_runner.log(rid, "success" if committed else "warn",
                         "Committed revision" if committed else "No changes produced by revision")
        agent_runner.finish_run(rid, rep, t0, tokens_in=res["tokens_in"], tokens_out=res["tokens_out"],
                                cost=res["cost"], error=res["error"])
        if res["error"] or not committed:
            reason = "Revision failed" if res["error"] else "Revision left blocking findings unresolved"
            agent_runner.log(rid, "error", reason)
            run.block(reason, preserve_review=True)
            return
    # --- ONE PR for the whole scope ---
    if (git_ops.rev_parse(path, f"refs/heads/{branch}") != candidate_sha
            or git_ops.rev_parse(path) != candidate_sha or not git_ops.is_clean_worktree(path)):
        run.block("Candidate changed during verification", preserve_review=True)
        return
    _require_scope_time(deadline, "PR publication")
    with Session(engine) as db, scope_state.publication(db, session_id, run.revision):
        _update_all(ids, status=TaskStatus.pr.value,
                    review_findings={**decision, "verified_sha": candidate_sha, "verification": verification})
        rid, t0 = agent_runner.start_run(rep, "pr")
        pr_title = f"Scope: {scope_title[:60]}"
        pr_body = prompts.scope_pr_body(scope_title, subs, qa_text, review_summary=rev_text)
        pr_link = ""
        if not _prs_enabled():
            agent_runner.log(
                rid, "info", f"[DEMO_MODE] Dry-run — would open one scope PR for {len(subs)} subtasks: {pr_title}",
            )
            agent_runner.log(rid, "info", pr_body)
            agent_runner.finish_run(rid, rep, t0)
        else:
            try:
                git_ops.push(path, branch, verified_sha=candidate_sha)
                agent_runner.log(rid, "info", f"Pushed {branch} to origin")
                pr_link = git_ops.gh_pr_create(path, pr_title, pr_body, branch=branch)
                _update_all(ids, pr_url=pr_link)
                agent_runner.log(rid, "success", f"Opened one scope PR for {len(subs)} subtasks: {pr_link}")
                agent_runner.finish_run(rid, rep, t0)
            except Exception as exc:  # noqa: BLE001
                agent_runner.finish_run(rid, rep, t0, error=f"PR publication failed: {exc}")
                # The verified candidate remains available for /pr retry.
                db.execute(update(ScopeSession).where(ScopeSession.id == session_id).values(status="failed"))
                db.commit()
                return
        db.execute(update(ScopeSession).where(ScopeSession.id == session_id).values(status="delivered"))
        db.commit()

    # --- Write-back: persist what this delivery learned (files, symbols,
    # gotchas) into the knowledge base so future runs on this repo start from
    # it instead of rediscovering everything. ---
    write_back.record_delivery(
        repo_url, f"scope-{session_id}", scope_title, path, branch,
        dev_summary=res.get("text", ""), qa_text=qa_text, review_text=rev_text,
        pr_url=pr_link, on_event=lambda lvl, msg: agent_runner.log(rid, lvl, msg))

    logger.info("run_scope %s finished (%d subtasks)", session_id, len(subs))
    return True
