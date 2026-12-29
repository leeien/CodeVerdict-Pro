"""Git + gh operations on cloned working copies the agents edit."""

import importlib.util
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
from configparser import ConfigParser
from configparser import Error as ConfigError
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

from ..config import settings
from . import lang

logger = logging.getLogger(__name__)

_GITHUB_API = "https://api.github.com"

# One working copy is SHARED per repo, so two scopes that run it concurrently
# race on branch/commit state (reset --hard under a live run destroys work — this
# actually corrupted a benchmark run). A per-repo lock serializes same-repo work
# while still letting DIFFERENT repos run in parallel. Keyed by clone slug.
_repo_locks: dict[str, threading.Lock] = {}
_repo_locks_guard = threading.Lock()


@contextmanager
def repo_lock(repo_url: str):
    """Hold the exclusive lock for this repo's shared working copy. Wrap any
    checkout→edit→commit→diff→PR sequence in it so concurrent scopes serialize
    instead of clobbering each other's branch state."""
    key = slug(repo_url)
    with _repo_locks_guard:
        lock = _repo_locks.setdefault(key, threading.Lock())
    with lock:
        yield


def _run(args: list[str], cwd: str | None = None, timeout: int = 600, check: bool = True,
         env: dict | None = None) -> str:
    run_env = {**os.environ, **env} if env else None
    # errors="replace": git grep/show can emit non-UTF-8 bytes (a latin-1 test
    # fixture, a binary-ish line). Default strict decoding would crash the whole
    # call — turning one odd byte in a grepped line into a failed scoping turn.
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, errors="replace",
                       timeout=timeout, env=run_env)
    if check and p.returncode != 0:
        raise RuntimeError(f"`{' '.join(args)}` failed: {(p.stderr or p.stdout).strip()[:400]}")
    return p.stdout


def _identity_args() -> list[str]:
    """`git -c` flags stamping the agent as commit author/committer, so delivery
    history is attributed to the agent rather than the server's git config."""
    return ["-c", f"user.name={settings.agent_git_name}",
            "-c", f"user.email={settings.agent_git_email}"]


def _token_env(token: str | None) -> dict | None:
    """gh env for a specific token — `gh` (and its git credential helper) then
    authenticate as that account, so pushes and PRs are BY it. Falls back to the
    shared bot token when none is passed; None means 'use the host's gh login'."""
    tok = (token or settings.github_bot_token or "").strip()
    return {"GH_TOKEN": tok, "GITHUB_TOKEN": tok} if tok else None


def _gh_api(method: str, path: str, token: str | None, body: dict | None = None,
           timeout: int = 15) -> tuple[int, dict]:
    """Bare GitHub REST call (stdlib urllib, no `gh` dependency). Returns
    (status_code, json_body_or_{}). Raises only on network failure, never on
    non-2xx — callers read the status themselves."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "CodeVerdict"}
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    data = json.dumps(body).encode() if body is not None else None
    if data:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{_GITHUB_API}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode() if e.fp else ""
        try:
            return e.code, json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return e.code, {}


def github_identity(token: str) -> dict:
    """Validate a GitHub token by fetching the authenticated user. Returns
    {login, name, id, email} or raises ValueError with a readable reason."""
    try:
        status, u = _gh_api("GET", "/user", token)
    except Exception as e:  # noqa: BLE001 — network/DNS/timeout
        raise ValueError(f"Could not reach GitHub: {str(e)[:120]}")
    if status in (401, 403):
        raise ValueError("GitHub rejected this token (invalid, expired, or missing 'repo' scope).")
    if status >= 400:
        raise ValueError(f"GitHub API error ({status}).")
    login = u.get("login")
    if not login:
        raise ValueError("GitHub returned no account for this token.")
    # noreply email keeps the commit author unlinked from a private address.
    email = u.get("email") or f"{u.get('id')}+{login}@users.noreply.github.com"
    return {"login": login, "name": u.get("name") or login, "id": u.get("id"), "email": email}


def repo_owner_name(repo_url: str) -> tuple[str, str] | None:
    """Parse (owner, name) from a github.com remote URL, https or ssh form."""
    m = (re.match(r"https://(?:[^@/]+@)?github\.com/([^/]+)/(.+?)(?:\.git)?$", repo_url)
         or re.match(r"git@github\.com:([^/]+)/(.+?)(?:\.git)?$", repo_url))
    return (m.group(1), m.group(2)) if m else None


def github_can_push(owner: str, name: str, token: str) -> bool | None:
    """Whether this token's account has push access to owner/name. None when
    undeterminable (repo not found / API hiccup) — callers should not assume
    write access in that case."""
    try:
        status, r = _gh_api("GET", f"/repos/{owner}/{name}", token)
    except Exception:  # noqa: BLE001
        return None
    if status != 200:
        return None
    return bool((r.get("permissions") or {}).get("push"))


def fork_repo(owner: str, name: str, token: str, timeout: int = 60) -> dict:
    """Fork owner/name into the token's account (idempotent — GitHub returns the
    existing fork if one is already there) and poll until it's clone-ready.
    Returns {owner, name, full_name, clone_url}. Raises RuntimeError on failure."""
    status, r = _gh_api("POST", f"/repos/{owner}/{name}/forks", token, body={}, timeout=30)
    if status not in (200, 201, 202):
        raise RuntimeError(f"GitHub fork request failed ({status}): "
                           f"{(r.get('message') or 'unknown error')[:200]}")
    fork_owner = r.get("owner", {}).get("login")
    fork_name = r.get("name")
    if not fork_owner or not fork_name:
        raise RuntimeError("GitHub did not return the fork's location.")
    # Fork creation is async — poll until the repo actually exists and is
    # queryable (GitHub docs: usually seconds, occasionally longer on big repos).
    deadline = time.time() + timeout
    while time.time() < deadline:
        s, _ = _gh_api("GET", f"/repos/{fork_owner}/{fork_name}", token, timeout=10)
        if s == 200:
            return {"owner": fork_owner, "name": fork_name,
                    "full_name": f"{fork_owner}/{fork_name}",
                    "clone_url": f"https://github.com/{fork_owner}/{fork_name}.git"}
        time.sleep(2)
    raise RuntimeError("Fork was created but isn't ready yet — try again in a moment.")


def slug(repo_url: str) -> str:
    # Test fixtures and local repositories may arrive as native paths. Treat
    # them as paths first; splitting a Windows drive path as if it were a URL
    # produces a slug such as ``C__\\Users\\...`` and an invalid clone target.
    if not re.match(r"^(?:https?|ssh)://|^git@", repo_url, re.IGNORECASE):
        return Path(repo_url).name or "repo"
    parts = [x for x in repo_url.rstrip("/").replace(".git", "").replace(":", "/").split("/") if x]
    return f"{parts[-2]}__{parts[-1]}" if len(parts) >= 2 else parts[-1]


def _expand_repos_dir(value: str) -> Path:
    """Expand ``~`` consistently when callers override the setting.

    ``Path.expanduser`` ignores ``HOME`` on Windows and reads ``USERPROFILE``
    instead. ``HOME`` is nevertheless the conventional override used by CI,
    containers, and the CLI, so honor it explicitly before falling back to the
    platform-native expansion.
    """
    if value == "~" or value.startswith("~/") or value.startswith("~\\"):
        home = os.environ.get("HOME") or os.environ.get("USERPROFILE")
        if home:
            return Path(home) / value[2:]
    return Path(value).expanduser()


def workdir(repo_url: str) -> Path:
    base = _expand_repos_dir(settings.repos_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base / slug(repo_url)


def ensure_clone(repo_url: str) -> str:
    """Clone the repo into the workspace (or fetch if already there). Returns path."""
    path = workdir(repo_url)
    if (path / ".git").exists():
        _run(["git", "fetch", "--all", "--prune"], cwd=str(path), check=False)
        return str(path)
    _run(["git", "clone", repo_url, str(path)], timeout=1800)
    return str(path)


def count_files(path: str) -> int:
    out = _run(["git", "ls-files"], cwd=path, check=False)
    return len([l for l in out.splitlines() if l.strip()])


def list_files(path: str, limit: int = 250) -> list[str]:
    out = _run(["git", "ls-files"], cwd=path, check=False)
    return [l for l in out.splitlines() if l.strip()][:limit]


def tree_for(repo_url: str, limit: int = 300) -> list[str]:
    """Real file tree from the already-cloned working copy (no network). Empty
    if the repo hasn't been cloned yet."""
    p = workdir(repo_url)
    if (p / ".git").exists():
        return list_files(str(p), limit)
    return []


def read_file(path: str, rel: str, max_chars: int = 6000) -> str | None:
    fp = Path(path) / rel
    try:
        return fp.read_text(encoding="utf-8", errors="replace")[:max_chars]
    except OSError:
        return None


def write_file(path: str, rel: str, content: str) -> None:
    """Write a file inside the working copy. Refuses any path that resolves
    outside `path` (blocks absolute/drive-letter/UNC/`..`/symlink escapes)."""
    base = Path(path).resolve()
    fp = (base / rel).resolve()
    if not fp.is_relative_to(base):
        raise ValueError(f"refusing to write outside working copy: {rel!r}")
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(content, encoding="utf-8")


# Lexical search lives in services/search.py (ripgrep). Searching a COMMITTED
# tree is expressed as a path, not a flag — `ref_worktree` below hands out a
# checkout pinned at origin's default branch for exactly that.

# One ref worktree per repo, created lazily. Scoping-time retrieval runs OUTSIDE
# the pipeline's `repo_lock` (it's a chat turn, not a delivery), so two turns on
# the same repo can race to create or re-point the same checkout.
_wt_locks: dict[str, threading.Lock] = {}
_wt_locks_guard = threading.Lock()


def ref_worktree(repo_url: str) -> str:
    """Path to a read-only checkout pinned at `origin/<default branch>`, or ""
    when one can't be provided.

    Anything computed BEFORE the pipeline resets the shared clone — PM scoping,
    ticket grounding, the planner's first look — must not see the working copy,
    which may still sit on a previous run's agent branch. Code from an unmerged
    delivery would read as code that exists, and a scope would be locked against
    it. `git grep <ref>` used to provide that isolation; ripgrep searches
    directories, so the isolation becomes a second checkout instead: cheap
    (shares the object store), reused across runs, and re-pointed when origin
    moves.

    Callers treat "" as 'search the working copy instead' — degraded isolation
    is better than no search.
    """
    main = workdir(repo_url)
    if not (main / ".git").exists():
        return ""
    key = slug(repo_url)
    with _wt_locks_guard:
        lock = _wt_locks.setdefault(key, threading.Lock())
    with lock:
        try:
            return _ensure_ref_worktree(str(main), main.parent / f"{key}__ref")
        except Exception as exc:  # noqa: BLE001 — isolation is a bonus, never a failure
            logger.warning("ref worktree for %s unavailable: %s", key, exc)
            return ""


def _ensure_ref_worktree(main: str, wt: Path) -> str:
    head = rev_parse(main, f"origin/{default_branch(main)}")
    if not head:
        return ""
    # A linked worktree's .git is a FILE (a gitdir pointer), not a directory.
    if (wt / ".git").exists():
        if rev_parse(str(wt), "HEAD") == head:
            return str(wt)
        _run(["git", "checkout", "--detach", head], cwd=str(wt), check=False, timeout=300)
        return str(wt) if rev_parse(str(wt), "HEAD") == head else ""
    # Stale registration (directory deleted under us) would make `worktree add`
    # fail with "already registered"; prune first — it is a no-op when clean.
    _run(["git", "worktree", "prune"], cwd=main, check=False, timeout=60)
    _run(["git", "worktree", "add", "--detach", str(wt), head],
         cwd=main, check=False, timeout=600)
    return str(wt) if (wt / ".git").exists() else ""


def is_clean_worktree(path: str) -> bool:
    """Check that Git can read the checkout and sees no working-tree changes."""
    try:
        return not _run(["git", "status", "--porcelain"], cwd=path, timeout=30).strip()
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return False


def rev_parse(path: str, ref: str = "HEAD") -> str:
    """Resolve a ref to a commit sha ('' when the ref doesn't exist)."""
    try:
        return _run(["git", "rev-parse", ref], cwd=path, check=False, timeout=30).strip()
    except Exception:  # noqa: BLE001
        return ""


def changed_files(path: str, old_sha: str, new_sha: str) -> tuple[list[str], list[str]] | None:
    """(changed_or_added, deleted) file paths between two commits, or None when
    the range can't be computed (e.g. `old_sha` no longer exists after a gc)."""
    try:
        out = _run(["git", "diff", "--name-status", f"{old_sha}..{new_sha}"],
                   cwd=path, timeout=120)
    except Exception:  # noqa: BLE001
        return None
    changed: list[str] = []
    deleted: list[str] = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status, paths = parts[0], parts[1:]
        if status.startswith("D"):
            deleted.append(paths[0])
        elif status.startswith("R") and len(paths) >= 2:  # rename: old gone, new changed
            deleted.append(paths[0])
            changed.append(paths[1])
        else:
            changed.append(paths[-1])
    return changed, deleted


def is_merged(path: str, branch: str) -> bool:
    """True iff `branch`'s tip is already an ancestor of origin's default
    branch — i.e. its changes are actually part of the code future runs clone
    and analyze, not just sitting on an unpushed/unmerged local branch (which
    is ALWAYS the case under DEMO_MODE, and also true of a real PR that hasn't
    been merged yet)."""
    base = f"origin/{default_branch(path)}"
    p = subprocess.run(["git", "merge-base", "--is-ancestor", branch, base],
                       cwd=path, capture_output=True, timeout=30)
    return p.returncode == 0


def diff_names(path: str, base: str | None = None, ref: str | None = None, *,
               detect_renames: bool = True, timeout: int = 120) -> list[str]:
    """File paths touched by a branch (same range semantics as `diff`)."""
    base = base or f"origin/{default_branch(path)}"
    spec = f"{base}...{ref}" if ref else base
    if not detect_renames:
        out = _run(["git", "diff", "--no-renames", "--name-only", "-z", spec], cwd=path, timeout=timeout)
        return [name for name in out.split("\0") if name]
    out = _run(["git", "diff", "--name-only", spec], cwd=path, check=False, timeout=timeout)
    return [l.strip() for l in out.splitlines() if l.strip()]


def default_branch(path: str) -> str:
    out = _run(["git", "symbolic-ref", "refs/remotes/origin/HEAD"], cwd=path, check=False).strip()
    name = out.split("/")[-1] if out else ""
    return name or "main"


def current_branch(path: str) -> str:
    return _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=path).strip()


def checkout_branch(path: str, name: str) -> None:
    """Start `name` fresh from origin's default branch. The clone is SHARED
    across runs, so first drop any leftovers from a previous/crashed run —
    uncommitted edits and untracked files (except the cached test env) would
    otherwise pollute this run's diff and QA verdict."""
    _run(["git", "reset", "--hard"], cwd=path, check=False)
    _run(["git", "clean", "-fd", "-e", ".agent-venv"], cwd=path, check=False)
    base = default_branch(path)
    _run(["git", "checkout", f"origin/{base}"], cwd=path, check=False)
    _run(["git", "checkout", "-B", name], cwd=path)


def add_commit(path: str, msg: str) -> bool:
    _run(["git", "add", "-A"], cwd=path)
    p = subprocess.run(["git", *_identity_args(), "commit", "-m", msg],
                       cwd=path, capture_output=True, text=True)
    return p.returncode == 0  # False when nothing to commit


def diff(path: str, base: str | None = None, ref: str | None = None, *, check: bool = False) -> str:
    """Diff. With `ref` (a branch), diff `base...ref` so it's independent of
    which branch is currently checked out (the shared clone is reused per repo).
    Without `ref`, diff base vs the working tree."""
    base = base or f"origin/{default_branch(path)}"
    spec = f"{base}...{ref}" if ref else base
    return _run(["git", "diff", spec], cwd=path, check=check, timeout=120)


def diff_worktree(path: str) -> str:
    """Diff of UNCOMMITTED work only (incl. new files via intent-to-add) — i.e.
    exactly what the Dev loop has done for the current ticket."""
    _run(["git", "add", "-N", "."], cwd=path, check=False)
    return _run(["git", "diff", "HEAD"], cwd=path, check=False, timeout=120)


def diff_stat(path: str, base: str | None = None, ref: str | None = None, *,
              timeout: int = 600) -> tuple[int, int]:
    base = base or f"origin/{default_branch(path)}"
    spec = f"{base}...{ref}" if ref else base
    out = _run(["git", "diff", "--numstat", spec], cwd=path, check=False, timeout=timeout)
    ins = dels = 0
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            if parts[0].isdigit():
                ins += int(parts[0])
            if parts[1].isdigit():
                dels += int(parts[1])
    return ins, dels


def _token_push_url(path: str, token: str | None, target: tuple[str, str] | None = None) -> str | None:
    """Tokenized https push URL for `target` (owner, name) — or origin's own
    (owner, name) when target is omitted — so the push authenticates as the
    given (or shared bot) account. Never persisted; used only as an explicit
    push target. None for a non-GitHub remote or no token available."""
    tok = (token or settings.github_bot_token or "").strip()
    if not tok:
        return None
    if target is None:
        origin = _run(["git", "remote", "get-url", "origin"], cwd=path, check=False).strip()
        target = repo_owner_name(origin)
        if target is None:
            return None  # non-GitHub remote — fall back to the host's credentials
    owner, name = target
    return f"https://x-access-token:{tok}@github.com/{owner}/{name}.git"


def push(path: str, branch: str, token: str | None = None,
         target: tuple[str, str] | None = None, *, verified_sha: str | None = None) -> None:
    """Publish a branch, using the verified commit as the push source when set."""
    args = ["git", "push"]
    refspec = branch
    if verified_sha is not None:
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", verified_sha):
            raise RuntimeError("Invalid verified commit SHA.")
        if rev_parse(path, f"refs/heads/{branch}") != verified_sha:
            raise RuntimeError("The delivery branch changed after verification.")
        refspec = f"{verified_sha}:refs/heads/{branch}"
    else:
        args.append("-u")
    url = _token_push_url(path, token, target)
    if not url and target is not None:
        raise RuntimeError("Pushing to a fork requires a token (none available).")
    _run([*args, url or "origin", refspec, "--force"], cwd=path, timeout=300)


def gh_pr_create(path: str, title: str, body: str, base: str | None = None,
                 token: str | None = None, repo: str | None = None,
                 head_owner: str | None = None, branch: str | None = None) -> str:
    """Open a PR for `branch` (defaults to whatever's checked out — but the
    working copy is a SHARED clone other runs can reset, so callers holding a
    specific branch name should always pass it explicitly rather than rely on
    the current checkout). With `repo` ("owner/name") + `head_owner`, opens a
    cross-repo PR from head_owner's fork branch into `repo` — the normal
    open-source contribution flow, usable even without write access to `repo`."""
    base = base or default_branch(path)
    branch = branch or current_branch(path)
    head = f"{head_owner}:{branch}" if head_owner else branch
    env = _token_env(token)  # with a token, the PR is created BY that account
    args = ["gh", "pr", "create", "--title", title, "--body", body, "--base", base, "--head", head]
    if repo:
        args += ["--repo", repo]
    out = _run(args, cwd=path, timeout=180, check=False, env=env)
    if _is_pr_url(out):
        return out.strip()
    # If a PR already exists, gh prints the existing URL to stderr; try to surface it.
    # (For a cross-repo/fork PR, `gh pr view` needs the head ref explicitly —
    # the checked-out branch name alone doesn't resolve against a foreign repo.)
    fields = "url,state,baseRefName,headRefName,headRepositoryOwner"
    view_args = ["gh", "pr", "view", head, "--json", fields] + (["--repo", repo] if repo else [])
    try:
        existing = json.loads(_run(view_args, cwd=path, check=False, env=env))
    except json.JSONDecodeError:
        existing = {}
    if isinstance(existing, dict):
        url = existing.get("url") or ""
        owner = (existing.get("headRepositoryOwner") or {}).get("login", "")
        if (existing.get("state") == "OPEN" and existing.get("baseRefName") == base
                and existing.get("headRefName") == branch and _is_pr_url(url)
                and (not head_owner or owner.casefold() == head_owner.casefold())):
            return url.strip()
    raise RuntimeError(f"Could not create or find a pull request for {head}")


def _is_pr_url(output: str) -> bool:
    return bool(re.fullmatch(r"https?://[^\s]+/pull/\d+/?", output.strip()))


def _exclude_local(path: str, pattern: str) -> None:
    """Add a pattern to .git/info/exclude so agent-created dirs (like the test
    venv) never get committed by `git add -A`."""
    try:
        f = Path(path) / ".git" / "info" / "exclude"
        existing = f.read_text(encoding="utf-8") if f.exists() else ""
        if pattern not in existing:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(existing + f"\n{pattern}\n", encoding="utf-8")
    except OSError:
        pass


def _dev_requirements(root: Path) -> list[str]:
    """Test-only dependency NAMES declared outside PEP-621 extras.

    Poetry dev-groups and PEP-735 dependency-groups are invisible to
    ``pip install -e .[test]``, so a repo like Textualize/rich installs green
    and then cannot collect its own suite (missing ``attrs``) — QA reads that
    as a code failure and burns revision rounds on phantom problems. Version
    constraints are dropped on purpose: this env only has to import.
    """
    pyproject = root / "pyproject.toml"
    if not pyproject.exists():
        return []
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — malformed/unreadable: nothing to add
        return []

    tables: list[dict] = []
    poetry = data.get("tool", {}).get("poetry", {})
    tables.append(poetry.get("dev-dependencies", {}))
    for group in poetry.get("group", {}).values():
        tables.append(group.get("dependencies", {}))

    names: list[str] = []
    for table in tables:
        if isinstance(table, dict):
            names += [k for k in table if k != "python"]
    # PEP-735: values are requirement strings, not a name->spec mapping.
    for reqs in data.get("dependency-groups", {}).values():
        if isinstance(reqs, list):
            names += [re.split(r"[\[<>=!~; ]", r, maxsplit=1)[0] for r in reqs if isinstance(r, str)]

    seen: set[str] = set()
    out: list[str] = []
    for n in names:
        if n and n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return out


def _agent_python(root: Path) -> Path:
    executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return root / ".agent-venv" / executable


def test_python(path: str) -> str:
    """Interpreter to run the repo's tests with. Builds a per-repo env
    (.agent-venv, via uv: repo installed editable + pytest) so tests that import
    the package actually run; cached across runs. Falls back to this server's
    interpreter when uv is missing or the install fails."""
    root = Path(path).resolve()  # uv runs with cwd=path
    venv_py = _agent_python(root)
    if venv_py.exists():
        return str(venv_py)
    uv = shutil.which("uv")
    installable = (root / "setup.py").exists() or (root / "pyproject.toml").exists() or (root / "setup.cfg").exists()
    if uv and installable:
        _exclude_local(path, ".agent-venv/")
        try:
            _run([uv, "venv", ".agent-venv"], cwd=path, timeout=120)
            _run([uv, "pip", "install", "--python", str(venv_py), "-e", ".", "pytest"],
                 cwd=path, timeout=600)
            # Test extras (pytest plugins, fixtures…) — best-effort, name varies.
            for extra in ("test", "tests", "dev"):
                _run([uv, "pip", "install", "--python", str(venv_py), "-e", f".[{extra}]"],
                     cwd=path, timeout=600, check=False)
            # Poetry dev-groups / PEP-735 groups — not reachable via extras.
            dev_reqs = _dev_requirements(root)
            if dev_reqs:
                _run([uv, "pip", "install", "--python", str(venv_py), *dev_reqs],
                     cwd=path, timeout=600, check=False)
            if venv_py.exists():
                return str(venv_py)
        except Exception:  # noqa: BLE001 — best-effort; fall through to server python
            shutil.rmtree(root / ".agent-venv", ignore_errors=True)
    return sys.executable


def ensure_test_env(path: str) -> "lang.Runner | None":
    """Detect the repo's test ecosystem and make it runnable (best-effort):
    python → per-repo venv via test_python(); node → npm install when
    node_modules is missing; ruby → bundle install when the bundle isn't
    satisfied; go/cargo/maven/gradle fetch their own deps on first run.
    Returns the runner, or None when no ecosystem is recognized."""
    root = Path(path).resolve()
    runner = lang.detect_runner(root)
    if runner is None:
        return None
    if runner.setup == "npm" and not (root / "node_modules").exists():
        _exclude_local(path, "node_modules/")
        try:
            has_lock = (root / "package-lock.json").exists()
            _run(["npm", "ci" if has_lock else "install", "--no-audit", "--no-fund"],
                 cwd=path, timeout=600, check=False)
        except Exception:  # noqa: BLE001 — best-effort; tests then report None
            pass
    if runner.setup == "bundle":
        try:
            p = subprocess.run(["bundle", "check"], cwd=path, capture_output=True,
                               text=True, timeout=60)
            if p.returncode != 0:
                _run(["bundle", "install", "--quiet"], cwd=path, timeout=600, check=False)
        except Exception:  # noqa: BLE001 — best-effort; tests then report None
            pass
    return runner


def existing_pytest_python(path: str) -> str | None:
    """Resolve the existing interpreter without creating or installing anything."""
    cached = _agent_python(Path(path).resolve())
    if cached.is_file():
        return str(cached)
    return sys.executable if importlib.util.find_spec("pytest") is not None else None


def test_command(path: str) -> str:
    """Command string the Dev agent should run tests with, '' when tests can't
    actually run here (advertising a broken command just misleads the agent).
    For pytest, reuse the baseline environment without another installation."""
    runner = ensure_test_env(path)
    if runner is None:
        return ""
    if runner.setup == "venv":
        if runner.kind == "python":
            root = Path(path).resolve()
            if not _has_pytest_suite(root):
                return ""
            py = existing_pytest_python(path)
            if not py:
                return ""
            if os.name == "nt":
                # PowerShell needs the call operator for a quoted executable.
                return "& '" + py.replace("'", "''") + "' " + " ".join(runner.cmd)
            return shlex.join([py, *runner.cmd])
        return shlex.join([test_python(path), *runner.cmd])
    return runner.label


def import_check(path: str, files: list[str]) -> tuple[bool | None, str]:
    """Smoke-check edited source files for semantic corruption the edit-time
    parse gate can't see (e.g. a stray module-scope reference). Python modules
    are imported in the repo's test env; Go repos get `go build ./...`; Rust
    `cargo check`. Returns (ok, detail); ok is None when nothing is checkable
    (unknown language / missing toolchain — fail open)."""
    src = [f for f in files if not lang.is_test_file(f)]
    if any(f.endswith(".go") for f in src):
        return _build_smoke(path, ["go", "build", "./..."], "go.mod", "go")
    if any(f.endswith(".rs") for f in src):
        return _build_smoke(path, ["cargo", "check", "-q"], "Cargo.toml", "cargo")
    return _python_import_check(path, src)


def _build_smoke(path: str, cmd: list[str], manifest: str, tool: str) -> tuple[bool | None, str]:
    root = Path(path).resolve()
    if not (root / manifest).exists() or shutil.which(tool) is None:
        return None, f"no {tool} toolchain/manifest — skipped"
    try:
        p = subprocess.run(cmd, cwd=path, capture_output=True, text=True, timeout=300)
    except Exception as exc:  # noqa: BLE001
        return None, f"could not run {' '.join(cmd)}: {exc}"
    if p.returncode == 0:
        return True, f"`{' '.join(cmd)}` OK"
    return False, (p.stderr or p.stdout)[-2000:]


def _python_import_check(path: str, files: list[str]) -> tuple[bool | None, str]:
    root = Path(path).resolve()  # absolute — subprocess runs with cwd=path
    venv_py = _agent_python(root)
    py = str(venv_py) if venv_py.exists() else sys.executable
    mods: list[str] = []
    for f in files:
        if not f.endswith(".py"):
            continue
        # file path → dotted module (only for files inside a package with __init__)
        parts = f[:-3].split("/")
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        if parts:
            mods.append(".".join(parts))
    if not mods:
        return None, "no importable modules edited"
    stmt = "import importlib,sys\n" + "\n".join(
        f"importlib.import_module({m!r})" for m in mods)
    try:
        p = subprocess.run([py, "-c", stmt], cwd=path, capture_output=True, text=True, timeout=120)
    except Exception as exc:  # noqa: BLE001
        return None, f"could not run import check: {exc}"
    if p.returncode == 0:
        return True, f"imported OK: {', '.join(mods)}"
    return False, (p.stderr or p.stdout)[-2000:]


def _has_pytest_suite(root: Path) -> bool:
    if (root / "tests").exists() or (root / "pytest.ini").exists() or any(root.glob("test_*.py")):
        return True

    for name, section in (("setup.cfg", "tool:pytest"), ("tox.ini", "pytest")):
        config = ConfigParser(interpolation=None)
        try:
            config.read(root / name, encoding="utf-8")
        except (OSError, UnicodeError, ConfigError):
            continue
        if config.has_section(section):
            return True

    try:
        with (root / "pyproject.toml").open("rb") as config:
            data = tomllib.load(config)
    except (OSError, ValueError):
        return False

    tool = data.get("tool", {})
    pytest = tool.get("pytest") if isinstance(tool, dict) else None
    return isinstance(pytest, dict)


def failing_tests(path: str, timeout: int = 600, *, deadline: float | None = None,
                  passed_ids: set[str] | None = None) -> set[str] | None:
    """Ids of tests that FAIL/ERROR on the tree AS IT STANDS NOW. Returns None
    when there is no runnable suite OR the ecosystem's output has no reliably
    parseable per-test ids (e.g. npm — the runner behind `npm test` varies).
    Captured on the clean tree BEFORE Dev edits so QA can subtract these
    pre-existing failures and judge only the regressions the change actually
    introduced — a repo that ships with failing tests (e.g. textual's
    env-sensitive snapshot tests) otherwise makes QA read every stale failure
    as a new regression and burn revision rounds on nothing."""
    runner = lang.detect_runner(Path(path))
    if runner is None or runner.fail_re is None:
        return None
    limits = {"deadline": deadline} if deadline is not None else {}
    if passed_ids is not None and runner.kind == "python":
        result = run_test_suite(path, timeout=timeout, record_passes=True, **limits)
        passed_ids.update(result.passed_ids or ())
    else:
        result = run_test_suite(path, timeout=timeout, **limits)
    if result.passed is True:
        return set()
    return result.failing_ids


def _suite_result(runner: lang.Runner, exit_code: int, output: str,
                  executed_tests: int = 0, failed_tests: int = 0) -> bool | None:
    """Grade the observed test execution, preserving inconclusive runs."""
    if runner.kind in {"gradle", "maven"}:
        for total, failed, skipped in re.findall(
            r"(?m)^\s*(\d+) tests? completed(?:, (\d+) failed)?(?:, (\d+) skipped)?", output
        ):
            executed_tests += int(total) - int(skipped or 0)
            failed_tests += int(failed or 0)
        for total, failed, errors, skipped in re.findall(
            r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)", output
        ):
            executed_tests += int(total) - int(skipped)
            failed_tests += int(failed) + int(errors)
        if failed_tests:
            return False
        if executed_tests > 0:
            return exit_code == 0
        return None
    if lang.no_tests_found(runner, exit_code, output):
        return None
    if runner.kind == "python":
        if exit_code == 0:
            return True if re.search(r"\b[1-9]\d* passed\b", output) else None
        if exit_code == 1 and re.search(r"\b[1-9]\d* failed\b", output):
            return False
        return None
    if runner.kind == "django":
        ran = re.search(r"(?m)^Ran ([1-9]\d*) tests? in ", output)
        if not ran:
            return None
        if exit_code == 0 and re.search(rf"(?m)^OK \(skipped={ran[1]}\)", output):
            return None
    if runner.kind == "sympy":
        finished = re.search(r"(?m)^=+ tests finished: (.+)", output)
        if not finished or not re.search(r"\b[1-9]\d* (?:passed|failed|exceptions?)\b", finished[1]):
            return None
    if exit_code == 0 and runner.kind == "node" and not re.search(
        r"(?im)^\s*(?:#\s*pass\s+[1-9]\d*|Tests?\s*:?\s+[1-9]\d*\s+passed|[1-9]\d*\s+passing)\b",
        output,
    ):
        return None
    return exit_code == 0


@dataclass(frozen=True)
class TestSuiteResult:
    passed: bool | None
    output: str
    failing_ids: set[str] | None = None
    reason: str | None = None
    pytest_python: str | None = None
    passed_ids: set[str] | None = None


def run_tests(path: str, test_paths: list[str] | None = None,
              timeout: int = 600, *, deadline: float | None = None) -> tuple[bool | None, str]:
    """Run the repository tests and return their verdict and output."""
    limits = {"deadline": deadline} if deadline is not None else {}
    result = run_test_suite(path, test_paths, timeout, **limits)
    return result.passed, result.output


def _junit_reports(root: Path, kind: str) -> dict[Path, tuple[int, int]]:
    pattern = {
        "gradle": "**/build/test-results/**/TEST-*.xml",
        "maven": "**/target/surefire-reports/TEST-*.xml",
    }.get(kind)
    if not pattern:
        return {}
    reports = {}
    for path in root.glob(pattern):
        try:
            stat = path.stat()
        except OSError:
            continue
        reports[path] = stat.st_mtime_ns, stat.st_size
    return reports


def _fresh_test_counts(root: Path, kind: str, before: dict[Path, tuple[int, int]]) -> tuple[int, int]:
    executed = 0
    failed = 0
    for path, stamp in _junit_reports(root, kind).items():
        if before.get(path) == stamp:
            continue
        try:
            report = ElementTree.parse(path).getroot()
        except (OSError, ElementTree.ParseError):
            continue
        for case in report.iter("testcase"):
            if case.find("skipped") is None:
                executed += 1
                if case.find("failure") is not None or case.find("error") is not None:
                    failed += 1
    return executed, failed


def run_test_suite(path: str, test_paths: list[str] | None = None,
                   timeout: int = 600, *, pytest_node: str | None = None,
                   pytest_python: str | None = None, deadline: float | None = None,
                   record_passes: bool = False) -> TestSuiteResult:
    """Run a full or targeted suite and capture failure IDs before trimming logs."""
    from .llm import remaining_timeout

    root = Path(path).resolve()
    try:
        if not remaining_timeout(deadline, timeout):
            return TestSuiteResult(None, "Scope time budget exhausted before test setup.", reason="timeout")
        reuse_pytest = pytest_node is not None and pytest_python is not None
        runner = lang.detect_runner_by_kind("python") if reuse_pytest else ensure_test_env(path)
        targets = [
            Path(target).as_posix()
            for target in test_paths or []
            if not Path(target).is_absolute()
            and not Path(target).drive
            and (root / target).resolve().is_relative_to(root)
            and (root / target).is_file()
        ]
        if test_paths and len(targets) != len(test_paths):
            return TestSuiteResult(None, "Could not run tests: invalid requested test files.",
                                   reason="invalid_targets")
        if pytest_node is None and targets and all(Path(target).suffix == ".py" for target in targets) and (
            runner is None or runner.kind not in {"python", "django", "sympy"}
        ):
            runner = lang.detect_runner_by_kind("python")
        if runner is None or (runner.kind == "python" and not targets and not _has_pytest_suite(root)):
            return TestSuiteResult(None, "No recognized test suite found.", reason="no_suite")
        if pytest_node is not None:
            file, separator, selector = pytest_node.partition("::")
            if runner.kind != "python" or targets != [file] or not separator or not selector:
                return TestSuiteResult(None, "Invalid pytest acceptance selector.", reason="invalid_targets")
            targets = [pytest_node]
        args = list(runner.cmd)
        python = None
        if runner.setup == "venv":
            python = pytest_python if reuse_pytest else test_python(path)
            args.insert(0, python)
            if runner.kind == "python":
                # Respect the repository's verbosity without stacking a second -q.
                args.remove("-q")
                args.extend(["-rpfE" if record_passes else "-rfE", "-p", "no:cacheprovider"])
            if runner.kind == "django":
                # runtests.py takes labels rooted in tests/, not file paths.
                targets = [
                    target.removeprefix("tests/").removesuffix(".py").replace("/", ".")
                    for target in targets if target.startswith("tests/") and target.endswith(".py")
                ]
            if test_paths and not targets:
                return TestSuiteResult(None, "Could not run tests: no valid requested test files.",
                                       reason="invalid_targets")
            if runner.kind == "python" and targets:
                args.append("--")
            args.extend(targets)
        elif test_paths and runner.accepts_paths and runner.kind == "go":
            # go test targets packages, not files — map the touched test files
            # to their package dirs.
            pkgs = sorted({"./" + str(Path(t).parent) for t in test_paths
                           if (root / t).exists()})
            if pkgs:
                args = ["go", "test", *pkgs]
            else:
                return TestSuiteResult(None, "Could not run tests: no valid requested packages.",
                                       reason="invalid_targets")
        previous_reports = _junit_reports(root, runner.kind)
        timeout = remaining_timeout(deadline, timeout)
        if not timeout:
            return TestSuiteResult(None, "Scope time budget exhausted before running tests.", reason="timeout")
        p = subprocess.run(args, cwd=path, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
        executed_tests, failed_tests = _fresh_test_counts(root, runner.kind, previous_reports)
        passed = _suite_result(runner, p.returncode, out, executed_tests, failed_tests)
        tail = out[-4000:]
        if passed is None:
            reason = "no_tests" if lang.no_tests_found(runner, p.returncode, out) else "execution_error"
            return TestSuiteResult(None, f"Could not run tests to verification (exit {p.returncode}):\n{tail}",
                                   reason=reason)
        failing_ids = lang.parse_failures(runner, out) if passed is False else None
        passed_ids = None
        if record_passes and runner.kind == "python":
            parts = re.split(r"(?m)^=+\s*short test summary info\s*=+[ \t]*$", out)
            if len(parts) > 1:
                passed_ids = set(re.findall(
                    r"(?m)^PASSED[ \t]+([^\r\n]+?\.py::[^ \t\r\n\[]+(?:\[[^\r\n]*?\])?)[ \t]*$",
                    parts[-1],
                ))
        return TestSuiteResult(passed, tail, failing_ids, "passed" if passed else "failed",
                               pytest_python=python if runner.kind == "python" else None,
                               passed_ids=passed_ids)
    except subprocess.TimeoutExpired as exc:
        return TestSuiteResult(None, f"Test execution timed out after {exc.timeout}s.", reason="timeout")
    except Exception as exc:  # noqa: BLE001 — test envs vary wildly
        return TestSuiteResult(None, f"Could not run tests: {exc}", reason="execution_error")
