# Architecture

[中文首页](../README.md) · [D4 replay](../benchmarks/d4/README.md) · [Evaluation](../benchmarks/results/README.md)

## Components

The terminal drives a scope of approved tickets. The orchestrator owns the branch,
verification records and delivery decision. Model providers supply plans, edits
and review findings. Only the verified candidate is eligible for publication.

```mermaid
flowchart TB
    CLI["Terminal / CLI"] --> Core["Scope and ticket approval"]
    Core --> DB[("SQLite · SQLModel")]
    Core --> Orch["Scope orchestrator"]
    Orch --> DB
    Orch --> Planner["Planner"]
    Planner --> KB["Code graph · symbols · text · embeddings"]
    Orch --> Dev["Dev / revision"]
    Dev --> KB
    Dev --> Git["Candidate branch"]
    Git --> QA["Branch tests"]
    Git --> Gate["Original pytest suite"]
    Baseline["Base SHA + pinned external tests"] --> Gate
    Gate --> Judge["Delivery decision"]
    QA --> Judge
    Orch --> Review["QA model · reviewer or jury"]
    Review --> Judge
    Judge -->|bounded retry| Dev
    Judge -->|approved SHA| PR["Dry run or GitHub PR"]
    Judge -->|incomplete or exhausted| Stop["Blocked"]
```

## The pipeline

The normal path combines retrieval, an approved scope, an isolated working copy
and a bounded revision loop. Provider assignments are configurable per stage.
The [fast path](#verified-fast-path) has stricter eligibility requirements.

### Why a separate Planner

The PM talks to a human; the Planner talks to the repository. Keeping them apart
is the single biggest structural decision here, and it follows the measurement in
the literature: removing the planner from a multi-agent pipeline drops it to
single-agent performance (AgentForge), and specialized planning/navigation roles
beat one all-purpose agent (HyperAgent).

Concretely, the PM works from summaries and never opens the code, so its guesses
about *which file* were wrong often enough to matter — one live run pinned
`Table.__rich__` to `rich/json.py` and sent the Dev agent at three files it had
no business editing. The PM now owns the requirement and the acceptance criteria
and nothing else. The Planner runs at pipeline entry, when the working copy is
clean and the code graph is current, queries the index directly, and emits a plan
whose every symbol is then **deterministically verified** against the graph, the
symbol map and ripgrep. A symbol that resolves nowhere is marked as new rather
than silently pointed at whatever matched first.

Its output replaces the ticket's localization, and is read by Dev (as the
approach), by QA and the jury (as what the diff is supposed to be doing), and by
the human (in the task drawer).

### Retrieval: one pipeline, called by every agent

`knowledge/retriever.retrieve_context` is five stages, each independently
switchable so their contribution is measurable rather than assumed
(see `benchmarks/retrieval-ablation.md`):

| # | Stage | What it adds |
|---|---|---|
| 1 | **fuse** | BM25 over graph nodes + local dense embeddings, weighted RRF |
| 2 | **expand** | each top hit's 1-hop neighbourhood — callers, callees, class members, covering tests |
| 3 | **refine** | ripgrep over the query's identifiers: strings, comments, config, templates the AST index cannot model |
| 4 | **rerank** | one order out of four incomparable score scales |
| 5 | **snippets** | the winners' real source, or a cached summary when a node is too large to inline |

The same stages back the callable tools (`search`, `lookup`, `callers`, `expand`,
`outline`, `snippet`, `grep`) that the Planner, the Dev agent, QA and every juror
reach through — one dispatcher, four surfaces, no tool exclusive to one vendor's
agent.

### Sequence of a pipeline run

```mermaid
sequenceDiagram
    actor User
    participant CLI
    participant O as Orchestrator
    participant G as Git
    participant D as Dev
    participant T as Frozen pytest
    participant R as QA and review
    User->>CLI: Confirm checks and approve scope
    CLI->>O: Run approved revision
    O->>G: Resolve base and create working branch
    O->>T: Capture base passes and reproduce pinned failures
    loop Initial attempt and bounded revisions
        O->>D: Plan, scope and any previous evidence
        D-->>O: Working copy changes
        O->>G: Commit and read candidate SHA
        O->>T: Restore production changes onto base
        T-->>O: Node differences and assertion traces
        O->>O: Check candidate branch tests
        alt Confirmed regression
            O->>O: Record evidence for revision
        else Complete verification
            O->>R: Inspect patch and evidence
            R-->>O: QA and review verdicts
        else Incomplete verification
            O->>O: Block delivery
        end
    end
    opt Approved candidate only
        O->>G: Verify branch head and clean working tree
        O-->>CLI: Record dry run or publish verified SHA
    end
```

[Scope orchestration](../backend/app/services/orchestrator.py) records
`verification.frozen_pytest` for each checked candidate. The
[comparison code](../backend/app/services/frozen_pytest.py) tracks node IDs
before trimming diagnostic output. A checkout protects the original test inputs
from edits to the candidate branch. It does not sandbox execution.

## The agents

| Agent | Default role | Prompt source |
|---|---|---|
| **PM** | Clarify the request in a Socratic loop, then draft approvable tickets | `pm_agent` |
| **Planner** | Decide how the change is made; verify every pin against the graph | `planner` |
| **Dev** | Implement the plan in a cloned working copy | `prompts.dev` / `prompts.revise` |
| **QA** | Run tests and review the diff skeptically | `prompts.QA_SYSTEM` / `qa_user` |
| **Jury** | A panel of specialized judges reviews the diff independently, in parallel, each on its own model | `jury/personas.py` + `jury/prompts.py` |
| **Foreperson** | Merge the judges' opinions, resolve conflicts, drop guesses, decide | `jury/synthesis.py` |
| **Review** (jury off) | Single-reviewer fallback: review the diff against the acceptance criteria | `prompts.review` / `REVIEW_SYSTEM` |
| **PR** | Push the branch and open the PR (the `gh` CLI, not an LLM) | `prompts.pr_body` |

Each stage's provider and model are configurable independently — see
[configuration.md](configuration.md).

## Two design ideas worth calling out

### Cross-provider bias reduction

The agent that *writes* the code and the agent that *reviews* it are deliberately
different model families. Author and reviewer having uncorrelated blind spots means a
bug one model can't see, the other is more likely to catch. The default posture puts
a frontier model on the Dev step (the one stage that genuinely needs it) and cheaper
models on QA/Review — see the [benchmarks](../benchmarks/kb-vs-claude-code.md) for why
that split holds up in practice.

### Bounded revise loop

The orchestrator is a sequential state machine over `TaskStatus`, chosen over a graph
framework for transparency. On top of it sits a control loop: if QA fails or Review
requests changes, the feedback is fed back to the Dev agent and QA + Review re-run, up
to `MAX_REVISION_ROUNDS` times. Verdicts are parsed from free text with deliberately
conservative rules — an explicit `VERDICT: FAIL` triggers a revision, but a softer
`CONCERNS` does not, and an agent call that errors with no verdict at all is stamped
`INCONCLUSIVE` rather than silently read as a pass. (These rules are unit-tested in
[`tests/test_orchestrator_verdicts.py`](../tests/test_orchestrator_verdicts.py).)

### Original pytest suite and approved checks

For Python projects with a recognized pytest suite, the orchestrator records the
base commit's test outcomes before Dev. Every candidate is verified in a fresh
local clone of that commit. The verifier restores changed Python sources
(`.py`, `.pyi`, `.pyx`), including deletions, while keeping original tests,
collected test modules, fixtures under test directories, and pytest configuration.
The normal candidate suite still covers the agent's new tests. Other languages,
data files, and packaging changes are outside this source-only comparison.

A confirmed ticket's external pytest node runs from pinned bytes even with
`FAST_PATH_ENABLED=false`. It must fail on the base and pass on the candidate.
New failures and missing baseline passes go to Dev with node IDs and assertion
evidence. Incomplete runs block delivery. See `verification.frozen_pytest` for
per-commit results. This separates Git changes and test inputs. Run untrusted
code in a sandbox as repository code still executes with the test user's rights.

### Verified fast path

A small Python fix can use deterministic QA and one model review when the approved
acceptance test goes from failing to passing and the repository checks support the
candidate. With an operator-maintained acceptance file and one uniquely resolved
source symbol, the same route can use local search before Dev. The gate checks the
patch size and paths and requires the externally managed test to pass using the
same test bytes. It also compares repository test results against the baseline.
Publication requires an explicit reviewer approval and the same verified commit.
Set `FAST_PATH_ENABLED=false` to disable the route.

## Execution model

The Dev and Review agents don't use a bespoke tool schema — when pointed at the Claude
Code CLI they drive it as a subprocess, which is itself an agent with file-editing
tools. `claude_agent.run_claude` parses the CLI's `stream-json` events (`tool_use`,
`text`, `result`), turning real tool calls into live log lines and reading exact cost
from the final event. The OpenAI-compatible coding path instead uses structured JSON
output (`{files: [{path, content}]}`) that the service writes to disk behind safety
guards.

Runs record duration and any token or cost data supplied by the backend.
Missing usage data cannot be treated as zero cost.

## Persistence

State lives in SQLite via SQLModel — repos, scope sessions, chat messages, tasks,
agent runs, log entries, users, auth sessions, and runtime setting overrides. Schema
creation is `SQLModel.metadata.create_all`, with a small additive migration step in
[`database.py`](../backend/app/database.py) that `ALTER TABLE`s in new columns so an
existing database keeps working across upgrades.

## Safety posture

- **`DEMO_MODE` is on by default** — the PR stage is a dry-run that logs the PR it
  *would* open and never pushes, until you explicitly opt in and authenticate `gh`.
- **Nothing is served to a browser.** The only socket CodeVerdict opens is a
  loopback endpoint for the agents' index shim, authenticated by a per-run token
  minted in memory; the shim cannot name its own repo or working copy.
- **API keys are encrypted at rest** (Fernet) when saved from the Settings panel.
- The agents execute code from cloned repositories, so treat the host accordingly —
  the Docker image runs as a non-root user, and untrusted repos should be sandboxed
  (see [Security](../SECURITY.md)).
