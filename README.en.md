# CodeVerdict

[中文首页](README.md) · [D4 replay](benchmarks/d4/README.md) · [Evaluation data](benchmarks/results/README.md)

[Product walkthrough · Ticket approval to PR preview · 2:40 · Mandarin audio and captions](benchmarks/d4/D4.mp4) · [Preview](benchmarks/d4/D4-preview.gif) · [Subtitles](benchmarks/d4/D4.srt)

CodeVerdict is a terminal-based coding agent for working with existing codebases.
It turns a natural-language request into an engineering task, retrieves relevant
code, plans the change, invokes a coding agent, runs checks, and reviews the
result before delivery.

The project is designed for users who want a controllable development workflow:
each stage can use a different LLM provider or coding CLI, and code changes remain
behind a human approval gate.

## Highlights

- **Structured workflow**: Knowledge → PM → Planner → Dev → QA → Review.
- **Repository-aware retrieval**: Uses a code graph, semantic search, and keyword
  search to locate relevant files and symbols.
- **Configurable models**: Supports coding CLIs and OpenAI-compatible APIs,
  including DeepSeek.
- **Review jury**: Multiple independent review roles can evaluate a change and
  produce a consolidated verdict.
- **Safe delivery**: Supports demo mode, test execution, revision limits, and a
  manual approval step before changes are delivered.

### Original-test verification

For supported Python projects the orchestrator records pytest outcomes before Dev.
It restores candidate sources into a fresh copy of the base commit and checks
previously passing tests and approved external nodes. A regression goes back to
Dev with the failing node and assertion. The candidate branch still runs its own
tests. The [D4 example](benchmarks/d4/README.md) reproduces a quoting regression
that survived both the edited branch test and the independent feature check.

In a paired offline benchmark, the branch tests detected 6 of 10 injected
regressions. The isolated gate detected all 10 and blocked none of the 10
controls. These faults were selected for existing test coverage. The median
additional time was 6.25 seconds. In a separate, earlier end-to-end comparison,
direct Codex solved 16 of 17 tasks and the workflow solved 14. See the
[paired records](benchmarks/results/README.md) for scope and limitations.

## Requirements

- Python 3.11 or later
- Git
- At least one model provider:
  - a logged-in coding CLI such as Claude Code, Codex, Cursor, Aider, or Gemini CLI;
    or
  - an API key for an LLM provider such as DeepSeek, OpenAI, Groq, OpenRouter, or
    a local OpenAI-compatible endpoint.

Optional tools:

- `ripgrep` for faster search
- `codebase-memory-mcp` for the complete code graph
- GitHub CLI (`gh`) for creating pull requests

## Install

Clone the repository and install the project dependencies:

```bash
git clone https://github.com/leeien/CodeVerdict-AI.git
cd CodeVerdict-AI
pip install -e ".[semantic,treesitter]"
```

Start the interactive terminal:

```bash
codeverdict
```

On macOS or Linux, you may also use:

```bash
./run.sh
```

On Windows PowerShell:

```powershell
cd .\CodeVerdict
.\.venv\Scripts\codeverdict.exe
```

If the virtual environment does not exist yet, create it and install first:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[semantic,treesitter]"
codeverdict
```

## Configure a model provider

If you have no local configuration yet, copy .env.example to .env before adding API keys.

For DeepSeek, set the following values in `.env`. Do not commit this file or share
your API key.

```dotenv
CUSTOM_API_KEY=your_deepseek_api_key
CUSTOM_BASE_URL=https://api.deepseek.com

KNOWLEDGE_PROVIDER=custom
KNOWLEDGE_MODEL=deepseek-v4-flash
PM_PROVIDER=custom
PM_MODEL=deepseek-v4-pro
PLANNER_PROVIDER=custom
PLANNER_MODEL=deepseek-v4-pro
CODING_PROVIDER=custom
DEV_MODEL=deepseek-v4-pro
QA_PROVIDER=custom
QA_MODEL=deepseek-v4-flash
REVIEW_PROVIDER=custom
REVIEW_MODEL=deepseek-v4-pro
```

You can also change providers and models from the CodeVerdict terminal:

```text
/settings
/models
/model dev custom deepseek-v4-pro
```

Verify your local environment at any time:

```bash
codeverdict doctor
```

## Basic usage

Start by indexing a repository. CodeVerdict works on its own working copy, so the
source repository is not modified directly.

```text
/kb add https://github.com/pallets/click
```

Then describe the task in plain language and run the workflow:

```text
Add a --dry-run flag to the CLI runner
/tickets
/approve all
/run
/review
```

Common commands:

| Command | Description |
| --- | --- |
| `/doctor` | Check dependencies, model configuration, and optional tools. |
| `/kb add <repo-url>` | Clone and index a repository. |
| `/tickets` | View tasks generated from the request. |
| `/approve all` | Approve pending tasks before code changes are attempted. |
| `/run` | Run the Planner → Dev → QA → Review workflow. |
| `/review` | View the final verdict, findings, and diff. |
| `/models` | View model assignments for all stages. |
| `/settings` | Configure providers, API keys, delivery options, and limits. |
| `/costs` | View available token and cost information. |
| `/quit` | Exit the terminal. |

The same operations are available as commands for automation:

```bash
codeverdict doctor --json
codeverdict ingest https://github.com/pallets/click --wait
codeverdict scope "Add a --dry-run flag to the CLI runner"
codeverdict draft --json
codeverdict approve all
codeverdict run
```

## How it works

```text
Index repository
  → Retrieve relevant code and symbols
  → Clarify and create engineering tasks
  → Human approval
  → Plan implementation
  → Record the original pytest baseline where supported
  → Generate changes on an isolated branch
  → Check the branch and replay production sources against original tests
  → Run QA and review, then revise within budget
  → Produce a delivery verdict
```

The knowledge base can use `codebase-memory-mcp` for code-graph analysis and
local embeddings with Qdrant for semantic retrieval. If optional tools are not
installed, CodeVerdict degrades to simpler symbol and keyword search rather than
failing immediately.

The review stage supports specialized independent judges, such as correctness,
reliability, security, and architecture. A foreperson consolidates their findings
into one verdict. This design is inspired by the
[SE-Jury paper](https://arxiv.org/abs/2505.20854); paper results are not presented
as benchmark results for this repository.

### Adaptive review

Set `JURY_ADAPTIVE_ENABLED=true` with Jury enabled to try adaptive review. A candidate can start
with one reviewer after model QA passes and an approved acceptance test passes after failing on
the baseline. The complete suite must pass, the patch must stay in localized Python source, and
the graph must report impact within the changed files. An inconclusive single review escalates
to the Jury. The delivery record includes test evidence, review route, and the verified commit.

### Verified fast path

For a small Python fix, the verified fast path uses a deterministic test gate followed by a
single model reviewer. A single approved criterion can name an existing pytest test. That test
must be the only baseline failure and the candidate's full suite must pass. The patch is limited
to at most two localized Python source files and 120 changed lines.

To use local symbol search in place of model planning, set `FAST_PATH_ACCEPTANCE_DIR` to a
directory of operator-maintained pytest files outside the checkout. Before approving a draft,
confirm a source file, symbol and test node for the ticket.

```text
codeverdict acceptance TASK-101 rich/ansi.py AnsiDecoder test_windows_crlf.py::test_windows
codeverdict acceptance TASK-101
codeverdict approve TASK-101
```

The interactive shell also accepts `/acceptance` with the same arguments. The confirmation
keeps the drafted acceptance criteria and records the test fingerprint. A single criterion
containing backticked source and test nodes also works. CodeVerdict must find a unique local definition and reproduce
the failure on the base before Dev runs. The candidate may change the pinned source and one
ordinary Python test file within the same 120-line limit. It must preserve all previously passing
tests and pass the same external test. The delivery record includes the acceptance test hash,
commit SHAs and the review verdict.

Use `FAST_PATH_ENABLED=false` or the **Verified fast path** setting to require model QA and Review.
A run with an empty patch is recorded as `no_changes` and can be retried with `/run`.

Run the Windows CRLF benchmark through the production delivery path with a local public Rich clone
containing commit `9d8f9a3`.

```powershell
.\.venv\Scripts\python.exe benchmarks/e2e/windows_fast_path.py --production --repo <rich-clone> --out <fresh-directory> --timeout 1800
```

## Testing and development

Install development dependencies and run the checks:

```bash
pip install -e ".[dev]"
pytest
ruff check backend/app tests
```

The test suite covers the CLI, model backends, knowledge and retrieval pipeline,
jury logic, delivery gates, runtime settings, and other core workflow behavior.

Additional architecture and evaluation notes are available in:

- [Architecture](docs/architecture.md)
- [Knowledge base](docs/knowledge-base.md)
- [Configuration](docs/configuration.md)
- [Retrieval ablation](benchmarks/retrieval-ablation.md)
- [CodeVerdict and Claude Code task comparison](benchmarks/kb-vs-claude-code.md)

## License

MIT License. See [LICENSE](LICENSE).
