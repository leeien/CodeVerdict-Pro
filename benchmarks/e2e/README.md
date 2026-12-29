# Rich end-to-end evaluation

Run from the CodeVerdict checkout with its Python 3.11+ development environment.
Install the Rich test dependency with `python -m pip install attrs`. Use a local
Textualize/rich clone containing `9d8f9a372cc5916fd4781fec207ced7ddac2f08f`.
The default is `~/.codeverdict/workspace/Textualize__rich`. Override with
`--repo PATH`. Choose a fresh output directory per run.

```powershell
.\.venv\Scripts\python.exe benchmarks/e2e/run.py check --out ..\rich-check
.\.venv\Scripts\python.exe benchmarks/e2e/run.py live --provider claude-cli --model sonnet --task windows --out ..\rich-live
```

**check** validates all selected hidden checks fail on the original source. It
also replays both saved experiment 3 patches for checklist, windows and links.
The other seven requests are new evaluation tasks on Rich. They have no
historical patches. Check mode uses no model calls.

## Checklist offline regression

```powershell
.\.venv\Scripts\python.exe benchmarks/e2e/run.py checklist-regression --repo <rich-clone> --out <fresh-directory>
```

The three fixtures in `fixtures/checklist/` are deltas from the pinned Rich base.
The run checks the original repository suite and each independent Checklist scenario.

| Fixture | Rich candidate | Same-line markers | Marker followed by newline | Matching link reference |
| --- | --- | --- | --- | --- |
| `same-line-only.diff` | `a55edf2`, initial candidate | Pass | Fail | Fail |
| `continuation-fix.diff` | `96a9617`, first revision | Pass | Pass | Fail |
| `verified-fix.diff` | `cc563bc`, delivered revision | Pass | Pass | Pass |

Historical `check` replays use the current acceptance tests, so some archived
patches can fail newly added cases. Use `checklist-regression` to check this exact
sequence, including the expected failures. A successful run requires the expected
outcomes and zero newly failing or missing baseline tests. See `report.json` and
the per-fixture `pytest.log` and `pytest.xml`.

The **Checklist offline regression** job runs on pull requests and pushes to
`main` using the full pinned Rich commit above. Download the
`checklist-offline-regression` artifact for the report, pytest files and
console log after the replay step succeeds or fails.

## Live comparison

**live** invokes real configured models and consumes their quotas. Repeat
`--task` to select cases or omit it for all ten. Both arms receive the same
request and requested Dev model. Use `--provider codex --model MODEL_ID` for
Codex. With a ChatGPT login the adapter uses the account default. The recorded
label describes the requested configuration. PM, Planner, QA and Review use
the environment and project .env settings. Each run uses fresh state, so
interactive database overrides do not apply.

Each task runs a direct coding adapter and the CLI sequence ingest, scope,
draft, approve all, run. Approval is automatic for benchmark tickets only.
Jira and publishing are disabled. A scope requiring more conversation stops
at draft. Both arms have a wall limit of 1200 seconds each including setup
and cold indexing, configurable with `--timeout`. Grading time is excluded.
Keep the output local as it contains logs, checkouts and databases.

## Reading report.json

- Resolve rate counts correct deliveries over all attempts including timeouts.
  The evaluator applies only rich/ edits to a fresh base, runs original tests
  and an external task check, and requires a Python test file change under
  tests/. It detects lost baseline passes and new failures by test ID.
  Test file presence is a coarse signal. The score does not measure how well
  the submitted tests assert the requirement.
- False acceptance rate divides approved incorrect patches by all incorrect
  patches with a graded final approve/reject decision. Direct runs have no
  review decision. Missing decisions and grading errors are excluded from
  this denominator. Null means insufficient evidence.
- Cost per resolve sums recorded costs including failed attempts and divides
  by resolved count. Missing usage or zero resolutions yields null. Codex
  generally supplies no dollar figure. Median seconds includes failed runs.
- Inspect rows, worker.log, candidate.diff, pytest.log and pytest.xml for
  individual failures. A Dev fallback disqualifies that attempt. The live
  process exits nonzero on incomplete stages, fallbacks or evaluator errors.
  Use report.json to determine correctness. Historical replay and live results
  are independent. This small single-repository benchmark is for regression
  tracking, with behavioral checks that sample each requirement.
