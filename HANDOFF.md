# Handoff

Updated: 2026-07-17
Current phase: Phase RT / RT-2 and RT-3 foundation
Checkpoint branch: `codex/reframe-foundation-checkpoint`, based on `bc4a947` from `main`

## Mission and accepted boundary

Build MarketReason, a research/portfolio decision-support workbench—not a trading system—from the
existing GAT, then add an observable tool-using system MoE and later a LoRA-adapter MoE. Preserve
Streamlit for the first vertical slice, use Pydantic AI behind provider-neutral model ports, retain
MLflow plus OpenTelemetry-compatible traces, and treat PRTGA as an ablation-gated research
hypothesis rather than an established novelty claim.

The first market/model operations slice is U.S. equities, EOD only. Monitoring and retraining
eligibility may be automated. Challenger launch and every champion promotion require owner action
under D-020.

## Decisions now authoritative

- D-001 through D-005, D-007 through D-016, and D-018 through D-022 are accepted in
  `DECISIONS.md`; D-006 is superseded by D-022.
- D-005 intentionally defers model size until hardware, latency, privacy, and spend are known.
- D-022 names the project MarketReason and the distribution/import package `marketreason`. New
  modules migrate under `src/marketreason/`; legacy `bimodal-stock-gat` identifiers remain only as
  compatibility names for the existing baseline until deliberately migrated.
- D-012 is a free-first U.S. EOD bakeoff, then Tiingo, with Massive/Intrinio reserved for a later
  production-oriented tier. SEC and FRED remain primary sources.
- D-017 is the sole unresolved decision. Keep news rights as `unknown`; do not assume permission to
  retain full text, display, redistribute, or train on it.

## Completed in the latest work period

### Workspace and environment

- Replaced the temporary planning label with the owner-authorized MarketReason identity and updated
  project-facing metadata and the uv root-package lock entry. No source modules have moved yet.
- Created and officially validated `.agents/skills/maintain-project-context`. Its read-only checker
  reports 20 accepted summary decisions, one unresolved decision, and one superseded decision.
- Audited the complete pre-existing dirty worktree, staged all 71 visible source/doc/config/test
  paths, and created this owner-approved recoverable checkpoint on a dedicated branch. Generated
  artifacts, environments, and caches remain ignored.
- Replaced the tool-only `pyproject.toml` with a Python 3.12 PEP 621 project and uv dependency
  groups: core, `model`, `web`, `agents`, `performance`, and `dev`.
- Generated `uv.lock` with 229 resolved packages and materialized `.venv` with every extra.
- Aligned CI and `Dockerfile.app` to Python 3.12/uv. Docker itself and remote GitHub Actions were not
  run locally.
- MLflow 3.14 rejects its legacy filesystem tracking backend; local defaults and the training test
  now use SQLite (`sqlite:///mlflow.db`).

### RT-0 and publication safety

- Training cannot publish directly. Candidate bundles are complete, content-hashed, bound to an
  explicit owner approval, protected against stale champion state, and selected by an atomic,
  verified serving pointer.
- A complete fixture candidate training run now passes in the locked environment.
- Python 3.12 compatibility/type issues exposed by the first baseline were repaired without changing
  model policy. Formatting was normalized on the affected source/test files.

### RT-1 monitoring contracts and RT-3 partial monitor

- `src/retraining/contracts.py` defines strict Pydantic v2 contracts for windows, policies, metrics,
  drift alerts, eligibility rules/decisions, metric gates, promotion reports, states, and model
  aliases.
- `src/retraining/monitor.py` computes fixed-window finite-data integrity, per-feature two-sample KS
  distance, and graph-edge turnover. Reports and decision IDs are deterministic for a dataset,
  window, and policy; history writes are atomic and idempotent.
- One breach produces `observe`; persistent failed features plus adequate samples can produce
  `eligible`; corrupt data produces `quarantined`. Eligibility only requests owner review.
- `src/pipeline/monitor.py` is the network-free CLI. `/monitor/live` and Streamlit now read its
  persisted report and return `unavailable` rather than inventing synthetic confidence drift.
- Bootstrap thresholds are deliberately labeled `bootstrap-v1-uncalibrated`.

### RT-2 canonical data partial

- `src/data/canonical/` adds strict Pydantic records for stable issuer/listing identity, valid-time
  mappings, raw/adjusted policy, rights class, and effective/available/retrieved evidence times.
- Bronze payloads are immutable and content-addressed; request secrets are redacted from manifests.
- Silver EOD bars use an explicit Arrow schema, Pandera table checks, Zstandard Parquet, DuckDB
  availability-cutoff queries, and hash-bearing build manifests.
- The slice is network-free and covered by a raw Alpha Vantage-shaped fixture. It does not select or
  endorse Alpha Vantage as the durable provider.

## Verification evidence

All commands ran from the repository root in the uv environment:

```text
.venv/bin/pytest -q                         27 passed, 3 warnings
.venv/bin/black --check src app tests       61 files unchanged
.venv/bin/ruff check src app tests          passed
.venv/bin/mypy src app                      53 source files, no issues
UV_CACHE_DIR=.uv-cache uv lock --check      229 packages resolved, lock current
python3 .agents/skills/maintain-project-context/scripts/check_context.py --root .
                                               accepted=20, owner-input-needed=1, superseded=1
```

The remaining warnings are two upstream PyTorch `torch.jit.script` deprecations and one NumPy
timedelta warning in a test assertion. The application containers, live provider calls, full
historical dataset build, actual Docker build, and remote CI have not been exercised.

A FastAPI `TestClient` smoke passed for `/health` and `/monitor/live`; with no persisted local report,
the latter correctly returned `unavailable`. `docker compose config` could not run because the
Docker CLI is not installed in this workspace.

## Exact next implementation sequence

1. Continue RT-2: replace causal `bfill` paths, adopt XNYS sessions for EOD completeness and label
   maturity, add explicit missingness, and materialize a gold snapshot from the silver bar contract.
2. Add dated provider-identifier/security-master mapping tables and corporate-action policy tests.
3. Build the network-free free-source bakeoff harness and score preserved samples; do not add paid
   credentials or news training while D-017 is open.
4. Continue RT-3 with persisted champion predictions, calibration/coverage distributions, delayed
   30-calendar-day label joins, segment metrics, and operational health. Calibrate thresholds from
   historical stable windows before scheduling the monitor.
5. Compose RT-4 build -> train -> evaluate -> report for an isolated challenger. Owner action must
   remain the launch boundary.
6. Replace the prototype `retrain.py` stage logic with MLflow `champion`/`challenger`/`rollback`
   aliases, data-driven gates, smoke tests, and rollback before any production claim.
7. Begin the Phase 1 migration under `src/marketreason/` in small compatibility-preserving slices;
   keep the current `src.*` entrypoints working until import/contract tests prove each move.
8. Ask for D-017 only when paid/news storage, display, redistribution, or training would enter scope.

## Risks and non-completions

- This checkpoint intentionally captures both the new foundation and older worktree changes whose
  provenance was not reconstructed. Use it as the recovery boundary before cleanup or moves and
  follow `docs/cleanup-plan.md`.
- The worktree was already dirty. Preserve the modified notebook, deleted `src/adapters`,
  `src/domain`, and `src/interfaces` stubs, provider/data changes, and other untracked work unless
  provenance is established. Do not use reset/checkout as cleanup.
- `requirements.txt` is now a labeled legacy list; `pyproject.toml` plus `uv.lock` are authoritative.
- Existing graph artifacts remain NPZ/PyTorch caches, not canonical data. The new bronze/silver slice
  is not yet wired into feature generation or training.
- Current monitor eligibility covers data, feature, and graph evidence only. It lacks stored
  predictions, delayed realized performance, segments, source operations, and calibrated policy.
- `retrain.py` still uses deprecated MLflow stages and one validation loss; do not use it to promote.
- The approval JSON is integrity-bound but not authenticated or signed. Keep the UI read-only and
  require a candidate-specific owner decision.
- The single-ticker `predict` path still presents a historical label, not inference. The API name is
  potentially confusing even though the UI labels the mode.
- D-017 blocks any assumption about professional news rights.

## Source map

- Workspace behavior: `AGENTS.md`
- Owner authority: `DECISIONS.md`
- Executable roadmap: `WORKPLAN.md`
- Resumption skill: `.agents/skills/maintain-project-context/`
- Architecture direction: `docs/proposed-architecture.md`
- Repository findings: `docs/knowledge/repository-audit.md`
- Model/tool research: `docs/knowledge/research-notes.md`
- Data stack and provider bakeoff: `docs/knowledge/professional-data-stack.md`
- Retraining design: `docs/knowledge/retraining-loop.md`
- Operations: `docs/runbooks/retrain.md`
- Safe structural reset: `docs/cleanup-plan.md`
