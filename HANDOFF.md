# Handoff

Updated: 2026-07-30
Current phase: Phase RT / RT-3 foundation; RT-2 complete
Checkpoint branch: `codex/reframe-foundation-checkpoint`, based on `bc4a947` from `main`
Recovery checkpoint: `91beccf` preserves the audited foundation before cleanup
Governance and repository-hygiene checkpoint: `7feb8d2`
Implementation checkpoints: `db4c184` (MarketReason identity), `a11826b` (first package slice),
`dd4190f` (causal XNYS labels), and `7caf67f` (EOD completeness watermarks).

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

- D-001 through D-005, D-007 through D-016, and D-018 through D-023 are accepted in
  `DECISIONS.md`; D-006 is superseded by D-022.
- D-005 intentionally defers model size until hardware, latency, privacy, and spend are known.
- D-022 names the project MarketReason and the distribution/import package `marketreason`. New
  modules migrate under `src/marketreason/`; legacy `bimodal-stock-gat` identifiers remain only as
  compatibility names for the existing baseline until deliberately migrated.
- D-012 is a free-first U.S. EOD bakeoff, then Tiingo, with Massive/Intrinio reserved for a later
  production-oriented tier. SEC and FRED remain primary sources.
- D-017 is the sole unresolved decision. Keep news rights as `unknown`; do not assume permission to
  retain full text, display, redistribute, or train on it.
- D-023 selects `uv_build>=0.11.26,<0.12`. `marketreason` installs editably and the wheel/sdist
  contains only package-owned modules.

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

### Developer workflow guardrails

- Added repository-local Codex skills under `.agents/skills/`: `quality-gate`, `research-evidence`,
  `provider-adapter`, `point-in-time-evaluation`, and `model-release-governance`. They restate the
  existing project controls; they do not approve D-017 or change D-020.
- Audited all six repository skills, including `maintain-project-context`. Each material workflow now
  records affected decision IDs, evidence paths, and decision impact before implementation.
- Backfilled one complete detailed record for each of D-001 through D-023. Where exact wording for
  an older accepted choice was unavailable, the record explicitly says it is reconstructed approval
  evidence rather than inventing an owner quote.
- Expanded the read-only context checker to reject missing/duplicate decision detail, invalid or
  mismatched status, missing rationale/evidence/history, non-contiguous IDs, and unresolved gates
  omitted from `WORKPLAN.md` or `HANDOFF.md`.
- Aligned the documented and GitHub Actions quality ladders across application code, tests, scripts,
  lock validation, and decision/context governance.
- Installed these personal Codex skills for the current user profile: `security-best-practices`,
  `security-threat-model`, `playwright`, `jupyter-notebook`, and `sentry`. They are outside the
  repository and must be installed again on a different Codex profile/workstation.
- All six repository skills pass the skill-creator `quick_validate.py` structural check. Their
  default prompts were checked to use the complete `$skill-name` form.

### Repository hygiene

- Applied the safe hygiene portion of `docs/cleanup-plan.md` after the recoverable `91beccf`
  checkpoint: four tracked `.DS_Store` files under `src/` were removed and remain covered by
  `.gitignore`.
- Preserved ignored environments, caches, artifacts, MLflow state, the notebook, and ignored cache
  remnants under `src/adapters`, `src/domain`, and `src/interfaces`.
- No package move, shim removal, artifact relocation, notebook archival, or other structural choice
  was treated as cleanup. Those remain tested work-plan slices.

### Obsidian project mirror

- Added `scripts/sync_obsidian.py` plus `docs/runbooks/obsidian-sync.md`. The stdlib-only command
  validates the vault, writes only fixed MarketReason paths, and refuses to overwrite notes that
  lack its generated marker.
- The mirror now includes the complete decision register, records changed source paths and decision
  IDs in its update log, and exposes a non-writing `--check` mode that fails when generated notes are
  missing, stale, or no longer sync-owned.
- Initial synchronization created the MarketReason project hub, status, decision register, research
  index, update log, and `docs/knowledge/` mirrors in the configured local vault. The generated
  project metadata follows the project's America/New_York date convention.
- The repository is authoritative. The mirror is one-way and manually refreshed with
  `python3 scripts/sync_obsidian.py --vault-root <vault>` or
  `MARKETREASON_OBSIDIAN_VAULT`; it has no background schedule or vault-to-repository import.

### Phase 1 installable package slice

- `marketreason.contracts.retraining` is now the canonical implementation for the Pydantic
  monitoring, decision, gate, promotion, and alias contracts.
- `marketreason.retraining.monitor` is now the canonical persisted-monitor implementation.
  The existing CLI and FastAPI service consume the new path.
- `src/data/canonical` and `src/retraining` are small compatibility modules that re-export exact
  canonical class/function objects. Import-identity tests guard the shims.
- D-023 enables editable installation through `uv_build`. Packaged modules contain no `src.*`
  imports; graph monitoring uses a package-owned array protocol, feature-name contract, and NumPy
  top-k edge calculation.
- `uv build --no-sources` produced a package-only wheel and sdist. A temporary clean Python 3.12
  environment installed the wheel outside the repository and imported all 15 submodules.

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

### RT-2 canonical data and gold snapshot

- `marketreason.data.canonical` adds strict Pydantic records for stable issuer/listing identity,
  valid-time
  mappings, raw/adjusted policy, rights class, and effective/available/retrieved evidence times.
- Bronze payloads are immutable and content-addressed; request secrets are redacted from manifests.
- Silver EOD bars use an explicit Arrow schema, Pandera table checks, Zstandard Parquet, DuckDB
  availability-cutoff queries, and hash-bearing build manifests.
- The slice is network-free and covered by a raw Alpha Vantage-shaped fixture. It does not select or
  endorse Alpha Vantage as the durable provider.
- All runtime OHLCV/feature `bfill()` calls are removed. Incomplete leading rows are dropped rather
  than populated from later observations; causal regime forward-fill remains only after a dated
  join.
- `marketreason.data.sessions` resolves the first XNYS session on/after the calendar-day
  target. Dataset construction requires that exact session and omits the snapshot if provider data
  is missing instead of silently using a later close. Artifact manifests carry a versioned rule ID.
- Tests cover leading missing prices, the July 4, 2025 XNYS holiday, and a missing expected July 7
  observation.
- `marketreason.data.security_master` selects the latest cutoff-visible revisions, rejects
  ambiguous/overlapping identifiers, permits non-overlapping ticker reuse and symbol changes, and
  derives active/IPO/delisted expected XNYS rows from inclusive listing validity.
- `marketreason.data.observations` joins cutoff-visible bars to the dated expected rows and leaves
  missing market values null with an explicit `observed` flag. It rejects duplicate visible bars
  rather than selecting one implicitly.
- `EodCompletenessReport` records expected/observed/missing counts, incomplete sessions, the last
  session before the first gap, and the latest snapshot whose exact label session is mature. A later
  complete session cannot hide an earlier gap.
- `marketreason.data.gold` writes a deterministic raw-price gold Parquet, completeness JSON, and
  manifest with input/output hashes, universe/cutoff/calendar/label rules, rights, code commit, and
  uv-lock identity. `src.pipeline.build_gold_dataset` is the thin CLI composition root.
- Monitoring reports now embed the gold reference and watermarks. Canonical mismatches or
  incompleteness quarantine the batch; explicit legacy graph-only mode cannot create eligibility.

## Verification evidence

The RT-2/package slice was verified on 2026-07-30 from the repository root:

```text
UV_CACHE_DIR=.uv-cache uv sync --all-extras --locked
                                                229 packages resolved; 205 checked
UV_CACHE_DIR=.uv-cache uv run pytest -q
                                                49 passed, 6 known upstream warnings
UV_CACHE_DIR=.uv-cache uv run black --check
  src app tests scripts .agents/.../scripts      87 files unchanged
UV_CACHE_DIR=.uv-cache uv run ruff check
  src app tests scripts .agents/.../scripts      passed
UV_CACHE_DIR=.uv-cache uv run mypy
  src app scripts .agents/.../scripts            72 source files, no issues
UV_CACHE_DIR=.uv-cache uv lock --check           229 packages resolved, lock current
UV_CACHE_DIR=.uv-cache uv build --no-sources     wheel and sdist built
temporary Python 3.12 wheel install             15 package submodules imported outside repo
build_gold_dataset --help + monitor --help      passed
FastAPI TestClient /health + /monitor/live      200/200
uv run .../check_context.py --root .             23/23 detailed decisions; passed with
                                                15 transparent reconstruction warnings
git diff --check                               passed
Obsidian freshness check                       not run; no vault is configured in this environment
```

The remaining warnings are two upstream PyTorch `torch.jit.script` deprecations and four
`exchange_calendars`/pandas NumPy-timedelta deprecations. The application containers, live provider
calls, full historical dataset build, actual Docker build, and remote CI have not been exercised.

A FastAPI `TestClient` smoke passed for `/health` and `/monitor/live`; with no persisted local
report, the latter correctly returned `unavailable`. The focused causal/package suite covers
security-master revisions, IPO/delist windows, ticker reuse, mapping ambiguity, gold
determinism/missingness, monitor lineage/quarantine, API serialization, and shim identity.
Live provider calls, a full historical provider dataset, Docker, and remote CI were not exercised.

## Exact next implementation sequence

1. Continue RT-3 with persisted champion predictions, calibration/coverage distributions, delayed
   30-calendar-day label joins, segment metrics, and operational health. Consume the immutable gold
   snapshot/reference rather than reconstructing historical rows.
2. Calibrate monitoring thresholds from historical stable windows and elapsed matured horizon
   blocks before scheduling or relying on challenger eligibility.
3. Add corporate-action records/policies and build the network-free free-source bakeoff harness;
   do not add paid
   credentials or news training while D-017 is open.
4. Compose RT-4 build -> train -> evaluate -> report for an isolated challenger. Owner action must
   remain the launch boundary.
5. Replace the prototype `retrain.py` stage logic with MLflow `champion`/`challenger`/`rollback`
   aliases, data-driven gates, smoke tests, and rollback before any production claim.
6. Continue Phase 1 under `src/marketreason/` in small compatibility-preserving slices; keep the
   current `src.*` entrypoints working until import/contract tests prove each move.
7. Ask for D-017 only when paid/news storage, display, redistribution, or training would enter scope.

## Risks and non-completions

- This checkpoint intentionally captures both the new foundation and older worktree changes whose
  provenance was not reconstructed. Use it as the recovery boundary before cleanup or moves and
  follow `docs/cleanup-plan.md`.
- The worktree was already dirty. Preserve the modified notebook, deleted `src/adapters`,
  `src/domain`, and `src/interfaces` stubs, provider/data changes, and other untracked work unless
  provenance is established. Do not use reset/checkout as cleanup.
- `requirements.txt` is now a labeled legacy list; `pyproject.toml` plus `uv.lock` are authoritative.
- Existing graph artifacts remain NPZ/PyTorch caches, not canonical data. The gold observation
  snapshot is not yet the feature/tensor materialization used by training.
- The legacy graph arrays remain a dense intersection across tickers and do not yet carry explicit
  observation masks. The canonical gold table preserves dynamic active/delisted missingness, but
  the legacy tensor builder has not adopted those masks.
- Security-master correctness is proven against network-free fixtures, not a selected full U.S.
  provider history. Do not claim full-market coverage before the approved bakeoff.
- Current monitor eligibility covers data, feature, and graph evidence only. It lacks stored
  predictions, delayed realized performance, segments, source operations, and calibrated policy.
- `retrain.py` still uses deprecated MLflow stages and one validation loss; do not use it to promote.
- The approval JSON is integrity-bound but not authenticated or signed. Keep the UI read-only and
  require a candidate-specific owner decision.
- The single-ticker `predict` path still presents a historical label, not inference. The API name is
  potentially confusing even though the UI labels the mode.
- D-017 blocks any assumption about professional news rights.
- The exact owner wording for accepted D-001 through D-016 was not preserved. Their detailed
  rationale records transparently cite reconstructed approval evidence and must not be presented as
  new owner quotes.
- The Obsidian mirror is local and outside Git. Its freshness is verifiable, but unrelated vault
  content and vault-level history are not repository-controlled.

## Source map

- Workspace behavior: `AGENTS.md`
- Owner authority: `DECISIONS.md`
- Executable roadmap: `WORKPLAN.md`
- Resumption skill: `.agents/skills/maintain-project-context/`
- Architecture direction: `docs/proposed-architecture.md`
- Repository findings: `docs/knowledge/repository-audit.md`
- Model/tool research: `docs/knowledge/research-notes.md`
- Python packaging research: `docs/knowledge/python-packaging.md`
- Data stack and provider bakeoff: `docs/knowledge/professional-data-stack.md`
- Retraining design: `docs/knowledge/retraining-loop.md`
- Build/governance review: `docs/knowledge/build-governance-review.md`
- Decision workflow: `docs/runbooks/decision-governance.md`
- Operations: `docs/runbooks/retrain.md`
- Obsidian mirror: `docs/runbooks/obsidian-sync.md`
- Safe structural reset: `docs/cleanup-plan.md`
