# Handoff

Updated: 2026-08-08
Current phase: Phase RT / RT-5 evidence completion; gate/publication foundation implemented
Checkpoint branch: `codex/reframe-foundation-checkpoint`, based on `bc4a947` from `main`
Recovery checkpoint: `91beccf` preserves the audited foundation before cleanup
Governance and repository-hygiene checkpoint: `7feb8d2`
Implementation checkpoints: `db4c184` (MarketReason identity), `a11826b` (first package slice),
`dd4190f` (causal XNYS labels), `7caf67f` (EOD completeness watermarks), `4cd2019`
(point-in-time EOD gold dataset), `5642595` (configuration gates, provider readiness, and RT-3
monitoring), and `8b37c89` (owner-gated RT-4 challenger plus gold-derived tensors). The RT-5
gate/publication foundation is checkpointed at `1d5ad3a`. Commit `7f8ef52` adds the durable
commit-to-milestone/decision ledger. The branch remains unpushed.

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

- D-001 through D-005, D-007 through D-016, and D-018 through D-024 are accepted in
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
- D-024 keeps the next phases local-first with optional Docker. An ignored `.env.local` may supply
  credentials, process environment variables take precedence, and typed capability checks plus an
  explicit live action gate every provider connection.

## Completed in the latest work period

### Workspace and environment

- Replaced the temporary planning label with the owner-authorized MarketReason identity and updated
  project-facing metadata and the uv root-package lock entry. Canonical data, configuration, and
  retraining modules have since moved under `src/marketreason/` behind tested compatibility shims.
- Created and officially validated `.agents/skills/maintain-project-context`. Its read-only checker
  now reports 22 accepted summary decisions, one unresolved decision, one superseded decision, and
  24/24 detailed records.
- Audited the complete pre-existing dirty worktree, staged all 71 visible source/doc/config/test
  paths, and created the owner-approved recoverable checkpoint on a dedicated branch. All later
  implementation work through RT-5 and the implementation-history ledger is committed. Generated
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
- The 2026-08-08 Git integrity audit found a previously dangling GitHub Desktop stash commit with
  the older notebook and large demo artifacts. Local tag
  `archive/github-desktop-main-stash-2026-05-06` now preserves commit `3741add`; no object pruning or
  artifact deletion was performed.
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
- `uv build --no-sources` produces a package-only wheel and sdist. The latest temporary clean
  Python 3.12 verification imports every packaged submodule outside the repository.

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

### Configuration and provider readiness

- `marketreason.config` provides Pydantic Settings with `SecretStr` credentials, optional ignored
  `.env.local` loading, process-environment precedence, local SQLite/artifact defaults, and typed
  configured/missing/optional/blocked-by-decision capability results.
- `src.pipeline.config_doctor` reports readiness for `offline`, `local-app`,
  `alpha-vantage-prices`, `stooq-prices`, `sec-edgar`, `provider-bakeoff`, `obsidian`, and
  `docker-metadata` without displaying values. `.env.example` documents names and purpose only.
- Network-backed price/SEC commands require `--live` and their matching capability check. Missing
  configuration fails before HTTP; no source substitution or stale-data fallback is allowed.
- The shared live-fixture client uses HTTPX/Tenacity with explicit timeout, bounded retry, and typed
  transport/rate-limit/server/malformed-response failures. Offline fixtures cover those behaviors.
- Price and SEC fixture refresh is domain-specific. News endpoints and downloadable-news access
  raise the D-017 gate even when an Alpha Vantage key exists.
- Docker's default MLflow/API/UI stack remains credential-free and local. Postgres is available only
  through the opt-in `metadata` profile and requires user-supplied local credentials.
- The network-free bakeoff harness scores checked-in provider responses and records missing
  point-in-time, identity, correction, adjustment, and schema evidence. It never selects a provider.
  Live scoring, terms review, recommendation, and owner approval under D-012 remain open.

### RT-3 prediction, outcome, and operational monitoring

- Champion predictions are strict, immutable JSONL batches bound to a complete gold snapshot and one
  verified champion bundle/version. Probability vectors, class/confidence/coverage fields, segments,
  latency, status, and stable prediction IDs are persisted with content hashes.
- Matured outcomes join by immutable prediction ID to the exact first XNYS session on or after the
  30-calendar-day target. Missing exact-session prices remain excluded and counted; no later-session
  substitution or future-value imputation occurs.
- Monitoring can verify prediction/outcome manifests and report confidence KS, coverage, operation
  success, bundle integrity, p95 latency, matured direction accuracy, MAE, ECE, and sufficiently
  populated sector/liquidity/regime/listing-status segments.
- Gold/prediction/outcome lineage mismatches, inference failures, and bundle-integrity failures
  quarantine the report. Graph-only legacy evidence remains unverified and cannot become eligible.
  D-020 still requires owner action to launch a challenger or promote a champion.
- Historical stable reports can produce a typed threshold-calibration candidate only after minimum
  report and elapsed-horizon-block requirements. Candidates are always marked unapproved; fixture
  calibration is implementation evidence, not a production threshold claim.

### RT-4 owner-gated challenger composition

- `ChallengerLaunchApproval`, `ChallengerRunInputs`, `ChallengerRunRequest`,
  `ChallengerEvaluationReport`, `ModelBundleReference`, and `ChallengerRunReport` are strict,
  package-owned contracts. Approval must come from `project-owner` and bind the exact eligible
  monitor decision, graph dataset, dataset manifest, gold snapshot, config, and expected champion
  hashes.
- `src.pipeline.challenger inspect` reports exact approval bindings without spending training
  resources. Both inspection and execution require a clean committed worktree.
- `src.pipeline.challenger run` derives one content-addressed run directory, persists `request.json`,
  invokes existing training only into its isolated candidate directory, evaluates candidate and
  optional champion bundles on the same frozen holdout, and writes hash-backed evaluation/report
  evidence. It never calls promotion or changes a serving pointer/alias.
- Training rechecks graph/dataset/monitor/gold/config/lock/code/seed/horizon/embargo bindings before
  compute. Frozen split evaluation rejects overlap, insufficient embargo, label spillover,
  mismatched test indices, changed datasets, and non-finite metrics.
- A repeated complete run returns the same report without retraining. Partial output and mutated
  request, evaluation, or bundle evidence are rejected for manual inspection.
- The report always says `promotion_ready=false` and requires separate owner promotion approval.
  Legacy graph tensors lack verified gold derivation; RT-4 embeds that fact, and `promote inspect`
  prohibits promotion of such a challenger.

### Gold-derived mask-aware graph tensors

- `marketreason.data.graph_tensors` owns the `GraphArrays` contract, deterministic pickle-free NPZ
  serialization, causal feature construction, exact XNYS labels, and a stable build identity.
- `GraphTensorManifest` binds the gold manifest/observation hashes, feature schema, parameters,
  stable listing IDs, mask semantics, code commit, environment lock, and exact array/PyTorch-cache
  hashes. `src.pipeline.build_graph_tensors` is the thin model-side composition CLI.
- Nodes use stable `listing_id`, preserving symbol changes and non-overlapping ticker reuse. IPO,
  delisting, missing-bar, and unavailable-label structure remains explicit in `price_mask`,
  `node_mask`, and `label_mask`; numeric zero is only a masked cache placeholder.
- The no-imputation feature window includes the snapshot session. Scaling ignores missing values and
  re-zeroes them after normalization; graph edges exclude incomplete return windows; training loss,
  calibration, tabular baselines, monitoring drift, and evaluation exclude invalid targets/features.
- D-017 remains enforced: the materialized text dimension is empty, runtime datasets allocate only
  the configured zero text tensor, and every text mask is false.
- RT-4 now rejects any claimed verified lineage unless the typed manifest's gold, arrays, and
  dataset paths and hashes match exactly. Independently built legacy arrays remain valid only for
  non-promotable research.

### RT-5 gate, alias, publication, and rollback foundation

- `marketreason.retraining.promotion` loads typed gate policy, validates immutable RT-4 evidence,
  requires candidate/champion graph dataset, horizon, embargo, window, and exact slice hashes to
  match, and evaluates improvement, non-inferiority, absolute, integrity, sample, and seed gates.
- `ChallengerEvaluationReport` now records the deterministic evaluation-slice digest, training seed,
  segment/research/operational metric surfaces, and limitations. Champion evaluation uses the
  candidate's exact frozen split rather than its own potentially different split file.
- The checked-in `configs/promotion_gates.yaml` is explicitly `fixture_only`, requires two seeds and
  segment/research/API-smoke evidence, and therefore remains inconclusive for the current one-seed
  RT-4 output. Missing evidence cannot be converted to a pass or owner-review readiness.
- `src.pipeline.gate_challenger` writes one immutable, code/lock-bound, non-publishing gate report
  from a clean committed worktree. The unsafe one-metric MLflow-stage `retrain.py` path is retired.
- RT-4 candidates now require a passed RT-5 report plus schema-v2 owner approval bound to the exact
  report, bundle, registered model/version, and expected current bundle/version. MLflow registration
  tags bind the model version back to both bundle and report.
- `src.pipeline.promote` applies `challenger`, `rollback`, and `champion` aliases with an atomic local
  serving-pointer replacement and compensates both alias and pointer state on failure. A separate
  exact owner approval gates rollback; promotion and rollback are idempotent when state is intact.
- FastAPI bundle health exposes the registered model/version, promotion report ID, release
  transition, and rollback availability. Approval files remain integrity-bound but unauthenticated,
  and the UI remains read-only.

## Verification evidence

The configuration/provider/RT-3 checkpoint, committed RT-4/gold-to-tensor bridge, and committed
RT-5 gate/publication foundation were verified on 2026-08-08 from the repository root:

```text
UV_CACHE_DIR=.uv-cache uv sync --all-extras --locked
                                                229 packages resolved; 205 checked
all provider/SEC/Postgres/Obsidian vars unset
UV_CACHE_DIR=.uv-cache uv run pytest -q          87 passed, 6 known upstream warnings
UV_CACHE_DIR=.uv-cache uv run black --check
  src app tests scripts .agents/.../scripts      113 files unchanged
UV_CACHE_DIR=.uv-cache uv run ruff check
  src app tests scripts .agents/.../scripts      passed
UV_CACHE_DIR=.uv-cache uv run mypy
  src app scripts .agents/.../scripts            90 source files, no issues
UV_CACHE_DIR=.uv-cache uv lock --check           229 packages resolved, lock current
UV_CACHE_DIR=.uv-cache uv build --no-sources     package-only wheel and sdist built
temporary external Python 3.12 wheel install    23 package modules imported outside repo
config doctor offline / Obsidian                ready=true / optional, no values exposed
gate/promote/retrain/config CLI smoke            passed without provider HTTP
fake MLflow alias + pointer promotion/rollback  passed including smoke-failure compensation
FastAPI TestClient health/monitor/sources       200/200/200
uv run .../check_context.py --root .             24/24 detailed decisions; passed with
                                                15 transparent reconstruction warnings
git diff --check                               passed
docker compose config                          unavailable; Docker is not installed
Obsidian doctor                                 optional; no vault is configured
```

The remaining warnings are the known two upstream PyTorch `torch.jit.script` deprecations and four
`exchange_calendars`/pandas NumPy-timedelta deprecations. Static tests verify that Compose keeps
Postgres behind the `metadata` profile, leaves its credentials empty by default, and excludes it from
the default API dependency graph; the configuration doctor rejects missing or known development
passwords. An actual Compose parse/build must be rerun on a Docker-equipped workstation.

The FastAPI smoke covers `/health`, `/monitor/live`, and `/sources/health`; with no persisted local
report, the monitor correctly returned `unavailable`. No live provider call, full historical
provider build, real MLflow alias transaction, container build, remote CI, or provider terms/rights
review was performed. A clean external wheel install required ordinary public-PyPI dependency
downloads after the sandboxed attempt could not resolve DNS; no provider API or credential was used.

## Exact next implementation sequence

1. Complete RT-5 evaluation evidence: train/evaluate multiple seeds on identical purged walk-forward
   folds; persist paired uncertainty; generate populated segment, baseline, research-utility,
   cost/drawdown/benchmark, artifact, and candidate API-smoke evidence without touching the final
   holdout repeatedly.
2. Calibrate practical gate thresholds from a sufficiently long approved historical corpus, record
   the proposed policy evidence, and obtain explicit owner approval before changing the checked-in
   fixture-only policy to `owner_approved`.
3. Run one real local-SQLite MLflow registration/alias/pointer promotion and rollback drill with a
   fixture candidate after the policy/evidence gates can pass. Preserve the generated artifacts
   outside Git and keep both D-020 owner approvals exact.
4. Continue offline until a live provider scorecard is deliberately scheduled. At that checkpoint,
   request `ALPHA_VANTAGE_API_KEY` (secret) and `SEC_USER_AGENT` (contact identity);
   `STOOQ_API_KEY` remains optional unless Stooq rejects anonymous access. Store them in ignored
   `.env.local`, run the matching doctor checks, and make only bounded price/SEC sample requests.
5. Score the live samples, review terms/rights, record a provider recommendation, and request the
   D-012 owner source decision before a full historical build, durable source selection, or paid
   tier. Do not enable news while D-017 is open.
6. Calibrate real monitoring thresholds only after an approved provider produces sufficient stable
   historical windows and elapsed matured-label blocks.
7. Continue Phase 1 under `src/marketreason/` in small compatibility-preserving slices; keep the
   current `src.*` entrypoints working until import/contract tests prove each move.
8. Ask for D-017 only when paid/news storage, display, redistribution, or training would enter scope.

## Risks and non-completions

- Recovery commit `91beccf` intentionally captures the original foundation and older changes whose
  provenance was not reconstructed. The tracked tree was clean before the 2026-08-08 documentation
  reconciliation; do not rewrite that recovery history merely to make it more granular.
- Ignored local artifacts and cache remnants are not pending source work. Preserve them until their
  reproducibility or backup is established. The archival tag for `3741add` is local and must not be
  pruned or deleted as routine cleanup.
- `requirements.txt` is now a labeled legacy list; `pyproject.toml` plus `uv.lock` are authoritative.
- Graph NPZ/PyTorch files remain derived caches, not canonical data; their typed manifest and gold
  source are authoritative. Legacy independently built arrays still lack masks/lineage and remain
  non-promotable.
- The implemented graph cache keeps a fixed union of listing nodes for the bounded acceptance slice.
  A full U.S. historical universe would make dense `[T,S,L,F]` materialization impractical; measure
  and implement partitioned or sparse/dynamic-node storage before claiming full-market scale.
- Security-master correctness is proven against network-free fixtures, not a selected full U.S.
  provider history. Do not claim full-market coverage before the approved bakeoff.
- Prediction/outcome/segment/operations monitoring is implemented against deterministic fixtures,
  not a full approved historical corpus. Threshold outputs remain candidate evidence and are not
  production-calibrated policy.
- Prediction persistence is a typed CLI/API boundary; the existing champion EOD path does not yet
  orchestrate it automatically. That scheduling composition belongs to RT-6.
- The provider HTTP policy is used by explicit live fixture refresh. Some retained legacy provider
  classes still use `requests`; do not treat them as approved live orchestration or as automatic
  fallback.
- The offline bakeoff does not establish full-market coverage, commercial terms, or a winning
  provider. No provider purchase or durable selection is authorized.
- The deprecated stage-transition `retrain.py` helper is disabled. The new alias path is covered by
  a fake registry, not yet by a real local MLflow promotion/rollback drill.
- RT-4 evaluates one configured seed on one frozen temporal holdout and records this limitation.
  The RT-5 engine correctly marks the checked-in two-seed, segment, research-utility, and API-smoke
  requirements inconclusive; generating that evidence remains open.
- MLflow alias calls and the local serving pointer cannot share one database transaction. The
  implementation snapshots and compensates both states on failure, but a process crash during the
  external alias sequence still requires integrity inspection and a recovery command/runbook slice.
- The fixture-only promotion policy is not historically calibrated or owner-approved. Do not edit
  its status or use synthetic test thresholds for a real model release.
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
- Commit/milestone trace: `docs/implementation-history.md`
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
- Configuration and external-connection gates: `docs/runbooks/configuration.md`
- Operations: `docs/runbooks/retrain.md`
- Obsidian mirror: `docs/runbooks/obsidian-sync.md`
- Safe structural reset: `docs/cleanup-plan.md`
