# Repository Reframe Work Plan

Last updated: 2026-08-08

## Objective

Build MarketReason by reframing the current bimodal stock GAT into a reproducible, tool-using
mixture-of-experts research system with typed contracts, an observable routing/attention design,
leakage-safe evaluation, and a web application for exploring data, expert decisions, tool traces,
graph relations, and model results.

Approvals live in `DECISIONS.md`. The workspace foundation and first retraining/data control-plane
slices are now implemented. D-022 establishes `MarketReason`/`marketreason`, D-023 selects
`uv_build`, and D-024 establishes the local-first configuration and connection lifecycle; the
compatibility-preserving module migration is active.

## Current checkpoint

**Phase RT / RT-5 foundation — in progress; the gold-to-tensor prerequisite is complete.** RT-0 is
reproducible in one Python 3.12 uv-locked environment. RT-1 contracts
are implemented for monitor metrics, alerts, eligibility decisions, gates, promotion reports, and
aliases. A persisted network-free monitor now measures data integrity, KS feature drift, and graph
turnover; canonical gold lineage is required before repeated breaches may create owner-review
eligibility. RT-2 now derives a cutoff-visible active/delisted universe, writes immutable
bronze/silver/gold Parquet and manifests, and exposes completeness/label-maturity watermarks.
RT-3 now persists champion predictions and exact-session matured outcomes, reports prediction,
coverage, realized-performance, segment, and operational metrics, and emits unapproved threshold
calibration candidates from stable history. D-024 keeps these flows network-free by default and
requires typed capability checks plus explicit live intent before provider access. The offline
free-source bakeoff harness is ready; live scoring and provider selection remain open under D-012.
RT-4 now requires a candidate-specific owner launch approval bound to the eligible monitor,
training/gold/config/lock hashes, and expected champion; writes an isolated content-addressed run;
evaluates candidate and champion bundles on the same frozen purged holdout; and produces an
immutable report without publication. A deterministic package-owned materializer now derives
fixed-node graph tensors directly from a hash-verified gold observation table using stable
`listing_id` identity and explicit feature, active-node, and exact-label masks. Scaling, graph
construction, training loss, calibration, baselines, monitoring, and evaluation honor those masks.
RT-4 accepts verified lineage only when the typed dataset manifest binds the exact gold, array, and
PyTorch-cache hashes; legacy independently built tensors remain non-promotable.
RT-5 now retires deprecated MLflow stages, evaluates typed improvement/non-inferiority/absolute
gates, requires the candidate and champion to share the exact candidate-derived frozen slice,
persists immutable promotion reports, binds owner approval to the report and registered version,
and provides compensating `challenger`/`rollback`/`champion` alias plus atomic serving-pointer
publication and rollback. The checked-in policy remains fixture-only, and the current one-seed
holdout lacks required segment, research-utility, and API-smoke evidence; those conditions are
explicitly inconclusive and prevent real promotion readiness.
MarketReason is installable through `uv_build`, with canonical imports and tested legacy shims.
D-017 remains open and gates news retention/display/training, not this price-only work.

Repository development guardrails now include versioned local Codex skills for continuity, quality
verification, research evidence, provider adapters, point-in-time evaluation, and owner-gated model
release. Decision impact and evidence are traced through the decision register, work plan,
implementation, verification, and handoff. This supports every phase but does not change a product,
data, or dependency decision.

A protected, one-way local Obsidian mirror exports the project hub, current status, complete decision
register, source/decision change log, and `docs/knowledge/` notes. A read-only freshness check proves
whether it matches the repository, which remains authoritative.

## Phase 0 — Preserve, understand, and agree

- [x] Inventory tracked, untracked, generated, and modified files.
- [x] Map current data, model, training, serving, and UI responsibilities.
- [x] Record current research and package candidates in `docs/knowledge/`.
- [x] Add root `AGENTS.md`, decision register, work plan, cleanup plan, and handoff protocol.
- [x] Add non-destructive ignore rules for local artifacts and caches.
- [x] Approve first market scope/cadence and implementation priority (D-018/D-019).
- [x] Approve retraining trigger and promotion governance (D-020).
- [x] Record owner selections for D-001 through D-016 and D-021; retain D-017 as unresolved.
- [x] Initialize and validate `.agents/skills/maintain-project-context` under D-010.
- [x] Backfill a rationale/evidence/history record for every decision without inventing missing owner
  wording; enforce decision coverage and unresolved-gate visibility with a tested checker.
- [x] Align local and CI verification scopes and add the lock/governance checks to both.
- [x] Bootstrap the Python 3.12 uv lock and record baseline test/lint/type-check results.
- [x] Create an owner-approved recoverable checkpoint branch before cleanup or moves.
- [x] Remove tracked macOS metadata after the recovery checkpoint; preserve ignored artifacts,
  environments, caches, and structural migration targets.
- [x] Adopt MarketReason/`marketreason` as the durable project and package identity (D-022).

Exit criteria: owner approves the first build slice, environment and runtime assumptions are known,
the old baseline is recoverable, and current tests have an evidence-backed status.

## Phase 1 — Fresh package skeleton and contracts

Approved target direction:

```text
src/marketreason/
  contracts/        # Pydantic settings, domain records, tool/expert/trace schemas
  data/             # point-in-time ingestion, normalization, feature and corpus builders
  tools/            # typed market, filings, news, retrieval, calculator, and backtest tools
  experts/          # quantitative, news, filings, risk/graph, and synthesis experts
  routing/          # router policies, budgets, load balancing, routing traces
  attention/        # PRTGA hypothesis and baseline attention modules
  models/           # base model, adapters, graph encoders, checkpoints
  orchestration/    # agent loop and expert/tool coordination
  evals/            # datasets, evaluators, ablations, walk-forward harness
  inference/        # model/runtime ports and serving composition
apps/
  api/               # FastAPI transport only
  web/               # exploration UI
tests/
  unit/ contract/ integration/ evals/ fixtures/
```

Work items:

- [ ] Replace manual config/dataclass validation at boundaries with Pydantic v2 and
  `pydantic-settings`.
- [x] Configuration slice: add secret-aware `MarketReasonSettings`, optional ignored `.env.local`
  loading with environment precedence, local SQLite/artifact defaults, and typed capability
  readiness reports under D-024.
- [ ] Define ports for `ModelRuntime`, `Expert`, `Tool`, `DataProvider`, `TraceStore`, and
  `ArtifactStore`.
- [ ] Define versioned `Evidence`, `ToolResult`, `ExpertOpinion`, `RouteDecision`, `Forecast`, and
  `RunTrace` contracts.
- [x] Add a PEP 621 core plus uv `model`, `web`, `agents`, `performance`, and `dev` groups; platform-
  specific acceleration groups wait for measured runtime requirements.
- [x] Move retraining contracts and monitoring behavior under `src/marketreason/`; retain tested,
  identity-preserving `src.retraining` compatibility imports.
- [x] Enable editable installation and canonical `marketreason.*` imports through the owner-selected
  `uv_build`; all shipped package modules are free of transitional `src.*` dependencies, and a
  clean-wheel import gate passes.
- [ ] Move code by capability with compatibility shims; do not perform a single untestable big-bang
  rewrite.

Exit criteria: package installs from a lock file; contract and import tests pass; old graph baseline
can still be invoked through a compatibility adapter.

## Phase RT — U.S. EOD retraining control loop (first implementation milestone)

Execute before the MoE vertical slice. Detailed contract, cadence, state-machine, metric, registry,
UI, and exit-criteria design lives in `docs/knowledge/retraining-loop.md`.

- [x] Governance: automate EOD monitoring/eligibility; require owner approval for challenger launch
  and champion promotion initially (D-020).
- [x] RT-0: lock the environment, run the baseline verification ladder, reproduce one complete
  initial training/validation bundle, and record actual results.
- [x] RT-0 evidence: Python 3.12 lock resolves 229 packages; 27 tests pass, including a complete
  fixture candidate-training bundle; Black, Ruff, mypy, and lock validation pass.
- [x] RT-1: define versioned monitoring, drift-alert, retrain-decision, metric-gate, promotion-report,
  model-alias, and serving-pointer contracts.
- [x] RT-1 evidence: Pydantic v2 control-plane contracts plus typed bundle descriptor,
  candidate-specific approval, and serving-pointer contracts have network-free tests.
- [x] RT-2: create reproducible U.S. EOD reference/current datasets, label-maturity watermarks, and
  point-in-time joins; remove causal backward fill before trusting monitor output.
- [x] RT-2 partial: add immutable content-addressed bronze payloads, secret-redacted request
  manifests, stable issuer/listing identity, causal evidence times, explicit Arrow Parquet schema,
  Pandera checks, DuckDB availability-cutoff queries, and hash-bearing silver manifests.
- [x] RT-2 causal/session slice: remove every runtime `bfill()` from OHLCV ingestion and feature
  preparation; resolve labels through XNYS and require the exact expected session rather than
  advancing over missing provider data.
- [x] RT-2 completeness slice: expand cutoff-visible bars into an explicit XNYS listing/session
  observation grid; reject ambiguous duplicates and compute contiguous-completeness plus 30-day
  label-maturity watermarks.
- [x] RT-2 gold/security-master slice: persist revisioned listing/provider mappings, derive
  cutoff-visible IPO/delist/ticker-reuse universes, materialize deterministic raw-price gold
  Parquet/manifests, and require verified gold coverage before monitor eligibility.
- [x] RT-3: replace synthetic `/monitor/live` values and mean-only drift helpers with persisted data,
  feature, prediction, graph, delayed-performance, and operational metrics.
- [x] RT-3 evidence: persist immutable prediction and outcome batches tied to gold/champion
  lineage; join only the exact 30-calendar-day XNYS label session; report confidence, coverage,
  realized direction/MAE/calibration, sector/liquidity/regime/listing-status segments, latency,
  inference failures, and bundle verification; quarantine corrupt operational evidence.
- [x] RT-3 calibration boundary: derive candidate thresholds only from integrity-verified,
  non-quarantined stable reports with enough elapsed horizon blocks; label them unapproved until
  full approved historical data and owner review are available.
- [x] RT-4: compose idempotent data -> train -> evaluate -> challenger-report execution without
  allowing candidate training to publish into the champion location.
- [x] RT-4 safety boundary: reject direct publication from `train`; candidate output is isolated.
- [x] RT-4 evidence: require an exact owner launch approval; bind monitor, gold, graph, config,
  environment, code, seed, and expected-champion identities; validate frozen embargo/label purges;
  persist candidate/champion evaluation metrics and hashes; return an existing complete run
  idempotently; reject mutated evidence and unverified gold-to-tensor promotion.
- [x] RT-4 gold-tensor bridge: materialize deterministic mask-aware features, graph arrays, and a
  PyTorch dataset cache from one immutable gold snapshot; preserve stable listing identity,
  exact-session labels, explicit active/feature/label missingness, and exact output hashes.
- [ ] RT-5: replace deprecated MLflow stages with `champion`, `challenger`, and `rollback` aliases;
  add configurable multi-metric/non-inferiority gates, owner approval, atomic publish, smoke tests,
  and rollback.
- [x] RT-5 gate/publication foundation: retire stage transitions; persist deterministic typed gate
  reports with explicit inconclusive outcomes and identical-slice hashes; bind schema-v2 owner
  approval and registered-version tags to exact bundle/report/current state; compensate MLflow
  alias and serving-pointer failure; and perform exact owner-approved rollback in fixture tests.
- [ ] RT-5 evidence completion: add multi-seed purged walk-forward evaluation and paired uncertainty;
  generate sufficiently populated segment, research-utility/cost/drawdown/benchmark, and candidate
  API-smoke evidence; calibrate the practical gate thresholds from approved historical data; record
  owner approval of that policy; and perform a real MLflow alias/pointer rollback drill.
- [ ] RT-6: automate the deterministic EOD monitor through Dagster only after the price/filing slice
  stabilizes, preserving D-016 timing and D-020 owner gates.
- [ ] RT-7: expose real monitoring windows, alerts, gate evidence, model lineage, decisions, and
  rollback status in the retained web application.

Exit criteria: a fixture EOD batch is idempotent; labels mature without leakage; drift creates one
auditable decision; a challenger cannot overwrite the champion; gates are reproducible; promotion
is atomic and owner-authorized; and the prior champion can be restored and smoke-tested.

## Phase 2 — Point-in-time data and safe tools

- [x] Approve D-012 through D-016; retain D-017 as the release gate for news rights and paid tier.
- [ ] Run the free-first provider bakeoff in `docs/knowledge/professional-data-stack.md`; do not
  purchase or hard-code a vendor before business-use constraints are approved.
- [x] Build the network-free bakeoff harness and representative Alpha Vantage/Stooq response
  fixtures; leave live sample scoring, terms review, provider recommendation, and owner selection
  open.
- [x] Define the first issuer/listing identity, valid-time mapping, raw/adjusted policy, and
  `effective_at`/`available_at`/`retrieved_at` semantics before feature migration.
- [ ] Convert provider payloads to versioned Pydantic records with event time, ingestion time,
  source, freshness, confidence, and licensing metadata.
- [ ] Split network clients from parsers; keep fixture tests network-free.
- [x] Provider-readiness slice: centralize HTTPX/Tenacity timeout and bounded-retry behavior for
  explicit live fixture refresh, classify rate-limit/transport/malformed failures, and prove
  configuration failures cause zero HTTP calls.
- [ ] Build typed read-only tools for market history, SEC filings, news/events, graph neighbors,
  deterministic calculations, retrieval, and leakage-safe backtests.
- [ ] Add timeouts, bounded retries, rate-limit handling, caching, circuit breakers, and explicit
  degraded results.
- [x] Extend the implemented bronze/silver EOD foundation into versioned gold snapshots and
  security-master/provider-mapping tables; keep Arrow/Parquet, DuckDB, Pandera, and manifests.
- [x] Materialize graph features/tensors from the immutable gold observation table with explicit
  observation masks and hash lineage; only this manifest-backed path may assert verified RT-4
  gold-to-tensor lineage.
- [x] Replace generic business-day and backward-fill assumptions on the canonical path with XNYS
  sessions, explicit missingness masks, a no-future-imputation policy, and active/delisted fixture
  coverage. Retained legacy builders remain compatibility-only.
- [ ] Add shared HTTPX/Tenacity provider clients with timeouts, rate limits, idempotency, bounded
  retries, circuit breakers, and response observability.
- [ ] Add Dagster only after the first stable price/SEC slice; benchmark Polars only on measured
  bottlenecks and defer Feast until online/offline feature parity is required.
- [ ] Add data-quality, freshness, provenance, and look-ahead leakage tests.

Exit criteria: every tool has contract tests, recorded fixtures, provenance, and deterministic failure
behavior; dataset builds are reproducible from a manifest.

## Phase 3 — Observable system-level MoE vertical slice

- [ ] Implement expert interfaces and start with five roles: quantitative/graph, news/event,
  filings/fundamentals, risk/regime, and synthesis.
- [ ] Wrap the current GAT as the first quantitative expert/baseline.
- [ ] Implement a deterministic router baseline, then a learned/LLM router that selects a bounded
  top-k expert set based on intent, regime, data quality, uncertainty, tool availability, and budget.
- [ ] Use structured expert outputs; require evidence references and calibrated abstention.
- [ ] Persist router scores, selected experts, model versions, tool calls, latency, cost, and failures.
- [ ] Build one end-to-end query: explain and compare a portfolio/candidate set as of a historical
  date without future leakage.

Exit criteria: the vertical slice works through API and UI, is replayable offline, and is compared
against the existing GAT and a single dense-model baseline.

## Phase 4 — PRTGA attention research gate

- [ ] Write the precise mathematical specification and tensor contracts.
- [ ] Implement causal temporal attention, dynamic graph-restricted cross-attention, signed relation
  biases, freshness decay, provenance-quality bias, and regime conditioning as separable switches.
- [ ] Export interpretable attention summaries without treating raw weights as causal explanations.
- [ ] Compare against GATv2, graph transformer, plain cross-attention, and router-only baselines.
- [ ] Run one-factor and combination ablations; measure forecast, calibration, compute, stability,
  and routing effects.
- [ ] Complete a broader literature search and document the delta from closest prior art before any
  novelty claim.

Exit criteria: the mechanism improves at least one pre-registered target without unacceptable
regressions, survives leakage checks, and has an honest novelty assessment.

## Phase 5 — Trainable adapter MoE

- [ ] Select the approved open-weight base SLM and licensing-compatible financial corpora.
- [ ] Train specialist LoRA adapters independently before mixing them.
- [ ] Add top-k adapter routing with capacity/load-balance losses and an always-on shared path.
- [ ] Compare PEFT/X-LoRA/MixLoRA-compatible implementation options through a small spike.
- [ ] Distill reliable tool selection from curated traces only after the tool layer is stable.
- [ ] Add quantized local and server inference adapters behind `ModelRuntime`.

Exit criteria: adapter MoE beats the same base model and isolated adapters on a held-out multi-task
suite at an acceptable latency/memory cost.

## Phase 6 — Exploration web application

- [ ] Keep the existing portfolio, graph, training, and source-health concepts during migration.
- [ ] Add conversation/query workspace, expert routing diagram, evidence/provenance viewer, tool-call
  timeline, graph/attention explorer, model comparison, eval browser, and replay controls.
- [ ] Stream typed run events from the API and support cancellable long-running requests.
- [ ] Clearly label historical labels, predictions, simulations, stale sources, uncertainty, and
  model/runtime versions.
- [ ] Add read-only defaults and an explicit human approval boundary for any future mutating tool.

Exit criteria: a user can reproduce a run, inspect why experts/tools were selected, identify the
evidence cutoff, and compare baselines without reading logs.

## Phase 7 — Evaluation, operations, and release

- [ ] Pre-register forecast, calibration, routing, tool-use, financial-simulation, latency, cost, and
  reliability metrics.
- [ ] Add walk-forward evaluation with embargoes, transaction-cost assumptions, benchmark/index
  comparisons, drawdown, and confidence intervals.
- [ ] Add prompt/model/tool contract regression suites and adversarial tool-input tests.
- [ ] Add CI matrices for core and optional groups; publish model/data cards and artifact manifests.
- [ ] Update runbooks for provider outages, model rollback, router degradation, and data incidents.

Exit criteria: tagged, reproducible research release with passing gates, documented limitations, and
an updated `HANDOFF.md` that another agent can execute without reconstructing context.
