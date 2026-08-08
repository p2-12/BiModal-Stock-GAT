# MarketReason

MarketReason is an evidence-routed market intelligence research workbench. This repository currently
contains a correlation-weighted GAT for 30-calendar-day U.S. EOD stock research plus FastAPI and
Streamlit applications. Its approved reframe into a typed, tool-using LLM/SLM mixture-of-experts
system is under construction. The current GAT remains the first quantitative expert and evaluation
baseline.

The MarketReason identity, staged system-MoE then adapter-MoE direction, Pydantic AI,
Streamlit-first UI, PRTGA research hypothesis, uv environment, professional data foundation, and
U.S. EOD retraining priority are approved in the decision register. PRTGA is not an established
novelty claim. D-017 remains open for news rights/provider tier.

Start here:

- [`WORKPLAN.md`](WORKPLAN.md) — phased repository-wide build plan and gates.
- [`DECISIONS.md`](DECISIONS.md) — proposals that require owner approval.
- [`HANDOFF.md`](HANDOFF.md) — exact current state and next action for another agent.
- [`docs/implementation-history.md`](docs/implementation-history.md) — commit-to-milestone and
  decision trace for the local checkpoint branch.
- [`docs/proposed-architecture.md`](docs/proposed-architecture.md) — target system and attention
  research hypothesis.
- [`docs/knowledge/`](docs/knowledge/) — repository audit, source-linked model research, and the
  professional data-stack/provider review.
- [`docs/runbooks/decision-governance.md`](docs/runbooks/decision-governance.md) — how proposals,
  approvals, implementation evidence, and mirror updates stay connected.
- [`docs/cleanup-plan.md`](docs/cleanup-plan.md) — safe fresh-build cleanup sequence.
- [`docs/runbooks/configuration.md`](docs/runbooks/configuration.md) — exact credential and
  connection checkpoints.

The system is intended for research and decision support, not financial advice or autonomous trade
execution, unless the owner explicitly changes that boundary.

## Development environment

Python 3.12, `pyproject.toml`, and `uv.lock` are authoritative. Install every currently supported
surface and verify it with:

```bash
uv sync --all-extras --locked
uv run pytest -q
uv run black --check src app tests scripts .agents/skills/maintain-project-context/scripts
uv run ruff check src app tests scripts .agents/skills/maintain-project-context/scripts
uv run mypy src app scripts .agents/skills/maintain-project-context/scripts
uv lock --check
uv run python .agents/skills/maintain-project-context/scripts/check_context.py --root .
```

The core includes Pydantic/Pandera, Arrow/Parquet, DuckDB, HTTPX/Tenacity, and exchange calendars.
Optional groups isolate model, web, agent/telemetry, performance-benchmark, and developer packages.
`requirements.txt` remains only as a legacy compatibility list.

D-023 selects `uv_build`, so `uv sync` installs the pure-Python `marketreason` distribution
editably from `src/marketreason/`. Canonical data, point-in-time, and monitoring APIs now use
top-level `marketreason.*` imports; tested `src.data.canonical` and `src.retraining` shims preserve
the legacy application while capabilities migrate.

### Configuration readiness

D-024 keeps the next phases local-first. No API key is required for tests, package builds, RT-3,
RT-4 composition, RT-5 gate/publication fixtures, offline provider fixtures, or local SQLite MLflow.
Verify that baseline with:

```bash
uv run python -m src.pipeline.config_doctor --capability offline
```

When a live capability is actually scheduled, copy only its variables from `.env.example` into the
ignored `.env.local`; process environment variables override that file. The doctor reports
configured/missing state without printing values. See
[`docs/runbooks/configuration.md`](docs/runbooks/configuration.md) for the full capability schedule.

### Codex development guardrails

Repository-local skills under `.agents/skills/` make the established engineering controls easy to
apply on future Codex tasks:

- `$quality-gate` verifies focused work and the locked test, format, lint, type, lock, and diff checks.
- `$provider-adapter` governs typed, provenance-preserving provider integrations and fixtures.
- `$point-in-time-evaluation` protects data cutoffs, universes, labels, embargoes, and walk-forward evaluation.
- `$model-release-governance` preserves D-020 owner-gated challenger and promotion controls.
- `$research-evidence` records source-backed, reproducible findings and routes material choices through the decision register.

Use the applicable skill when beginning the relevant work. These repository skills complement
personal Codex skills such as security review, threat modeling, browser testing, notebook hygiene,
and Sentry integration.

### Obsidian project mirror

The optional one-way Obsidian mirror tracks current project status, the complete decision register,
source-snapshot updates, and `docs/knowledge/` research notes while preserving the repository as
authoritative. Configure `MARKETREASON_OBSIDIAN_VAULT`, run `python3 scripts/sync_obsidian.py`, and
verify freshness with `python3 scripts/sync_obsidian.py --check`; see
[`docs/runbooks/obsidian-sync.md`](docs/runbooks/obsidian-sync.md) for generated paths and safety
rules.

## Current GAT baseline: training/evaluation pipeline

This project now includes dedicated pipeline entrypoints in `src/pipeline/` and structured configs in `configs/`:

- `configs/data.yaml`
- `configs/model.yaml`
- `configs/train.yaml`

### 1) Build the first 30-calendar-day dataset

```bash
uv run python -m src.pipeline.build_dataset \
  --config-dir configs \
  --tickers AAPL,MSFT,NVDA,AMZN,GOOGL,META,JPM,XOM,SPY,QQQ,DIA \
  --start 2015-01-01 \
  --end 2026-05-28 \
  --cache-prices artifacts/stooq_prices_cache.pkl \
  --output-arrays artifacts/graph_arrays.npz \
  --output-dataset artifacts/graph_dataset.pt \
  --version-dir artifacts/datasets/stooq_30d_v1_20260528 \
  --no-text \
  --live
```

This writes scalar 30-calendar-day labels and `label_dates`, replacing older
multi-horizon artifacts.

`--live` is required only when the local cache is incomplete. Without it, the command fails before
an HTTP request. If Stooq returns an API-key instruction page, set `STOOQ_API_KEY` in `.env.local`,
run the `stooq-prices` doctor, and rerun. News/text building remains disabled by D-017.

### 2) First training run

```bash
uv run python -m src.pipeline.train \
  --config-dir configs \
  --dataset artifacts/graph_dataset.pt \
  --output-dir artifacts/model_bundles/stooq_30d_v1_20260528 \
  --run-baselines
```

Training writes a candidate bundle into the output directory:

- `model.pt`
- `scaler.json`
- `thresholds.json`
- `calibration.json`
- `splits.json`
- `test_indices.json`
- `artifact_manifest.json`
- `baseline_metrics.json`

Direct `--publish-current`/`--current-dir` arguments are disabled by D-020. Training can only write a
candidate directory; publication is a separate owner-approved operation.

The default target is a 30-calendar-day return label using the first XNYS session on or after the
target date. That exact session must be present in the dataset; a missing provider observation is
not silently replaced with a later session. Splits are chronological with a 30-day embargo.

### 3) Retraining control loop

The deprecated one-metric MLflow-stage helper is disabled. Retraining now proceeds through the
persisted monitor, candidate-specific owner launch approval, isolated RT-4 challenger, immutable
RT-5 gate report, registry version, separate owner promotion approval, and alias/pointer
transaction documented below and in
[`docs/runbooks/retrain.md`](docs/runbooks/retrain.md).

### 4) Offline evaluation

By run id:

```bash
uv run python -m src.pipeline.evaluate \
  --config-dir configs \
  --dataset artifacts/graph_dataset.pt \
  --run-id <mlflow_run_id>
```

By registry URI (name+alias, after Phase RT):

```bash
uv run python -m src.pipeline.evaluate \
  --config-dir configs \
  --dataset artifacts/graph_dataset.pt \
  --model-uri models:/bimodal-stock-gat@champion
```

### 5) RT-5 gate, registry, promotion, and rollback flow

Generate a deterministic, non-publishing gate report from the RT-4 report:

```bash
uv run python -m src.pipeline.gate_challenger \
  --challenger-report <challenger-run>/report.json \
  --policy configs/promotion_gates.yaml \
  --environment-lock uv.lock \
  --output <challenger-run>/promotion_report.json
```

The checked-in policy is deliberately `fixture_only`. One-seed evidence, missing segment/research
utility, or missing API-smoke evidence produces `inconclusive`; it cannot become ready for owner
promotion review. Do not change the policy to `owner_approved` without recorded historical evidence
and an explicit owner decision on its thresholds.

After a report passes an approved policy, register the exact candidate and bind the MLflow version
with bundle/report tags:

```bash
uv run python -m src.pipeline.register \
  --config-dir configs \
  --dataset artifacts/graph_dataset.pt \
  --model-path <challenger-run>/candidate/model.pt \
  --candidate-dir <challenger-run>/candidate \
  --promotion-report <challenger-run>/promotion_report.json \
  --name marketreason-gat
```

Then inspect the candidate and its complete gate evidence:

```bash
uv run python -m src.pipeline.promote inspect \
  --candidate-dir <challenger-run>/candidate \
  --promotion-report <challenger-run>/promotion_report.json
```

Only the owner may create the schema-v2 approval. It binds the candidate bundle, promotion report,
registered model/version, and expected current bundle/version. `promote apply` verifies those
bindings and MLflow tags, moves `challenger`, `rollback`, and `champion` aliases through a
compensating transaction, atomically replaces the serving pointer, and restores prior state if the
smoke check fails:

```bash
uv run python -m src.pipeline.promote apply \
  --candidate-dir <challenger-run>/candidate \
  --approval <owner-approved-promotion.json> \
  --pointer artifacts/current_bundle.json
```

Inspect an exact rollback target before asking the owner for a rollback approval:

```bash
uv run python -m src.pipeline.promote rollback-inspect \
  --pointer artifacts/current_bundle.json

uv run python -m src.pipeline.promote rollback-apply \
  --approval <owner-approved-rollback.json> \
  --pointer artifacts/current_bundle.json
```

The API resolves and verifies `artifacts/current_bundle.json` and exposes the registry model/version,
promotion report, transition, and rollback availability. The alias operations are compensating
rather than a database-atomic MLflow transaction; the local serving pointer remains atomically
replaced. Approval JSON is integrity-bound but not authenticated, so the UI remains read-only.

## App package (FastAPI + Streamlit)

A new `app/` package provides:

- FastAPI backend for prediction, graph snapshots, MLflow metrics, and live monitor endpoints.
- Streamlit frontend with 4 tabs:
  1. Portfolio Signals
  2. Network View
  3. Training & Evaluation
  4. Sources & Monitor

Key API endpoints:

- `POST /predict/portfolio`: 30-day portfolio/candidate decision-support signals.
- `POST /graph/snapshot`: historical label graph view for a cached artifact date.
- `GET /graph/metadata`: available artifact dates/tickers and latest date.
- `GET /sources/health`: configured source stack and artifact/model freshness.

For personal research defaults, historical training data uses Stooq; the explicit live-fixture
surface supports Alpha Vantage daily prices and SEC EDGAR filings. News retrieval is blocked while
D-017 remains unresolved, including Alpha Vantage news, GDELT, and downloadable news datasets.

Strict model serving is the default. Set `MODEL_REQUIRED=false` only when you want
explicit demo heuristic predictions without a trained bundle.

### Provider fixture refresh

After the offline bakeoff harness passes and a live sample is deliberately scheduled, configure
`ALPHA_VANTAGE_API_KEY` and the non-secret SEC contact identity in `.env.local`, then validate:

```bash
uv run python -m src.pipeline.config_doctor --capability provider-bakeoff

uv run python -m src.pipeline.fetch_provider_fixtures \
  --tickers AAPL,MSFT,NVDA \
  --as-of 2026-05-28 \
  --price-lookback-days 100 \
  --filing-lookback-days 30 \
  --include-alpha-prices \
  --include-sec \
  --live \
  --output-dir artifacts/provider_cache
```

This command is price/SEC-only and never prints credential values. Score checked-in fixtures without
network access:

```bash
uv run python -m src.pipeline.provider_bakeoff \
  --fixtures tests/fixtures/providers \
  --output artifacts/provider_bakeoff/latest.json
```

The report surfaces point-in-time, identity, correction, adjustment, and schema gaps. It never
selects a provider; a durable source or paid tier still requires owner approval under D-012.

### Persisted drift and retraining eligibility

Generate a network-free report from a fixed graph artifact:

```bash
uv run python -m src.pipeline.monitor \
  --dataset artifacts/graph_arrays.npz \
  --dataset-version stooq_30d_v1_20260528 \
  --gold-manifest artifacts/datasets/gold/eod_observations/<version>/<snapshot>/manifest.json \
  --output artifacts/monitoring/latest.json
```

The monitor records finite-data integrity, per-feature two-sample KS distance, and graph-edge
turnover across fixed reference/current windows. RT-3 can additionally consume immutable champion
prediction and matured-outcome manifests to report confidence/coverage distributions, exact-session
realized performance, calibration, segments, latency, failures, and bundle integrity. Incomplete,
mismatched, or operationally corrupt evidence is quarantined. `--legacy-unverified` permits
graph-only inspection but never eligibility. Thresholds remain `bootstrap-v1-uncalibrated` until a
historical candidate is separately reviewed.

### Canonical data foundation

`marketreason.data.canonical` provides content-addressed immutable bronze payloads,
secret-redacted request manifests, typed silver EOD Parquet, and DuckDB cutoff queries.
`marketreason.data.security_master` persists revisioned listing/provider mappings and derives the
historical active/delisted universe from inclusive listing validity and `available_at`.
`marketreason.data.gold` then writes a deterministic gold Parquet grid plus completeness report and
hash-bearing manifest. Missing expected bars remain null with `observed=false`; they are never
imputed.

Build a gold snapshot from validated silver and security-master manifests:

```bash
uv run python -m src.pipeline.build_gold_dataset \
  --silver-manifest artifacts/datasets/silver/bars/<version>/manifest.json \
  --security-master-manifest artifacts/datasets/silver/security_master/<version>/manifest.json \
  --dataset-version us_eod_gold_v1 \
  --start-session 2015-01-02 \
  --end-session 2026-05-28 \
  --available-cutoff 2026-05-29T02:00:00Z \
  --output-root artifacts/datasets
```

The v1 gold dataset uses one declared price-adjustment policy (`raw` by default), XNYS sessions,
and a 30-calendar-day label horizon. Rights default to `unknown`; do not retain, display,
redistribute, or train on news until D-017 is decided.

Build the model-ready graph tensors only from that immutable gold snapshot:

```bash
uv run python -m src.pipeline.build_graph_tensors \
  --gold-manifest artifacts/datasets/gold/eod_observations/<version>/<snapshot>/manifest.json \
  --market-proxy-listing-id <stable-SPY-listing-id> \
  --config-dir configs \
  --environment-lock uv.lock \
  --output-root artifacts/datasets
```

The gold snapshot's dataset version must currently match `dataset_version` in `configs/data.yaml`.
The command requires a clean committed worktree so its code identity is reproducible, but it needs
no provider connection or credential. It writes deterministic, pickle-free graph arrays, a
PyTorch dataset cache, and a typed manifest under
`gold/graph_tensors/dataset_version=<version>/build_id=<hash>/`.

Nodes use stable `listing_id` identity, so ticker reuse and symbol changes do not merge securities.
Missing values are stored as numeric zero only in the cache and remain governed by explicit
per-feature, active-node, and exact-label masks. No market value is forward- or backward-filled.
Scaling, graph edges, training losses, calibration, baselines, monitoring, and evaluation all
exclude masked observations. News tensors remain empty while D-017 is unresolved.

### RT-3 prediction and delayed-label evidence

Persist typed champion outputs supplied as JSON or JSONL:

```bash
uv run python -m src.pipeline.record_predictions \
  --predictions artifacts/monitoring/prediction_input.jsonl \
  --gold-manifest artifacts/datasets/gold/eod_observations/<version>/<snapshot>/manifest.json \
  --output-root artifacts
```

After the exact 30-calendar-day XNYS labels are available in a later gold snapshot:

```bash
uv run python -m src.pipeline.join_prediction_outcomes \
  --prediction-manifest artifacts/monitoring/predictions/<batch>/manifest.json \
  --gold-manifest artifacts/datasets/gold/eod_observations/<version>/<snapshot>/manifest.json \
  --output-root artifacts
```

Pass the resulting manifests to `src.pipeline.monitor` with `--prediction-manifest` and optionally
`--outcome-manifest`. Candidate thresholds can be derived from integrity-verified stable history
with `src.pipeline.calibrate_monitoring`; the output is always marked unapproved and cannot update
policy automatically.

### RT-4 owner-gated challenger execution

RT-4 composes validation, isolated training, frozen-holdout evaluation, and an immutable challenger
report. It requires no provider credentials, but it does require a clean committed worktree, an
eligible persisted monitor, and a candidate-specific owner launch decision.

First print the exact evidence the decision must bind:

```bash
uv run python -m src.pipeline.challenger inspect \
  --monitor-report artifacts/monitoring/latest.json \
  --gold-manifest <gold/manifest.json> \
  --graph-arrays artifacts/graph_arrays.npz \
  --dataset artifacts/graph_dataset.pt \
  --dataset-manifest <dataset_manifest.json> \
  --config-dir configs \
  --environment-lock uv.lock
```

The owner—not the pipeline—creates a `ChallengerLaunchApproval` JSON with
`owner_approved=true`, `approved_by="project-owner"`, an aware approval timestamp and decision ID,
and every value under the printed `approval_bindings`. Execute only that reviewed approval:

```bash
uv run python -m src.pipeline.challenger run \
  --monitor-report artifacts/monitoring/latest.json \
  --gold-manifest <gold/manifest.json> \
  --graph-arrays artifacts/graph_arrays.npz \
  --dataset artifacts/graph_dataset.pt \
  --dataset-manifest <dataset_manifest.json> \
  --config-dir configs \
  --environment-lock uv.lock \
  --launch-approval <owner-approved-launch.json> \
  --output-root artifacts
```

The content-derived run directory holds `request.json`, an isolated candidate bundle, candidate and
optional champion evaluations, and `report.json`. Repeating a complete run returns the same report;
partial or mutated evidence is rejected. No serving pointer or MLflow alias is changed.

Use the `build_graph_tensors` outputs and manifest above to obtain verified gold-to-tensor lineage.
RT-4 rejects a manifest that claims verified lineage unless its gold, array, and PyTorch dataset
hashes match exactly. Legacy graph tensors remain unverified and `promote inspect` rejects their
challengers.

### RT-5 promotion-gate foundation

`marketreason.retraining.promotion` evaluates typed improvement, non-inferiority, absolute,
integrity, sample, seed, and identical-slice gates. Candidate and champion evaluation now use the
candidate's exact frozen test split, and their reports record a deterministic slice hash. Missing
evidence is `inconclusive`, while mismatched causal frames or failed required metrics are `fail`.
Promotion reports are immutable and perform no publication.

The registry/pointer path rejects RT-4 candidates without a passed RT-5 report and schema-v2 owner
approval. Registered versions must carry exact candidate-bundle and promotion-report tags. Alias and
serving-pointer changes are compensated on failure, and rollback requires a second exact owner
approval. The checked-in gate policy is still fixture-only and requires evidence not yet generated
by the single-seed RT-4 slice, so no production-calibrated promotion policy is claimed.

### Local deployment

Start the credential-free local MLflow + API + UI stack:

```bash
docker compose up --build
```

Postgres is an opt-in local metadata profile. Configure `POSTGRES_USER`, `POSTGRES_PASSWORD`, and
`POSTGRES_DB`, require the `docker-metadata` doctor to pass, then use
`docker compose --env-file .env.local --profile metadata up --build` (or export the variables in
the process environment). These development services are not approved for shared-network exposure.

Services:
- Streamlit UI: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`
- MLflow server: `http://localhost:5000`
