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
- [`docs/proposed-architecture.md`](docs/proposed-architecture.md) — target system and attention
  research hypothesis.
- [`docs/knowledge/`](docs/knowledge/) — repository audit, source-linked model research, and the
  professional data-stack/provider review.
- [`docs/runbooks/decision-governance.md`](docs/runbooks/decision-governance.md) — how proposals,
  approvals, implementation evidence, and mirror updates stay connected.
- [`docs/cleanup-plan.md`](docs/cleanup-plan.md) — safe fresh-build cleanup sequence.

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
  --no-text
```

This writes scalar 30-calendar-day labels and `label_dates`, replacing older
multi-horizon artifacts.

If Stooq returns an API-key instruction page, set `STOOQ_API_KEY` and rerun the
same command.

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

### 3) Re-training run (new cut date + benchmark gate)

**Current limitation:** this command is a prototype promotion helper, not a complete retraining loop.
It expects an existing candidate run, compares one validation-loss metric, and uses deprecated MLflow
stages. Direct publication from training is now rejected, but the drift, challenger-validation,
registry-alias, and rollback loop remains to be built as specified in
[`docs/knowledge/retraining-loop.md`](docs/knowledge/retraining-loop.md).

```bash
uv run python -m src.pipeline.retrain \
  --new-cut-date 2026-05-01 \
  --backfill-days 120 \
  --candidate-run-id <mlflow_run_id> \
  --champion-model-name bimodal-stock-gat
```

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

### 5) Model promotion flow

Register weights + signature:

```bash
uv run python -m src.pipeline.register \
  --config-dir configs \
  --dataset artifacts/graph_dataset.pt \
  --model-path artifacts/model.pt \
  --name bimodal-stock-gat
```

The current `src/pipeline/retrain.py` only compares one candidate metric with the registered
champion. Phase RT will replace this with measured drift, isolated challengers, walk-forward and
multi-metric gates, MLflow aliases, explicit owner approval, atomic publication, and rollback.

The first D-020 safety slice is available now. Inspect and hash a complete candidate without
publishing it:

```bash
uv run python -m src.pipeline.promote inspect \
  --candidate-dir artifacts/model_bundles/stooq_30d_v1_20260528
```

After reviewing the candidate and full validation report, the owner creates an approval file bound
to the printed directory and bundle digest:

```json
{
  "schema_version": 1,
  "decision_id": "PROM-YYYYMMDD-001",
  "approved_by": "project-owner",
  "approved_at_utc": "2026-07-17T20:05:00+00:00",
  "owner_approved": true,
  "candidate_dir": "/absolute/path/to/candidate",
  "candidate_bundle_sha256": "<inspect output>",
  "expected_current_bundle_sha256": null
}
```

Use `null` only for the first champion. Later approvals must name the current digest so stale
approvals cannot replace a newer champion. Apply the approval atomically:

```bash
uv run python -m src.pipeline.promote apply \
  --candidate-dir artifacts/model_bundles/stooq_30d_v1_20260528 \
  --approval artifacts/approvals/PROM-YYYYMMDD-001.json \
  --pointer artifacts/current_bundle.json
```

The API resolves and verifies `artifacts/current_bundle.json` by default; override it with
`BUNDLE_POINTER_PATH`. Multi-metric gates, MLflow alias synchronization, a rollback command, and a
trusted approval UI remain Phase RT work. Do not create an approval file without the project owner's
explicit candidate-specific decision.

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

For personal research defaults, historical training data uses Stooq; serving is wired for
Alpha Vantage daily prices and news/sentiment, SEC EDGAR filings, and GDELT broad news.
Set `STOOQ_API_KEY` for Stooq CSV downloads if prompted by Stooq. Set
`ALPHA_VANTAGE_API_KEY` and `SEC_USER_AGENT` before enabling live refresh workflows.

Strict model serving is the default. Set `MODEL_REQUIRED=false` only when you want
explicit demo heuristic predictions without a trained bundle.

### Provider fixture refresh

After adding API keys, cache provider payloads with:

```bash
export ALPHA_VANTAGE_API_KEY="..."
export SEC_USER_AGENT="Your Name your.email@example.com"

uv run python -m src.pipeline.fetch_provider_fixtures \
  --tickers AAPL,MSFT,NVDA \
  --as-of 2026-05-28 \
  --price-lookback-days 100 \
  --news-lookback-days 7 \
  --filing-lookback-days 30 \
  --output-dir artifacts/provider_cache
```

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
turnover across fixed reference/current windows. A validated gold manifest must cover those windows
before repeated breaches can mark a challenger as `eligible`; `--legacy-unverified` permits
graph-only inspection but never eligibility. Incomplete or mismatched canonical data is
quarantined. Thresholds are labeled
`bootstrap-v1-uncalibrated` until historical calibration is completed. `/monitor/live` and the
Streamlit Sources & Monitor tab read the persisted report, including completeness and label-maturity
watermarks; they no longer emit synthetic drift.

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

### Local deployment

Start everything (MLflow + API + UI + optional Postgres):

```bash
docker compose up --build
```

Services:
- Streamlit UI: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`
- MLflow server: `http://localhost:5000`
