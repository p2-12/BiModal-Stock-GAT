# Architecture

## Layered Components

- `src/data/`: provider adapters, graph arrays, and the new canonical bronze/silver data boundary.
- `src/data/canonical/`: Pydantic identities/times, immutable raw objects, validated Arrow/Parquet
  EOD bars, DuckDB access, and data-build manifests.
- `src/retraining/`: monitoring, alerts, eligibility, gates, promotion, and alias contracts plus the
  deterministic persisted monitor.
- `src/pipeline/`: operator CLIs for datasets, monitoring, training, evaluation, promotion,
  registration, and fixture fetches.
- `src/train/`: model fit/evaluation helpers and baselines.
- `app/backend/`: FastAPI inference and monitoring service.
- `app/frontend/`: Streamlit operator UI.

## Data Flow

1. Provider adapters preserve content-addressed bronze payloads and redacted request metadata.
2. Pydantic records plus Pandera/Arrow checks produce versioned silver tables; DuckDB enforces
   availability cutoffs for local queries.
3. Dataset pipelines assemble compatibility graph artifacts pending the gold-snapshot migration.
4. The monitor persists fixed-window data/feature/graph metrics and an eligibility decision.
5. Training writes isolated candidate bundles and MLflow metadata; only owner-approved promotion
   can update the verified serving pointer.
6. FastAPI and Streamlit expose predictions, graph context, source health, and persisted monitoring.

## Logging

Structured events include:

- `run_trace_id` for training/evaluation runs.
- `dataset_version` for reproducibility.
- `prediction_trace_id` for per-request inference tracing.
