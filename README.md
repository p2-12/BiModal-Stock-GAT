# Bimodal Correlation-Weighted GAT for Stock Movement Prediction

## Training/Evaluation Pipeline

This project now includes dedicated pipeline entrypoints in `src/pipeline/` and structured configs in `configs/`:

- `configs/data.yaml`
- `configs/model.yaml`
- `configs/train.yaml`

### 1) First training run

```bash
python -m src.pipeline.train \
  --config-dir configs \
  --dataset artifacts/graph_dataset.pt \
  --output-dir artifacts \
  --run-baselines
```

Training now writes a serving bundle into `artifacts/`:

- `model.pt`
- `scaler.json`
- `calibration.json`
- `artifact_manifest.json`

The default target is a 30-calendar-day return label using the first available trading
close on or after the target date. Splits are chronological with a 30-day embargo.

### 2) Re-training run (new cut date + benchmark gate)

```bash
python -m src.pipeline.retrain \
  --new-cut-date 2026-05-01 \
  --backfill-days 120 \
  --candidate-run-id <mlflow_run_id> \
  --champion-model-name bimodal-stock-gat
```

### 3) Offline evaluation

By run id:

```bash
python -m src.pipeline.evaluate \
  --config-dir configs \
  --dataset artifacts/graph_dataset.pt \
  --run-id <mlflow_run_id>
```

By registry URI (name+stage):

```bash
python -m src.pipeline.evaluate \
  --config-dir configs \
  --dataset artifacts/graph_dataset.pt \
  --model-uri models:/bimodal-stock-gat/Staging
```

### 4) Model promotion flow

Register weights + signature:

```bash
python -m src.pipeline.register \
  --config-dir configs \
  --dataset artifacts/graph_dataset.pt \
  --model-path artifacts/model.pt \
  --name bimodal-stock-gat
```

Automatic promote-to-staging logic is handled by `src/pipeline/retrain.py`, which compares the candidate metric against the current production champion and only promotes on improvement.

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
Set `ALPHA_VANTAGE_API_KEY` and `SEC_USER_AGENT` before enabling live refresh workflows.

### Local deployment

Start everything (MLflow + API + UI + optional Postgres):

```bash
docker compose up --build
```

Services:
- Streamlit UI: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`
- MLflow server: `http://localhost:5000`
