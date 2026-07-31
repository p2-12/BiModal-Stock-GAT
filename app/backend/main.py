from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.backend.schemas import GraphSnapshotRequest, PortfolioPredictRequest, PredictRequest
from app.backend.service import AppService, AppSettings, ModelBundleError
from marketreason.config import MarketReasonSettings

runtime_settings = MarketReasonSettings()
settings = AppSettings(
    dataset_path=str(runtime_settings.graph_arrays_path),
    config_dir=str(runtime_settings.config_dir),
    model_path=str(runtime_settings.model_path),
    scaler_path=str(runtime_settings.scaler_path),
    calibration_path=str(runtime_settings.calibration_path),
    manifest_path=str(runtime_settings.manifest_path),
    bundle_pointer_path=str(runtime_settings.bundle_pointer_path),
    monitor_report_path=str(runtime_settings.monitor_report_path),
    provider_cache_dir=str(runtime_settings.provider_cache_dir),
    mlflow_tracking_uri=runtime_settings.mlflow_tracking_uri,
    model_required=runtime_settings.model_required,
    runtime_settings=runtime_settings,
)
svc = AppService(settings)
app = FastAPI(title="MarketReason API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        return svc.predict(req.ticker, req.date)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/predict/portfolio")
def predict_portfolio(req: PortfolioPredictRequest):
    try:
        return svc.predict_portfolio(
            req.as_of_date,
            req.portfolio_positions,
            req.candidate_tickers,
        )
    except ModelBundleError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/graph/snapshot")
def graph_snapshot(req: GraphSnapshotRequest):
    try:
        return svc.snapshot(req.date, req.tickers)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/graph/metadata")
def graph_metadata():
    return svc.graph_metadata()


@app.get("/metrics/runs")
def metrics_runs(experiment_name: str = "Default", max_results: int = 20):
    return {"runs": svc.mlflow_runs(experiment_name=experiment_name, max_results=max_results)}


@app.get("/monitor/live")
def monitor_live():
    return svc.live_monitor()


@app.get("/sources/health")
def sources_health():
    return svc.sources_health()
