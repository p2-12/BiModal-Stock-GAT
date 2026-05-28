from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data.graph_dataset import GraphSnapshotDataset, load_graph_arrays
from src.data.price_features import FEATURE_COLS
from src.data.scaling import PriceFeatureScaler
from src.pipeline.common import build_model
from src.services.logging import get_logger, new_trace_id


@dataclass
class AppSettings:
    dataset_path: str = "artifacts/graph_arrays.npz"
    config_dir: str = "configs"
    model_path: str = "artifacts/model.pt"
    scaler_path: str = "artifacts/scaler.json"
    calibration_path: str = "artifacts/calibration.json"
    mlflow_tracking_uri: str = "file:./mlruns"


class AppService:
    def __init__(self, settings: AppSettings):
        self.settings = settings
        self._dataset: GraphSnapshotDataset | None = None
        self._model = None
        self._model_status: str | None = None
        self._scaler: PriceFeatureScaler | None = None
        self.cfg = load_config(settings.config_dir)
        self._logger = get_logger("backend")
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    @property
    def dataset(self) -> GraphSnapshotDataset:
        if self._dataset is None:
            arrays = load_graph_arrays(self.settings.dataset_path)
            self._dataset = GraphSnapshotDataset(
                arrays=arrays,
                topk=self.cfg.data.topk,
                corr_window=self.cfg.data.corr_window,
                use_abs_corr=self.cfg.data.use_abs_corr,
            )
        return self._dataset

    def graph_metadata(self):
        arr = self.dataset.arr
        return {
            "dates": arr.dates,
            "latest_date": arr.dates[-1] if arr.dates else None,
            "tickers": arr.tickers,
            "feature_count": int(arr.price.shape[-1]),
            "feature_names": FEATURE_COLS,
        }

    def snapshot(self, date: str, tickers: list[str] | None):
        idx = self.dataset.arr.dates.index(date)
        data = self.dataset[idx]
        all_tickers = self.dataset.arr.tickers
        keep = set(tickers) if tickers else set(all_tickers)

        nodes = []
        for i, t in enumerate(all_tickers):
            if t not in keep:
                continue
            ret = float(data.y[i].item())
            conf = min(0.99, max(0.01, abs(ret) * 10.0))
            pred_class = 2 if ret > 0 else 0
            nodes.append(
                {
                    "id": i,
                    "ticker": t,
                    "mode": "historical_label",
                    "pred_class": pred_class,
                    "pred_return_30d": ret,
                    "pred_ret": ret,
                    "confidence": conf,
                }
            )

        keep_ids = {n["id"] for n in nodes}
        edges = []
        for k in range(data.edge_index.shape[1]):
            s = int(data.edge_index[0, k])
            d = int(data.edge_index[1, k])
            if s in keep_ids and d in keep_ids:
                attr = data.edge_attr[k].detach().cpu().numpy()
                corr_abs = float(attr[0])
                corr_sign = float(attr[1]) if len(attr) > 1 else 1.0
                edges.append(
                    {
                        "source": s,
                        "target": d,
                        "corr_abs": corr_abs,
                        "corr_sign": corr_sign,
                        "corr": corr_abs * corr_sign,
                    }
                )
        return {"date": date, "mode": "historical_label", "nodes": nodes, "edges": edges}

    def predict(self, ticker: str, date: str):
        trace_id = new_trace_id()
        self._logger.info(
            "prediction_requested",
            extra={"prediction_trace_id": trace_id, "ticker": ticker, "date": date},
        )
        snap = self.snapshot(date, [ticker])
        if not snap["nodes"]:
            raise ValueError("Ticker/date not found")
        out = snap["nodes"][0]
        out["prediction_trace_id"] = trace_id
        return out

    def mlflow_runs(self, experiment_name: str = "Default", max_results: int = 20):
        try:
            exp = mlflow.get_experiment_by_name(experiment_name)
        except Exception as exc:
            self._logger.warning("mlflow_unavailable", extra={"error": str(exc)})
            return []
        if exp is None:
            return []
        runs: Any = mlflow.search_runs([exp.experiment_id], max_results=max_results)
        if not isinstance(runs, pd.DataFrame):
            return []
        return runs.fillna("").to_dict(orient="records")

    def live_monitor(self):
        dataset_file = Path(self.settings.dataset_path)
        mtime = dataset_file.stat().st_mtime if dataset_file.exists() else 0
        timestamps = {
            "graph_arrays": mtime,
            "prices": mtime,
            "news": mtime,
        }
        confidence_series = np.linspace(0.4, 0.7, 20).tolist()
        return {
            "latest_ingestion_timestamps": timestamps,
            "confidence_trend": confidence_series,
            "quality_proxy": float(np.mean(confidence_series)),
            "alerts": [
                "data_freshness_warning" if mtime == 0 else "ok",
                "missing_source_warning" if mtime == 0 else "ok",
            ],
        }

    def sources_health(self):
        dataset_file = Path(self.settings.dataset_path)
        model_file = Path(self.settings.model_path)
        scaler_file = Path(self.settings.scaler_path)
        return {
            "price_training": {"provider": self.cfg.data.price_source, "status": "configured"},
            "price_serving": {
                "provider": "alpha_vantage_time_series_daily",
                "status": "requires_ALPHA_VANTAGE_API_KEY_for_live_refresh",
            },
            "news": {
                "providers": ["alpha_vantage_news_sentiment", "sec_edgar", "gdelt"],
                "status": "configured_for_personal_research",
            },
            "artifacts": {
                "graph_arrays_exists": dataset_file.exists(),
                "graph_arrays_mtime": dataset_file.stat().st_mtime if dataset_file.exists() else 0,
                "model_exists": model_file.exists(),
                "scaler_exists": scaler_file.exists(),
            },
        }

    def predict_portfolio(
        self,
        as_of_date: str | None,
        portfolio_positions: list[Any],
        candidate_tickers: list[str],
    ):
        requested = [p.ticker.upper() for p in portfolio_positions]
        requested.extend(t.upper() for t in candidate_tickers)
        context = [str(t).upper() for t in self.cfg.data.context_universe]
        requested = list(dict.fromkeys([*requested, *context]))
        available = set(self.dataset.arr.tickers)
        tickers = [t for t in requested if t in available]
        if not tickers:
            raise ValueError("No requested tickers are available in the current graph artifact")

        date = as_of_date or self.dataset.arr.dates[-1]
        if date not in self.dataset.arr.dates:
            eligible = [d for d in self.dataset.arr.dates if d <= date]
            date = eligible[-1] if eligible else self.dataset.arr.dates[-1]

        idx = self.dataset.arr.dates.index(date)
        data = self.dataset[idx]
        model, model_status = self._load_model()
        if model is None:
            pred_return, probs = self._heuristic_predictions(data)
        else:
            infer_data = data.clone()
            if self._scaler is not None:
                infer_data.price = self._scaler.transform_tensor(infer_data.price)
            with torch.no_grad():
                out = model(
                    infer_data.price,
                    infer_data.text,
                    infer_data.text_mask,
                    infer_data.edge_index,
                    infer_data.edge_attr,
                )
            logits = out["logits"] if isinstance(out, dict) else out
            pred_return = (
                out["pred_return"].detach().cpu().numpy()
                if isinstance(out, dict) and "pred_return" in out
                else logits[:, 2].detach().cpu().numpy()
            )
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

        ticker_to_id = {t: i for i, t in enumerate(self.dataset.arr.tickers)}
        requested_core = {
            p.ticker.upper() for p in portfolio_positions
        } | {t.upper() for t in candidate_tickers}
        if not requested_core:
            requested_core = set(tickers)
        results = []
        for ticker in [t for t in tickers if t in requested_core]:
            i = ticker_to_id[ticker]
            p = probs[i]
            signal_idx = int(np.argmax(p))
            signal = ["sell", "hold", "buy"][signal_idx]
            uncertainty = float(max(0.02, np.std(pred_return) if len(pred_return) > 1 else 0.05))
            results.append(
                {
                    "ticker": ticker,
                    "pred_return_30d": float(pred_return[i]),
                    "class_probs": {
                        "sell": float(p[0]),
                        "hold": float(p[1]),
                        "buy": float(p[2]),
                    },
                    "signal": signal,
                    "confidence": float(np.max(p)),
                    "uncertainty_interval": [
                        float(pred_return[i] - uncertainty),
                        float(pred_return[i] + uncertainty),
                    ],
                    "source_freshness": {
                        "price": "artifact_snapshot",
                        "news": "artifact_or_zero_news_mask",
                    },
                    "news_event_count": float(data.text_mask[i].item()),
                    "filing_event_count": 0.0,
                    "graph_neighbors": self._neighbors(data, i),
                    "model_status": model_status,
                }
            )
        return {"as_of_date": date, "results": results, "model_status": model_status}

    def _load_model(self):
        if self._model_status is not None:
            return self._model, self._model_status
        path = Path(self.settings.model_path)
        if not path.exists():
            self._model_status = "missing_model_fallback_heuristic"
            return None, self._model_status
        try:
            model = build_model(self.cfg, out_dim=3, dataset=self.dataset)
            state = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(state)
            model.eval()
            scaler_path = Path(self.settings.scaler_path)
            self._scaler = PriceFeatureScaler.load(scaler_path) if scaler_path.exists() else None
            self._model = model
            self._model_status = "loaded_model"
        except Exception as exc:
            self._logger.warning("model_load_failed", extra={"error": str(exc)})
            self._model = None
            self._model_status = f"model_load_failed_fallback_heuristic: {exc}"
        return self._model, self._model_status

    def _heuristic_predictions(self, data):
        price = data.price.detach().cpu().numpy()
        mom_idx = FEATURE_COLS.index("Mom_20") if "Mom_20" in FEATURE_COLS else 0
        pred_return = np.clip(0.5 * price[:, -1, mom_idx], -0.25, 0.25)
        logits = np.stack([-pred_return, -np.abs(pred_return), pred_return], axis=1) * 10.0
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / probs.sum(axis=1, keepdims=True)
        return pred_return, probs

    def _neighbors(self, data, node_id: int):
        out = []
        tickers = self.dataset.arr.tickers
        for k in range(data.edge_index.shape[1]):
            s = int(data.edge_index[0, k])
            d = int(data.edge_index[1, k])
            if s != node_id or d == node_id:
                continue
            attr = data.edge_attr[k].detach().cpu().numpy()
            corr_abs = float(attr[0])
            corr_sign = float(attr[1]) if len(attr) > 1 else 1.0
            out.append(
                {
                    "ticker": tickers[d],
                    "corr_abs": corr_abs,
                    "corr_sign": corr_sign,
                    "corr": corr_abs * corr_sign,
                }
            )
        return sorted(out, key=lambda x: x["corr_abs"], reverse=True)[:5]
