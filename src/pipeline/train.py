from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import torch

from src.data.artifact_manifest import ArtifactManifest
from src.data.price_features import FEATURE_COLS
from src.config import load_config
from src.pipeline.common import build_model, current_git_commit, load_dataset
from src.services.logging import get_logger, new_trace_id
from src.train.baselines import run_tabular_baselines
from src.train.train_node import set_seed, train_node_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--dataset", required=True)
    p.add_argument("--output-dir", default="artifacts")
    p.add_argument("--run-baselines", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config_dir)
    if cfg.train.mlflow_tracking_uri:
        mlflow.set_tracking_uri(cfg.train.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.train.experiment_name)

    dataset = load_dataset(args.dataset)
    out_dim = 3 if cfg.train.task == "classify" else 1
    if cfg.train.task == "dual":
        out_dim = 3
    model = build_model(cfg, out_dim=out_dim, dataset=dataset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger("train")
    run_trace_id = new_trace_id()
    set_seed(cfg.train.seed)
    with mlflow.start_run(run_name=cfg.train.run_name):
        logger.info(
            "training_start",
            extra={"run_trace_id": run_trace_id, "dataset_version": cfg.data.dataset_version},
        )
        mlflow.log_dict(cfg.to_dict(), "config/full_config.json")
        mlflow.log_text(json.dumps(cfg.to_dict(), indent=2), "config/full_config_pretty.json")
        mlflow.log_param("git_commit", current_git_commit())
        mlflow.log_param("seed", cfg.train.seed)
        mlflow.log_param("dataset_version", cfg.data.dataset_version)
        mlflow.log_param("feature_schema_version", cfg.data.feature_schema_version)

        result, splits, thresholds, _ = train_node_model(
            model=model,
            dataset=dataset,
            task=cfg.train.task,
            batch_size=cfg.train.batch_size,
            epochs=cfg.train.epochs,
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            patience=cfg.train.patience,
            label_mode=cfg.data.label_mode,
            threshold_k=cfg.data.threshold_k,
            regression_loss_weight=cfg.train.regression_loss_weight,
            embargo_days=cfg.data.embargo_days,
            logger=logger,
        )
        if result.best_state_dict is not None:
            model.load_state_dict(result.best_state_dict)
        logger.info("training_complete", extra={"run_trace_id": run_trace_id})
        mlflow.log_metrics({"best_val_loss": min(result.history["val_loss"])})
        mlflow.log_dict(result.history, "metrics/history.json")
        mlflow.log_dict(
            {"splits": [s.tolist() for s in splits], "thresholds": thresholds},
            "artifacts/splits_thresholds.json",
        )
        model_path = output_dir / "model.pt"
        scaler_path = output_dir / "scaler.json"
        calibration_path = output_dir / "calibration.json"
        manifest_path = output_dir / "artifact_manifest.json"
        torch.save(model.state_dict(), model_path)
        if result.scaler is not None:
            result.scaler.save(scaler_path)
        calibration = {"method": "identity_temperature", "temperature": 1.0}
        calibration_path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        split_dates = {
            name: [dataset.arr.dates[int(i)] for i in idxs]
            for name, idxs in zip(["train", "val", "test"], splits, strict=False)
        }
        manifest = ArtifactManifest(
            dataset_version=cfg.data.dataset_version,
            feature_schema_version=cfg.data.feature_schema_version,
            feature_names=list(FEATURE_COLS),
            lookback=cfg.data.lookback,
            label_rule="first_trading_close_on_or_after_snapshot_plus_30_calendar_days",
            forecast_horizon_days=cfg.data.forecast_horizon_days,
            topk=cfg.data.topk,
            corr_window=cfg.data.corr_window,
            use_abs_corr=cfg.data.use_abs_corr,
            scaler_path=str(scaler_path),
            thresholds=thresholds if thresholds != (None, None) else None,
            split_dates=split_dates,
            source_versions={
                "price_training": cfg.data.price_source,
                "price_serving": "alpha_vantage_time_series_daily",
                "news": "alpha_vantage_news_sentiment,sec_edgar,gdelt",
            },
        )
        manifest.save(manifest_path)
        mlflow.log_artifact(str(model_path), artifact_path="")
        mlflow.log_artifact(str(scaler_path), artifact_path="")
        mlflow.log_artifact(str(calibration_path), artifact_path="")
        mlflow.log_artifact(str(manifest_path), artifact_path="")
        if args.run_baselines and thresholds[0] is not None:
            baseline_metrics = {
                f"baseline_{res.name}_{metric}": value
                for res in run_tabular_baselines(dataset, splits, thresholds)
                for metric, value in res.metrics.items()
            }
            mlflow.log_metrics(baseline_metrics)
            (output_dir / "baseline_metrics.json").write_text(
                json.dumps(baseline_metrics, indent=2), encoding="utf-8"
            )


if __name__ == "__main__":
    main()
