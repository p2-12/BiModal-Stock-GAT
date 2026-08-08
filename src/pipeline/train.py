from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import torch
import torch.nn.functional as F
from pydantic import ValidationError
from torch_geometric.loader import DataLoader

from marketreason.contracts.retraining import ChallengerRunRequest
from marketreason.data.gold import gold_snapshot_reference
from marketreason.data.sessions import XNYS_LABEL_RULE_V1
from marketreason.retraining.challenger import (
    sha256_config_dir,
    sha256_file,
    validate_launch_evidence,
)
from marketreason.retraining.monitor import load_monitoring_report
from src.config import load_config
from src.data.artifact_manifest import ArtifactManifest
from src.data.price_features import FEATURE_COLS
from src.pipeline.common import build_model, current_git_commit, load_dataset
from src.services.logging import get_logger, new_trace_id
from src.train.baselines import run_tabular_baselines
from src.train.train_node import set_seed, train_node_model
from src.train.trainer import prepare_data_item, valid_target_mask


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _state_dict_cpu(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def _split_payload(dataset, splits) -> dict[str, Any]:
    names = ["train", "val", "test"]
    payload: dict[str, Any] = {"indices": {}, "dates": {}, "label_dates": {}}
    label_dates = getattr(dataset.arr, "label_dates", None)
    for name, idxs in zip(names, splits, strict=False):
        idx_list = [int(i) for i in idxs.tolist()]
        payload["indices"][name] = idx_list
        payload["dates"][name] = [dataset.arr.dates[i] for i in idx_list]
        payload["label_dates"][name] = (
            [label_dates[i] for i in idx_list] if label_dates is not None else []
        )
    return payload


def _fit_temperature_calibration(
    model,
    dataset,
    val_idx,
    task: str,
    thresholds,
    scaler,
    batch_size: int,
) -> dict:
    if task not in {"classify", "dual"}:
        return {
            "method": "identity_temperature",
            "temperature": 1.0,
            "fitted": False,
            "reason": "task_is_not_classification",
        }
    if len(val_idx) == 0:
        return {
            "method": "identity_temperature",
            "temperature": 1.0,
            "fitted": False,
            "reason": "empty_validation_split",
        }
    lo, hi = thresholds
    if lo is None or hi is None:
        return {
            "method": "identity_temperature",
            "temperature": 1.0,
            "fitted": False,
            "reason": "missing_thresholds",
        }

    try:
        loader = DataLoader(
            [prepare_data_item(dataset[i], task, lo, hi, scaler) for i in val_idx],
            batch_size=batch_size,
            shuffle=False,
        )
        device = next(model.parameters()).device
        logits_all = []
        labels_all = []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                out = model(
                    batch.price,
                    batch.text,
                    batch.text_mask,
                    batch.edge_index,
                    batch.edge_attr,
                    price_mask=getattr(batch, "price_mask", None),
                )
                logits = out["logits"] if isinstance(out, dict) else out
                target_mask = valid_target_mask(batch)
                if target_mask.any():
                    logits_all.append(logits[target_mask].detach().cpu())
                    labels_all.append(batch.y.view(-1)[target_mask].detach().cpu())
        if not logits_all:
            return {
                "method": "identity_temperature",
                "temperature": 1.0,
                "fitted": False,
                "reason": "no_valid_validation_targets",
            }
        logits = torch.cat(logits_all, dim=0)
        labels = torch.cat(labels_all, dim=0)
        temps = torch.linspace(0.5, 5.0, steps=91)
        losses = torch.tensor([F.cross_entropy(logits / t, labels).item() for t in temps])
        best_i = int(torch.argmin(losses).item())
        return {
            "method": "temperature_scaling",
            "temperature": float(temps[best_i].item()),
            "fitted": True,
            "validation_n": int(labels.numel()),
            "validation_nll": float(losses[best_i].item()),
        }
    except Exception as exc:
        return {
            "method": "identity_temperature",
            "temperature": 1.0,
            "fitted": False,
            "reason": str(exc),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--dataset", required=True)
    p.add_argument("--output-dir", default="artifacts")
    p.add_argument("--run-baselines", action="store_true")
    p.add_argument(
        "--challenger-request",
        help="Owner-approved immutable RT-4 request that binds this isolated candidate run.",
    )
    p.add_argument("--publish-current", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--current-dir", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.publish_current or args.current_dir is not None:
        p.error(
            "direct publication from training is disabled by D-020; "
            "train into a candidate directory and use the owner-approved promotion workflow"
        )

    challenger_request = None
    if args.challenger_request:
        try:
            challenger_request = ChallengerRunRequest.model_validate_json(
                Path(args.challenger_request).read_text(encoding="utf-8")
            )
        except (OSError, ValidationError) as exc:
            p.error(f"cannot load challenger request: {exc}")
        inputs = challenger_request.inputs
        if Path(args.dataset).resolve() != Path(inputs.graph_dataset_path).resolve():
            p.error("challenger request graph dataset path does not match --dataset")
        if sha256_file(args.dataset) != inputs.graph_dataset_sha256:
            p.error("challenger request graph dataset digest does not match --dataset")
        if sha256_file(inputs.graph_arrays_path) != inputs.graph_arrays_sha256:
            p.error("challenger request graph-array digest no longer matches")
        if sha256_file(inputs.dataset_manifest_path) != inputs.dataset_manifest_sha256:
            p.error("challenger request dataset-manifest digest no longer matches")
        if sha256_file(inputs.monitoring_report_path) != inputs.monitoring_report_sha256:
            p.error("challenger request monitoring-report digest no longer matches")
        if gold_snapshot_reference(inputs.gold_snapshot.manifest_path) != inputs.gold_snapshot:
            p.error("challenger request gold snapshot reference no longer matches")
        try:
            validate_launch_evidence(
                load_monitoring_report(inputs.monitoring_report_path),
                inputs,
            )
        except RuntimeError as exc:
            p.error(str(exc))
        if Path(args.config_dir).resolve() != Path(inputs.config_dir).resolve():
            p.error("challenger request config directory does not match --config-dir")
        if sha256_config_dir(args.config_dir) != inputs.config_sha256:
            p.error("challenger request config digest does not match --config-dir")
        if sha256_file(inputs.environment_lock_path) != inputs.environment_lock_sha256:
            p.error("challenger request environment lock digest no longer matches")
        if current_git_commit() != inputs.code_commit:
            p.error("challenger request code commit does not match the current checkout")
        if Path(args.output_dir).resolve() != Path(challenger_request.candidate_output_dir):
            p.error("challenger request candidate directory does not match --output-dir")

    cfg = load_config(args.config_dir)
    if challenger_request is not None:
        inputs = challenger_request.inputs
        if cfg.data.dataset_version != inputs.dataset_version:
            p.error("challenger request dataset version does not match configuration")
        if cfg.data.feature_schema_version != inputs.feature_schema_version:
            p.error("challenger request feature schema does not match configuration")
        if cfg.data.forecast_horizon_days != inputs.label_horizon_calendar_days:
            p.error("challenger request label horizon does not match configuration")
        if cfg.data.embargo_days != inputs.embargo_calendar_days:
            p.error("challenger request embargo does not match configuration")
        if cfg.train.seed != inputs.seed:
            p.error("challenger request seed does not match configuration")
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
    git_commit = current_git_commit()
    with mlflow.start_run(run_name=cfg.train.run_name) as run:
        logger.info(
            "training_start",
            extra={"run_trace_id": run_trace_id, "dataset_version": cfg.data.dataset_version},
        )
        mlflow.log_dict(cfg.to_dict(), "config/full_config.json")
        mlflow.log_text(json.dumps(cfg.to_dict(), indent=2), "config/full_config_pretty.json")
        mlflow.log_param("git_commit", git_commit)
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
        model_path = output_dir / "model.pt"
        scaler_path = output_dir / "scaler.json"
        calibration_path = output_dir / "calibration.json"
        manifest_path = output_dir / "artifact_manifest.json"
        thresholds_path = output_dir / "thresholds.json"
        splits_path = output_dir / "splits.json"
        test_indices_path = output_dir / "test_indices.json"
        baseline_metrics_path = output_dir / "baseline_metrics.json"

        torch.save(_state_dict_cpu(model), model_path)
        if result.scaler is not None:
            result.scaler.save(scaler_path)
        else:
            raise RuntimeError("training did not produce a scaler")

        split_payload = _split_payload(dataset, splits)
        thresholds_payload = {
            "mode": cfg.data.label_mode,
            "threshold_k": cfg.data.threshold_k,
            "lo": thresholds[0],
            "hi": thresholds[1],
        }
        calibration = _fit_temperature_calibration(
            model=model,
            dataset=dataset,
            val_idx=splits[1],
            task=cfg.train.task,
            thresholds=thresholds,
            scaler=result.scaler,
            batch_size=cfg.train.batch_size,
        )
        _write_json(calibration_path, calibration)
        _write_json(thresholds_path, thresholds_payload)
        _write_json(splits_path, split_payload)
        _write_json(test_indices_path, {"test_indices": split_payload["indices"]["test"]})
        mlflow.log_dict(
            {"splits": split_payload["indices"], "thresholds": thresholds_payload},
            "artifacts/splits_thresholds.json",
        )
        split_dates = {
            name: [dataset.arr.dates[int(i)] for i in idxs]
            for name, idxs in zip(["train", "val", "test"], splits, strict=False)
        }
        dataset_shape = {
            "price": list(dataset.arr.price.shape),
            "price_mask": list(dataset.arr.resolved_price_mask().shape),
            "node_mask": list(dataset.arr.resolved_node_mask().shape),
            "label_mask": list(dataset.arr.resolved_label_mask().shape),
            "text": list(dataset.arr.text.shape),
            "text_mask": list(dataset.arr.text_mask.shape),
            "future_ret": list(dataset.arr.future_ret.shape),
            "snapshot_count": len(dataset.arr.dates),
            "ticker_count": len(dataset.arr.tickers),
            "valid_label_count": int(dataset.arr.resolved_label_mask().sum()),
        }
        manifest = ArtifactManifest(
            dataset_version=cfg.data.dataset_version,
            feature_schema_version=cfg.data.feature_schema_version,
            feature_names=list(FEATURE_COLS),
            lookback=cfg.data.lookback,
            label_rule=XNYS_LABEL_RULE_V1,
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
                "news": "blocked-by-D-017",
            },
            model_path=str(model_path),
            calibration_path=str(calibration_path),
            thresholds_path=str(thresholds_path),
            splits_path=str(splits_path),
            test_indices_path=str(test_indices_path),
            mlflow_run_id=run.info.run_id,
            git_commit=git_commit,
            dataset_shape=dataset_shape,
            ticker_universe=list(dataset.arr.tickers),
            listing_universe=list(dataset.arr.resolved_listing_ids()),
            challenger_run_id=(
                challenger_request.run_id if challenger_request is not None else None
            ),
            gold_snapshot_id=(
                challenger_request.inputs.gold_snapshot.snapshot_id
                if challenger_request is not None
                else None
            ),
            gold_manifest_sha256=(
                challenger_request.inputs.gold_snapshot.manifest_sha256
                if challenger_request is not None
                else None
            ),
            monitoring_report_id=(
                challenger_request.inputs.monitoring_report_id
                if challenger_request is not None
                else None
            ),
            monitoring_decision_id=(
                challenger_request.inputs.monitoring_decision_id
                if challenger_request is not None
                else None
            ),
            training_dataset_sha256=(
                challenger_request.inputs.graph_dataset_sha256
                if challenger_request is not None
                else None
            ),
            dataset_manifest_sha256=(
                challenger_request.inputs.dataset_manifest_sha256
                if challenger_request is not None
                else None
            ),
            config_sha256=(
                challenger_request.inputs.config_sha256 if challenger_request is not None else None
            ),
            environment_lock_sha256=(
                challenger_request.inputs.environment_lock_sha256
                if challenger_request is not None
                else None
            ),
            gold_to_tensor_lineage_verified=(
                challenger_request.inputs.gold_to_tensor_lineage_verified
                if challenger_request is not None
                else None
            ),
            training_seed=cfg.train.seed,
        )
        manifest.save(manifest_path)
        mlflow.log_artifact(str(model_path), artifact_path="")
        mlflow.log_artifact(str(scaler_path), artifact_path="")
        mlflow.log_artifact(str(calibration_path), artifact_path="")
        mlflow.log_artifact(str(manifest_path), artifact_path="")
        mlflow.log_artifact(str(thresholds_path), artifact_path="")
        mlflow.log_artifact(str(splits_path), artifact_path="")
        mlflow.log_artifact(str(test_indices_path), artifact_path="")
        baseline_metrics = {}
        if args.run_baselines and thresholds[0] is not None:
            baseline_metrics = {
                f"baseline_{res.name}_{metric}": value
                for res in run_tabular_baselines(dataset, splits, thresholds)
                for metric, value in res.metrics.items()
            }
            if baseline_metrics:
                mlflow.log_metrics(baseline_metrics)
        _write_json(baseline_metrics_path, baseline_metrics)
        mlflow.log_artifact(str(baseline_metrics_path), artifact_path="")


if __name__ == "__main__":
    main()
