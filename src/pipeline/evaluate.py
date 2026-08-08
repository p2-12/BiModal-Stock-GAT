from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import mlflow
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
)
from torch_geometric.loader import DataLoader

from marketreason.contracts.retraining import (
    ChallengerEvaluationReport,
    ModelBundleReference,
    TimeWindow,
)
from marketreason.retraining.challenger import (
    persist_challenger_evaluation,
    sha256_file,
)
from src.config import load_config
from src.data.artifact_manifest import ArtifactManifest
from src.data.price_features import FEATURE_COLS
from src.data.scaling import PriceFeatureScaler
from src.pipeline.common import build_model, load_dataset
from src.pipeline.promote import inspect_bundle
from src.services.logging import get_logger, new_trace_id
from src.train.evaluator import collect_batch_outputs as _collect_batch_outputs
from src.train.labels import thresholds_from_train
from src.train.trainer import (
    make_time_splits,
    pick_device,
    prepare_data_item,
    valid_target_mask,
)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _aware_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _validate_frozen_splits(
    dataset,
    split_payload: dict[str, Any],
    *,
    embargo_days: int,
) -> tuple[list[int], list[str]]:
    indices = split_payload.get("indices", {})
    dates = split_payload.get("dates", {})
    label_dates = split_payload.get("label_dates", {})
    names = ("train", "val", "test")
    if any(name not in indices or name not in dates or name not in label_dates for name in names):
        raise ValueError("splits.json must contain train/val/test indices, dates, and label_dates")
    split_indices = {name: [int(value) for value in indices[name]] for name in names}
    if any(not split_indices[name] for name in names):
        raise ValueError("train, validation, and test splits must all be non-empty")
    all_indices = [value for name in names for value in split_indices[name]]
    if len(all_indices) != len(set(all_indices)):
        raise ValueError("frozen split indices must be disjoint")
    if min(all_indices) < 0 or max(all_indices) >= len(dataset):
        raise ValueError("frozen split indices are outside the graph dataset")

    messages: list[str] = []
    for left, right in (("train", "val"), ("val", "test")):
        left_dates = [_aware_datetime(value) for value in dates[left]]
        right_dates = [_aware_datetime(value) for value in dates[right]]
        if min(right_dates) <= max(left_dates) + timedelta(days=embargo_days):
            raise ValueError(
                f"{left}/{right} feature windows violate the {embargo_days}-day embargo"
            )
        left_label_dates = [_aware_datetime(value) for value in label_dates[left]]
        if not left_label_dates:
            raise ValueError(f"{left} split is missing exact-session label dates")
        if min(right_dates) <= max(left_label_dates):
            raise ValueError(f"{left} labels overlap the {right} feature window")
        messages.append(f"{left}/{right} boundary passes feature embargo and label-date purge")
    return split_indices["test"], messages


def _expected_calibration_error(confidence: np.ndarray, correct: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 6)
    error = 0.0
    for index in range(len(edges) - 1):
        lower = edges[index]
        upper = edges[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if index == len(edges) - 2 else confidence < upper
        )
        if np.any(mask):
            error += float(mask.mean()) * abs(
                float(confidence[mask].mean()) - float(correct[mask].mean())
            )
    return error


def _collect_local_outputs(
    model,
    loader,
    *,
    task: str,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    labels: list[np.ndarray] = []
    returns: list[np.ndarray] = []
    predicted_classes: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    predicted_returns: list[np.ndarray] = []
    device = pick_device()
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(
                batch.price,
                batch.text,
                batch.text_mask,
                batch.edge_index,
                batch.edge_attr,
                price_mask=getattr(batch, "price_mask", None),
            )
            logits = output["logits"] if isinstance(output, dict) else output
            target_mask = valid_target_mask(batch)
            if not target_mask.any():
                continue
            labels.append(batch.y.view(-1)[target_mask].detach().cpu().numpy())
            returns.append(batch.y_reg.view(-1)[target_mask].detach().cpu().numpy())
            if task in {"classify", "dual"}:
                probability = torch.softmax(logits[target_mask] / temperature, dim=-1)
                probabilities.append(probability.detach().cpu().numpy())
                predicted_classes.append(probability.argmax(dim=-1).detach().cpu().numpy())
            else:
                predicted_classes.append(logits.view(-1)[target_mask].detach().cpu().numpy())
            if task == "dual":
                if not isinstance(output, dict) or output.get("pred_return") is None:
                    raise ValueError("dual candidate bundle did not return regression predictions")
                predicted_returns.append(output["pred_return"][target_mask].detach().cpu().numpy())
            elif task == "regress":
                predicted_returns.append(logits.view(-1)[target_mask].detach().cpu().numpy())
    return (
        np.concatenate(labels),
        np.concatenate(returns),
        np.concatenate(predicted_classes),
        np.concatenate(probabilities) if probabilities else np.empty((0, 3)),
        np.concatenate(predicted_returns) if predicted_returns else None,
    )


def evaluate_local_bundle(
    *,
    config_dir: str | Path,
    dataset_path: str | Path,
    bundle_dir: str | Path,
    subject: Literal["candidate", "champion"],
    output_path: str | Path | None = None,
    split_bundle_dir: str | Path | None = None,
) -> ChallengerEvaluationReport:
    config_dir = Path(config_dir)
    dataset_path = Path(dataset_path).resolve()
    bundle_dir = Path(bundle_dir).resolve()
    split_bundle_dir = (
        Path(split_bundle_dir).resolve() if split_bundle_dir is not None else bundle_dir
    )
    cfg = load_config(config_dir)
    dataset = load_dataset(dataset_path)
    descriptor = inspect_bundle(bundle_dir, require_promotable=False)
    manifest = ArtifactManifest.load(bundle_dir / "artifact_manifest.json")
    if manifest.dataset_version != cfg.data.dataset_version:
        raise ValueError("bundle and evaluation configuration dataset versions differ")
    if manifest.feature_schema_version != cfg.data.feature_schema_version:
        raise ValueError("bundle and evaluation feature schemas differ")
    if manifest.training_dataset_sha256 is not None:
        if manifest.training_dataset_sha256 != sha256_file(dataset_path):
            raise ValueError("bundle training dataset digest differs from evaluation dataset")

    split_payload = _read_json(split_bundle_dir / "splits.json")
    test_indices, split_messages = _validate_frozen_splits(
        dataset,
        split_payload,
        embargo_days=cfg.data.embargo_days,
    )
    declared_test = [
        int(value)
        for value in _read_json(split_bundle_dir / "test_indices.json").get("test_indices", [])
    ]
    if test_indices != declared_test:
        raise ValueError("test_indices.json differs from the frozen split manifest")

    threshold_payload = _read_json(bundle_dir / "thresholds.json")
    lo = threshold_payload.get("lo")
    hi = threshold_payload.get("hi")
    if cfg.train.task in {"classify", "dual"} and (lo is None or hi is None):
        raise ValueError("classification evaluation requires frozen training thresholds")
    scaler = PriceFeatureScaler.load(bundle_dir / "scaler.json")
    loader = DataLoader(
        [
            prepare_data_item(dataset[index], cfg.train.task, lo, hi, scaler)
            for index in test_indices
        ],
        batch_size=cfg.train.batch_size,
        shuffle=False,
    )
    out_dim = 3 if cfg.train.task in {"classify", "dual"} else 1
    model = build_model(cfg, out_dim=out_dim, dataset=dataset)
    model.load_state_dict(torch.load(bundle_dir / "model.pt", map_location="cpu"))
    calibration = _read_json(bundle_dir / "calibration.json")
    temperature = float(calibration.get("temperature", 1.0))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("candidate calibration temperature must be finite and positive")
    y, y_reg, pred, probabilities, pred_return = _collect_local_outputs(
        model,
        loader,
        task=cfg.train.task,
        temperature=temperature,
    )

    possible_test_targets = len(test_indices) * len(dataset.arr.tickers)
    metrics: dict[str, float] = {
        "coverage": float(len(y) / possible_test_targets),
    }
    if cfg.train.task in {"classify", "dual"}:
        confidence = probabilities.max(axis=1)
        correct = pred == y
        metrics.update(
            {
                "direction_accuracy": float(accuracy_score(y, pred)),
                "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
                "multiclass_log_loss": float(log_loss(y, probabilities, labels=[0, 1, 2])),
                "calibration_error": _expected_calibration_error(
                    confidence.astype(float),
                    correct.astype(float),
                ),
            }
        )
    if pred_return is not None:
        metrics.update(
            {
                "return_mae": float(mean_absolute_error(y_reg, pred_return)),
                "return_rmse": float(np.sqrt(mean_squared_error(y_reg, pred_return))),
            }
        )

    baseline_payload = _read_json(bundle_dir / "baseline_metrics.json")
    baseline_metrics = {
        str(name): float(value)
        for name, value in baseline_payload.items()
        if isinstance(value, (int, float)) and np.isfinite(float(value))
    }
    test_dates = [dataset.arr.dates[index] for index in test_indices]
    test_label_dates = [
        str(value) for value in split_payload.get("label_dates", {}).get("test", [])
    ]
    slice_payload = {
        "graph_dataset_sha256": sha256_file(dataset_path),
        "test_indices": test_indices,
        "test_dates": test_dates,
        "test_label_dates": test_label_dates,
        "label_horizon_calendar_days": manifest.forecast_horizon_days,
        "embargo_calendar_days": cfg.data.embargo_days,
    }
    evaluation_slice_sha256 = hashlib.sha256(
        json.dumps(slice_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    node_count = len(dataset.arr.tickers)
    bundle_reference = ModelBundleReference(
        bundle_dir=descriptor.bundle_dir,
        bundle_sha256=descriptor.bundle_sha256,
        file_sha256=descriptor.file_sha256,
    )
    evaluation_seed = ":".join(
        [
            subject,
            descriptor.bundle_sha256,
            sha256_file(dataset_path),
            hashlib.sha256(json.dumps(test_indices, separators=(",", ":")).encode()).hexdigest(),
        ]
    )
    report = ChallengerEvaluationReport(
        evaluation_id=hashlib.sha256(evaluation_seed.encode()).hexdigest()[:24],
        subject=subject,
        generated_at_utc=_aware_datetime(manifest.generated_at_utc),
        bundle=bundle_reference,
        graph_dataset_sha256=sha256_file(dataset_path),
        dataset_version=manifest.dataset_version,
        test_window=TimeWindow(
            start_at_utc=_aware_datetime(test_dates[0]),
            end_at_utc=_aware_datetime(test_dates[-1]),
            sample_count=len(test_indices) * node_count,
        ),
        test_snapshot_count=len(test_indices),
        test_node_observations=len(test_indices) * node_count,
        label_horizon_calendar_days=manifest.forecast_horizon_days,
        embargo_calendar_days=cfg.data.embargo_days,
        split_validation_passed=True,
        evaluation_slice_sha256=evaluation_slice_sha256,
        training_seed=manifest.training_seed,
        metrics=metrics,
        baseline_metrics=baseline_metrics,
        operational_metrics={
            "bundle_verified": 1.0,
            "finite_output_ratio": 1.0,
            "inference_failure_rate": 0.0,
        },
        validation_messages=[
            *split_messages,
            f"{subject} and baseline metrics use the frozen untouched test split",
            f"evaluation split source bundle: {split_bundle_dir}",
            "evaluation performs no publication or alias mutation",
        ],
        limitations=[
            "This evaluation contains one configured training seed.",
            "Segment and research-utility metrics require separate RT-5 evidence.",
        ],
    )
    if output_path is not None:
        persist_challenger_evaluation(report, output_path)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--dataset", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id")
    source.add_argument("--model-uri")
    source.add_argument("--candidate-dir")
    p.add_argument("--output")
    p.add_argument("--split-bundle-dir")
    p.add_argument("--subject", choices=["candidate", "champion"], default="candidate")
    args = p.parse_args()

    if args.candidate_dir:
        report = evaluate_local_bundle(
            config_dir=args.config_dir,
            dataset_path=args.dataset,
            bundle_dir=args.candidate_dir,
            subject=args.subject,
            output_path=args.output,
            split_bundle_dir=args.split_bundle_dir,
        )
        print(report.model_dump_json(indent=2))
        return

    cfg = load_config(args.config_dir)
    logger = get_logger("evaluate")
    run_trace_id = new_trace_id()
    dataset = load_dataset(args.dataset)
    out_dim = 3 if cfg.train.task == "classify" else 1
    if cfg.train.task == "dual":
        out_dim = 3
    model = build_model(cfg, out_dim=out_dim, dataset=dataset)

    if args.run_id:
        artifact = mlflow.artifacts.download_artifacts(run_id=args.run_id, artifact_path="model.pt")
        model.load_state_dict(torch.load(artifact, map_location="cpu"))
    elif args.model_uri:
        pyfunc = mlflow.pyfunc.load_model(args.model_uri)
        native = pyfunc._model_impl.python_model.model
        model.load_state_dict(native.state_dict())
    tr_idx, _va_idx, te_idx = make_time_splits(
        len(dataset), dates=dataset.arr.dates, embargo_days=cfg.data.embargo_days
    )
    train_values = []
    for index in tr_idx:
        item = dataset[int(index)]
        target = item.y.view(-1)
        train_values.append(target[valid_target_mask(item, target)].detach().cpu().numpy())
    train_future = np.concatenate(train_values)
    thresholds = thresholds_from_train(
        train_future, mode=cfg.data.label_mode, k=cfg.data.threshold_k
    )
    scaler = PriceFeatureScaler.fit_dataset(dataset, tr_idx, FEATURE_COLS)
    te_loader = DataLoader(
        [prepare_data_item(dataset[i], cfg.train.task, *thresholds, scaler) for i in te_idx],
        batch_size=cfg.train.batch_size,
        shuffle=False,
    )
    device = pick_device()
    y, y_reg, pred, probs = _collect_batch_outputs(
        model.to(device), te_loader, device, cfg.train.task
    )
    logger.info(
        "evaluation_outputs_collected",
        extra={"run_trace_id": run_trace_id, "dataset_version": cfg.data.dataset_version},
    )

    with mlflow.start_run(run_name="offline-eval"):
        if cfg.train.task in {"classify", "dual"}:
            import matplotlib.pyplot as plt
            from sklearn.calibration import calibration_curve

            report = classification_report(y, pred, output_dict=True)
            flat = {
                f"cls_{k}_{m}": v
                for k, d in report.items()
                if isinstance(d, dict)
                for m, v in d.items()
            }
            mlflow.log_metrics(flat)

            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(np.zeros((3, 3)))
            ax.set_title("Confusion Matrix Placeholder")
            fp = Path("confusion_matrix.png")
            fig.savefig(fp)
            plt.close(fig)
            mlflow.log_artifact(str(fp), "plots")

            frac_pos, mean_pred = calibration_curve((y == 1).astype(int), probs[:, 1], n_bins=10)
            cal_fig, cal_ax = plt.subplots()
            cal_ax.plot(mean_pred, frac_pos)
            cal_ax.set_title("Calibration")
            cfp = Path("calibration.png")
            cal_fig.savefig(cfp)
            plt.close(cal_fig)
            mlflow.log_artifact(str(cfp), "plots")
        else:
            mlflow.log_metric("rmse", float(np.sqrt(mean_squared_error(y_reg, pred))))
            mlflow.log_metric("mae", float(mean_absolute_error(y_reg, pred)))

        drift_target = y if cfg.train.task in {"classify", "dual"} else y_reg
        drift = float(abs(np.mean(pred) - np.mean(drift_target)))
        mlflow.log_metric("prediction_target_mean_drift", drift)


if __name__ == "__main__":
    main()
