from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import mlflow
import torch
from mlflow.models import infer_signature

from marketreason.contracts.retraining import GateOutcome
from marketreason.retraining.promotion import PromotionGateError, load_promotion_report
from src.config import load_config
from src.pipeline.common import build_model, load_dataset
from src.pipeline.promote import PromotionError, inspect_bundle


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--dataset", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--candidate-dir")
    p.add_argument("--promotion-report")
    args = p.parse_args()

    if (args.candidate_dir is None) != (args.promotion_report is None):
        p.error("--candidate-dir and --promotion-report must be supplied together")
    candidate = None
    promotion_report = None
    promotion_report_sha256 = None
    if args.candidate_dir is not None:
        try:
            candidate = inspect_bundle(args.candidate_dir)
        except PromotionError as exc:
            p.error(str(exc))
        if Path(args.model_path).resolve() != Path(candidate.bundle_dir, "model.pt").resolve():
            p.error("--model-path must be the exact model.pt in --candidate-dir")
        try:
            promotion_report = load_promotion_report(args.promotion_report)
        except PromotionGateError as exc:
            p.error(str(exc))
        promotion_report_sha256 = _sha256(args.promotion_report)
        if promotion_report.candidate_bundle_sha256 != candidate.bundle_sha256:
            p.error("promotion report is bound to a different candidate bundle")

    cfg = load_config(args.config_dir)
    dataset = load_dataset(args.dataset)
    model = build_model(cfg, out_dim=3, dataset=dataset)
    model.load_state_dict(torch.load(args.model_path, map_location="cpu"))
    model.eval()

    sample = dataset[0]
    with torch.no_grad():
        out = model(
            sample.price, sample.text, sample.text_mask, sample.edge_index, sample.edge_attr
        )
    sig_out = out["logits"].numpy() if isinstance(out, dict) else out.numpy()
    sig = infer_signature(sample.price.numpy(), sig_out)

    with mlflow.start_run(run_name="register-model") as run:
        mlflow.log_artifact(args.model_path, "weights")
        info = mlflow.pytorch.log_model(
            model, artifact_path="model", signature=sig, registered_model_name=args.name
        )
        if info.registered_model_version is None:
            raise RuntimeError("MLflow did not return a registered model version")
        model_version = str(info.registered_model_version)
        client = mlflow.tracking.MlflowClient()
        client.set_model_version_tag(
            args.name, model_version, "data_version", cfg.data.dataset_version
        )
        client.set_model_version_tag(
            args.name, model_version, "feature_schema_version", cfg.data.feature_schema_version
        )
        client.set_model_version_tag(args.name, model_version, "label_mode", cfg.data.label_mode)
        if candidate is not None and promotion_report is not None:
            assert promotion_report_sha256 is not None
            tags = {
                "candidate_bundle_sha256": candidate.bundle_sha256,
                "promotion_report_sha256": promotion_report_sha256,
                "promotion_report_id": promotion_report.report_id,
                "challenger_run_id": promotion_report.challenger_run_id or "unknown",
                "automated_gate_outcome": promotion_report.automated_outcome.value,
            }
            for key, value in tags.items():
                client.set_model_version_tag(args.name, model_version, key, value)
            if (
                promotion_report.automated_outcome is GateOutcome.PASS
                and promotion_report.owner_review_ready
            ):
                client.set_registered_model_alias(args.name, "challenger", model_version)
        print(f"{run.info.run_id} model_version={model_version}")


if __name__ == "__main__":
    main()
