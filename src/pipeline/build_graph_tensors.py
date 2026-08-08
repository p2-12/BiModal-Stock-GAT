"""Thin CLI for immutable gold -> mask-aware graph tensor materialization."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tempfile
from datetime import date
from pathlib import Path

import torch

from marketreason.contracts.data import GraphTensorManifest, ObjectDigest
from marketreason.data.gold import sha256_file
from marketreason.data.graph_tensors import (
    FEATURE_WINDOW_RULE_V1,
    GRAPH_TENSOR_SCHEMA_REVISION,
    GraphTensorError,
    build_gold_graph_arrays,
    feature_schema_sha256,
    graph_tensor_build_id,
    save_graph_arrays,
)
from src.config import AppConfig, load_config


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temp_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise GraphTensorError(f"cannot persist graph dataset artifact {path}: {exc}") from exc


def _torch_bytes(value: object) -> bytes:
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def _clean_code_commit() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GraphTensorError(f"cannot inspect Git identity: {exc}") from exc
    if status.strip():
        raise GraphTensorError(
            "verified graph-tensor materialization requires a clean committed worktree"
        )
    return commit


def materialize_graph_tensor_dataset(
    *,
    gold_manifest_path: str | Path,
    config: AppConfig,
    market_proxy_listing_id: str,
    output_root: str | Path,
    environment_lock_path: str | Path,
    code_commit: str,
) -> tuple[GraphTensorManifest, Path]:
    """Write deterministic arrays, a model cache, and the manifest last."""

    gold_manifest_file = Path(gold_manifest_path).resolve()
    lock_path = Path(environment_lock_path).resolve()
    if len(code_commit) != 40 or any(char not in "0123456789abcdef" for char in code_commit):
        raise GraphTensorError("code_commit must be a full lowercase Git SHA")
    arrays, gold, gold_observations, excluded_count = build_gold_graph_arrays(
        gold_manifest_file,
        lookback=config.data.lookback,
        stride=config.data.stride,
        market_proxy_listing_id=market_proxy_listing_id,
    )
    if gold.dataset_version != config.data.dataset_version:
        raise GraphTensorError(
            "gold and graph dataset versions must match until monitoring accepts an explicit "
            "dataset-manifest lineage reference"
        )
    if gold.label_horizon_calendar_days != config.data.forecast_horizon_days:
        raise GraphTensorError("gold and graph configuration label horizons differ")

    gold_manifest_hash = sha256_file(gold_manifest_file)
    lock_hash = sha256_file(lock_path)
    build_id = graph_tensor_build_id(
        gold_manifest_sha256=gold_manifest_hash,
        dataset_version=config.data.dataset_version,
        feature_schema_version=config.data.feature_schema_version,
        lookback=config.data.lookback,
        stride=config.data.stride,
        topk=config.data.topk,
        corr_window=config.data.corr_window,
        use_abs_corr=config.data.use_abs_corr,
        market_proxy_listing_id=market_proxy_listing_id,
        environment_lock_sha256=lock_hash,
        code_commit=code_commit,
    )
    output_dir = (
        Path(output_root)
        / "gold"
        / "graph_tensors"
        / f"dataset_version={config.data.dataset_version}"
        / f"build_id={build_id}"
    ).resolve()
    arrays_path = output_dir / "graph_arrays.npz"
    dataset_path = output_dir / "graph_dataset.pt"
    manifest_path = output_dir / "dataset_manifest.json"

    if not manifest_path.exists() and (arrays_path.exists() or dataset_path.exists()):
        raise GraphTensorError(
            "partial graph-tensor output exists without a manifest; inspect it before retrying"
        )
    save_graph_arrays(arrays_path, arrays)
    if not dataset_path.exists():
        from src.data.graph_dataset import GraphSnapshotDataset

        dataset = GraphSnapshotDataset(
            arrays=arrays,
            topk=config.data.topk,
            corr_window=config.data.corr_window,
            use_abs_corr=config.data.use_abs_corr,
            text_dim=config.model.text_dim,
        )
        _atomic_write(dataset_path, _torch_bytes(dataset))

    output_hashes = {
        "arrays": sha256_file(arrays_path),
        "dataset": sha256_file(dataset_path),
    }
    manifest = GraphTensorManifest(
        build_id=build_id,
        dataset_version=config.data.dataset_version,
        feature_schema_version=config.data.feature_schema_version,
        feature_names=list(config_feature_names()),
        feature_schema_sha256=feature_schema_sha256(
            feature_schema_version=config.data.feature_schema_version
        ),
        generated_at_utc=gold.generated_at_utc,
        available_cutoff_utc=gold.available_cutoff_utc,
        start_session=date.fromisoformat(arrays.dates[0]),
        end_session=date.fromisoformat(arrays.dates[-1]),
        calendar_name=gold.calendar_name,
        label_rule=gold.label_rule,
        forecast_horizon_days=gold.label_horizon_calendar_days,
        lookback=config.data.lookback,
        stride=config.data.stride,
        topk=config.data.topk,
        corr_window=config.data.corr_window,
        use_abs_corr=config.data.use_abs_corr,
        market_proxy_listing_id=market_proxy_listing_id,
        listing_ids=arrays.resolved_listing_ids(),
        ticker_labels=list(arrays.tickers),
        gold_snapshot_id=gold.snapshot_id,
        gold_manifest_path=str(gold_manifest_file),
        gold_manifest_sha256=gold_manifest_hash,
        gold_observations=ObjectDigest(
            path=str(Path(gold_observations.path).resolve()),
            sha256=gold_observations.sha256,
            row_count=gold_observations.row_count,
        ),
        stable_outputs={},
        versioned_outputs={
            "arrays": str(arrays_path),
            "dataset": str(dataset_path),
        },
        output_sha256=output_hashes,
        shape_summary={
            "price": list(arrays.price.shape),
            "price_mask": list(arrays.resolved_price_mask().shape),
            "node_mask": list(arrays.resolved_node_mask().shape),
            "label_mask": list(arrays.resolved_label_mask().shape),
            "future_ret": list(arrays.future_ret.shape),
            "text": list(arrays.text.shape),
            "snapshot_count": len(arrays.dates),
            "listing_count": len(arrays.resolved_listing_ids()),
            "valid_label_count": int(arrays.resolved_label_mask().sum()),
            "text_enabled": False,
            "feature_window_rule": FEATURE_WINDOW_RULE_V1,
            "schema_revision": GRAPH_TENSOR_SCHEMA_REVISION,
        },
        mask_semantics={
            "price_mask": "true only where a causal engineered feature is finite",
            "node_mask": "true only where the listing is active on the snapshot session",
            "label_mask": (
                "true only where snapshot and exact target-session closes are both observed"
            ),
            "masked_value": "numeric cache stores zero; consumers must apply the matching mask",
        },
        excluded_snapshot_count=excluded_count,
        validation_status="passed",
        validation_messages=[
            "derived from the exact hash-verified gold observation parquet",
            "stable listing_id node identity preserves symbol changes and ticker reuse",
            "inclusive snapshot-session lookback uses no forward or backward fill",
            "exact XNYS target sessions are retained only when observed",
            "scaling, graph edges, loss, calibration, baselines, and evaluation consume masks",
            "news tensor is empty and text_mask is false while D-017 is unresolved",
        ],
        code_commit=code_commit,
        environment_lock_sha256=lock_hash,
    )
    payload = (manifest.model_dump_json(indent=2) + "\n").encode()
    if manifest_path.exists():
        try:
            existing = GraphTensorManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise GraphTensorError(f"cannot load existing graph tensor manifest: {exc}") from exc
        if existing != manifest:
            raise GraphTensorError(
                "existing graph tensor manifest conflicts with deterministic build ID"
            )
        for name, output_path in existing.versioned_outputs.items():
            if name in existing.output_sha256:
                if sha256_file(output_path) != existing.output_sha256[name]:
                    raise GraphTensorError(f"graph tensor output digest mismatch: {name}")
    else:
        _atomic_write(manifest_path, payload)
    return manifest, manifest_path


def config_feature_names() -> tuple[str, ...]:
    from marketreason.data.features import PRICE_FEATURE_NAMES

    return tuple(PRICE_FEATURE_NAMES)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build immutable, mask-aware graph tensors from one gold EOD snapshot."
    )
    parser.add_argument("--gold-manifest", required=True)
    parser.add_argument("--market-proxy-listing-id", required=True)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--environment-lock", default="uv.lock")
    parser.add_argument("--output-root", default="artifacts/datasets")
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        manifest, manifest_path = materialize_graph_tensor_dataset(
            gold_manifest_path=args.gold_manifest,
            config=load_config(args.config_dir),
            market_proxy_listing_id=args.market_proxy_listing_id,
            output_root=args.output_root,
            environment_lock_path=args.environment_lock,
            code_commit=_clean_code_commit(),
        )
    except (GraphTensorError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "build_id": manifest.build_id,
                "arrays": manifest.versioned_outputs["arrays"],
                "dataset": manifest.versioned_outputs["dataset"],
                "gold_to_tensor_lineage_verified": True,
                "shape_summary": manifest.shape_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
