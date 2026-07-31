from __future__ import annotations

import argparse
import json
from pathlib import Path

from marketreason.contracts.retraining import MonitoringPolicy
from marketreason.data.gold import gold_snapshot_reference
from marketreason.retraining.monitor import (
    generate_monitoring_report,
    load_monitoring_report,
    persist_monitoring_report,
    sha256_file,
)
from marketreason.retraining.predictions import (
    load_outcome_batch,
    load_prediction_batch,
)
from src.data.graph_dataset import load_graph_arrays


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a persisted U.S. EOD monitoring and retraining-eligibility report."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--output", default="artifacts/monitoring/latest.json")
    parser.add_argument("--reference-size", type=int, default=40)
    parser.add_argument("--current-size", type=int, default=20)
    parser.add_argument("--required-persistence", type=int, default=2)
    parser.add_argument("--minimum-failed-features", type=int, default=2)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--corr-window", type=int, default=60)
    parser.add_argument(
        "--prediction-manifest",
        help="Immutable champion prediction-batch manifest for RT-3 metrics.",
    )
    parser.add_argument(
        "--outcome-manifest",
        help="Immutable matured-outcome manifest; requires --prediction-manifest.",
    )
    lineage = parser.add_mutually_exclusive_group(required=True)
    lineage.add_argument(
        "--gold-manifest",
        help="Validated canonical gold manifest covering the monitoring windows.",
    )
    lineage.add_argument(
        "--legacy-unverified",
        action="store_true",
        help="Compute graph-only metrics without permitting retraining eligibility.",
    )
    args = parser.parse_args()
    if args.outcome_manifest is not None and args.prediction_manifest is None:
        raise SystemExit("--outcome-manifest requires --prediction-manifest")

    output = Path(args.output)
    previous = load_monitoring_report(output) if output.exists() else None
    policy = MonitoringPolicy(
        reference_size=args.reference_size,
        current_size=args.current_size,
        required_persistence=args.required_persistence,
        minimum_failed_features=args.minimum_failed_features,
    )
    report = generate_monitoring_report(
        load_graph_arrays(args.dataset),
        dataset_path=args.dataset,
        dataset_sha256=sha256_file(args.dataset),
        dataset_version=args.dataset_version,
        policy=policy,
        previous_report=previous,
        gold_snapshot=(
            gold_snapshot_reference(args.gold_manifest) if args.gold_manifest is not None else None
        ),
        prediction_batch=(
            load_prediction_batch(args.prediction_manifest)
            if args.prediction_manifest is not None
            else None
        ),
        outcome_batch=(
            load_outcome_batch(args.outcome_manifest) if args.outcome_manifest is not None else None
        ),
        topk=args.topk,
        corr_window=args.corr_window,
    )
    persisted = persist_monitoring_report(report, output)
    print(json.dumps(persisted.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
