"""Retired compatibility entrypoint for the unsafe stage-based retraining helper."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "The one-metric MLflow-stage retraining helper is retired. Use monitor, challenger, "
            "gate_challenger, register, and promote so D-020 owner gates remain explicit."
        )
    )
    parser.add_argument("--new-cut-date")
    parser.add_argument("--backfill-days", type=int)
    parser.add_argument("--candidate-run-id")
    parser.add_argument("--champion-model-name")
    parser.add_argument("--metric")
    parser.parse_args()
    parser.error(
        "deprecated stage transitions are disabled; follow docs/runbooks/retrain.md for the "
        "owner-gated RT-4/RT-5 flow"
    )


if __name__ == "__main__":
    main()
