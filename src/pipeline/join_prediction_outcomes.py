from __future__ import annotations

import argparse
import json

from marketreason.retraining.predictions import materialize_matured_outcomes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Join immutable predictions to exact matured XNYS outcomes."
    )
    parser.add_argument("--prediction-manifest", required=True)
    parser.add_argument("--gold-manifest", required=True)
    parser.add_argument("--output-root", default="artifacts")
    args = parser.parse_args()

    reference = materialize_matured_outcomes(
        args.prediction_manifest,
        outcome_gold_manifest_path=args.gold_manifest,
        output_root=args.output_root,
    )
    print(json.dumps(reference.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
