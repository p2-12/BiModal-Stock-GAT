from __future__ import annotations

import argparse
import json
from pathlib import Path

from marketreason.contracts.retraining import ChampionPrediction
from marketreason.data.gold import gold_snapshot_reference
from marketreason.retraining.predictions import persist_prediction_batch


def _load_predictions(path: str | Path) -> list[ChampionPrediction]:
    payload = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix == ".jsonl":
        return [
            ChampionPrediction.model_validate_json(line)
            for line in payload.splitlines()
            if line.strip()
        ]
    parsed = json.loads(payload)
    if not isinstance(parsed, list):
        raise ValueError("prediction input must be a JSON array or JSONL records")
    return [ChampionPrediction.model_validate(record) for record in parsed]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Persist immutable typed champion predictions against a gold snapshot."
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--gold-manifest", required=True)
    parser.add_argument("--output-root", default="artifacts")
    args = parser.parse_args()

    reference = persist_prediction_batch(
        _load_predictions(args.predictions),
        gold_snapshot=gold_snapshot_reference(args.gold_manifest),
        output_root=args.output_root,
    )
    print(json.dumps(reference.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
