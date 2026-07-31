from __future__ import annotations

import argparse
import json
from datetime import datetime

from marketreason.providers.bakeoff import (
    evaluate_fixture_directory,
    persist_bakeoff_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score network-free price/SEC fixtures without selecting a provider."
    )
    parser.add_argument(
        "--fixtures",
        default="tests/fixtures/providers",
    )
    parser.add_argument(
        "--output",
        default="artifacts/provider_bakeoff/latest.json",
    )
    parser.add_argument(
        "--evaluated-at",
        help="Optional aware ISO-8601 timestamp for a reproducible fixture evaluation.",
    )
    args = parser.parse_args()

    evaluated_at = datetime.fromisoformat(args.evaluated_at) if args.evaluated_at else None
    report = evaluate_fixture_directory(args.fixtures, evaluated_at_utc=evaluated_at)
    persist_bakeoff_report(report, args.output)
    print(json.dumps(report.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
