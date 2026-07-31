from __future__ import annotations

import argparse
import json

from marketreason.config import Capability, MarketReasonSettings, configuration_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Report MarketReason capability readiness without exposing configuration values."
        )
    )
    parser.add_argument(
        "--capability",
        required=True,
        choices=[capability.value for capability in Capability],
    )
    parser.add_argument(
        "--env-file",
        default=".env.local",
        help="Optional local environment file; process environment variables take precedence.",
    )
    args = parser.parse_args()

    settings = MarketReasonSettings(_env_file=args.env_file)
    report = configuration_report(args.capability, settings)
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    raise SystemExit(0 if report.ready else 2)


if __name__ == "__main__":
    main()
