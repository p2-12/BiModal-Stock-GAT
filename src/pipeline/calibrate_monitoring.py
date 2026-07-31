from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from marketreason.retraining.monitor import load_monitoring_report
from marketreason.retraining.predictions import (
    calibrate_monitoring_thresholds,
    persist_threshold_calibration,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Propose unapproved monitoring thresholds from stable persisted report history."
        )
    )
    parser.add_argument("--history-dir", required=True)
    parser.add_argument(
        "--output",
        default="artifacts/monitoring/threshold-calibration-candidate.json",
    )
    parser.add_argument("--minimum-reports", type=int, default=12)
    parser.add_argument("--minimum-horizon-blocks", type=int, default=6)
    parser.add_argument("--horizon-days", type=int, default=30)
    parser.add_argument("--generated-at")
    args = parser.parse_args()

    paths = sorted(Path(args.history_dir).glob("*.json"))
    reports = [load_monitoring_report(path) for path in paths]
    generated_at = datetime.fromisoformat(args.generated_at) if args.generated_at else None
    report = calibrate_monitoring_thresholds(
        reports,
        generated_at_utc=generated_at,
        minimum_required_reports=args.minimum_reports,
        minimum_required_horizon_blocks=args.minimum_horizon_blocks,
        horizon_calendar_days=args.horizon_days,
    )
    persist_threshold_calibration(report, args.output)
    print(json.dumps(report.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
