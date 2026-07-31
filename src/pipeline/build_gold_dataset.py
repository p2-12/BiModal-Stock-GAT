"""CLI composition root for a deterministic point-in-time EOD gold snapshot."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime

from marketreason.contracts.data import PriceAdjustment
from marketreason.data import materialize_eod_gold_snapshot


def _aware_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamp must include an explicit timezone")
    return parsed


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a manifest-backed, point-in-time U.S. EOD gold observation snapshot."
    )
    parser.add_argument("--silver-manifest", required=True)
    parser.add_argument("--security-master-manifest", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--start-session", required=True)
    parser.add_argument("--end-session", required=True)
    parser.add_argument("--available-cutoff", required=True, type=_aware_datetime)
    parser.add_argument("--output-root", default="artifacts/datasets")
    parser.add_argument("--calendar", default="XNYS")
    parser.add_argument("--label-horizon-days", type=int, default=30)
    parser.add_argument(
        "--adjustment",
        choices=[value.value for value in PriceAdjustment],
        default=PriceAdjustment.RAW.value,
    )
    parser.add_argument("--environment-lock", default="uv.lock")
    args = parser.parse_args()

    manifest = materialize_eod_gold_snapshot(
        silver_manifest_path=args.silver_manifest,
        security_master_manifest_path=args.security_master_manifest,
        root=args.output_root,
        dataset_version=args.dataset_version,
        start_session=args.start_session,
        end_session=args.end_session,
        available_cutoff_utc=args.available_cutoff,
        label_horizon_calendar_days=args.label_horizon_days,
        calendar_name=args.calendar,
        adjustment=PriceAdjustment(args.adjustment),
        environment_lock_path=args.environment_lock,
        code_commit=_git_commit(),
    )
    print(json.dumps(manifest.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
