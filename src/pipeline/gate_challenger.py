"""Build an immutable RT-5 multi-metric gate report without publication."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from marketreason.retraining.challenger import ChallengerRunError, sha256_file
from marketreason.retraining.promotion import (
    PromotionGateError,
    build_promotion_report,
    load_promotion_gate_policy,
    persist_promotion_report,
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PromotionGateError(f"cannot resolve gate code commit: {exc}") from exc


def _require_clean_worktree() -> None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PromotionGateError(f"cannot inspect the Git worktree: {exc}") from exc
    if result.stdout.strip():
        raise PromotionGateError("promotion-gate evaluation requires a clean committed worktree")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate immutable RT-4 evidence under an explicit RT-5 gate policy."
    )
    parser.add_argument("--challenger-report", required=True)
    parser.add_argument("--policy", default="configs/promotion_gates.yaml")
    parser.add_argument("--environment-lock", default="uv.lock")
    parser.add_argument("--candidate-model-version")
    parser.add_argument("--output")
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        _require_clean_worktree()
        challenger_path = Path(args.challenger_report).resolve()
        output_path = (
            Path(args.output).resolve()
            if args.output is not None
            else challenger_path.with_name("promotion_report.json")
        )
        report = build_promotion_report(
            challenger_report_path=challenger_path,
            policy=load_promotion_gate_policy(args.policy),
            candidate_model_version=args.candidate_model_version,
            gate_code_commit=_git_commit(),
            gate_environment_lock_sha256=sha256_file(args.environment_lock),
        )
        report = persist_promotion_report(report, output_path)
    except (ChallengerRunError, PromotionGateError) as exc:
        parser.error(str(exc))
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
