"""Owner-gated RT-4 validation -> train -> evaluate -> report composition."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from marketreason.contracts.data import GraphTensorManifest
from marketreason.contracts.retraining import (
    ChallengerRunInputs,
    ChallengerRunReport,
    ModelBundleReference,
)
from marketreason.data.gold import gold_snapshot_reference, load_gold_snapshot_manifest
from marketreason.retraining.challenger import (
    ChallengerRunError,
    build_challenger_request,
    load_challenger_report,
    load_launch_approval,
    persist_challenger_evaluation,
    persist_challenger_report,
    persist_challenger_request,
    sha256_config_dir,
    sha256_file,
    validate_launch_evidence,
)
from marketreason.retraining.monitor import load_monitoring_report
from src.config import load_config
from src.pipeline.evaluate import evaluate_local_bundle
from src.pipeline.promote import BundlePointer, inspect_bundle, load_bundle_pointer

CommandRunner = Callable[[list[str]], None]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ChallengerRunError(f"cannot read JSON input {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ChallengerRunError(f"JSON input must contain an object: {path}")
    return payload


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ChallengerRunError(f"cannot resolve the code commit: {exc}") from exc


def _require_clean_worktree() -> None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ChallengerRunError(f"cannot inspect the Git worktree: {exc}") from exc
    if result.stdout.strip():
        raise ChallengerRunError(
            "challenger inspection/execution requires a clean committed worktree"
        )


def _declared_output_paths(payload: dict[str, Any]) -> set[Path]:
    paths: set[Path] = set()
    for section in ("stable_outputs", "versioned_outputs"):
        values = payload.get(section, {})
        if isinstance(values, dict):
            for value in values.values():
                if isinstance(value, str) and value:
                    paths.add(Path(value).resolve())
    return paths


def _load_champion(pointer_path: str | Path | None) -> tuple[BundlePointer | None, str | None]:
    if pointer_path is None:
        return None, None
    path = Path(pointer_path)
    if not path.exists():
        return None, None
    pointer = load_bundle_pointer(path)
    return pointer, pointer.bundle_sha256


def build_challenger_inputs(
    *,
    monitoring_report_path: str | Path,
    gold_manifest_path: str | Path,
    graph_arrays_path: str | Path,
    graph_dataset_path: str | Path,
    dataset_manifest_path: str | Path,
    config_dir: str | Path,
    environment_lock_path: str | Path,
) -> ChallengerRunInputs:
    monitor_path = Path(monitoring_report_path).resolve()
    gold_path = Path(gold_manifest_path).resolve()
    arrays_path = Path(graph_arrays_path).resolve()
    dataset_path = Path(graph_dataset_path).resolve()
    dataset_manifest_file = Path(dataset_manifest_path).resolve()
    config_path = Path(config_dir).resolve()
    lock_path = Path(environment_lock_path).resolve()

    monitoring_report = load_monitoring_report(monitor_path)
    gold_manifest = load_gold_snapshot_manifest(gold_path)
    gold_reference = gold_snapshot_reference(gold_path)
    dataset_manifest = _read_json(dataset_manifest_file)
    cfg = load_config(config_path)

    declared_paths = _declared_output_paths(dataset_manifest)
    if arrays_path not in declared_paths or dataset_path not in declared_paths:
        raise ChallengerRunError(
            "graph arrays and training dataset must both be declared dataset-manifest outputs"
        )
    if dataset_manifest.get("dataset_version") != cfg.data.dataset_version:
        raise ChallengerRunError("dataset manifest and configuration versions differ")
    if dataset_manifest.get("feature_schema_version") != cfg.data.feature_schema_version:
        raise ChallengerRunError("dataset manifest and configuration feature schemas differ")
    if dataset_manifest.get("label_rule") != gold_manifest.label_rule:
        raise ChallengerRunError("dataset and gold label rules differ")
    if dataset_manifest.get("forecast_horizon_days") != gold_manifest.label_horizon_calendar_days:
        raise ChallengerRunError("dataset and gold label horizons differ")
    if cfg.data.forecast_horizon_days != gold_manifest.label_horizon_calendar_days:
        raise ChallengerRunError("configuration and gold label horizons differ")
    if cfg.data.embargo_days < cfg.data.forecast_horizon_days:
        raise ChallengerRunError("training embargo must cover the complete label horizon")

    arrays_sha256 = sha256_file(arrays_path)
    dataset_sha256 = sha256_file(dataset_path)
    lineage_verified = False
    if dataset_manifest.get("gold_to_tensor_lineage_verified") is True:
        try:
            graph_manifest = GraphTensorManifest.model_validate(dataset_manifest)
        except ValidationError as exc:
            raise ChallengerRunError(
                f"dataset manifest claims verified gold lineage but is invalid: {exc}"
            ) from exc
        exact_lineage = (
            graph_manifest.gold_snapshot_id == gold_manifest.snapshot_id
            and graph_manifest.gold_manifest_sha256 == gold_reference.manifest_sha256
            and Path(graph_manifest.versioned_outputs["arrays"]).resolve() == arrays_path
            and Path(graph_manifest.versioned_outputs["dataset"]).resolve() == dataset_path
            and graph_manifest.output_sha256["arrays"] == arrays_sha256
            and graph_manifest.output_sha256["dataset"] == dataset_sha256
        )
        if not exact_lineage:
            raise ChallengerRunError(
                "dataset manifest verified-lineage claim does not match exact gold and outputs"
            )
        lineage_verified = True
    inputs = ChallengerRunInputs(
        graph_dataset_path=str(dataset_path),
        graph_dataset_sha256=dataset_sha256,
        graph_arrays_path=str(arrays_path),
        graph_arrays_sha256=arrays_sha256,
        dataset_manifest_path=str(dataset_manifest_file),
        dataset_manifest_sha256=sha256_file(dataset_manifest_file),
        dataset_version=cfg.data.dataset_version,
        feature_schema_version=cfg.data.feature_schema_version,
        label_rule=gold_manifest.label_rule,
        label_horizon_calendar_days=gold_manifest.label_horizon_calendar_days,
        embargo_calendar_days=cfg.data.embargo_days,
        gold_snapshot=gold_reference,
        monitoring_report_path=str(monitor_path),
        monitoring_report_sha256=sha256_file(monitor_path),
        monitoring_report_id=monitoring_report.report_id,
        monitoring_decision_id=monitoring_report.decision.decision_id,
        config_dir=str(config_path),
        config_sha256=sha256_config_dir(config_path),
        environment_lock_path=str(lock_path),
        environment_lock_sha256=sha256_file(lock_path),
        code_commit=_git_commit(),
        seed=cfg.train.seed,
        gold_to_tensor_lineage_verified=lineage_verified,
    )
    validate_launch_evidence(monitoring_report, inputs)
    return inputs


def _run_command(command: list[str]) -> None:
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ChallengerRunError(f"challenger command failed: {' '.join(command)}") from exc


def execute_challenger(
    *,
    inputs: ChallengerRunInputs,
    launch_approval_path: str | Path,
    output_root: str | Path,
    champion_pointer_path: str | Path | None,
    command_runner: CommandRunner = _run_command,
) -> ChallengerRunReport:
    approval = load_launch_approval(launch_approval_path)
    champion_pointer, champion_sha256 = _load_champion(champion_pointer_path)
    request = build_challenger_request(
        approval=approval,
        inputs=inputs,
        output_root=output_root,
        expected_champion_bundle_sha256=champion_sha256,
    )
    run_dir = Path(request.candidate_output_dir).parent
    request_path = run_dir / "request.json"
    report_path = run_dir / "report.json"
    if report_path.exists():
        report = load_challenger_report(report_path)
        if report.run_id != request.run_id:
            raise ChallengerRunError(
                "existing challenger report has the wrong deterministic run ID"
            )
        if Path(report.request_path).resolve() != request_path.resolve():
            raise ChallengerRunError("existing challenger report references the wrong request path")
        if report.request_sha256 != sha256_file(request_path):
            raise ChallengerRunError("existing challenger report request digest is invalid")
        if report.candidate_evaluation_sha256 != sha256_file(report.candidate_evaluation_path):
            raise ChallengerRunError("existing candidate evaluation digest is invalid")
        if (
            report.champion_evaluation_path is not None
            and report.champion_evaluation_sha256 != sha256_file(report.champion_evaluation_path)
        ):
            raise ChallengerRunError("existing champion evaluation digest is invalid")
        candidate = inspect_bundle(
            report.candidate_bundle.bundle_dir,
            require_promotable=False,
        )
        if (
            candidate.bundle_sha256 != report.candidate_bundle.bundle_sha256
            or candidate.file_sha256 != report.candidate_bundle.file_sha256
        ):
            raise ChallengerRunError("existing challenger candidate bundle digest is invalid")
        return report

    persist_challenger_request(request, request_path)
    candidate_dir = Path(request.candidate_output_dir)
    if candidate_dir.exists() and any(candidate_dir.iterdir()):
        raise ChallengerRunError(
            "partial challenger candidate exists without a report; inspect it before retrying"
        )

    command_runner(
        [
            sys.executable,
            "-m",
            "src.pipeline.train",
            "--config-dir",
            inputs.config_dir,
            "--dataset",
            inputs.graph_dataset_path,
            "--output-dir",
            request.candidate_output_dir,
            "--run-baselines",
            "--challenger-request",
            str(request_path),
        ]
    )
    candidate_descriptor = inspect_bundle(candidate_dir, require_promotable=False)
    candidate_evaluation_path = run_dir / "candidate_evaluation.json"
    candidate_evaluation = evaluate_local_bundle(
        config_dir=inputs.config_dir,
        dataset_path=inputs.graph_dataset_path,
        bundle_dir=candidate_dir,
        subject="candidate",
        output_path=candidate_evaluation_path,
    )
    persist_challenger_evaluation(candidate_evaluation, candidate_evaluation_path)
    champion_evaluation = None
    champion_evaluation_path = None
    if champion_pointer is not None and champion_pointer_path is not None:
        champion_evaluation_path = run_dir / "champion_evaluation.json"
        champion_evaluation = evaluate_local_bundle(
            config_dir=inputs.config_dir,
            dataset_path=inputs.graph_dataset_path,
            bundle_dir=champion_pointer.resolved_bundle_dir(champion_pointer_path),
            subject="champion",
            output_path=champion_evaluation_path,
            split_bundle_dir=candidate_dir,
        )
        persist_challenger_evaluation(champion_evaluation, champion_evaluation_path)

    limitations = [
        "RT-4 records evaluation evidence but does not implement RT-5 promotion gates.",
        "A completed run is not owner approval to promote and performs no publication.",
        "The current slice uses one configured seed and one untouched temporal holdout.",
    ]
    if not inputs.gold_to_tensor_lineage_verified:
        limitations.append(
            "The legacy graph tensor is not proven to be derived from the selected gold snapshot; "
            "promotion inspection is blocked."
        )
    report = ChallengerRunReport(
        run_id=request.run_id,
        launch_decision_id=approval.decision_id,
        completed_at_utc=datetime.now(timezone.utc),
        request_path=str(request_path.resolve()),
        request_sha256=sha256_file(request_path),
        candidate_bundle=ModelBundleReference(
            bundle_dir=candidate_descriptor.bundle_dir,
            bundle_sha256=candidate_descriptor.bundle_sha256,
            file_sha256=candidate_descriptor.file_sha256,
        ),
        candidate_evaluation=candidate_evaluation,
        candidate_evaluation_path=str(candidate_evaluation_path.resolve()),
        candidate_evaluation_sha256=sha256_file(candidate_evaluation_path),
        champion_evaluation=champion_evaluation,
        champion_evaluation_path=(
            str(champion_evaluation_path.resolve())
            if champion_evaluation_path is not None
            else None
        ),
        champion_evaluation_sha256=(
            sha256_file(champion_evaluation_path) if champion_evaluation_path is not None else None
        ),
        gold_to_tensor_lineage_verified=inputs.gold_to_tensor_lineage_verified,
        limitations=limitations,
    )
    return persist_challenger_report(report, report_path)


def _add_evidence_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--monitor-report", required=True)
    parser.add_argument("--gold-manifest", required=True)
    parser.add_argument("--graph-arrays", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--environment-lock", default="uv.lock")
    parser.add_argument("--champion-pointer", default="artifacts/current_bundle.json")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect or execute an immutable owner-gated RT-4 challenger without publication."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inspect_command = commands.add_parser(
        "inspect",
        help="print exact hashes an owner launch approval must bind",
    )
    _add_evidence_arguments(inspect_command)
    run_command = commands.add_parser(
        "run",
        help="train and evaluate only after exact owner launch approval",
    )
    _add_evidence_arguments(run_command)
    run_command.add_argument("--launch-approval", required=True)
    run_command.add_argument("--output-root", default="artifacts")
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        _require_clean_worktree()
        inputs = build_challenger_inputs(
            monitoring_report_path=args.monitor_report,
            gold_manifest_path=args.gold_manifest,
            graph_arrays_path=args.graph_arrays,
            graph_dataset_path=args.dataset,
            dataset_manifest_path=args.dataset_manifest,
            config_dir=args.config_dir,
            environment_lock_path=args.environment_lock,
        )
        _champion, champion_sha256 = _load_champion(args.champion_pointer)
        if args.command == "inspect":
            payload = {
                "eligible_for_owner_launch_review": True,
                "inputs": inputs.model_dump(mode="json"),
                "approval_bindings": {
                    "monitoring_report_id": inputs.monitoring_report_id,
                    "monitoring_decision_id": inputs.monitoring_decision_id,
                    "monitoring_report_sha256": inputs.monitoring_report_sha256,
                    "training_dataset_sha256": inputs.graph_dataset_sha256,
                    "dataset_manifest_sha256": inputs.dataset_manifest_sha256,
                    "gold_snapshot_id": inputs.gold_snapshot.snapshot_id,
                    "gold_manifest_sha256": inputs.gold_snapshot.manifest_sha256,
                    "config_sha256": inputs.config_sha256,
                    "expected_champion_bundle_sha256": champion_sha256,
                },
                "owner_launch_approval_required": True,
                "publication_performed": False,
            }
        else:
            payload = execute_challenger(
                inputs=inputs,
                launch_approval_path=args.launch_approval,
                output_root=args.output_root,
                champion_pointer_path=args.champion_pointer,
            ).model_dump(mode="json")
    except ChallengerRunError as exc:
        parser.error(str(exc))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
