"""Owner-gated, immutable RT-4 challenger-run evidence helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from pydantic import ValidationError

from marketreason.contracts.retraining import (
    ChallengerEvaluationReport,
    ChallengerLaunchApproval,
    ChallengerRunInputs,
    ChallengerRunReport,
    ChallengerRunRequest,
    MonitoringReport,
    RetrainState,
)


class ChallengerRunError(RuntimeError):
    """Raised when challenger evidence is unauthorized, inconsistent, or mutable."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ChallengerRunError(f"cannot hash challenger input {path}: {exc}") from exc
    return digest.hexdigest()


def sha256_config_dir(path: str | Path) -> str:
    root = Path(path)
    digest = hashlib.sha256()
    for name in ("data.yaml", "model.yaml", "train.yaml"):
        file_path = root / name
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(file_path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_launch_approval(path: str | Path) -> ChallengerLaunchApproval:
    try:
        return ChallengerLaunchApproval.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise ChallengerRunError(f"cannot load challenger launch approval {path}: {exc}") from exc


def validate_launch_evidence(
    monitoring_report: MonitoringReport,
    inputs: ChallengerRunInputs,
) -> None:
    decision = monitoring_report.decision
    if (
        decision.new_state is not RetrainState.ELIGIBLE
        or not decision.eligible
        or not decision.owner_action_required
        or decision.allowed_next_action != "review_challenger_launch"
    ):
        raise ChallengerRunError(
            "monitoring evidence is not eligible for an owner-approved challenger launch"
        )
    if not monitoring_report.data_lineage_verified or monitoring_report.gold_snapshot is None:
        raise ChallengerRunError("challenger launch requires verified canonical gold lineage")
    if monitoring_report.report_id != inputs.monitoring_report_id:
        raise ChallengerRunError("monitoring report ID differs from challenger inputs")
    if monitoring_report.decision.decision_id != inputs.monitoring_decision_id:
        raise ChallengerRunError("monitoring decision ID differs from challenger inputs")
    if monitoring_report.dataset_version != inputs.dataset_version:
        raise ChallengerRunError("monitoring and training dataset versions differ")
    if monitoring_report.dataset_sha256 != inputs.graph_arrays_sha256:
        raise ChallengerRunError("monitoring graph-array digest differs from challenger inputs")
    if Path(monitoring_report.dataset_path).resolve() != Path(inputs.graph_arrays_path).resolve():
        raise ChallengerRunError("monitoring graph-array path differs from challenger inputs")
    if monitoring_report.gold_snapshot != inputs.gold_snapshot:
        raise ChallengerRunError("monitoring and challenger gold snapshot references differ")
    if (
        monitoring_report.prediction_batch is not None
        and not monitoring_report.prediction_lineage_verified
    ):
        raise ChallengerRunError("supplied prediction/outcome evidence has invalid lineage")


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def build_challenger_request(
    *,
    approval: ChallengerLaunchApproval,
    inputs: ChallengerRunInputs,
    output_root: str | Path,
    expected_champion_bundle_sha256: str | None,
) -> ChallengerRunRequest:
    seed_payload = {
        "approval": approval.model_dump(mode="json"),
        "inputs": inputs.model_dump(mode="json"),
        "expected_champion_bundle_sha256": expected_champion_bundle_sha256,
    }
    run_id = hashlib.sha256(_canonical_json(seed_payload)).hexdigest()[:24]
    candidate_output_dir = (
        Path(output_root).resolve() / "challengers" / f"run_id={run_id}" / "candidate"
    )
    try:
        return ChallengerRunRequest(
            run_id=run_id,
            launch_approval=approval,
            inputs=inputs,
            candidate_output_dir=str(candidate_output_dir),
            expected_champion_bundle_sha256=expected_champion_bundle_sha256,
        )
    except ValidationError as exc:
        raise ChallengerRunError(
            f"challenger launch approval does not bind exact inputs: {exc}"
        ) from exc


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temp_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise ChallengerRunError(f"cannot persist challenger evidence {path}: {exc}") from exc


def persist_challenger_request(
    request: ChallengerRunRequest,
    path: str | Path,
) -> ChallengerRunRequest:
    path = Path(path)
    if path.exists():
        try:
            existing = ChallengerRunRequest.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise ChallengerRunError(
                f"cannot load existing challenger request {path}: {exc}"
            ) from exc
        if existing != request:
            raise ChallengerRunError(
                "existing challenger request conflicts with deterministic run ID"
            )
        return existing
    _atomic_write(path, (request.model_dump_json(indent=2) + "\n").encode())
    return request


def load_challenger_evaluation(path: str | Path) -> ChallengerEvaluationReport:
    try:
        return ChallengerEvaluationReport.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise ChallengerRunError(f"cannot load challenger evaluation {path}: {exc}") from exc


def persist_challenger_evaluation(
    report: ChallengerEvaluationReport,
    path: str | Path,
) -> ChallengerEvaluationReport:
    path = Path(path)
    if path.exists():
        existing = load_challenger_evaluation(path)
        if existing != report:
            raise ChallengerRunError(
                "existing challenger evaluation conflicts with immutable inputs"
            )
        return existing
    _atomic_write(path, (report.model_dump_json(indent=2) + "\n").encode())
    return report


def load_challenger_report(path: str | Path) -> ChallengerRunReport:
    try:
        return ChallengerRunReport.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise ChallengerRunError(f"cannot load challenger report {path}: {exc}") from exc


def persist_challenger_report(
    report: ChallengerRunReport,
    path: str | Path,
) -> ChallengerRunReport:
    path = Path(path)
    if path.exists():
        existing = load_challenger_report(path)
        if existing != report:
            raise ChallengerRunError(
                "existing challenger report conflicts with deterministic run ID"
            )
        return existing
    _atomic_write(path, (report.model_dump_json(indent=2) + "\n").encode())
    return report
