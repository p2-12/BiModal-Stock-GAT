"""Deterministic RT-5 multi-metric promotion-gate evidence."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import yaml
from pydantic import ValidationError

from marketreason.contracts.retraining import (
    ChallengerEvaluationReport,
    GateComparison,
    GateOutcome,
    GatePolicyStatus,
    MetricGate,
    PromotionGateDefinition,
    PromotionGatePolicy,
    PromotionReport,
)
from marketreason.retraining.challenger import (
    ChallengerRunError,
    load_challenger_evaluation,
    load_challenger_report,
    sha256_file,
)


class PromotionGateError(RuntimeError):
    """Raised when RT-5 evidence is unreadable, inconsistent, or mutable."""


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def load_promotion_gate_policy(path: str | Path) -> PromotionGatePolicy:
    try:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return PromotionGatePolicy.model_validate(payload)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise PromotionGateError(f"cannot load promotion gate policy {path}: {exc}") from exc


def load_promotion_report(path: str | Path) -> PromotionReport:
    try:
        return PromotionReport.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise PromotionGateError(f"cannot load promotion report {path}: {exc}") from exc


def persist_promotion_report(report: PromotionReport, path: str | Path) -> PromotionReport:
    path = Path(path)
    if path.exists():
        existing = load_promotion_report(path)
        if existing != report:
            raise PromotionGateError(
                f"immutable promotion report already exists with different evidence: {path}"
            )
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = report.model_dump(mode="json")
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temp_name = stream.name
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise PromotionGateError(f"cannot persist promotion report {path}: {exc}") from exc
    return load_promotion_report(path)


def _metric_value(report: ChallengerEvaluationReport, metric_name: str) -> float | None:
    scope, separator, name = metric_name.partition(".")
    if not separator:
        scope = "metrics"
        name = metric_name
    sources: dict[str, dict[str, float]] = {
        "metrics": report.metrics,
        "baseline_metrics": report.baseline_metrics,
        "research_metrics": report.research_metrics,
        "operational_metrics": report.operational_metrics,
    }
    if scope == "segment_metrics":
        segment, nested_separator, nested_name = name.partition(".")
        if not nested_separator:
            return None
        value = report.segment_metrics.get(segment, {}).get(nested_name)
    else:
        value = sources.get(scope, {}).get(name)
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def evaluate_metric_gate(
    definition: PromotionGateDefinition,
    *,
    candidate: ChallengerEvaluationReport,
    champion: ChallengerEvaluationReport | None,
) -> MetricGate:
    candidate_value = _metric_value(candidate, definition.metric_name)
    champion_value = (
        _metric_value(champion, definition.metric_name) if champion is not None else None
    )
    relative = definition.comparison in {
        GateComparison.MINIMUM_IMPROVEMENT,
        GateComparison.NON_INFERIORITY,
    }
    if candidate_value is None or (relative and champion_value is None):
        missing = ["candidate" if candidate_value is None else "champion"]
        if candidate_value is None and relative and champion_value is None:
            missing = ["candidate", "champion"]
        return MetricGate(
            gate_id=definition.gate_id,
            metric_name=definition.metric_name,
            comparison=definition.comparison,
            direction=definition.direction,
            champion_value=champion_value,
            candidate_value=candidate_value,
            minimum_delta=definition.minimum_delta,
            maximum_regression=definition.maximum_regression,
            absolute_threshold=definition.absolute_threshold,
            required=definition.required,
            segment=definition.segment,
            outcome=GateOutcome.INCONCLUSIVE,
            reason=f"missing finite {' and '.join(missing)} metric evidence",
        )

    observed_delta: float | None = None
    if relative:
        assert champion_value is not None
        observed_delta = (
            candidate_value - champion_value
            if definition.direction == "higher_is_better"
            else champion_value - candidate_value
        )
        if definition.comparison is GateComparison.MINIMUM_IMPROVEMENT:
            passed = observed_delta >= definition.minimum_delta
            threshold_text = f"required improvement {definition.minimum_delta:.12g}"
        else:
            passed = observed_delta >= -definition.maximum_regression
            threshold_text = f"maximum regression {definition.maximum_regression:.12g}"
    else:
        assert definition.absolute_threshold is not None
        if definition.comparison is GateComparison.MINIMUM_ABSOLUTE:
            passed = candidate_value >= definition.absolute_threshold
            threshold_text = f"minimum absolute value {definition.absolute_threshold:.12g}"
        else:
            passed = candidate_value <= definition.absolute_threshold
            threshold_text = f"maximum absolute value {definition.absolute_threshold:.12g}"

    return MetricGate(
        gate_id=definition.gate_id,
        metric_name=definition.metric_name,
        comparison=definition.comparison,
        direction=definition.direction,
        champion_value=champion_value,
        candidate_value=candidate_value,
        observed_delta=observed_delta,
        minimum_delta=definition.minimum_delta,
        maximum_regression=definition.maximum_regression,
        absolute_threshold=definition.absolute_threshold,
        required=definition.required,
        segment=definition.segment,
        outcome=GateOutcome.PASS if passed else GateOutcome.FAIL,
        reason=(
            f"candidate satisfies {threshold_text}"
            if passed
            else f"candidate does not satisfy {threshold_text}"
        ),
    )


def _integrity_outcome(
    *,
    candidate: ChallengerEvaluationReport,
    champion: ChallengerEvaluationReport | None,
    policy: PromotionGatePolicy,
    gold_to_tensor_lineage_verified: bool,
) -> tuple[GateOutcome, list[str]]:
    failures: list[str] = []
    inconclusive: list[str] = []
    if not gold_to_tensor_lineage_verified:
        failures.append("gold-to-tensor lineage is not verified")
    if not candidate.split_validation_passed:
        failures.append("candidate split validation failed")
    if candidate.test_snapshot_count < policy.minimum_test_snapshots:
        inconclusive.append("candidate test snapshot count is below policy minimum")
    if candidate.test_node_observations < policy.minimum_test_node_observations:
        inconclusive.append("candidate node-observation count is below policy minimum")
    if candidate.training_seed is None:
        inconclusive.append("candidate training seed is not recorded")
    if policy.minimum_seed_count > 1:
        inconclusive.append(
            "the current challenger report contains one seed; policy requires multiple seeds"
        )
    if champion is None:
        inconclusive.append("no champion evaluation is present for paired comparison")
    else:
        if not champion.split_validation_passed:
            failures.append("champion split validation failed")
        shared_fields = {
            "graph_dataset_sha256": (
                candidate.graph_dataset_sha256,
                champion.graph_dataset_sha256,
            ),
            "dataset_version": (candidate.dataset_version, champion.dataset_version),
            "test_window": (candidate.test_window, champion.test_window),
            "test_snapshot_count": (
                candidate.test_snapshot_count,
                champion.test_snapshot_count,
            ),
            "test_node_observations": (
                candidate.test_node_observations,
                champion.test_node_observations,
            ),
            "label_horizon_calendar_days": (
                candidate.label_horizon_calendar_days,
                champion.label_horizon_calendar_days,
            ),
            "embargo_calendar_days": (
                candidate.embargo_calendar_days,
                champion.embargo_calendar_days,
            ),
        }
        mismatched = [name for name, values in shared_fields.items() if values[0] != values[1]]
        if mismatched:
            failures.append(f"candidate/champion evaluation frames differ: {sorted(mismatched)}")
        if policy.require_identical_evaluation_slice:
            if (
                candidate.evaluation_slice_sha256 is None
                or champion.evaluation_slice_sha256 is None
            ):
                inconclusive.append("paired evaluation slice hashes are missing")
            elif candidate.evaluation_slice_sha256 != champion.evaluation_slice_sha256:
                failures.append("candidate/champion evaluation slice hashes differ")
    if failures:
        return GateOutcome.FAIL, [*failures, *inconclusive]
    if inconclusive:
        return GateOutcome.INCONCLUSIVE, inconclusive
    return GateOutcome.PASS, []


def _combine_outcomes(
    *, integrity: GateOutcome, gates: list[MetricGate], policy: PromotionGatePolicy
) -> GateOutcome:
    required = [gate for gate in gates if gate.required]
    if integrity is GateOutcome.FAIL or any(gate.outcome is GateOutcome.FAIL for gate in required):
        return GateOutcome.FAIL
    if (
        integrity is GateOutcome.INCONCLUSIVE
        or any(gate.outcome is GateOutcome.INCONCLUSIVE for gate in required)
        or policy.status is GatePolicyStatus.FIXTURE_ONLY
    ):
        return GateOutcome.INCONCLUSIVE
    return GateOutcome.PASS


def build_promotion_report(
    *,
    challenger_report_path: str | Path,
    policy: PromotionGatePolicy,
    candidate_model_version: str | None = None,
    gate_code_commit: str | None = None,
    gate_environment_lock_sha256: str | None = None,
) -> PromotionReport:
    challenger_path = Path(challenger_report_path).resolve()
    try:
        challenger = load_challenger_report(challenger_path)
        challenger_sha256 = sha256_file(challenger_path)
        candidate_path = Path(challenger.candidate_evaluation_path).resolve()
        candidate_sha256 = sha256_file(candidate_path)
        if candidate_sha256 != challenger.candidate_evaluation_sha256:
            raise PromotionGateError("candidate evaluation digest differs from challenger report")
        candidate = load_challenger_evaluation(candidate_path)
        if candidate != challenger.candidate_evaluation:
            raise PromotionGateError("candidate evaluation payload differs from challenger report")

        champion = None
        champion_sha256 = None
        if challenger.champion_evaluation_path is not None:
            champion_path = Path(challenger.champion_evaluation_path).resolve()
            champion_sha256 = sha256_file(champion_path)
            if champion_sha256 != challenger.champion_evaluation_sha256:
                raise PromotionGateError(
                    "champion evaluation digest differs from challenger report"
                )
            champion = load_challenger_evaluation(champion_path)
            if champion != challenger.champion_evaluation:
                raise PromotionGateError(
                    "champion evaluation payload differs from challenger report"
                )
    except ChallengerRunError as exc:
        raise PromotionGateError(str(exc)) from exc

    gates = [
        evaluate_metric_gate(definition, candidate=candidate, champion=champion)
        for definition in policy.gates
    ]
    integrity_outcome, limitations = _integrity_outcome(
        candidate=candidate,
        champion=champion,
        policy=policy,
        gold_to_tensor_lineage_verified=challenger.gold_to_tensor_lineage_verified,
    )
    gates.insert(
        0,
        MetricGate(
            gate_id="integrity-evaluation-frame",
            metric_name="integrity.evaluation_frame",
            comparison=GateComparison.MINIMUM_ABSOLUTE,
            direction="higher_is_better",
            candidate_value=(1.0 if integrity_outcome is GateOutcome.PASS else 0.0),
            absolute_threshold=1.0,
            required=True,
            outcome=integrity_outcome,
            reason=(
                "gold lineage, causal split, sample, seed, and paired-slice checks pass"
                if integrity_outcome is GateOutcome.PASS
                else "; ".join(limitations)
            ),
        ),
    )
    if policy.status is GatePolicyStatus.FIXTURE_ONLY:
        limitations.append(
            "promotion gate policy is fixture-only and cannot authorize owner promotion review"
        )
    automated_outcome = _combine_outcomes(
        integrity=integrity_outcome,
        gates=gates,
        policy=policy,
    )
    seed_payload = {
        "challenger_report_sha256": challenger_sha256,
        "policy": policy.model_dump(mode="json"),
        "candidate_model_version": candidate_model_version,
        "gate_code_commit": gate_code_commit,
        "gate_environment_lock_sha256": gate_environment_lock_sha256,
    }
    report_id = hashlib.sha256(_canonical_json(seed_payload)).hexdigest()[:24]
    return PromotionReport(
        report_id=report_id,
        challenger_run_id=challenger.run_id,
        challenger_report_path=str(challenger_path),
        challenger_report_sha256=challenger_sha256,
        candidate_bundle_sha256=challenger.candidate_bundle.bundle_sha256,
        current_champion_sha256=(champion.bundle.bundle_sha256 if champion is not None else None),
        candidate_evaluation_id=candidate.evaluation_id,
        candidate_evaluation_sha256=candidate_sha256,
        champion_evaluation_id=(champion.evaluation_id if champion is not None else None),
        champion_evaluation_sha256=champion_sha256,
        evaluation_slice_sha256=candidate.evaluation_slice_sha256,
        gate_code_commit=gate_code_commit,
        gate_environment_lock_sha256=gate_environment_lock_sha256,
        gate_policy=policy,
        candidate_model_version=candidate_model_version,
        gates=gates,
        automated_outcome=automated_outcome,
        owner_review_ready=automated_outcome is GateOutcome.PASS,
        limitations=limitations,
        generated_at_utc=challenger.completed_at_utc,
    )
