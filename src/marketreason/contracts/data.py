"""Versioned point-in-time data, security-master, and dataset contracts."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from .base import ContractModel


class QualityFlag(str, Enum):
    VERIFIED = "verified"
    ESTIMATED = "estimated"
    LOW_CONFIDENCE = "low_confidence"
    STALE = "stale"


class RightsClass(str, Enum):
    UNKNOWN = "unknown"
    PUBLIC_PRIMARY = "public_primary"
    LICENSED_INTERNAL = "licensed_internal"
    LICENSED_DISPLAY = "licensed_display"
    LICENSED_TRAINING = "licensed_training"


class PriceAdjustment(str, Enum):
    RAW = "raw"
    SPLIT_ADJUSTED = "split_adjusted"
    TOTAL_RETURN_ADJUSTED = "total_return_adjusted"


class EvidenceTimes(ContractModel):
    effective_at_utc: AwareDatetime
    available_at_utc: AwareDatetime
    retrieved_at_utc: AwareDatetime

    @model_validator(mode="after")
    def validate_causal_order(self) -> "EvidenceTimes":
        if self.available_at_utc < self.effective_at_utc:
            raise ValueError("available_at_utc must not precede effective_at_utc")
        if self.retrieved_at_utc < self.available_at_utc:
            raise ValueError("retrieved_at_utc must not precede available_at_utc")
        return self


class ObjectDigest(ContractModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    row_count: int | None = Field(default=None, ge=0)


class RawObjectRef(ContractModel):
    schema_version: Literal[1] = 1
    provider: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    retrieved_at_utc: AwareDatetime
    object_path: str = Field(min_length=1)
    object_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    media_type: str = Field(min_length=1)
    request_parameters: dict[str, str | int | float | bool | None]
    rights_class: RightsClass = RightsClass.UNKNOWN


class SecurityIdentity(ContractModel):
    """Compatibility view for a single dated listing identity."""

    issuer_id: str = Field(min_length=1)
    listing_id: str = Field(min_length=1)
    ticker: str = Field(min_length=1)
    mic: str = Field(min_length=4, max_length=4)
    currency: str = Field(min_length=3, max_length=3)
    valid_from: date
    valid_to: date | None = None
    cik: str | None = None
    figi: str | None = None

    @model_validator(mode="after")
    def validate_identity(self) -> "SecurityIdentity":
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError("valid_to must not precede valid_from")
        return self


class CanonicalBar(ContractModel):
    schema_version: Literal[1] = 1
    issuer_id: str = Field(min_length=1)
    listing_id: str = Field(min_length=1)
    ticker: str = Field(min_length=1)
    mic: str = Field(min_length=4, max_length=4)
    currency: str = Field(min_length=3, max_length=3)
    session_date: date
    times: EvidenceTimes
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)
    adjustment: PriceAdjustment = PriceAdjustment.RAW
    adjustment_version: str = "raw-v1"
    provider: str = Field(min_length=1)
    provider_record_id: str | None = None
    raw_object_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    quality_flag: QualityFlag
    rights_class: RightsClass = RightsClass.UNKNOWN

    @model_validator(mode="after")
    def validate_bar(self) -> "CanonicalBar":
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high must be greater than or equal to open, close, and low")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("low must be less than or equal to open, close, and high")
        return self


class DataBuildManifest(ContractModel):
    schema_version: Literal[1] = 1
    build_id: str = Field(min_length=1)
    layer: Literal["bronze", "silver", "gold"]
    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    schema_name: str = Field(min_length=1)
    schema_revision: str = Field(min_length=1)
    generated_at_utc: AwareDatetime
    available_cutoff_utc: AwareDatetime
    source_objects: list[ObjectDigest]
    output_objects: list[ObjectDigest]
    validation_status: Literal["passed", "failed"]
    validation_messages: list[str]
    rights_classes: list[RightsClass]


class ListingRecord(ContractModel):
    """A revisioned listing-validity record known at a declared availability time."""

    schema_version: Literal[1] = 1
    record_id: str = Field(min_length=1)
    record_version: int = Field(default=1, ge=1)
    issuer_id: str = Field(min_length=1)
    listing_id: str = Field(min_length=1)
    mic: str = Field(min_length=4, max_length=4)
    currency: str = Field(min_length=3, max_length=3)
    valid_from: date
    valid_to: date | None = None
    available_at_utc: AwareDatetime
    retrieved_at_utc: AwareDatetime
    source: str = Field(min_length=1)
    raw_object_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    cik: str | None = None
    figi: str | None = None
    rights_class: RightsClass = RightsClass.UNKNOWN

    @model_validator(mode="after")
    def validate_listing(self) -> "ListingRecord":
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError("valid_to must not precede valid_from")
        if self.retrieved_at_utc < self.available_at_utc:
            raise ValueError("retrieved_at_utc must not precede available_at_utc")
        return self


class ProviderIdentifierMapping(ContractModel):
    """A revisioned provider identifier mapped to one stable listing over an inclusive interval."""

    schema_version: Literal[1] = 1
    record_id: str = Field(min_length=1)
    record_version: int = Field(default=1, ge=1)
    provider: str = Field(min_length=1)
    identifier_type: str = Field(min_length=1)
    provider_identifier: str = Field(min_length=1)
    listing_id: str = Field(min_length=1)
    valid_from: date
    valid_to: date | None = None
    available_at_utc: AwareDatetime
    retrieved_at_utc: AwareDatetime
    raw_object_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    rights_class: RightsClass = RightsClass.UNKNOWN

    @model_validator(mode="after")
    def validate_mapping(self) -> "ProviderIdentifierMapping":
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError("valid_to must not precede valid_from")
        if self.retrieved_at_utc < self.available_at_utc:
            raise ValueError("retrieved_at_utc must not precede available_at_utc")
        return self


class SecurityMasterManifest(ContractModel):
    schema_version: Literal[1] = 1
    build_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    generated_at_utc: AwareDatetime
    available_cutoff_utc: AwareDatetime
    source_objects: list[ObjectDigest]
    listing_object: ObjectDigest
    mapping_object: ObjectDigest
    validation_status: Literal["passed", "failed"]
    validation_messages: list[str]
    rights_classes: list[RightsClass]


class EodCompletenessReport(ContractModel):
    schema_version: Literal[1] = 1
    calendar_name: str = Field(min_length=1)
    available_cutoff_utc: AwareDatetime
    start_session: date
    end_session: date
    expected_listing_ids: list[str] = Field(min_length=1)
    expected_rows: int = Field(ge=1)
    observed_rows: int = Field(ge=0)
    missing_rows: int = Field(ge=0)
    incomplete_sessions: list[date]
    complete_through_session: date | None
    label_horizon_calendar_days: int = Field(ge=1)
    latest_mature_snapshot_session: date | None

    @model_validator(mode="after")
    def validate_report(self) -> "EodCompletenessReport":
        if self.end_session < self.start_session:
            raise ValueError("end_session must not precede start_session")
        if self.expected_rows != self.observed_rows + self.missing_rows:
            raise ValueError("expected_rows must equal observed_rows plus missing_rows")
        if len(set(self.expected_listing_ids)) != len(self.expected_listing_ids):
            raise ValueError("expected_listing_ids must be unique")
        if self.complete_through_session is not None and not (
            self.start_session <= self.complete_through_session <= self.end_session
        ):
            raise ValueError("complete_through_session must be inside the report range")
        if self.latest_mature_snapshot_session is not None and not (
            self.start_session <= self.latest_mature_snapshot_session <= self.end_session
        ):
            raise ValueError("latest_mature_snapshot_session must be inside the report range")
        return self


class GoldSnapshotManifest(ContractModel):
    schema_version: Literal[1] = 1
    snapshot_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    schema_revision: str = "eod_gold_v1"
    generated_at_utc: AwareDatetime
    available_cutoff_utc: AwareDatetime
    start_session: date
    end_session: date
    calendar_name: str = Field(min_length=1)
    label_rule: str = Field(min_length=1)
    label_horizon_calendar_days: int = Field(ge=1)
    adjustment: PriceAdjustment
    security_master_build_id: str = Field(min_length=1)
    source_objects: list[ObjectDigest]
    output_objects: list[ObjectDigest]
    completeness: EodCompletenessReport
    validation_status: Literal["passed", "failed"]
    validation_messages: list[str]
    rights_classes: list[RightsClass]
    code_commit: str | None = None
    environment_lock_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def validate_snapshot(self) -> "GoldSnapshotManifest":
        if self.end_session < self.start_session:
            raise ValueError("end_session must not precede start_session")
        if self.completeness.available_cutoff_utc != self.available_cutoff_utc:
            raise ValueError("completeness cutoff must match the gold snapshot cutoff")
        if self.completeness.start_session != self.start_session:
            raise ValueError("completeness start_session must match the gold snapshot")
        if self.completeness.end_session != self.end_session:
            raise ValueError("completeness end_session must match the gold snapshot")
        if self.completeness.calendar_name != self.calendar_name:
            raise ValueError("completeness calendar must match the gold snapshot")
        return self


class GoldSnapshotReference(ContractModel):
    manifest_path: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    snapshot_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    available_cutoff_utc: AwareDatetime
    security_master_build_id: str = Field(min_length=1)
    validation_status: Literal["passed", "failed"]
    completeness: EodCompletenessReport


class GraphTensorManifest(ContractModel):
    """Immutable lineage from one gold observation snapshot to model-ready graph tensors."""

    schema_version: Literal[1] = 1
    build_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    feature_schema_version: str = Field(min_length=1)
    feature_names: list[str] = Field(min_length=1)
    feature_schema_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    generated_at_utc: AwareDatetime
    available_cutoff_utc: AwareDatetime
    start_session: date
    end_session: date
    calendar_name: str = Field(min_length=1)
    label_rule: str = Field(min_length=1)
    forecast_horizon_days: int = Field(ge=1)
    lookback: int = Field(ge=1)
    stride: int = Field(ge=1)
    topk: int = Field(ge=1)
    corr_window: int = Field(ge=2)
    use_abs_corr: bool
    market_proxy_listing_id: str = Field(min_length=1)
    node_identity: Literal["listing_id"] = "listing_id"
    listing_ids: list[str] = Field(min_length=1)
    ticker_labels: list[str] = Field(min_length=1)
    gold_snapshot_id: str = Field(min_length=1)
    gold_manifest_path: str = Field(min_length=1)
    gold_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    gold_observations: ObjectDigest
    gold_to_tensor_lineage_verified: Literal[True] = True
    stable_outputs: dict[str, str] = Field(default_factory=dict)
    versioned_outputs: dict[str, str] = Field(min_length=2)
    output_sha256: dict[str, str] = Field(min_length=2)
    shape_summary: dict[str, list[int] | int | str | bool | None]
    mask_semantics: dict[str, str] = Field(min_length=3)
    excluded_snapshot_count: int = Field(ge=0)
    validation_status: Literal["passed"]
    validation_messages: list[str] = Field(min_length=1)
    code_commit: str = Field(pattern=r"^[a-f0-9]{40}$")
    environment_lock_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def validate_graph_tensor_manifest(self) -> "GraphTensorManifest":
        if self.end_session < self.start_session:
            raise ValueError("end_session must not precede start_session")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique")
        if len(set(self.listing_ids)) != len(self.listing_ids):
            raise ValueError("listing_ids must be unique")
        if len(self.ticker_labels) != len(self.listing_ids):
            raise ValueError("ticker_labels must align one-to-one with listing_ids")
        required_outputs = {"arrays", "dataset"}
        if not required_outputs.issubset(self.versioned_outputs):
            raise ValueError("versioned_outputs must include arrays and dataset")
        if set(self.output_sha256) != required_outputs:
            raise ValueError("output_sha256 must contain exactly arrays and dataset")
        invalid_hashes = [
            name
            for name, digest in self.output_sha256.items()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)
        ]
        if invalid_hashes:
            raise ValueError(f"invalid output hashes: {sorted(invalid_hashes)}")
        if self.market_proxy_listing_id not in self.listing_ids:
            raise ValueError("market_proxy_listing_id must be present in listing_ids")
        return self
