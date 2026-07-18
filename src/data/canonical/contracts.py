from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from src.data.contracts.schemas import QualityFlag


class CanonicalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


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


class SecurityIdentity(CanonicalModel):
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


class EvidenceTimes(CanonicalModel):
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


class RawObjectRef(CanonicalModel):
    schema_version: Literal[1] = 1
    provider: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    retrieved_at_utc: AwareDatetime
    object_path: str = Field(min_length=1)
    object_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    media_type: str = Field(min_length=1)
    request_parameters: dict[str, str | int | float | bool | None]
    rights_class: RightsClass = RightsClass.UNKNOWN


class CanonicalBar(CanonicalModel):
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


class ObjectDigest(CanonicalModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    row_count: int | None = Field(default=None, ge=0)


class DataBuildManifest(CanonicalModel):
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
