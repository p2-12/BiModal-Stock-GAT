"""Contracts for EOD session completeness and label-maturity controls."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from .base import ContractModel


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
