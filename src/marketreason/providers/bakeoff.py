"""Network-free provider fixture scoring without selecting a durable source."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, Field

from marketreason.contracts.base import ContractModel


class ProviderFixtureScore(ContractModel):
    provider: str = Field(min_length=1)
    domain: Literal["eod_prices", "sec_filings"]
    fixture_path: str = Field(min_length=1)
    fixture_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    record_count: int = Field(ge=0)
    schema_valid: bool
    effective_time_present: bool
    available_time_present: bool
    stable_provider_identity_present: bool
    correction_metadata_present: bool
    adjustment_policy_declared: bool
    score: float = Field(ge=0.0, le=1.0)
    findings: list[str]


class ProviderBakeoffReport(ContractModel):
    schema_version: Literal[1] = 1
    report_id: str = Field(min_length=1)
    evaluated_at_utc: AwareDatetime
    assessment_scope: Literal["offline_fixture_contract_only"] = "offline_fixture_contract_only"
    candidates: list[ProviderFixtureScore] = Field(min_length=1)
    news_included: Literal[False] = False
    news_decision_gate: Literal["D-017"] = "D-017"
    selected_provider: None = None
    owner_decision_required: Literal[True] = True


class ProviderBakeoffError(RuntimeError):
    """Raised when an offline fixture cannot be scored safely."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _score(
    *,
    provider: str,
    domain: Literal["eod_prices", "sec_filings"],
    path: Path,
    record_count: int,
    schema_valid: bool,
    effective_time_present: bool,
    available_time_present: bool,
    stable_provider_identity_present: bool,
    correction_metadata_present: bool,
    adjustment_policy_declared: bool,
    findings: list[str],
) -> ProviderFixtureScore:
    components = [
        schema_valid,
        effective_time_present,
        available_time_present,
        stable_provider_identity_present,
        correction_metadata_present,
        adjustment_policy_declared,
    ]
    return ProviderFixtureScore(
        provider=provider,
        domain=domain,
        fixture_path=str(path.resolve()),
        fixture_sha256=_sha256_file(path),
        record_count=record_count,
        schema_valid=schema_valid,
        effective_time_present=effective_time_present,
        available_time_present=available_time_present,
        stable_provider_identity_present=stable_provider_identity_present,
        correction_metadata_present=correction_metadata_present,
        adjustment_policy_declared=adjustment_policy_declared,
        score=sum(components) / len(components),
        findings=findings,
    )


def _alpha_vantage_score(path: Path) -> ProviderFixtureScore:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProviderBakeoffError(f"cannot parse Alpha Vantage fixture {path}: {exc}") from exc
    rows = payload.get("Time Series (Daily)", {})
    required = {"1. open", "2. high", "3. low", "4. close", "5. volume"}
    schema_valid = (
        isinstance(rows, dict)
        and bool(rows)
        and all(isinstance(row, dict) and required.issubset(row) for row in rows.values())
    )
    symbol = payload.get("Meta Data", {}).get("2. Symbol")
    return _score(
        provider="alpha_vantage",
        domain="eod_prices",
        path=path,
        record_count=len(rows) if isinstance(rows, dict) else 0,
        schema_valid=schema_valid,
        effective_time_present=bool(rows),
        available_time_present=False,
        stable_provider_identity_present=bool(symbol),
        correction_metadata_present=False,
        adjustment_policy_declared=False,
        findings=[
            "Daily fixture provides dated OHLCV rows and a provider symbol.",
            "Fixture does not expose provider availability, corrections, or adjustment metadata.",
        ],
    )


def _stooq_score(path: Path) -> ProviderFixtureScore:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            fields = set(reader.fieldnames or [])
    except OSError as exc:
        raise ProviderBakeoffError(f"cannot parse Stooq fixture {path}: {exc}") from exc
    required = {"Date", "Open", "High", "Low", "Close", "Volume"}
    schema_valid = bool(rows) and required.issubset(fields)
    return _score(
        provider="stooq",
        domain="eod_prices",
        path=path,
        record_count=len(rows),
        schema_valid=schema_valid,
        effective_time_present=schema_valid,
        available_time_present=False,
        stable_provider_identity_present=False,
        correction_metadata_present=False,
        adjustment_policy_declared=False,
        findings=[
            "CSV fixture provides dated OHLCV rows.",
            (
                "Fixture does not expose stable identity, availability, corrections, "
                "or adjustment metadata."
            ),
        ],
    )


def _sec_score(path: Path) -> ProviderFixtureScore:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProviderBakeoffError(f"cannot parse SEC fixture {path}: {exc}") from exc
    recent = payload.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accessions = recent.get("accessionNumber", [])
    record_count = min(len(forms), len(dates), len(accessions))
    schema_valid = record_count > 0 and len(forms) == len(dates) == len(accessions)
    return _score(
        provider="sec_edgar",
        domain="sec_filings",
        path=path,
        record_count=record_count,
        schema_valid=schema_valid,
        effective_time_present=bool(dates),
        available_time_present=False,
        stable_provider_identity_present=bool(accessions),
        correction_metadata_present=False,
        adjustment_policy_declared=False,
        findings=[
            "Fixture provides filing dates, forms, and stable accession numbers.",
            "Acceptance/availability timestamps and amendment lineage require richer fixtures.",
        ],
    )


def evaluate_fixture_directory(
    fixture_dir: str | Path,
    *,
    evaluated_at_utc: AwareDatetime | None = None,
) -> ProviderBakeoffReport:
    fixture_dir = Path(fixture_dir)
    candidates: list[ProviderFixtureScore] = []
    for path in sorted(fixture_dir.glob("alpha_vantage_daily_*.json")):
        candidates.append(_alpha_vantage_score(path))
    for path in sorted(fixture_dir.glob("stooq_daily_*.csv")):
        candidates.append(_stooq_score(path))
    for path in sorted(fixture_dir.glob("sec_submissions_*.json")):
        candidates.append(_sec_score(path))
    if not candidates:
        raise ProviderBakeoffError(f"no supported price/SEC fixtures found under {fixture_dir}")

    digest = hashlib.sha256(b"provider-bakeoff-v1\n")
    for candidate in candidates:
        digest.update(candidate.provider.encode())
        digest.update(b":")
        digest.update(candidate.domain.encode())
        digest.update(b":")
        digest.update(candidate.fixture_sha256.encode())
        digest.update(b"\n")
    return ProviderBakeoffReport(
        report_id=digest.hexdigest()[:24],
        evaluated_at_utc=evaluated_at_utc or datetime.now(timezone.utc),
        candidates=candidates,
    )


def persist_bakeoff_report(
    report: ProviderBakeoffReport,
    output_path: str | Path,
) -> ProviderBakeoffReport:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (report.model_dump_json(indent=2) + "\n").encode()
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            delete=False,
        ) as stream:
            temp_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, output_path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise ProviderBakeoffError(f"cannot persist bakeoff report {output_path}: {exc}") from exc
    return report
