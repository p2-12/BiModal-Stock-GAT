from datetime import datetime, timezone
from pathlib import Path

from marketreason.providers.bakeoff import (
    evaluate_fixture_directory,
    persist_bakeoff_report,
)

FIXTURES = Path(__file__).parent / "fixtures" / "providers"


def test_offline_bakeoff_scores_only_price_and_sec_fixtures(tmp_path):
    evaluated_at = datetime(2026, 7, 30, 20, tzinfo=timezone.utc)

    first = evaluate_fixture_directory(FIXTURES, evaluated_at_utc=evaluated_at)
    second = evaluate_fixture_directory(FIXTURES, evaluated_at_utc=evaluated_at)
    persisted = persist_bakeoff_report(first, tmp_path / "bakeoff.json")

    assert first == second == persisted
    assert {candidate.provider for candidate in first.candidates} == {
        "alpha_vantage",
        "stooq",
        "sec_edgar",
    }
    assert {candidate.domain for candidate in first.candidates} == {
        "eod_prices",
        "sec_filings",
    }
    assert all("news" not in candidate.fixture_path for candidate in first.candidates)
    assert first.news_included is False
    assert first.news_decision_gate == "D-017"
    assert first.selected_provider is None
    assert first.owner_decision_required is True


def test_fixture_score_surfaces_point_in_time_and_correction_gaps():
    report = evaluate_fixture_directory(
        FIXTURES,
        evaluated_at_utc=datetime(2026, 7, 30, 20, tzinfo=timezone.utc),
    )

    assert all(candidate.schema_valid for candidate in report.candidates)
    assert all(candidate.record_count == 2 for candidate in report.candidates)
    assert all(not candidate.available_time_present for candidate in report.candidates)
    assert all(not candidate.correction_metadata_present for candidate in report.candidates)
