import datetime as dt

import pandas as pd
import pytest

from src.marketreason.data.observations import (
    ObservationGridError,
    build_eod_observation_grid,
    eod_completeness_report,
)
from src.marketreason.data.sessions import label_session, sessions_in_range


def _bars(
    sessions: pd.DatetimeIndex,
    listing_ids: list[str],
    *,
    retrieved_date: dt.date,
) -> pd.DataFrame:
    rows = []
    for session in sessions:
        for listing_id in listing_ids:
            rows.append(
                {
                    "listing_id": listing_id,
                    "session_date": session,
                    "available_at_utc": dt.datetime.combine(
                        session.date(), dt.time(22), tzinfo=dt.timezone.utc
                    ),
                    "retrieved_at_utc": dt.datetime.combine(
                        retrieved_date, dt.time(2), tzinfo=dt.timezone.utc
                    ),
                    "close": 100.0,
                }
            )
    return pd.DataFrame(rows)


def test_observation_grid_exposes_missing_session_and_contiguous_watermark():
    sessions = sessions_in_range("2025-05-01", "2025-07-10")
    listings = ["listing:xnas:aapl", "listing:xnas:msft"]
    bars = _bars(sessions, listings, retrieved_date=dt.date(2025, 7, 11))
    missing = (bars["session_date"] == pd.Timestamp("2025-07-07")) & (
        bars["listing_id"] == "listing:xnas:msft"
    )
    bars = bars.loc[~missing]

    grid = build_eod_observation_grid(
        bars,
        expected_listing_ids=listings,
        start_session="2025-05-01",
        end_session="2025-07-10",
        available_cutoff_utc=dt.datetime(2025, 7, 11, 23, tzinfo=dt.timezone.utc),
    )
    report = eod_completeness_report(grid, label_horizon_calendar_days=30)

    missing_row = grid[
        (grid["session_date"] == pd.Timestamp("2025-07-07"))
        & (grid["listing_id"] == "listing:xnas:msft")
    ].iloc[0]
    assert missing_row["observed"] is False or not bool(missing_row["observed"])
    assert report.missing_rows == 1
    assert report.complete_through_session == dt.date(2025, 7, 3)
    assert dt.date(2025, 7, 4) not in report.incomplete_sessions
    assert report.latest_mature_snapshot_session is not None
    assert (
        label_session(report.latest_mature_snapshot_session, 30).date()
        <= report.complete_through_session
    )


def test_available_cutoff_turns_late_bar_into_explicit_missing_row():
    sessions = sessions_in_range("2025-07-01", "2025-07-03")
    bars = _bars(sessions, ["listing:xnas:aapl"], retrieved_date=dt.date(2025, 7, 4))
    bars.loc[bars["session_date"] == pd.Timestamp("2025-07-03"), "available_at_utc"] = pd.Timestamp(
        "2025-07-05T01:00:00Z"
    )

    grid = build_eod_observation_grid(
        bars,
        expected_listing_ids=["listing:xnas:aapl"],
        start_session="2025-07-01",
        end_session="2025-07-03",
        available_cutoff_utc=dt.datetime(2025, 7, 4, tzinfo=dt.timezone.utc),
    )
    report = eod_completeness_report(grid, label_horizon_calendar_days=1)

    assert grid["observed"].tolist() == [True, True, False]
    assert report.complete_through_session == dt.date(2025, 7, 2)


def test_duplicate_visible_bars_are_rejected():
    sessions = sessions_in_range("2025-07-01", "2025-07-01")
    bars = _bars(sessions, ["listing:xnas:aapl"], retrieved_date=dt.date(2025, 7, 2))
    bars = pd.concat([bars, bars], ignore_index=True)

    with pytest.raises(ObservationGridError, match="multiple cutoff-visible bars"):
        build_eod_observation_grid(
            bars,
            expected_listing_ids=["listing:xnas:aapl"],
            start_session="2025-07-01",
            end_session="2025-07-01",
            available_cutoff_utc=dt.datetime(2025, 7, 2, 23, tzinfo=dt.timezone.utc),
        )
