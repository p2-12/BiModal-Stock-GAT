"""Cutoff-aware EOD observation grids and completeness watermarks."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from marketreason.contracts.data import EodCompletenessReport

from .sessions import DEFAULT_MARKET_CALENDAR, label_session, sessions_in_range

REQUIRED_BAR_COLUMNS = {"listing_id", "session_date", "available_at_utc"}


class ObservationGridError(ValueError):
    """Raised when a point-in-time observation grid would be ambiguous or invalid."""


def _aware_cutoff(value: datetime | pd.Timestamp) -> pd.Timestamp:
    cutoff = pd.Timestamp(value)
    if cutoff.tzinfo is None:
        raise ObservationGridError("available_cutoff_utc must be timezone-aware")
    return cutoff.tz_convert("UTC")


def build_eod_observation_grid(
    bars: pd.DataFrame,
    *,
    expected_listing_ids: list[str] | None = None,
    expected_observations: pd.DataFrame | None = None,
    start_session: str | pd.Timestamp,
    end_session: str | pd.Timestamp,
    available_cutoff_utc: datetime | pd.Timestamp,
    calendar_name: str = DEFAULT_MARKET_CALENDAR,
) -> pd.DataFrame:
    """Cross expected listings with exchange sessions and mark cutoff-visible bars.

    Missing rows remain missing. This function never forward-fills or backward-fills market values.
    """

    missing_columns = REQUIRED_BAR_COLUMNS.difference(bars.columns)
    if missing_columns:
        raise ObservationGridError(f"bars missing required columns: {sorted(missing_columns)}")
    if (expected_listing_ids is None) == (expected_observations is None):
        raise ObservationGridError(
            "provide exactly one of expected_listing_ids or expected_observations"
        )

    cutoff = _aware_cutoff(available_cutoff_utc)
    sessions = sessions_in_range(start_session, end_session, calendar_name=calendar_name)
    if sessions.empty:
        raise ObservationGridError("requested range contains no market sessions")

    if expected_observations is None:
        assert expected_listing_ids is not None
        listing_ids = list(dict.fromkeys(str(value) for value in expected_listing_ids))
        if not listing_ids:
            raise ObservationGridError("expected_listing_ids must not be empty")
        if len(listing_ids) != len(expected_listing_ids):
            raise ObservationGridError("expected_listing_ids must be unique")
        expected = pd.MultiIndex.from_product(
            [sessions, listing_ids], names=["session_date", "listing_id"]
        ).to_frame(index=False)
    else:
        expected_required = {"session_date", "listing_id"}
        missing_expected = expected_required.difference(expected_observations.columns)
        if missing_expected:
            raise ObservationGridError(
                f"expected observations missing required columns: {sorted(missing_expected)}"
            )
        expected = expected_observations.copy()
        expected["session_date"] = pd.to_datetime(expected["session_date"]).dt.normalize()
        expected["listing_id"] = expected["listing_id"].astype(str)
        expected = expected[expected["session_date"].isin(sessions)].copy()
        if expected.empty:
            raise ObservationGridError("expected observations contain no requested sessions")
        if expected.duplicated(["session_date", "listing_id"]).any():
            raise ObservationGridError(
                "expected observations contain duplicate session/listing pairs"
            )
        listing_ids = sorted(expected["listing_id"].unique().tolist())

    visible = bars.copy()
    visible["listing_id"] = visible["listing_id"].astype(str)
    visible["session_date"] = pd.to_datetime(visible["session_date"]).dt.normalize()
    visible["available_at_utc"] = pd.to_datetime(visible["available_at_utc"], utc=True)
    visible = visible[
        visible["listing_id"].isin(listing_ids)
        & visible["session_date"].isin(sessions)
        & (visible["available_at_utc"] <= cutoff)
    ].copy()

    duplicated = visible.duplicated(["listing_id", "session_date"], keep=False)
    if duplicated.any():
        keys = (
            visible.loc[duplicated, ["listing_id", "session_date"]]
            .drop_duplicates()
            .astype(str)
            .to_dict(orient="records")
        )
        raise ObservationGridError(f"multiple cutoff-visible bars for listing/session: {keys}")

    visible["_observed"] = True
    grid = expected.merge(visible, on=["session_date", "listing_id"], how="left", sort=True)
    grid["observed"] = grid.pop("_observed").eq(True)
    grid["calendar_name"] = calendar_name
    grid["available_cutoff_utc"] = cutoff
    return grid.sort_values(["session_date", "listing_id"], kind="stable").reset_index(drop=True)


def eod_completeness_report(
    grid: pd.DataFrame,
    *,
    label_horizon_calendar_days: int,
) -> EodCompletenessReport:
    """Summarize contiguous completeness and the latest causally mature snapshot."""

    required = {
        "session_date",
        "listing_id",
        "observed",
        "calendar_name",
        "available_cutoff_utc",
    }
    missing_columns = required.difference(grid.columns)
    if missing_columns:
        raise ObservationGridError(f"grid missing required columns: {sorted(missing_columns)}")
    if grid.empty:
        raise ObservationGridError("grid must not be empty")
    if label_horizon_calendar_days < 1:
        raise ObservationGridError("label_horizon_calendar_days must be positive")
    if grid.duplicated(["session_date", "listing_id"]).any():
        raise ObservationGridError("grid contains duplicate session/listing pairs")
    if grid["calendar_name"].nunique(dropna=False) != 1:
        raise ObservationGridError("grid must contain exactly one calendar_name")
    if grid["available_cutoff_utc"].nunique(dropna=False) != 1:
        raise ObservationGridError("grid must contain exactly one available_cutoff_utc")

    sessions = pd.DatetimeIndex(pd.to_datetime(grid["session_date"]).unique()).sort_values()
    listing_ids = sorted(grid["listing_id"].astype(str).unique().tolist())
    expected_rows = len(grid)

    completeness = grid.groupby("session_date", sort=True)["observed"].all().reindex(sessions)
    incomplete_sessions = [
        pd.Timestamp(value).date() for value in sessions[~completeness.to_numpy()]
    ]
    complete_through: pd.Timestamp | None = None
    for session, complete in completeness.items():
        if not bool(complete):
            break
        complete_through = pd.Timestamp(session)

    latest_mature: pd.Timestamp | None = None
    if complete_through is not None:
        calendar_name = str(grid["calendar_name"].iloc[0])
        for snapshot in sessions:
            if (
                label_session(
                    snapshot,
                    label_horizon_calendar_days,
                    calendar_name=calendar_name,
                )
                <= complete_through
            ):
                latest_mature = pd.Timestamp(snapshot)
            else:
                break

    observed_rows = int(grid["observed"].sum())
    cutoff = pd.Timestamp(grid["available_cutoff_utc"].iloc[0]).to_pydatetime()
    return EodCompletenessReport(
        calendar_name=str(grid["calendar_name"].iloc[0]),
        available_cutoff_utc=cutoff,
        start_session=pd.Timestamp(sessions[0]).date(),
        end_session=pd.Timestamp(sessions[-1]).date(),
        expected_listing_ids=listing_ids,
        expected_rows=expected_rows,
        observed_rows=observed_rows,
        missing_rows=expected_rows - observed_rows,
        incomplete_sessions=incomplete_sessions,
        complete_through_session=(
            complete_through.date() if complete_through is not None else None
        ),
        label_horizon_calendar_days=label_horizon_calendar_days,
        latest_mature_snapshot_session=(
            latest_mature.date() if latest_mature is not None else None
        ),
    )
