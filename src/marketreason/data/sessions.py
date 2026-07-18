"""Exchange-session rules used by labels, completeness checks, and maturity watermarks."""

from __future__ import annotations

from functools import lru_cache

import exchange_calendars as exchange
import pandas as pd

DEFAULT_MARKET_CALENDAR = "XNYS"
XNYS_LABEL_RULE_V1 = "xnys_first_session_on_or_after_calendar_horizon_exact_observation_v1"


class MarketCalendarError(ValueError):
    """Raised when a required market session cannot be resolved safely."""


@lru_cache(maxsize=4)
def _calendar(name: str):
    try:
        return exchange.get_calendar(name)
    except (KeyError, ValueError) as exc:
        raise MarketCalendarError(f"unknown market calendar: {name}") from exc


def _session_date(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp.normalize()


def label_session(
    snapshot_session: str | pd.Timestamp,
    horizon_calendar_days: int,
    *,
    calendar_name: str = DEFAULT_MARKET_CALENDAR,
) -> pd.Timestamp:
    """Return the first exchange session on/after the calendar-day target.

    This resolves the expected session only. Callers must still require that exact session in their
    point-in-time dataset rather than silently advancing over missing provider data.
    """

    if horizon_calendar_days < 1:
        raise MarketCalendarError("horizon_calendar_days must be positive")
    target_date = _session_date(snapshot_session) + pd.Timedelta(horizon_calendar_days, unit="D")
    try:
        session = _calendar(calendar_name).date_to_session(target_date, direction="next")
    except (ValueError, TypeError) as exc:
        raise MarketCalendarError(
            f"cannot resolve {calendar_name} session on or after {target_date.date()}"
        ) from exc
    return _session_date(session)


def sessions_in_range(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    calendar_name: str = DEFAULT_MARKET_CALENDAR,
) -> pd.DatetimeIndex:
    """Return normalized exchange sessions inside an inclusive date range."""

    start_date = _session_date(start)
    end_date = _session_date(end)
    if end_date < start_date:
        raise MarketCalendarError("end must not precede start")
    try:
        sessions = _calendar(calendar_name).sessions_in_range(start_date, end_date)
    except (ValueError, TypeError) as exc:
        raise MarketCalendarError(
            f"cannot resolve {calendar_name} sessions from {start_date.date()} to {end_date.date()}"
        ) from exc
    return pd.DatetimeIndex(sessions).tz_localize(None).normalize()
