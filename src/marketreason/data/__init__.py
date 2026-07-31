"""Point-in-time data primitives for MarketReason."""

from .features import PRICE_FEATURE_NAMES
from .gold import (
    GOLD_ARROW_SCHEMA,
    GoldSnapshotError,
    gold_snapshot_reference,
    load_gold_snapshot_manifest,
    materialize_eod_gold_snapshot,
)
from .observations import (
    ObservationGridError,
    build_eod_observation_grid,
    eod_completeness_report,
)
from .security_master import (
    LISTING_ARROW_SCHEMA,
    MAPPING_ARROW_SCHEMA,
    SecurityMasterError,
    build_expected_eod_observations,
    load_security_master_manifest,
    read_security_master,
    resolve_security_master_records,
    write_security_master_snapshot,
)
from .sessions import (
    DEFAULT_MARKET_CALENDAR,
    XNYS_LABEL_RULE_V1,
    MarketCalendarError,
    label_session,
    sessions_in_range,
)

__all__ = [
    "DEFAULT_MARKET_CALENDAR",
    "GOLD_ARROW_SCHEMA",
    "GoldSnapshotError",
    "LISTING_ARROW_SCHEMA",
    "MAPPING_ARROW_SCHEMA",
    "ObservationGridError",
    "PRICE_FEATURE_NAMES",
    "SecurityMasterError",
    "XNYS_LABEL_RULE_V1",
    "MarketCalendarError",
    "build_eod_observation_grid",
    "build_expected_eod_observations",
    "eod_completeness_report",
    "gold_snapshot_reference",
    "label_session",
    "load_gold_snapshot_manifest",
    "load_security_master_manifest",
    "materialize_eod_gold_snapshot",
    "read_security_master",
    "resolve_security_master_records",
    "sessions_in_range",
    "write_security_master_snapshot",
]
