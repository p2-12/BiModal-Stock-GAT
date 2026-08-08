import importlib.metadata
from pathlib import Path

from marketreason.contracts.data import EvidenceTimes
from marketreason.retraining.monitor import generate_monitoring_report
from marketreason.retraining.promotion import build_promotion_report


def test_marketreason_distribution_is_installed_and_packaged_modules_are_dependency_clean():
    assert importlib.metadata.version("marketreason") == "0.1.0"
    package_root = Path("src/marketreason")
    violations = []
    for path in package_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "from src." in source or "import src." in source:
            violations.append(str(path))
    assert violations == []


def test_legacy_canonical_and_retraining_shims_preserve_object_identity():
    from src.data.canonical.contracts import EvidenceTimes as LegacyEvidenceTimes
    from src.retraining.monitor import generate_monitoring_report as legacy_monitor
    from src.retraining.promotion import build_promotion_report as legacy_promotion_report

    assert LegacyEvidenceTimes is EvidenceTimes
    assert legacy_monitor is generate_monitoring_report
    assert legacy_promotion_report is build_promotion_report
