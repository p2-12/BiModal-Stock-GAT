import json
from pathlib import Path

import pytest
import yaml

from marketreason.config import (
    Capability,
    ConfigurationError,
    ConfigurationStatus,
    MarketReasonSettings,
    configuration_report,
    require_capability,
)
from src.pipeline import config_doctor

API_ENV_NAMES = [
    "ALPHA_VANTAGE_API_KEY",
    "STOOQ_API_KEY",
    "SEC_USER_AGENT",
    "MARKETREASON_OBSIDIAN_VAULT",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
]


@pytest.fixture(autouse=True)
def _clear_external_configuration(monkeypatch):
    for name in API_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_process_environment_overrides_optional_local_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env.local"
    env_file.write_text(
        "ALPHA_VANTAGE_API_KEY=file-secret\n" "SEC_USER_AGENT=File User file@example.com\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "process-secret")

    settings = MarketReasonSettings(_env_file=env_file)

    assert settings.alpha_vantage_api_key is not None
    assert settings.alpha_vantage_api_key.get_secret_value() == "process-secret"
    assert settings.sec_user_agent == "File User file@example.com"
    assert "process-secret" not in repr(settings)
    assert "file-secret" not in repr(settings)


def test_offline_and_optional_capabilities_need_no_credentials(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    settings = MarketReasonSettings(_env_file=None, config_dir=config_dir)

    offline = configuration_report(Capability.OFFLINE, settings)
    stooq = configuration_report(Capability.STOOQ_PRICES, settings)
    obsidian = configuration_report(Capability.OBSIDIAN, settings)

    assert offline.ready is True
    assert stooq.ready is True
    assert obsidian.ready is True
    assert stooq.checks[0].status is ConfigurationStatus.OPTIONAL
    assert obsidian.checks[0].status is ConfigurationStatus.OPTIONAL


def test_live_capability_failure_names_variables_without_values():
    settings = MarketReasonSettings(_env_file=None)

    alpha = configuration_report(Capability.ALPHA_VANTAGE_PRICES, settings)
    sec = configuration_report(Capability.SEC_EDGAR, settings)
    bakeoff = configuration_report(Capability.PROVIDER_BAKEOFF, settings)

    assert alpha.ready is False
    assert sec.ready is False
    assert bakeoff.ready is False
    assert alpha.checks[0].environment_variable == "ALPHA_VANTAGE_API_KEY"
    assert any(check.status is ConfigurationStatus.BLOCKED_BY_DECISION for check in bakeoff.checks)
    with pytest.raises(ConfigurationError, match="ALPHA_VANTAGE_API_KEY"):
        require_capability(Capability.ALPHA_VANTAGE_PRICES, settings)


def test_blank_secret_and_invalid_sec_identity_are_not_configured():
    settings = MarketReasonSettings(
        _env_file=None,
        alpha_vantage_api_key="   ",
        sec_user_agent="anonymous-client",
    )

    assert configuration_report(Capability.ALPHA_VANTAGE_PRICES, settings).ready is False
    assert configuration_report(Capability.SEC_EDGAR, settings).ready is False


def test_configured_secret_is_redacted_from_report(monkeypatch):
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "never-print-this")
    settings = MarketReasonSettings(_env_file=None)

    report = configuration_report(Capability.ALPHA_VANTAGE_PRICES, settings)
    payload = report.model_dump_json()

    assert report.ready is True
    assert report.checks[0].status is ConfigurationStatus.CONFIGURED
    assert "never-print-this" not in payload


def test_local_app_reports_missing_files_as_paths(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    settings = MarketReasonSettings(
        _env_file=None,
        config_dir=config_dir,
        graph_arrays_path=tmp_path / "missing.npz",
        bundle_pointer_path=tmp_path / "missing-pointer.json",
        monitor_report_path=tmp_path / "missing-monitor.json",
        gold_manifest_path=tmp_path / "missing-gold-manifest.json",
    )

    report = configuration_report(Capability.LOCAL_APP, settings)

    assert report.ready is False
    missing_kinds = {
        check.kind for check in report.checks if check.status is ConfigurationStatus.MISSING
    }
    assert missing_kinds == {"path"}


def test_local_app_does_not_print_tracking_uri_credentials(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    secret_uri = "postgresql://runtime-user:never-print-this@metadata.local/mlflow"
    settings = MarketReasonSettings(
        _env_file=None,
        config_dir=config_dir,
        graph_arrays_path=tmp_path / "graph.npz",
        bundle_pointer_path=tmp_path / "pointer.json",
        monitor_report_path=tmp_path / "monitor.json",
        gold_manifest_path=tmp_path / "gold-manifest.json",
        mlflow_tracking_uri=secret_uri,
    )

    payload = configuration_report(Capability.LOCAL_APP, settings).model_dump_json()

    assert secret_uri not in payload
    assert "never-print-this" not in payload


def test_docker_metadata_requires_non_default_local_credentials():
    report = configuration_report(
        Capability.DOCKER_METADATA,
        MarketReasonSettings(_env_file=None),
    )

    assert report.ready is False
    assert {check.environment_variable for check in report.checks} == {
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_DB",
    }

    development_default = configuration_report(
        Capability.DOCKER_METADATA,
        MarketReasonSettings(
            _env_file=None,
            postgres_user="marketreason",
            postgres_password="mlflow",
            postgres_db="marketreason",
        ),
    )
    assert development_default.ready is False
    assert (
        next(
            check
            for check in development_default.checks
            if check.environment_variable == "POSTGRES_PASSWORD"
        ).status
        is ConfigurationStatus.MISSING
    )


def test_config_doctor_prints_machine_readable_offline_report(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        ["config_doctor", "--capability", "offline", "--env-file", "/dev/null"],
    )

    with pytest.raises(SystemExit) as exit_info:
        config_doctor.main()

    payload = json.loads(capsys.readouterr().out)
    assert exit_info.value.code == 0
    assert payload["capability"] == "offline"
    assert payload["ready"] is True


def test_local_env_file_is_ignored_and_example_is_tracked():
    ignore_text = Path(".gitignore").read_text(encoding="utf-8")
    example_lines = Path(".env.example").read_text(encoding="utf-8").splitlines()

    assert ".env.*" in ignore_text
    assert "!.env.example" in ignore_text
    assert all(not line.strip() or line.lstrip().startswith("#") for line in example_lines)


def test_docker_default_is_credential_free_and_metadata_is_opt_in():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    assert services["db"]["profiles"] == ["metadata"]
    assert services["db"]["environment"] == {
        "POSTGRES_USER": "${POSTGRES_USER:-}",
        "POSTGRES_PASSWORD": "${POSTGRES_PASSWORD:-}",
        "POSTGRES_DB": "${POSTGRES_DB:-}",
    }
    assert "db" not in services["api"]["depends_on"]
    assert services["api"]["depends_on"] == ["mlflow"]
