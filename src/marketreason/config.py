"""Typed local configuration and capability-readiness checks for MarketReason."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from marketreason.contracts.base import ContractModel


class Capability(str, Enum):
    OFFLINE = "offline"
    LOCAL_APP = "local-app"
    ALPHA_VANTAGE_PRICES = "alpha-vantage-prices"
    STOOQ_PRICES = "stooq-prices"
    SEC_EDGAR = "sec-edgar"
    PROVIDER_BAKEOFF = "provider-bakeoff"
    OBSIDIAN = "obsidian"
    DOCKER_METADATA = "docker-metadata"


class ConfigurationStatus(str, Enum):
    CONFIGURED = "configured"
    MISSING = "missing"
    OPTIONAL = "optional"
    BLOCKED_BY_DECISION = "blocked-by-decision"


class ConfigurationCheck(ContractModel):
    name: str = Field(min_length=1)
    status: ConfigurationStatus
    kind: Literal["secret", "identifier", "path", "setting", "decision"]
    required: bool
    environment_variable: str | None = None
    message: str = Field(min_length=1)


class ConfigurationReport(ContractModel):
    schema_version: Literal[1] = 1
    capability: Capability
    ready: bool
    checks: list[ConfigurationCheck]
    instructions: list[str]


class ConfigurationError(RuntimeError):
    """Raised before a capability can perform external or stateful work."""


class MarketReasonSettings(BaseSettings):
    """Local-first settings with optional ignored ``.env.local`` loading."""

    model_config = SettingsConfigDict(
        env_file=".env.local",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        case_sensitive=False,
    )

    graph_arrays_path: Path = Field(
        default=Path("artifacts/graph_arrays.npz"),
        validation_alias="GRAPH_ARRAYS_PATH",
    )
    config_dir: Path = Field(default=Path("configs"), validation_alias="CONFIG_DIR")
    model_path: Path = Field(
        default=Path("artifacts/model.pt"),
        validation_alias="MODEL_PATH",
    )
    scaler_path: Path = Field(
        default=Path("artifacts/scaler.json"),
        validation_alias="SCALER_PATH",
    )
    calibration_path: Path = Field(
        default=Path("artifacts/calibration.json"),
        validation_alias="CALIBRATION_PATH",
    )
    manifest_path: Path = Field(
        default=Path("artifacts/artifact_manifest.json"),
        validation_alias="MANIFEST_PATH",
    )
    bundle_pointer_path: Path = Field(
        default=Path("artifacts/current_bundle.json"),
        validation_alias="BUNDLE_POINTER_PATH",
    )
    monitor_report_path: Path = Field(
        default=Path("artifacts/monitoring/latest.json"),
        validation_alias="MONITOR_REPORT_PATH",
    )
    gold_manifest_path: Path = Field(
        default=Path("artifacts/datasets/gold/latest/manifest.json"),
        validation_alias="GOLD_MANIFEST_PATH",
    )
    provider_cache_dir: Path = Field(
        default=Path("artifacts/provider_cache"),
        validation_alias="PROVIDER_CACHE_DIR",
    )
    mlflow_tracking_uri: str = Field(
        default="sqlite:///mlflow.db",
        validation_alias="MLFLOW_TRACKING_URI",
    )
    model_required: bool = Field(default=True, validation_alias="MODEL_REQUIRED")

    alpha_vantage_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="ALPHA_VANTAGE_API_KEY",
    )
    stooq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="STOOQ_API_KEY",
    )
    sec_user_agent: str | None = Field(default=None, validation_alias="SEC_USER_AGENT")
    obsidian_vault: Path | None = Field(
        default=None,
        validation_alias="MARKETREASON_OBSIDIAN_VAULT",
    )

    postgres_user: str | None = Field(default=None, validation_alias="POSTGRES_USER")
    postgres_password: SecretStr | None = Field(
        default=None,
        validation_alias="POSTGRES_PASSWORD",
    )
    postgres_db: str | None = Field(default=None, validation_alias="POSTGRES_DB")


def _configured(
    name: str,
    *,
    kind: Literal["secret", "identifier", "path", "setting", "decision"],
    environment_variable: str | None,
    message: str,
    required: bool = True,
) -> ConfigurationCheck:
    return ConfigurationCheck(
        name=name,
        status=ConfigurationStatus.CONFIGURED,
        kind=kind,
        required=required,
        environment_variable=environment_variable,
        message=message,
    )


def _missing(
    name: str,
    *,
    kind: Literal["secret", "identifier", "path", "setting", "decision"],
    environment_variable: str | None,
    message: str,
    required: bool = True,
) -> ConfigurationCheck:
    return ConfigurationCheck(
        name=name,
        status=ConfigurationStatus.MISSING,
        kind=kind,
        required=required,
        environment_variable=environment_variable,
        message=message,
    )


def _path_check(name: str, path: Path, *, required: bool) -> ConfigurationCheck:
    if path.exists():
        return _configured(
            name,
            kind="path",
            environment_variable=None,
            required=required,
            message=f"Local path is available: {path}",
        )
    status = ConfigurationStatus.MISSING if required else ConfigurationStatus.OPTIONAL
    return ConfigurationCheck(
        name=name,
        status=status,
        kind="path",
        required=required,
        message=f"Local path is not present yet: {path}",
    )


def _secret_check(
    name: str,
    value: SecretStr | None,
    environment_variable: str,
    *,
    required: bool,
    missing_message: str,
) -> ConfigurationCheck:
    configured = value is not None and bool(value.get_secret_value().strip())
    if configured:
        return _configured(
            name,
            kind="secret",
            environment_variable=environment_variable,
            required=required,
            message=f"{environment_variable} is configured; its value is redacted.",
        )
    if required:
        return _missing(
            name,
            kind="secret",
            environment_variable=environment_variable,
            required=True,
            message=missing_message,
        )
    return ConfigurationCheck(
        name=name,
        status=ConfigurationStatus.OPTIONAL,
        kind="secret",
        required=False,
        environment_variable=environment_variable,
        message=missing_message,
    )


def _postgres_password_check(value: SecretStr | None) -> ConfigurationCheck:
    raw_value = "" if value is None else value.get_secret_value().strip()
    rejected_defaults = {"changeme", "marketreason", "mlflow", "password", "postgres"}
    if raw_value and raw_value.casefold() not in rejected_defaults:
        return _configured(
            "postgres_password",
            kind="secret",
            environment_variable="POSTGRES_PASSWORD",
            message="POSTGRES_PASSWORD is configured; its value is redacted.",
        )
    return _missing(
        "postgres_password",
        kind="secret",
        environment_variable="POSTGRES_PASSWORD",
        message=(
            "Set a non-empty, non-development-default POSTGRES_PASSWORD before enabling "
            "the metadata profile."
        ),
    )


def _sec_check(settings: MarketReasonSettings, *, required: bool = True) -> ConfigurationCheck:
    value = (settings.sec_user_agent or "").strip()
    valid = bool(value and "@" in value and " " in value)
    if valid:
        return _configured(
            "sec_user_agent",
            kind="identifier",
            environment_variable="SEC_USER_AGENT",
            required=required,
            message="SEC_USER_AGENT is configured with a contact identity.",
        )
    if required:
        return _missing(
            "sec_user_agent",
            kind="identifier",
            environment_variable="SEC_USER_AGENT",
            required=True,
            message='Set SEC_USER_AGENT="Your Name your.email@example.com" before SEC requests.',
        )
    return ConfigurationCheck(
        name="sec_user_agent",
        status=ConfigurationStatus.OPTIONAL,
        kind="identifier",
        required=False,
        environment_variable="SEC_USER_AGENT",
        message='SEC access is optional; configure "Name email@example.com" before enabling it.',
    )


def _news_gate() -> ConfigurationCheck:
    return ConfigurationCheck(
        name="news_rights",
        status=ConfigurationStatus.BLOCKED_BY_DECISION,
        kind="decision",
        required=False,
        message=(
            "D-017 is unresolved: live news retrieval, retention, display, redistribution, "
            "and training remain disabled."
        ),
    )


def configuration_report(
    capability: Capability | str,
    settings: MarketReasonSettings | None = None,
) -> ConfigurationReport:
    settings = settings or MarketReasonSettings()
    capability = Capability(capability)
    checks: list[ConfigurationCheck]
    instructions: list[str]

    if capability is Capability.OFFLINE:
        checks = [
            _path_check("config_dir", settings.config_dir, required=True),
            _configured(
                "network_mode",
                kind="setting",
                environment_variable=None,
                message="Offline mode performs no provider HTTP requests.",
            ),
        ]
        instructions = ["No API keys or external services are required for offline work."]
    elif capability is Capability.LOCAL_APP:
        checks = [
            _path_check("config_dir", settings.config_dir, required=True),
            _path_check("graph_arrays", settings.graph_arrays_path, required=True),
            _path_check(
                "bundle_pointer",
                settings.bundle_pointer_path,
                required=settings.model_required,
            ),
            _path_check("monitor_report", settings.monitor_report_path, required=False),
            _path_check("gold_manifest", settings.gold_manifest_path, required=False),
            _configured(
                "mlflow_tracking",
                kind="setting",
                environment_variable="MLFLOW_TRACKING_URI",
                message=(
                    "MLFLOW_TRACKING_URI is configured; its value is not included in this report."
                ),
            ),
        ]
        instructions = [
            "Build the missing local artifacts before prediction or monitoring endpoints are used.",
            "No provider key is required to serve existing immutable artifacts.",
        ]
    elif capability is Capability.ALPHA_VANTAGE_PRICES:
        checks = [
            _secret_check(
                "alpha_vantage_api_key",
                settings.alpha_vantage_api_key,
                "ALPHA_VANTAGE_API_KEY",
                required=True,
                missing_message=(
                    "Set ALPHA_VANTAGE_API_KEY in .env.local immediately before the first "
                    "Alpha Vantage price smoke."
                ),
            ),
            _news_gate(),
        ]
        instructions = [
            "Run only the price endpoint; the same key does not authorize news retention.",
            "Use --live only after this capability reports ready.",
        ]
    elif capability is Capability.STOOQ_PRICES:
        checks = [
            _secret_check(
                "stooq_api_key",
                settings.stooq_api_key,
                "STOOQ_API_KEY",
                required=False,
                missing_message=(
                    "STOOQ_API_KEY is optional until Stooq responds with an API-key requirement."
                ),
            ),
            _news_gate(),
        ]
        instructions = [
            "Anonymous price access may be attempted once with --live.",
            "If Stooq requests a key, configure STOOQ_API_KEY and rerun the doctor.",
        ]
    elif capability is Capability.SEC_EDGAR:
        checks = [_sec_check(settings), _news_gate()]
        instructions = [
            "SEC_USER_AGENT is an identification string, not a secret.",
            "Use --live only after this capability reports ready.",
        ]
    elif capability is Capability.PROVIDER_BAKEOFF:
        checks = [
            _secret_check(
                "alpha_vantage_api_key",
                settings.alpha_vantage_api_key,
                "ALPHA_VANTAGE_API_KEY",
                required=True,
                missing_message=(
                    "Configure ALPHA_VANTAGE_API_KEY only after the offline bakeoff harness passes."
                ),
            ),
            _secret_check(
                "stooq_api_key",
                settings.stooq_api_key,
                "STOOQ_API_KEY",
                required=False,
                missing_message=(
                    "Stooq credentials remain optional unless its endpoint requires one."
                ),
            ),
            _sec_check(settings),
            _news_gate(),
        ]
        instructions = [
            "The approved live bakeoff is price and SEC only.",
            "A scorecard informs an owner decision; it does not select or purchase a provider.",
        ]
    elif capability is Capability.OBSIDIAN:
        vault = settings.obsidian_vault
        valid = vault is not None and vault.is_dir() and (vault / ".obsidian").is_dir()
        checks = [
            (
                _configured(
                    "obsidian_vault",
                    kind="path",
                    environment_variable="MARKETREASON_OBSIDIAN_VAULT",
                    required=False,
                    message=f"Optional Obsidian vault is configured: {vault}",
                )
                if valid
                else ConfigurationCheck(
                    name="obsidian_vault",
                    status=ConfigurationStatus.OPTIONAL,
                    kind="path",
                    required=False,
                    environment_variable="MARKETREASON_OBSIDIAN_VAULT",
                    message="Obsidian is optional and is not configured with a valid vault.",
                )
            )
        ]
        instructions = ["Repository verification does not depend on the optional Obsidian mirror."]
    elif capability is Capability.DOCKER_METADATA:
        checks = [
            (
                _configured(
                    "postgres_user",
                    kind="identifier",
                    environment_variable="POSTGRES_USER",
                    message="POSTGRES_USER is configured for the opt-in metadata profile.",
                )
                if settings.postgres_user
                else _missing(
                    "postgres_user",
                    kind="identifier",
                    environment_variable="POSTGRES_USER",
                    message="Set POSTGRES_USER before enabling the Docker metadata profile.",
                )
            ),
            _postgres_password_check(settings.postgres_password),
            (
                _configured(
                    "postgres_db",
                    kind="identifier",
                    environment_variable="POSTGRES_DB",
                    message="POSTGRES_DB is configured for the opt-in metadata profile.",
                )
                if settings.postgres_db
                else _missing(
                    "postgres_db",
                    kind="identifier",
                    environment_variable="POSTGRES_DB",
                    message="Set POSTGRES_DB before enabling the Docker metadata profile.",
                )
            ),
        ]
        instructions = [
            "The metadata profile is optional; local SQLite remains the default.",
            "Do not expose the development stack to a shared network.",
        ]
    else:  # pragma: no cover - Enum exhaustiveness
        raise ValueError(f"unsupported capability: {capability}")

    ready = all(
        check.status is ConfigurationStatus.CONFIGURED for check in checks if check.required
    )
    return ConfigurationReport(
        capability=capability,
        ready=ready,
        checks=checks,
        instructions=instructions,
    )


def require_capability(
    capability: Capability | str,
    settings: MarketReasonSettings | None = None,
) -> ConfigurationReport:
    report = configuration_report(capability, settings)
    if report.ready:
        return report
    missing = [
        check.environment_variable or check.name
        for check in report.checks
        if check.required and check.status is not ConfigurationStatus.CONFIGURED
    ]
    raise ConfigurationError(
        f"{report.capability.value} is not configured; missing or invalid: {', '.join(missing)}"
    )
