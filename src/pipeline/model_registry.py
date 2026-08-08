"""Narrow MLflow alias adapter for RT-5 publication transactions."""

from __future__ import annotations

from typing import Protocol


class RegistryError(RuntimeError):
    """Raised when MLflow registry state cannot be read or changed safely."""


class AliasRegistry(Protocol):
    def get_alias(self, name: str, alias: str) -> str | None: ...

    def get_version_tags(self, name: str, version: str) -> dict[str, str]: ...

    def set_alias(self, name: str, alias: str, version: str) -> None: ...

    def delete_alias(self, name: str, alias: str) -> None: ...


class MlflowAliasRegistry:
    """Translate MLflow client behavior into the small alias boundary."""

    def __init__(self) -> None:
        try:
            from mlflow.exceptions import MlflowException
            from mlflow.tracking import MlflowClient
        except ImportError as exc:
            raise RegistryError("MLflow alias publication requires the model extra") from exc
        self._client = MlflowClient()
        self._mlflow_error = MlflowException

    def get_alias(self, name: str, alias: str) -> str | None:
        try:
            return str(self._client.get_model_version_by_alias(name, alias).version)
        except self._mlflow_error as exc:
            message = str(exc).lower()
            if "not found" in message or "does not exist" in message:
                return None
            raise RegistryError(f"cannot read MLflow alias {name}@{alias}: {exc}") from exc

    def get_version_tags(self, name: str, version: str) -> dict[str, str]:
        try:
            model_version = self._client.get_model_version(name, version)
        except self._mlflow_error as exc:
            raise RegistryError(
                f"cannot resolve MLflow model version {name} v{version}: {exc}"
            ) from exc
        return {str(key): str(value) for key, value in dict(model_version.tags).items()}

    def set_alias(self, name: str, alias: str, version: str) -> None:
        self._client.set_registered_model_alias(name, alias, version)

    def delete_alias(self, name: str, alias: str) -> None:
        try:
            self._client.delete_registered_model_alias(name, alias)
        except self._mlflow_error as exc:
            message = str(exc).lower()
            if "not found" not in message and "does not exist" not in message:
                raise RegistryError(f"cannot delete MLflow alias {name}@{alias}: {exc}") from exc
