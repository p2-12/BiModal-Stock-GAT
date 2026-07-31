"""Bounded provider HTTP behavior with typed failures and no implicit fallback."""

from __future__ import annotations

from enum import Enum
from typing import Any

import httpx
from pydantic import Field
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from marketreason.contracts.base import ContractModel


class ProviderFailureKind(str, Enum):
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    TRANSIENT_HTTP = "transient_http"
    HTTP = "http"
    MALFORMED_PAYLOAD = "malformed_payload"
    RETRY_EXHAUSTED = "retry_exhausted"


class ProviderHttpPolicy(ContractModel):
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    max_attempts: int = Field(default=3, ge=1, le=5)
    initial_backoff_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    maximum_backoff_seconds: float = Field(default=4.0, ge=0.0, le=60.0)


class ProviderHttpError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        kind: ProviderFailureKind,
        status_code: int | None = None,
    ):
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code


class _RetryableProviderError(RuntimeError):
    def __init__(self, kind: ProviderFailureKind, status_code: int | None = None):
        super().__init__(kind.value)
        self.kind = kind
        self.status_code = status_code


def _request_json_once(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, str | int | None] | None,
    headers: dict[str, str] | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    try:
        response = client.get(
            url,
            params=params,
            headers=headers,
            timeout=timeout_seconds,
        )
    except httpx.TimeoutException as exc:
        raise _RetryableProviderError(ProviderFailureKind.TIMEOUT) from exc
    except httpx.TransportError as exc:
        raise _RetryableProviderError(ProviderFailureKind.TRANSIENT_HTTP) from exc

    if response.status_code == 429:
        raise _RetryableProviderError(ProviderFailureKind.RATE_LIMIT, response.status_code)
    if 500 <= response.status_code <= 599:
        raise _RetryableProviderError(ProviderFailureKind.TRANSIENT_HTTP, response.status_code)
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise ProviderHttpError(
            f"provider request failed with HTTP {response.status_code}",
            kind=ProviderFailureKind.HTTP,
            status_code=response.status_code,
        ) from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise ProviderHttpError(
            "provider returned malformed JSON",
            kind=ProviderFailureKind.MALFORMED_PAYLOAD,
            status_code=response.status_code,
        ) from exc
    if not isinstance(payload, dict):
        raise ProviderHttpError(
            "provider returned a non-object JSON payload",
            kind=ProviderFailureKind.MALFORMED_PAYLOAD,
            status_code=response.status_code,
        )
    return payload


def get_json(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, str | int | None] | None = None,
    headers: dict[str, str] | None = None,
    policy: ProviderHttpPolicy | None = None,
) -> dict[str, Any]:
    policy = policy or ProviderHttpPolicy()
    retrying = Retrying(
        stop=stop_after_attempt(policy.max_attempts),
        wait=wait_exponential(
            multiplier=policy.initial_backoff_seconds,
            max=policy.maximum_backoff_seconds,
        ),
        retry=retry_if_exception_type(_RetryableProviderError),
        reraise=True,
    )
    try:
        for attempt in retrying:
            with attempt:
                return _request_json_once(
                    client,
                    url,
                    params=params,
                    headers=headers,
                    timeout_seconds=policy.timeout_seconds,
                )
    except _RetryableProviderError as exc:
        raise ProviderHttpError(
            f"provider request exhausted {policy.max_attempts} attempts after {exc.kind.value}",
            kind=ProviderFailureKind.RETRY_EXHAUSTED,
            status_code=exc.status_code,
        ) from exc
    raise AssertionError("provider retry loop ended without a result")  # pragma: no cover
