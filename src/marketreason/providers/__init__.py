"""Provider-neutral HTTP, fixture, and bakeoff boundaries."""

from .http import (
    ProviderFailureKind,
    ProviderHttpError,
    ProviderHttpPolicy,
    get_json,
)

__all__ = [
    "ProviderFailureKind",
    "ProviderHttpError",
    "ProviderHttpPolicy",
    "get_json",
]
