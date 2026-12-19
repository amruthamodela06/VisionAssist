"""HMAC-SHA256 session authentication and rate limiting for VisionAssist."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass

from fastapi import Request

from app.core.config import Settings
from app.core.exceptions import UnauthorizedError

_TOKEN_HEADER_B64 = (
    base64.urlsafe_b64encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
    )
    .rstrip(b"=")
    .decode("ascii")
)
_MAX_IAT_CLOCK_SKEW_SECONDS = 60
_MAX_SANITIZED_SUB_LEN = 64


@dataclass(frozen=True, slots=True)
class SessionTokenClaims:
    """Verified short-lived session token claims."""

    sub: str
    jti: str
    iss: str
    aud: str
    iat: int
    exp: int


class AuthRateLimiter:
    """Thread-safe sliding-window per-client rate limiter for /auth/session."""

    def __init__(
        self,
        *,
        max_attempts: int,
        window_seconds: int,
        max_tracked_keys: int = 10_000,
    ) -> None:
        self._max_attempts = max(1, int(max_attempts))
        self._window_seconds = max(1, int(window_seconds))
        self._max_tracked_keys = max(64, int(max_tracked_keys))
        self._lock = threading.Lock()
        self._attempts: dict[str, deque[float]] = {}

    def check_and_record(self, client_key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Record an attempt for client_key and return (allowed, retry_after_seconds)."""
        current = time.monotonic() if now is None else float(now)
        cutoff = current - self._window_seconds

        with self._lock:
            self._evict_if_needed(cutoff)
            timestamps = self._attempts.setdefault(client_key, deque())
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self._max_attempts:
                retry_after = max(1, int(timestamps[0] + self._window_seconds - current) + 1)
                return False, retry_after

            timestamps.append(current)
            return True, 0

    def _evict_if_needed(self, cutoff: float) -> None:
        if len(self._attempts) < self._max_tracked_keys:
            return
        stale_keys = [
            key
            for key, queue in self._attempts.items()
            if not queue or queue[-1] <= cutoff
        ]
        for key in stale_keys:
            self._attempts.pop(key, None)
        while len(self._attempts) >= self._max_tracked_keys:
            oldest_key = next(iter(self._attempts))
            self._attempts.pop(oldest_key, None)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    if not segment:
        raise ValueError("Empty base64url segment.")
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment.encode("ascii") + padding.encode("ascii"))


def _sha256_digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def _sanitize_subject(device_id: str | None) -> str:
    if not device_id:
        return "mobile-client"
    cleaned = "".join(
        ch for ch in device_id.strip() if ch.isalnum() or ch in {"-", "_", "."}
    )
    cleaned = cleaned[:_MAX_SANITIZED_SUB_LEN]
    return cleaned or "mobile-client"


def resolve_client_ip(request: Request, *, trust_proxy_headers: bool) -> str:
    """Resolve client IP safely without trusting spoofable headers unless enabled."""
    if trust_proxy_headers:
        forwarded_for = request.headers.get("x-forwarded-for", "")
        first_hop = forwarded_for.split(",", 1)[0].strip()
        if first_hop:
            return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def verify_pairing_credential(provided: str, settings: Settings) -> bool:
    """Verify the pairing credential in constant time against configured backend secret."""
    configured = settings.api_pairing_secret
    if configured is None:
        return False
    expected_secret = configured.get_secret_value()
    if not expected_secret:
        return False
    return hmac.compare_digest(_sha256_digest(provided), _sha256_digest(expected_secret))


def issue_session_token(
    settings: Settings,
    *,
    device_id: str | None = None,
    now: int | None = None,
) -> tuple[str, int]:
    """Mint a short-lived HMAC-SHA256 Bearer token and return (token, expires_in)."""
    signing_secret = settings.api_token_signing_secret
    if signing_secret is None or not signing_secret.get_secret_value():
        raise ValueError("API_TOKEN_SIGNING_SECRET must be configured to issue session tokens.")

    issued_at = int(time.time()) if now is None else int(now)
    ttl = int(settings.api_token_ttl_seconds)
    payload = {
        "sub": _sanitize_subject(device_id),
        "jti": secrets.token_urlsafe(24),
        "iss": settings.api_token_issuer,
        "aud": settings.api_token_audience,
        "iat": issued_at,
        "exp": issued_at + ttl,
    }
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signing_input = f"{_TOKEN_HEADER_B64}.{payload_b64}".encode("ascii")
    signature = hmac.new(
        signing_secret.get_secret_value().encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()
    token = f"{_TOKEN_HEADER_B64}.{payload_b64}.{_b64url_encode(signature)}"
    return token, ttl


def extract_bearer_token(authorization_header: str | None) -> str:
    """Strictly parse `Authorization: Bearer <token>` without leaking specifics."""
    if not authorization_header:
        raise UnauthorizedError()
    parts = authorization_header.strip().split(" ")
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise UnauthorizedError()
    return parts[1].strip()


def verify_session_token(
    token: str,
    settings: Settings,
    *,
    now: int | None = None,
) -> SessionTokenClaims:
    """Verify HMAC-SHA256 signature, header, expiry, issuer, audience, and jti."""
    signing_secret = settings.api_token_signing_secret
    if signing_secret is None or not signing_secret.get_secret_value():
        raise UnauthorizedError()

    segments = token.split(".")
    if len(segments) != 3 or any(not seg for seg in segments):
        raise UnauthorizedError()
    header_b64, payload_b64, sig_b64 = segments

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(
        signing_secret.get_secret_value().encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()

    try:
        actual_sig = _b64url_decode(sig_b64)
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, binascii.Error, json.JSONDecodeError) as exc:
        raise UnauthorizedError() from exc

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise UnauthorizedError()

    if (
        not isinstance(header, dict)
        or header.get("alg") != "HS256"
        or header.get("typ") != "JWT"
        or not isinstance(payload, dict)
    ):
        raise UnauthorizedError()

    iss = payload.get("iss")
    aud = payload.get("aud")
    sub = payload.get("sub")
    jti = payload.get("jti")
    iat = payload.get("iat")
    exp = payload.get("exp")

    if (
        not isinstance(iss, str)
        or not isinstance(aud, str)
        or not isinstance(sub, str)
        or not isinstance(jti, str)
        or isinstance(iat, bool)
        or isinstance(exp, bool)
        or not isinstance(iat, int)
        or not isinstance(exp, int)
    ):
        raise UnauthorizedError()

    if (
        not hmac.compare_digest(iss, settings.api_token_issuer)
        or not hmac.compare_digest(aud, settings.api_token_audience)
        or not sub.strip()
        or len(jti.strip()) < 16
    ):
        raise UnauthorizedError()

    current_time = int(time.time()) if now is None else int(now)
    if (
        iat > current_time + _MAX_IAT_CLOCK_SKEW_SECONDS
        or current_time >= exp
        or exp - iat <= 0
        or exp - iat > settings.api_token_ttl_seconds
    ):
        raise UnauthorizedError()

    return SessionTokenClaims(
        sub=sub,
        jti=jti,
        iss=iss,
        aud=aud,
        iat=iat,
        exp=exp,
    )
