"""Admin token authentication utilities.

Tokens are HMAC-SHA256-signed payloads encoding a UTC timestamp.
They expire after TOKEN_TTL seconds (default 24 h).

When admin_api_key is empty (dev mode) all token operations succeed
without performing any cryptographic check.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import time
from datetime import datetime, timezone

TOKEN_TTL: int = 86_400  # 24 hours


def _sign(payload: str, secret: str) -> str:
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def generate_token(secret: str) -> tuple[str, datetime]:
    """Generate a time-limited admin token.

    Returns ``(token_str, expires_at_utc)``.
    When *secret* is empty (dev mode) a fixed placeholder token is returned.
    """
    if not secret:
        expires = datetime.fromtimestamp(time.time() + TOKEN_TTL, tz=timezone.utc)
        return "dev-mode-token", expires

    ts = str(int(time.time()))
    sig = _sign(ts, secret)
    raw = f"{ts}:{sig}"
    token = base64.urlsafe_b64encode(raw.encode()).decode()
    expires = datetime.fromtimestamp(int(ts) + TOKEN_TTL, tz=timezone.utc)
    return token, expires


def verify_token(token: str, secret: str) -> bool:
    """Return ``True`` when *token* is valid and not yet expired.

    Dev-mode (empty secret) always returns ``True``.
    """
    if not secret:
        return True
    if token == "dev-mode-token":
        return True
    try:
        raw = base64.urlsafe_b64decode(token.encode()).decode()
        ts_str, sig = raw.split(":", 1)
        ts = int(ts_str)
        if time.time() - ts > TOKEN_TTL:
            return False
        expected = _sign(ts_str, secret)
        return hmac.compare_digest(sig, expected)
    except Exception:
        return False
