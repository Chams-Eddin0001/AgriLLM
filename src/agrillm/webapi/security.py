"""Security utilities: argon2id password hashing, sessions, CSRF, and rate limiting."""

from __future__ import annotations

import hmac
import os
import secrets
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Optional

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import HTTPException, Request

_PH = PasswordHasher()  # argon2id by default in argon2-cffi

SESSION_COOKIE_NAME = "agrillm_session"
SESSION_TTL_DAYS = 14


def hash_password(password: str) -> str:
    return _PH.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    if not password_hash or password_hash.startswith("!"):
        return False
    try:
        return _PH.verify(password_hash, password)
    except VerifyMismatchError:
        return False
    except Exception:
        return False


def new_session_tokens() -> tuple[str, str, str]:
    """Return (session_id, csrf_token, expires_at_iso)."""
    sid = secrets.token_urlsafe(32)
    csrf = secrets.token_urlsafe(24)
    exp = (datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS)).isoformat()
    return sid, csrf, exp


def verify_csrf(expected_token: Optional[str], provided_token: Optional[str]) -> None:
    if os.environ.get("AGRILLM_DISABLE_CSRF") == "1":
        return
    if not expected_token or not provided_token:
        raise HTTPException(status_code=403, detail="Missing CSRF token")
    if not hmac.compare_digest(expected_token, provided_token):
        raise HTTPException(status_code=403, detail="Invalid CSRF token")


class SlidingWindowRateLimiter:
    """Simple in-memory sliding-window rate limiter."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window_seconds: int = 60) -> None:
        now = time.monotonic()
        q = self._hits[key]
        cutoff = now - window_seconds
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait a moment.")
        q.append(now)


rate_limiter = SlidingWindowRateLimiter()


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
