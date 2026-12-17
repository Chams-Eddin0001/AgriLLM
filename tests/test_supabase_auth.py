"""Phase 2 tests: Supabase JWT verification, strict claims, and admin_users authorization."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from agrillm.inference.server import create_app
from agrillm.webapi.supabase_auth import is_admin_user, verify_supabase_jwt


def _make_hs256_token(sub: str, secret: str, iss: str, aud: str = "authenticated", exp_delta_s: int = 300, extra: dict | None = None) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": sub,
        "aud": aud,
        "iss": iss,
        "exp": int((now + timedelta(seconds=exp_delta_s)).timestamp()),
        "iat": int(now.timestamp()),
        **(extra or {}),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def test_supabase_jwt_verification_and_claims(monkeypatch):
    supa_url = "https://example.supabase.co"
    secret = "test-super-secret-jwt-key-minimum-32-bytes"
    monkeypatch.setenv("SUPABASE_URL", supa_url)
    monkeypatch.setenv("SUPABASE_JWT_SECRET", secret)

    valid_tok = _make_hs256_token(
        sub="11111111-1111-1111-1111-111111111111",
        secret=secret,
        iss=f"{supa_url}/auth/v1",
        extra={"user_metadata": {"role": "admin"}},
    )
    claims = verify_supabase_jwt(valid_tok)
    assert claims["sub"] == "11111111-1111-1111-1111-111111111111"

    # Expired token rejected
    expired_tok = _make_hs256_token("11111111-1111-1111-1111-111111111111", secret, f"{supa_url}/auth/v1", exp_delta_s=-10)
    with pytest.raises(HTTPException) as exc1:
        verify_supabase_jwt(expired_tok)
    assert exc1.value.status_code == 401

    # Wrong audience rejected
    wrong_aud = _make_hs256_token("11111111-1111-1111-1111-111111111111", secret, f"{supa_url}/auth/v1", aud="anon")
    with pytest.raises(HTTPException):
        verify_supabase_jwt(wrong_aud)

    # Wrong issuer rejected
    wrong_iss = _make_hs256_token("11111111-1111-1111-1111-111111111111", secret, "https://evil.supabase.co/auth/v1")
    with pytest.raises(HTTPException):
        verify_supabase_jwt(wrong_iss)


def test_require_supabase_auth_blocks_unauthenticated_and_ignores_user_metadata(tmp_path, monkeypatch):
    supa_url = "https://example.supabase.co"
    secret = "test-super-secret-jwt-key-minimum-32-bytes"
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "p2s.sqlite3"))
    monkeypatch.setenv("SUPABASE_URL", supa_url)
    monkeypatch.setenv("SUPABASE_JWT_SECRET", secret)
    monkeypatch.setenv("AGRILLM_REQUIRE_SUPABASE_AUTH", "1")

    app = create_app()
    with TestClient(app) as client:
        # Unauthenticated request must return 401
        assert client.get("/api/conversations").status_code == 401

        # Token with user_metadata.role=admin MUST NOT grant admin
        tok = _make_hs256_token(
            "22222222-2222-2222-2222-222222222222",
            secret,
            f"{supa_url}/auth/v1",
            extra={"user_metadata": {"role": "admin"}},
        )
        assert is_admin_user("22222222-2222-2222-2222-222222222222") is False

        # Valid Bearer token authenticates as sub
        res = client.get("/api/conversations", headers={"Authorization": f"Bearer {tok}"})
        assert res.status_code == 200
