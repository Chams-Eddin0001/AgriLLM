"""Supabase JWT verification (JWKS + HS256 fallback) and admin authorization."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Optional

import jwt
from fastapi import HTTPException, Request

from agrillm.webapi.supabase_client import (
    get_supabase_url,
    is_supabase_configured,
    log_audit_event,
    rest_select,
)


@lru_cache(maxsize=4)
def _get_jwks_client(jwks_url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(jwks_url, cache_keys=True)


def verify_supabase_jwt(token: str) -> dict[str, Any]:
    """
    Verify a Supabase access_token JWT:
    - signature (via JWKS ES256/RS256 or SUPABASE_JWT_SECRET HS256)
    - exp, aud='authenticated', iss='{SUPABASE_URL}/auth/v1'
    Returns decoded claims; `sub` is the trusted user_id.
    """
    supa_url = get_supabase_url()
    if not supa_url:
        raise HTTPException(status_code=503, detail="Supabase URL is not configured")

    issuer = f"{supa_url}/auth/v1"
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid authorization token") from exc

    alg = header.get("alg", "HS256")
    jwt_secret = os.environ.get("SUPABASE_JWT_SECRET", "").strip()

    try:
        if alg == "HS256":
            if not jwt_secret:
                raise HTTPException(status_code=401, detail="HS256 token received but SUPABASE_JWT_SECRET is unset")
            claims = jwt.decode(
                token,
                jwt_secret,
                algorithms=["HS256"],
                audience="authenticated",
                issuer=issuer,
                options={"require": ["exp", "sub", "aud", "iss"]},
            )
        else:
            jwks_url = f"{supa_url}/auth/v1/.well-known/jwks.json"
            signing_key = _get_jwks_client(jwks_url).get_signing_key_from_jwt(token).key
            claims = jwt.decode(
                token,
                signing_key,
                algorithms=[alg],
                audience="authenticated",
                issuer=issuer,
                options={"require": ["exp", "sub", "aud", "iss"]},
            )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status_code=401, detail="Session expired") from exc
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid session token") from exc

    if not claims.get("sub"):
        raise HTTPException(status_code=401, detail="Token missing subject")
    return claims


def extract_bearer_token(request: Request) -> Optional[str]:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def resolve_supabase_user_id(request: Request, required: bool = False) -> Optional[str]:
    """
    If Authorization: Bearer <jwt> is present, ALWAYS verify it and return `sub`.
    If `required` or `AGRILLM_REQUIRE_SUPABASE_AUTH=1`, reject missing/invalid tokens with 401.
    """
    token = extract_bearer_token(request)
    must_auth = required or os.environ.get("AGRILLM_REQUIRE_SUPABASE_AUTH", "0") == "1"

    if not token:
        if must_auth:
            raise HTTPException(status_code=401, detail="Authentication required")
        return None

    try:
        claims = verify_supabase_jwt(token)
        return str(claims["sub"])
    except HTTPException:
        log_audit_event(None, "auth_jwt_rejected", {"path": request.url.path})
        raise


def is_admin_user(user_id: str) -> bool:
    """Check admin membership from public.admin_users ONLY (never user_metadata)."""
    if not user_id or not is_supabase_configured():
        return False
    try:
        row = rest_select("admin_users", {"user_id": f"eq.{user_id}", "select": "user_id"}, single=True)
        return row is not None
    except Exception:
        return False


def require_admin_user(request: Request) -> str:
    uid = resolve_supabase_user_id(request, required=True)
    if not uid or not is_admin_user(uid):
        log_audit_event(uid, "admin_access_denied", {"path": request.url.path})
        raise HTTPException(status_code=403, detail="Admin access required")
    return uid
