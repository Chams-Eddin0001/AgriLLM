"""Server-side Supabase PostgREST, Storage, and Auth Admin helper (uses service_role key ONLY on server)."""

from __future__ import annotations

import os
from typing import Any, Optional

import httpx


def get_supabase_url() -> str:
    return os.environ.get("SUPABASE_URL", os.environ.get("NEXT_PUBLIC_SUPABASE_URL", "")).strip().rstrip("/")


def get_service_role_key() -> str:
    return os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()


def is_supabase_configured() -> bool:
    url = get_supabase_url()
    key = get_service_role_key()
    if not url or not key:
        return False
    if "YOUR_PROJECT_REF" in url or "YOUR_SUPABASE" in key:
        return False
    return url.startswith("https://") or url.startswith("http://")


def _admin_headers(extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    key = get_service_role_key()
    h = {
        "apikey": key,
        "Content-Type": "application/json",
    }
    if key.startswith("eyJ"):
        h["Authorization"] = f"Bearer {key}"
    if extra:
        h.update(extra)
    return h


def rest_select(
    table: str,
    params: dict[str, str],
    single: bool = False,
) -> Any:
    url = f"{get_supabase_url()}/rest/v1/{table}"
    headers = _admin_headers({"Accept": "application/vnd.pgrst.object+json" if single else "application/json"})
    resp = httpx.get(url, headers=headers, params=params, timeout=10.0)
    if single and resp.status_code == 406:
        return None
    resp.raise_for_status()
    return resp.json()


def rest_insert(table: str, payload: dict[str, Any] | list[dict[str, Any]], upsert: bool = False) -> Any:
    url = f"{get_supabase_url()}/rest/v1/{table}"
    prefer = "return=representation"
    if upsert:
        prefer = "resolution=merge-duplicates,return=representation"
    headers = _admin_headers({"Prefer": prefer})
    resp = httpx.post(url, headers=headers, json=payload, timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def rest_patch(table: str, params: dict[str, str], payload: dict[str, Any]) -> Any:
    url = f"{get_supabase_url()}/rest/v1/{table}"
    headers = _admin_headers({"Prefer": "return=representation"})
    resp = httpx.patch(url, headers=headers, params=params, json=payload, timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def rest_delete(table: str, params: dict[str, str]) -> None:
    url = f"{get_supabase_url()}/rest/v1/{table}"
    resp = httpx.delete(url, headers=_admin_headers(), params=params, timeout=10.0)
    resp.raise_for_status()


def storage_upload(bucket: str, path: str, data: bytes, content_type: str) -> None:
    url = f"{get_supabase_url()}/storage/v1/object/{bucket}/{path}"
    key = get_service_role_key()
    headers = {
        "apikey": key,
        "Content-Type": content_type,
        "x-upsert": "true",
    }
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    resp = httpx.post(url, headers=headers, content=data, timeout=20.0)
    resp.raise_for_status()


def storage_create_signed_url(bucket: str, path: str, expires_in: int = 120) -> str:
    url = f"{get_supabase_url()}/storage/v1/object/sign/{bucket}/{path}"
    resp = httpx.post(url, headers=_admin_headers(), json={"expiresIn": expires_in}, timeout=10.0)
    resp.raise_for_status()
    signed = resp.json().get("signedURL", "")
    if signed.startswith("/"):
        return f"{get_supabase_url()}/storage/v1{signed}"
    return signed


def storage_delete_prefix(bucket: str, prefix: str) -> None:
    list_url = f"{get_supabase_url()}/storage/v1/object/list/{bucket}"
    resp = httpx.post(list_url, headers=_admin_headers(), json={"prefix": prefix, "limit": 1000}, timeout=10.0)
    if resp.status_code >= 400:
        return
    items = resp.json() or []
    paths = [f"{prefix.rstrip('/')}/{it['name']}" for it in items if it.get("name")]
    if not paths:
        return
    del_url = f"{get_supabase_url()}/storage/v1/object/{bucket}"
    httpx.request("DELETE", del_url, headers=_admin_headers(), json={"prefixes": paths}, timeout=10.0)


def auth_admin_delete_user(user_id: str) -> None:
    url = f"{get_supabase_url()}/auth/v1/admin/users/{user_id}"
    resp = httpx.delete(url, headers=_admin_headers(), timeout=10.0)
    resp.raise_for_status()


def log_audit_event(user_id: Optional[str], event_type: str, metadata: Optional[dict[str, Any]] = None) -> None:
    """Record a security event without PII or message content."""
    if not is_supabase_configured():
        return
    try:
        rest_insert(
            "audit_log",
            {
                "user_id": user_id,
                "event_type": event_type[:80],
                "metadata": metadata or {},
            },
        )
    except Exception:
        pass
