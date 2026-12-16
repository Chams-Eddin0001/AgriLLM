"""Authentication, user settings, data export, and account deletion endpoints."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from agrillm.webapi.db import get_conn
from agrillm.webapi.security import (
    SESSION_COOKIE_NAME,
    client_ip,
    hash_password,
    new_session_tokens,
    rate_limiter,
    verify_csrf,
    verify_password,
)

router = APIRouter(prefix="/api", tags=["auth"])


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_session_cookie(response: Response, sid: str) -> None:
    secure = os.environ.get("AGRILLM_COOKIE_SECURE", "0") == "1"
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=sid,
        httponly=True,
        samesite="lax",
        secure=secure,
        max_age=14 * 24 * 3600,
        path="/",
    )


def resolve_session(request: Request) -> Optional[dict]:
    sid = request.cookies.get(SESSION_COOKIE_NAME)
    if not sid:
        return None
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT s.id AS session_id, s.csrf_token, s.expires_at,
                   u.id AS user_id, u.email, u.display_name, u.ui_lang, u.theme, u.memory_enabled
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.id = ?
            """,
            (sid,),
        ).fetchone()
        if not row:
            return None
        if row["expires_at"] < _now_iso():
            conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
            return None
        return dict(row)


def require_session(request: Request) -> dict:
    sess = resolve_session(request)
    if not sess:
        raise HTTPException(status_code=401, detail="Authentication required")
    if request.method.upper() in ("POST", "PUT", "PATCH", "DELETE"):
        verify_csrf(sess["csrf_token"], request.headers.get("x-csrf-token"))
    return sess


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=8, max_length=128)
    display_name: str = Field(..., min_length=1, max_length=80)
    ui_lang: str = Field("ar", pattern="^(ar|fr|en)$")


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)


class SettingsPatch(BaseModel):
    display_name: Optional[str] = Field(None, min_length=1, max_length=80)
    ui_lang: Optional[str] = Field(None, pattern="^(ar|fr|en)$")
    theme: Optional[str] = Field(None, pattern="^(light|dark)$")
    memory_enabled: Optional[bool] = None


@router.post("/auth/register")
def register(body: RegisterRequest, request: Request, response: Response):
    rate_limiter.check(f"auth:{client_ip(request)}", limit=20, window_seconds=60)
    email = body.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=422, detail="Invalid email address")

    uid = str(uuid.uuid4())
    pw_hash = hash_password(body.password)
    now = _now_iso()
    sid, csrf, exp = new_session_tokens()

    with get_conn() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            raise HTTPException(status_code=409, detail="An account with this email already exists")
        conn.execute(
            "INSERT INTO users (id, email, display_name, password_hash, ui_lang, theme, memory_enabled, created_at) "
            "VALUES (?, ?, ?, ?, ?, 'light', 1, ?)",
            (uid, email, body.display_name.strip(), pw_hash, body.ui_lang, now),
        )
        conn.execute(
            "INSERT INTO sessions (id, user_id, csrf_token, expires_at, created_at) VALUES (?, ?, ?, ?, ?)",
            (sid, uid, csrf, exp, now),
        )

    _set_session_cookie(response, sid)
    return {
        "user": {
            "id": uid,
            "email": email,
            "display_name": body.display_name.strip(),
            "ui_lang": body.ui_lang,
            "theme": "light",
            "memory_enabled": True,
            "is_guest": False,
        },
        "csrf_token": csrf,
    }


@router.post("/auth/login")
def login(body: LoginRequest, request: Request, response: Response):
    rate_limiter.check(f"auth:{client_ip(request)}", limit=20, window_seconds=60)
    email = body.email.strip().lower()
    with get_conn() as conn:
        user = conn.execute(
            "SELECT id, email, display_name, password_hash, ui_lang, theme, memory_enabled FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if not user or not verify_password(user["password_hash"], body.password):
            raise HTTPException(status_code=401, detail="Invalid email or password")

        sid, csrf, exp = new_session_tokens()
        conn.execute(
            "INSERT INTO sessions (id, user_id, csrf_token, expires_at, created_at) VALUES (?, ?, ?, ?, ?)",
            (sid, user["id"], csrf, exp, _now_iso()),
        )

    _set_session_cookie(response, sid)
    return {
        "user": {
            "id": user["id"],
            "email": user["email"],
            "display_name": user["display_name"],
            "ui_lang": user["ui_lang"],
            "theme": user["theme"],
            "memory_enabled": bool(user["memory_enabled"]),
            "is_guest": False,
        },
        "csrf_token": csrf,
    }


@router.post("/auth/logout")
def logout(request: Request, response: Response):
    sid = request.cookies.get(SESSION_COOKIE_NAME)
    if sid:
        with get_conn() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
    response.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return {"logged_out": True}


@router.get("/auth/me")
def me(request: Request):
    sess = resolve_session(request)
    if sess:
        return {
            "user": {
                "id": sess["user_id"],
                "email": sess["email"],
                "display_name": sess["display_name"],
                "ui_lang": sess["ui_lang"],
                "theme": sess["theme"],
                "memory_enabled": bool(sess["memory_enabled"]),
                "is_guest": False,
            },
            "csrf_token": sess["csrf_token"],
        }
    return {
        "user": {
            "id": "local-default",
            "email": "local@agrillm.local",
            "display_name": "Guest",
            "ui_lang": "ar",
            "theme": "light",
            "memory_enabled": True,
            "is_guest": True,
        },
        "csrf_token": "",
    }


@router.patch("/settings")
def update_settings(body: SettingsPatch, request: Request):
    sess = resolve_session(request)
    if sess:
        verify_csrf(sess["csrf_token"], request.headers.get("x-csrf-token"))
        uid = sess["user_id"]
    else:
        uid = "local-default"

    updates: list[str] = []
    params: list[object] = []
    if body.display_name is not None:
        updates.append("display_name = ?")
        params.append(body.display_name.strip())
    if body.ui_lang is not None:
        updates.append("ui_lang = ?")
        params.append(body.ui_lang)
    if body.theme is not None:
        updates.append("theme = ?")
        params.append(body.theme)
    if body.memory_enabled is not None:
        updates.append("memory_enabled = ?")
        params.append(1 if body.memory_enabled else 0)

    with get_conn() as conn:
        if updates:
            params.append(uid)
            conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", tuple(params))
        row = conn.execute(
            "SELECT id, email, display_name, ui_lang, theme, memory_enabled FROM users WHERE id = ?",
            (uid,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "user": {
            "id": row["id"],
            "email": row["email"],
            "display_name": row["display_name"],
            "ui_lang": row["ui_lang"],
            "theme": row["theme"],
            "memory_enabled": bool(row["memory_enabled"]),
            "is_guest": uid == "local-default",
        }
    }


@router.get("/auth/export")
def export_my_data(sess: dict = Depends(require_session)):
    uid = sess["user_id"]
    with get_conn() as conn:
        user = conn.execute(
            "SELECT id, email, display_name, ui_lang, theme, memory_enabled, created_at FROM users WHERE id = ?",
            (uid,),
        ).fetchone()
        convs = [dict(r) for r in conn.execute("SELECT * FROM conversations WHERE user_id = ?", (uid,)).fetchall()]
        msgs = [dict(r) for r in conn.execute("SELECT * FROM messages WHERE user_id = ?", (uid,)).fetchall()]
        mems = [dict(r) for r in conn.execute("SELECT * FROM memory_items WHERE user_id = ?", (uid,)).fetchall()]
        docs = [dict(r) for r in conn.execute("SELECT * FROM documents WHERE user_id = ?", (uid,)).fetchall()]
        fb = [dict(r) for r in conn.execute("SELECT * FROM feedback WHERE user_id = ?", (uid,)).fetchall()]

    bundle = {
        "exported_at": _now_iso(),
        "user": dict(user) if user else {},
        "conversations": convs,
        "messages": msgs,
        "memory_items": mems,
        "documents": docs,
        "feedback": fb,
    }
    return Response(
        content=json.dumps(bundle, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="agrillm-my-data.json"'},
    )


@router.delete("/auth/account")
def delete_my_account(response: Response, sess: dict = Depends(require_session)):
    uid = sess["user_id"]
    with get_conn() as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (uid,))

    user_dir = Path(os.environ.get("AGRILLM_USER_DATA_DIR", "data/user")) / uid
    if user_dir.exists() and user_dir.is_dir():
        shutil.rmtree(user_dir, ignore_errors=True)

    response.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return {"deleted": True}
