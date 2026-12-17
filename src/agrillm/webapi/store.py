"""Unified user-data store: uses Supabase when configured, with SQLite fallback for offline dev/tests."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from agrillm.webapi.db import get_conn
from agrillm.webapi.supabase_client import (
    auth_admin_delete_user,
    is_supabase_configured,
    log_audit_event,
    rest_delete,
    rest_insert,
    rest_patch,
    rest_select,
    storage_delete_prefix,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Profiles & Settings
# ---------------------------------------------------------------------------
def get_profile(user_id: str) -> Optional[dict[str, Any]]:
    if is_supabase_configured():
        row = rest_select("profiles", {"id": f"eq.{user_id}", "select": "*"}, single=True)
        if row:
            return {
                "id": row["id"],
                "display_name": row.get("display_name", ""),
                "ui_lang": row.get("language", "ar"),
                "governorate": row.get("governorate") or "",
                "memory_enabled": bool(row.get("memory_enabled", True)),
            }
        return None
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, display_name, ui_lang, theme, memory_enabled FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None


def update_profile(
    user_id: str,
    display_name: Optional[str] = None,
    ui_lang: Optional[str] = None,
    governorate: Optional[str] = None,
    memory_enabled: Optional[bool] = None,
    theme: Optional[str] = None,
) -> dict[str, Any]:
    if is_supabase_configured():
        payload: dict[str, Any] = {"id": user_id}
        if display_name is not None:
            payload["display_name"] = display_name.strip()[:80]
        if ui_lang is not None:
            payload["language"] = ui_lang
        if governorate is not None:
            payload["governorate"] = governorate.strip()[:80]
        if memory_enabled is not None:
            payload["memory_enabled"] = memory_enabled
        rows = rest_insert("profiles", payload, upsert=True)
        row = rows[0] if isinstance(rows, list) and rows else payload
        return {
            "id": user_id,
            "display_name": row.get("display_name", ""),
            "ui_lang": row.get("language", "ar"),
            "governorate": row.get("governorate") or "",
            "memory_enabled": bool(row.get("memory_enabled", True)),
            "is_guest": False,
        }

    updates: list[str] = []
    params: list[Any] = []
    if display_name is not None:
        updates.append("display_name = ?")
        params.append(display_name.strip())
    if ui_lang is not None:
        updates.append("ui_lang = ?")
        params.append(ui_lang)
    if theme is not None:
        updates.append("theme = ?")
        params.append(theme)
    if memory_enabled is not None:
        updates.append("memory_enabled = ?")
        params.append(1 if memory_enabled else 0)
    with get_conn() as conn:
        if updates:
            params.append(user_id)
            conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", tuple(params))
        row = conn.execute(
            "SELECT id, email, display_name, ui_lang, theme, memory_enabled FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else {"id": user_id}


# ---------------------------------------------------------------------------
# Conversations & Messages
# ---------------------------------------------------------------------------
def list_conversations(user_id: str, q: Optional[str] = None) -> list[dict[str, Any]]:
    if is_supabase_configured():
        params: dict[str, str] = {
            "user_id": f"eq.{user_id}",
            "select": "id,title,lang,pinned,created_at,updated_at",
            "order": "pinned.desc,updated_at.desc",
            "limit": "100",
        }
        if q and q.strip():
            params["title"] = f"ilike.*{q.strip()}*"
        return rest_select("conversations", params) or []

    with get_conn() as conn:
        if q and q.strip():
            like = f"%{q.strip()}%"
            rows = conn.execute(
                """
                SELECT DISTINCT c.id, c.title, c.lang, c.pinned, c.created_at, c.updated_at
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.user_id = ? AND (c.title LIKE ? OR m.content LIKE ?)
                ORDER BY c.pinned DESC, c.updated_at DESC
                LIMIT 100
                """,
                (user_id, like, like),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, title, lang, pinned, created_at, updated_at
                FROM conversations
                WHERE user_id = ?
                ORDER BY pinned DESC, updated_at DESC
                LIMIT 100
                """,
                (user_id,),
            ).fetchall()
    return [dict(r) for r in rows]


def create_conversation(user_id: str, title: str, lang: str) -> dict[str, Any]:
    cid = str(uuid.uuid4())
    now = _now_iso()
    if is_supabase_configured():
        rows = rest_insert(
            "conversations",
            {
                "id": cid,
                "user_id": user_id,
                "title": title.strip()[:120],
                "lang": lang,
                "pinned": False,
                "rolling_summary": "",
                "created_at": now,
                "updated_at": now,
            },
        )
        return rows[0] if isinstance(rows, list) and rows else {"id": cid, "title": title, "lang": lang, "pinned": False}

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO conversations (id, user_id, title, lang, pinned, rolling_summary, summary_upto_idx, created_at, updated_at)
            VALUES (?, ?, ?, ?, 0, '', 0, ?, ?)
            """,
            (cid, user_id, title.strip(), lang, now, now),
        )
    return {"id": cid, "title": title.strip(), "lang": lang, "pinned": 0, "created_at": now, "updated_at": now}


def get_conversation_detail(user_id: str, conversation_id: str) -> Optional[dict[str, Any]]:
    if is_supabase_configured():
        conv = rest_select(
            "conversations",
            {"id": f"eq.{conversation_id}", "user_id": f"eq.{user_id}", "select": "*"},
            single=True,
        )
        if not conv:
            return None
        msgs = rest_select(
            "messages",
            {
                "conversation_id": f"eq.{conversation_id}",
                "user_id": f"eq.{user_id}",
                "select": "id,role,content,citations,created_at",
                "order": "created_at.asc",
            },
        ) or []
        for m in msgs:
            m["metadata"] = m.pop("citations", {}) or {}
        return {"conversation": conv, "messages": msgs}

    with get_conn() as conn:
        conv = conn.execute(
            "SELECT id, title, lang, pinned, rolling_summary, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not conv:
            return None
        msgs = conn.execute(
            "SELECT id, role, content, metadata_json, created_at FROM messages WHERE conversation_id = ? AND user_id = ? ORDER BY created_at ASC",
            (conversation_id, user_id),
        ).fetchall()
    messages = []
    for m in msgs:
        d = dict(m)
        try:
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        except json.JSONDecodeError:
            d["metadata"] = {}
        messages.append(d)
    return {"conversation": dict(conv), "messages": messages}


def patch_conversation(
    user_id: str,
    conversation_id: str,
    title: Optional[str] = None,
    pinned: Optional[bool] = None,
    lang: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    now = _now_iso()
    if is_supabase_configured():
        payload: dict[str, Any] = {"updated_at": now}
        if title is not None:
            payload["title"] = title.strip()[:120]
        if pinned is not None:
            payload["pinned"] = bool(pinned)
        if lang is not None:
            payload["lang"] = lang
        rows = rest_patch(
            "conversations",
            {"id": f"eq.{conversation_id}", "user_id": f"eq.{user_id}"},
            payload,
        )
        return rows[0] if isinstance(rows, list) and rows else None

    with get_conn() as conn:
        conv = conn.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not conv:
            return None
        updates: list[str] = []
        params: list[Any] = []
        if title is not None:
            updates.append("title = ?")
            params.append(title.strip())
        if pinned is not None:
            updates.append("pinned = ?")
            params.append(1 if pinned else 0)
        if lang is not None:
            updates.append("lang = ?")
            params.append(lang)
        if updates:
            updates.append("updated_at = ?")
            params.append(now)
            params.extend([conversation_id, user_id])
            conn.execute(
                f"UPDATE conversations SET {', '.join(updates)} WHERE id = ? AND user_id = ?",
                tuple(params),
            )
        row = conn.execute(
            "SELECT id, title, lang, pinned, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
    return dict(row) if row else None


def delete_conversation(user_id: str, conversation_id: str) -> bool:
    if is_supabase_configured():
        existing = rest_select(
            "conversations",
            {"id": f"eq.{conversation_id}", "user_id": f"eq.{user_id}", "select": "id"},
            single=True,
        )
        if not existing:
            return False
        rest_delete("conversations", {"id": f"eq.{conversation_id}", "user_id": f"eq.{user_id}"})
        return True

    with get_conn() as conn:
        cur = conn.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
        return cur.rowcount > 0


def insert_message(
    msg_id: str,
    conversation_id: str,
    user_id: str,
    role: str,
    content: str,
    metadata: dict[str, Any],
    rolling_summary: Optional[str] = None,
) -> None:
    now = _now_iso()
    if is_supabase_configured():
        rest_insert(
            "messages",
            {
                "id": msg_id,
                "conversation_id": conversation_id,
                "user_id": user_id,
                "role": role,
                "content": content,
                "citations": metadata,
                "created_at": now,
            },
        )
        if rolling_summary is not None:
            rest_patch(
                "conversations",
                {"id": f"eq.{conversation_id}", "user_id": f"eq.{user_id}"},
                {"rolling_summary": rolling_summary, "updated_at": now},
            )
        return

    with get_conn() as conn:
        conn.execute(
            "INSERT INTO messages (id, conversation_id, user_id, role, content, metadata_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (msg_id, conversation_id, user_id, role, content, json.dumps(metadata, ensure_ascii=False), now),
        )
        if rolling_summary is not None:
            conn.execute(
                "UPDATE conversations SET rolling_summary = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (rolling_summary, now, conversation_id, user_id),
            )


# ---------------------------------------------------------------------------
# Memory & Feedback
# ---------------------------------------------------------------------------
def list_memory_items(user_id: str) -> tuple[bool, list[dict[str, Any]]]:
    if is_supabase_configured():
        prof = rest_select("profiles", {"id": f"eq.{user_id}", "select": "memory_enabled"}, single=True)
        enabled = bool(prof.get("memory_enabled", True)) if prof else True
        items = rest_select(
            "memory_items",
            {"user_id": f"eq.{user_id}", "select": "*", "order": "updated_at.desc"},
        ) or []
        return enabled, items

    with get_conn() as conn:
        u = conn.execute("SELECT memory_enabled FROM users WHERE id = ?", (user_id,)).fetchone()
        enabled = bool(u["memory_enabled"]) if u else True
        rows = conn.execute(
            "SELECT id, category, key, value, created_at, updated_at FROM memory_items WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
    return enabled, [dict(r) for r in rows]


def upsert_memory_item(user_id: str, category: str, key: str, value: str, source: str = "user_confirmed") -> dict[str, Any]:
    now = _now_iso()
    if is_supabase_configured():
        rows = rest_insert(
            "memory_items",
            {
                "user_id": user_id,
                "category": category,
                "key": key,
                "value": value,
                "source": source,
                "updated_at": now,
            },
            upsert=True,
        )
        return rows[0] if isinstance(rows, list) and rows else {"category": category, "key": key, "value": value}

    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM memory_items WHERE user_id = ? AND category = ? AND key = ?",
            (user_id, category, key),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE memory_items SET value = ?, updated_at = ? WHERE id = ?",
                (value, now, existing["id"]),
            )
            mid = existing["id"]
        else:
            mid = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO memory_items (id, user_id, category, key, value, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (mid, user_id, category, key, value, now, now),
            )
    return {"id": mid, "category": category, "key": key, "value": value}


def save_feedback(user_id: str, conversation_id: str, message_id: str, rating: int, note: str) -> str:
    now = _now_iso()
    if is_supabase_configured():
        fid = str(uuid.uuid4())
        rest_insert(
            "feedback",
            {
                "id": fid,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "message_id": message_id,
                "rating": rating,
                "comment": note.strip(),
                "created_at": now,
            },
        )
        return fid

    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM feedback WHERE user_id = ? AND message_id = ?",
            (user_id, message_id),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE feedback SET rating = ?, note = ?, created_at = ? WHERE id = ?",
                (rating, note.strip(), now, existing["id"]),
            )
            return existing["id"]
        fid = str(uuid.uuid4())
        conn.execute(
            "INSERT INTO feedback (id, user_id, conversation_id, message_id, rating, note, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (fid, user_id, conversation_id, message_id, rating, note.strip(), now),
        )
        return fid


def export_user_bundle(user_id: str) -> dict[str, Any]:
    if is_supabase_configured():
        prof = rest_select("profiles", {"id": f"eq.{user_id}", "select": "*"}, single=True) or {}
        convs = rest_select("conversations", {"user_id": f"eq.{user_id}", "select": "*"}) or []
        msgs = rest_select("messages", {"user_id": f"eq.{user_id}", "select": "*"}) or []
        mems = rest_select("memory_items", {"user_id": f"eq.{user_id}", "select": "*"}) or []
        atts = rest_select("attachments", {"user_id": f"eq.{user_id}", "select": "*"}) or []
        fb = rest_select("feedback", {"user_id": f"eq.{user_id}", "select": "*"}) or []
        vs = rest_select("vision_submissions", {"user_id": f"eq.{user_id}", "select": "*"}) or []
        log_audit_event(user_id, "data_export", {})
        return {
            "exported_at": _now_iso(),
            "profile": prof,
            "conversations": convs,
            "messages": msgs,
            "memory_items": mems,
            "attachments": atts,
            "feedback": fb,
            "vision_submissions": vs,
        }

    with get_conn() as conn:
        user = conn.execute(
            "SELECT id, email, display_name, ui_lang, theme, memory_enabled, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        convs = [dict(r) for r in conn.execute("SELECT * FROM conversations WHERE user_id = ?", (user_id,)).fetchall()]
        msgs = [dict(r) for r in conn.execute("SELECT * FROM messages WHERE user_id = ?", (user_id,)).fetchall()]
        mems = [dict(r) for r in conn.execute("SELECT * FROM memory_items WHERE user_id = ?", (user_id,)).fetchall()]
        docs = [dict(r) for r in conn.execute("SELECT * FROM documents WHERE user_id = ?", (user_id,)).fetchall()]
        fb = [dict(r) for r in conn.execute("SELECT * FROM feedback WHERE user_id = ?", (user_id,)).fetchall()]
    return {
        "exported_at": _now_iso(),
        "user": dict(user) if user else {},
        "conversations": convs,
        "messages": msgs,
        "memory_items": mems,
        "documents": docs,
        "feedback": fb,
    }


def delete_user_completely(user_id: str) -> None:
    if is_supabase_configured():
        storage_delete_prefix("user-uploads", user_id)
        storage_delete_prefix("vision-training", user_id)
        rest_delete("vision_submissions", {"user_id": f"eq.{user_id}"})
        rest_delete("attachments", {"user_id": f"eq.{user_id}"})
        rest_delete("memory_items", {"user_id": f"eq.{user_id}"})
        rest_delete("feedback", {"user_id": f"eq.{user_id}"})
        rest_delete("conversations", {"user_id": f"eq.{user_id}"})
        rest_delete("profiles", {"id": f"eq.{user_id}"})
        log_audit_event(None, "account_deleted", {})
        try:
            auth_admin_delete_user(user_id)
        except Exception:
            pass
        return

    with get_conn() as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    user_dir = Path(os.environ.get("AGRILLM_USER_DATA_DIR", "data/user")) / user_id
    if user_dir.exists() and user_dir.is_dir():
        shutil.rmtree(user_dir, ignore_errors=True)
