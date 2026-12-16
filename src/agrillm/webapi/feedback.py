"""Feedback (thumbs up/down) and conversation export (Markdown / printable HTML) endpoints."""

from __future__ import annotations

import html
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field

from agrillm.webapi.chat import get_current_user_id_optional
from agrillm.webapi.db import get_conn

router = APIRouter(prefix="/api", tags=["feedback"])


class FeedbackRequest(BaseModel):
    conversation_id: str = Field(..., min_length=1, max_length=80)
    message_id: str = Field(..., min_length=1, max_length=80)
    rating: int = Field(..., ge=-1, le=1)
    note: str = Field("", max_length=500)


@router.post("/feedback")
def submit_feedback(
    body: FeedbackRequest,
    user_id: str = Depends(get_current_user_id_optional),
):
    if body.rating not in (-1, 1):
        raise HTTPException(status_code=422, detail="rating must be -1 or 1")
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM feedback WHERE user_id = ? AND message_id = ?",
            (user_id, body.message_id),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE feedback SET rating = ?, note = ?, created_at = ? WHERE id = ?",
                (body.rating, body.note.strip(), now, existing["id"]),
            )
            fid = existing["id"]
        else:
            fid = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO feedback (id, user_id, conversation_id, message_id, rating, note, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (fid, user_id, body.conversation_id, body.message_id, body.rating, body.note.strip(), now),
            )
    return {"id": fid, "rating": body.rating}


@router.get("/conversations/{conversation_id}/export")
def export_conversation(
    conversation_id: str,
    format: str = Query("md", pattern="^(md|html)$"),
    user_id: str = Depends(get_current_user_id_optional),
):
    with get_conn() as conn:
        conv = conn.execute(
            "SELECT id, title, lang, created_at FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")
        msgs = conn.execute(
            "SELECT role, content, created_at FROM messages WHERE conversation_id = ? AND user_id = ? ORDER BY created_at ASC",
            (conversation_id, user_id),
        ).fetchall()

    title = conv["title"] or "AgriLLM Conversation"
    if format == "md":
        lines = [f"# {title}", "", f"*Exported from AgriLLM ({conv['created_at']})*", ""]
        for m in msgs:
            speaker = "User" if m["role"] == "user" else "AgriLLM"
            lines.append(f"## {speaker}")
            lines.append("")
            lines.append(m["content"])
            lines.append("")
        md_text = "\n".join(lines)
        return Response(
            content=md_text,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="conversation-{conversation_id[:8]}.md"'},
        )

    blocks = []
    for m in msgs:
        speaker = "User" if m["role"] == "user" else "AgriLLM"
        blocks.append(
            f"<div class='msg {m['role']}'><h3>{speaker}</h3><pre>{html.escape(m['content'])}</pre></div>"
        )
    html_doc = f"""<!doctype html>
<html dir="auto"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:780px;margin:2rem auto;padding:0 1rem;color:#111}}
.msg{{border:1px solid #ddd;border-radius:10px;padding:12px 16px;margin-bottom:14px}}
.msg.user{{background:#f0fdf4;border-color:#bbf7d0}}
pre{{white-space:pre-wrap;font-family:inherit;margin:0}}
</style></head><body><h1>{html.escape(title)}</h1>{''.join(blocks)}</body></html>"""
    return Response(
        content=html_doc,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="conversation-{conversation_id[:8]}.html"'},
    )
