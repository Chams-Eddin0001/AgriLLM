"""Plant-vision continuous improvement data engine and admin review queue."""

from __future__ import annotations

import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from agrillm.webapi.chat import get_current_user_id_optional
from agrillm.webapi.db import get_conn
from agrillm.webapi.supabase_auth import require_admin_user
from agrillm.webapi.supabase_client import (
    is_supabase_configured,
    log_audit_event,
    rest_insert,
    rest_patch,
    rest_select,
    storage_upload,
)

router = APIRouter(prefix="/api", tags=["vision-engine"])


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_admin(request: Request) -> str:
    if is_supabase_configured() or os.environ.get("AGRILLM_REQUIRE_SUPABASE_AUTH") == "1":
        return require_admin_user(request)
    # Local offline test/dev mode: require explicit x-admin-key if configured, else allow local-default
    expected = os.environ.get("AGRILLM_ADMIN_TEST_KEY")
    if expected:
        if request.headers.get("x-admin-key") != expected:
            raise HTTPException(status_code=403, detail="Admin access required")
    return "local-admin"


class VisionFeedbackIn(BaseModel):
    attachment_id: str = Field(..., min_length=1, max_length=80)
    is_correct: bool
    predicted_label: Optional[str] = Field(None, max_length=120)
    user_label: Optional[str] = Field(None, max_length=120)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    model_version: str = Field("vision_v1", max_length=64)
    consent_to_train: bool = False  # Opt-in, OFF by default


class VisionReviewPatch(BaseModel):
    review_status: str = Field(..., pattern="^(verified|rejected|pending)$")
    user_label: Optional[str] = Field(None, max_length=120)


@router.post("/vision/feedback")
def submit_vision_feedback(
    body: VisionFeedbackIn,
    user_id: str = Depends(get_current_user_id_optional),
):
    """
    Record user feedback on a plant-vision diagnosis.
    ONLY when consent_to_train=True is the EXIF-stripped photo copied into vision_submissions.
    """
    if not body.consent_to_train:
        return {"stored_for_training": False, "reason": "Opt-in consent not granted."}

    final_user_label = (body.user_label or (body.predicted_label if body.is_correct else "") or "").strip() or None
    sub_id = str(uuid.uuid4())
    now = _now_iso()

    if is_supabase_configured():
        att = rest_select(
            "attachments",
            {"id": f"eq.{body.attachment_id}", "user_id": f"eq.{user_id}", "select": "storage_path"},
            single=True,
        )
        if not att:
            raise HTTPException(status_code=404, detail="Attachment not found")
        vision_path = f"{user_id}/{sub_id}.jpg"
        # Reference the already EXIF-stripped attachment path
        rest_insert(
            "vision_submissions",
            {
                "id": sub_id,
                "user_id": user_id,
                "image_path": att["storage_path"],
                "model_version": body.model_version,
                "predicted_label": body.predicted_label,
                "confidence": body.confidence,
                "user_label": final_user_label,
                "consent_to_train": True,
                "review_status": "pending",
                "created_at": now,
            },
        )
        log_audit_event(user_id, "vision_submission_created", {"submission_id": sub_id})
        return {"stored_for_training": True, "submission_id": sub_id, "image_path": vision_path}

    with get_conn() as conn:
        att = conn.execute(
            "SELECT storage_path FROM attachments WHERE id = ? AND user_id = ?",
            (body.attachment_id, user_id),
        ).fetchone()
        if not att:
            raise HTTPException(status_code=404, detail="Attachment not found")

        src_path = Path(att["storage_path"])
        dest_dir = Path(os.environ.get("AGRILLM_USER_DATA_DIR", "data/user")) / "vision_submissions" / user_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{sub_id}{src_path.suffix or '.jpg'}"
        if src_path.exists():
            shutil.copy2(src_path, dest_path)

        conn.execute(
            """
            INSERT INTO vision_submissions (
                id, user_id, image_path, model_version, predicted_label, confidence,
                user_label, consent_to_train, review_status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 'pending', ?)
            """,
            (
                sub_id,
                user_id,
                str(dest_path),
                body.model_version,
                body.predicted_label,
                body.confidence,
                final_user_label,
                now,
            ),
        )
    return {"stored_for_training": True, "submission_id": sub_id}


def _active_learning_priority(row: dict[str, Any]) -> tuple[int, float]:
    """Lower tuple sorts first: prioritize user disagreement + low confidence."""
    pred = (row.get("predicted_label") or "").strip().lower()
    ulab = (row.get("user_label") or "").strip().lower()
    disagreed = 0 if (ulab and pred and ulab != pred) else 1
    return (disagreed, float(row.get("confidence") or 0.0))


@router.get("/admin/vision/submissions")
def list_vision_submissions(
    request: Request,
    status: str = Query("pending", pattern="^(pending|verified|rejected|all)$"),
    admin_uid: str = Depends(_require_admin),
):
    if is_supabase_configured():
        params: dict[str, str] = {"select": "*", "order": "confidence.asc,created_at.desc", "limit": "200"}
        if status != "all":
            params["review_status"] = f"eq.{status}"
        rows = rest_select("vision_submissions", params) or []
    else:
        with get_conn() as conn:
            if status == "all":
                qrows = conn.execute("SELECT * FROM vision_submissions ORDER BY confidence ASC, created_at DESC LIMIT 200").fetchall()
            else:
                qrows = conn.execute(
                    "SELECT * FROM vision_submissions WHERE review_status = ? ORDER BY confidence ASC, created_at DESC LIMIT 200",
                    (status,),
                ).fetchall()
            rows = [dict(r) for r in qrows]

    rows.sort(key=_active_learning_priority)
    return {"submissions": rows}


@router.patch("/admin/vision/submissions/{submission_id}")
def review_vision_submission(
    submission_id: str,
    body: VisionReviewPatch,
    request: Request,
    admin_uid: str = Depends(_require_admin),
):
    if is_supabase_configured():
        payload: dict[str, Any] = {"review_status": body.review_status, "reviewed_by": admin_uid}
        if body.user_label is not None:
            payload["user_label"] = body.user_label.strip()
        rows = rest_patch("vision_submissions", {"id": f"eq.{submission_id}"}, payload)
        if not rows:
            raise HTTPException(status_code=404, detail="Submission not found")
        log_audit_event(admin_uid, "vision_submission_reviewed", {"submission_id": submission_id, "status": body.review_status})
        return {"submission": rows[0]}

    with get_conn() as conn:
        row = conn.execute("SELECT id FROM vision_submissions WHERE id = ?", (submission_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Submission not found")
        if body.user_label is not None:
            conn.execute(
                "UPDATE vision_submissions SET review_status = ?, user_label = ?, reviewed_by = ? WHERE id = ?",
                (body.review_status, body.user_label.strip(), admin_uid, submission_id),
            )
        else:
            conn.execute(
                "UPDATE vision_submissions SET review_status = ?, reviewed_by = ? WHERE id = ?",
                (body.review_status, admin_uid, submission_id),
            )
        updated = conn.execute("SELECT * FROM vision_submissions WHERE id = ?", (submission_id,)).fetchone()
    return {"submission": dict(updated)}
