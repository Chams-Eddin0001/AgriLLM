"""Transparent user memory system with PII guard and 'Remember this?' proposals."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from agrillm.webapi.chat import get_current_user_id_optional
from agrillm.webapi.db import get_conn

router = APIRouter(prefix="/api", tags=["memory"])

ALLOWED_CATEGORIES = {"governorate", "crops", "farm_area", "irrigation", "soil", "language", "notes"}

# PII patterns we MUST NEVER store
_PII_PATTERNS = [
    re.compile(r"\b\d{8}\b"),  # 8-digit phone or Tunisian CIN
    re.compile(r"\+?216[\s-]?\d{2}[\s-]?\d{3}[\s-]?\d{3}"),  # +216 phone
    re.compile(r"-?\d{1,2}\.\d{4,}\s*,\s*-?\d{1,3}\.\d{4,}"),  # precise GPS lat,lon
    re.compile(r"(password|mot de passe|كلمة السر|كلمة المرور)", re.IGNORECASE),
]

_GOVERNORATES = [
    ("tunis", "Tunis"), ("ariana", "Ariana"), ("ben arous", "Ben Arous"), ("manouba", "Manouba"),
    ("nabeul", "Nabeul"), ("zaghouan", "Zaghouan"), ("bizerte", "Bizerte"), ("beja", "Béja"), ("béja", "Béja"),
    ("jendouba", "Jendouba"), ("kef", "Le Kef"), ("siliana", "Siliana"), ("sousse", "Sousse"),
    ("monastir", "Monastir"), ("mahdia", "Mahdia"), ("sfax", "Sfax"), ("kairouan", "Kairouan"),
    ("kasserine", "Kasserine"), ("sidi bouzid", "Sidi Bouzid"), ("gabes", "Gabès"), ("gabès", "Gabès"),
    ("medenine", "Médenine"), ("tataouine", "Tataouine"), ("gafsa", "Gafsa"), ("tozeur", "Tozeur"),
    ("kebili", "Kébili"),
    ("تونس", "Tunis"), ("نابل", "Nabeul"), ("بنزرت", "Bizerte"), ("باجة", "Béja"),
    ("جندوبة", "Jendouba"), ("الكاف", "Le Kef"), ("سليانة", "Siliana"), ("سوسة", "Sousse"),
    ("المنستير", "Monastir"), ("المهدية", "Mahdia"), ("صفاقس", "Sfax"), ("القيروان", "Kairouan"),
    ("القصرين", "Kasserine"), ("سيدي بوزيد", "Sidi Bouzid"), ("قابس", "Gabès"), ("مدنين", "Médenine"),
    ("تطاوين", "Tataouine"), ("قفصة", "Gafsa"), ("توزر", "Tozeur"), ("قبلي", "Kébili"),
]

_CROPS = [
    ("olive", "olive"), ("الزيتون", "olive"), ("زيتون", "olive"), ("olivier", "olive"),
    ("tomato", "tomato"), ("الطماطم", "tomato"), ("طماطم", "tomato"), ("tomate", "tomato"),
    ("potato", "potato"), ("البطاطا", "potato"), ("بطاطا", "potato"), ("pomme de terre", "potato"),
    ("wheat", "wheat"), ("القمح", "wheat"), ("قمح", "wheat"), ("blé", "wheat"),
    ("barley", "barley"), ("الشعير", "barley"), ("شعير", "barley"), ("orge", "barley"),
    ("citrus", "citrus"), ("القوارص", "citrus"), ("البرتقال", "citrus"), ("agrumes", "citrus"),
    ("pepper", "pepper"), ("الفلفل", "pepper"), ("فلفل", "pepper"), ("piment", "pepper"),
    ("date", "dates"), ("النخيل", "dates"), ("التمور", "dates"), ("dattes", "dates"),
    ("almond", "almond"), ("اللوز", "almond"), ("amandier", "almond"),
    ("grape", "grape"), ("العنب", "grape"), ("vigne", "grape"),
]

_IRRIGATION = [
    ("drip", "drip"), ("goutte", "drip"), ("تنقيط", "drip"), ("قطرة", "drip"),
    ("sprinkler", "sprinkler"), ("aspersion", "sprinkler"), ("رش", "sprinkler"),
    ("rainfed", "rainfed"), ("pluvial", "rainfed"), ("بعل", "rainfed"), ("بعلي", "rainfed"),
    ("flood", "surface/flood"), ("غمر", "surface/flood"),
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def contains_sensitive_pii(text: str) -> bool:
    return any(p.search(text) for p in _PII_PATTERNS)


def extract_memory_proposals(user_text: str, existing_items: list[dict]) -> list[dict[str, str]]:
    """Propose structured farm facts from a user message without saving silently."""
    if not user_text or contains_sensitive_pii(user_text):
        return []
    low = user_text.lower()
    existing_pairs = {(i["category"], i["key"], i["value"].lower()) for i in existing_items}
    proposals: list[dict[str, str]] = []

    for needle, canonical in _GOVERNORATES:
        if needle in low:
            if ("governorate", "governorate", canonical.lower()) not in existing_pairs:
                proposals.append({"category": "governorate", "key": "governorate", "value": canonical})
            break

    found_crops: list[str] = []
    for needle, canonical in _CROPS:
        if needle in low and canonical not in found_crops:
            found_crops.append(canonical)
    if found_crops:
        val = ", ".join(found_crops[:4])
        if ("crops", "crops", val.lower()) not in existing_pairs:
            proposals.append({"category": "crops", "key": "crops", "value": val})

    area_m = re.search(r"(\d+(?:[.,]\d+)?)\s*(ha|hectare|hectares|هكتار)\b", low)
    if area_m:
        val = f"{area_m.group(1)} ha"
        if ("farm_area", "farm_area", val.lower()) not in existing_pairs:
            proposals.append({"category": "farm_area", "key": "farm_area", "value": val})

    for needle, canonical in _IRRIGATION:
        if needle in low:
            if ("irrigation", "irrigation", canonical.lower()) not in existing_pairs:
                proposals.append({"category": "irrigation", "key": "irrigation", "value": canonical})
            break

    return proposals[:4]


def get_active_memory(user_id: str) -> tuple[bool, list[dict]]:
    with get_conn() as conn:
        u = conn.execute("SELECT memory_enabled FROM users WHERE id = ?", (user_id,)).fetchone()
        enabled = bool(u["memory_enabled"]) if u else True
        if not enabled:
            return False, []
        rows = conn.execute(
            "SELECT id, category, key, value, updated_at FROM memory_items WHERE user_id = ? ORDER BY category ASC, updated_at DESC",
            (user_id,),
        ).fetchall()
    return True, [dict(r) for r in rows]


def format_memory_block(items: list[dict]) -> str:
    if not items:
        return ""
    lines = ["User farm profile (saved memory — personalize advice when relevant):"]
    for it in items[:15]:
        lines.append(f"- {it['category']} ({it['key']}): {it['value']}")
    return "\n".join(lines)


class MemoryItemIn(BaseModel):
    category: str = Field(..., min_length=1, max_length=32)
    key: str = Field(..., min_length=1, max_length=64)
    value: str = Field(..., min_length=1, max_length=300)


class MemoryItemPatch(BaseModel):
    value: str = Field(..., min_length=1, max_length=300)


@router.get("/memory")
def list_memory(user_id: str = Depends(get_current_user_id_optional)):
    with get_conn() as conn:
        u = conn.execute("SELECT memory_enabled FROM users WHERE id = ?", (user_id,)).fetchone()
        enabled = bool(u["memory_enabled"]) if u else True
        rows = conn.execute(
            "SELECT id, category, key, value, created_at, updated_at FROM memory_items WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
    return {"memory_enabled": enabled, "items": [dict(r) for r in rows]}


@router.post("/memory")
def upsert_memory(
    body: MemoryItemIn,
    user_id: str = Depends(get_current_user_id_optional),
):
    cat = body.category.strip().lower()
    if cat not in ALLOWED_CATEGORIES:
        raise HTTPException(status_code=422, detail=f"Invalid category. Allowed: {sorted(ALLOWED_CATEGORIES)}")
    if contains_sensitive_pii(body.value) or contains_sensitive_pii(body.key):
        raise HTTPException(
            status_code=422,
            detail="Cannot store sensitive PII (passwords, ID numbers, phone numbers, or precise GPS coordinates) in memory.",
        )

    now = _now_iso()
    key = body.key.strip()[:64]
    val = body.value.strip()[:300]
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM memory_items WHERE user_id = ? AND category = ? AND key = ?",
            (user_id, cat, key),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE memory_items SET value = ?, updated_at = ? WHERE id = ?",
                (val, now, existing["id"]),
            )
            mid = existing["id"]
        else:
            mid = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO memory_items (id, user_id, category, key, value, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (mid, user_id, cat, key, val, now, now),
            )
    return {"id": mid, "category": cat, "key": key, "value": val}


@router.patch("/memory/{item_id}")
def edit_memory(
    item_id: str,
    body: MemoryItemPatch,
    user_id: str = Depends(get_current_user_id_optional),
):
    if contains_sensitive_pii(body.value):
        raise HTTPException(status_code=422, detail="Cannot store sensitive PII in memory.")
    now = _now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE memory_items SET value = ?, updated_at = ? WHERE id = ? AND user_id = ?",
            (body.value.strip(), now, item_id, user_id),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Memory item not found")
    return {"id": item_id, "value": body.value.strip()}


@router.delete("/memory/{item_id}")
def delete_memory_item(
    item_id: str,
    user_id: str = Depends(get_current_user_id_optional),
):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM memory_items WHERE id = ? AND user_id = ?", (item_id, user_id))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Memory item not found")
    return {"deleted": True, "id": item_id}


@router.delete("/memory")
def forget_everything(user_id: str = Depends(get_current_user_id_optional)):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM memory_items WHERE user_id = ?", (user_id,))
    return {"deleted_count": cur.rowcount}
