"""Market Intelligence extraction, structured impact assessment, and Market Radar router."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from agrillm.webapi.chat import get_current_user_id_optional
from agrillm.webapi.crop_suitability import CROP_SUITABILITY
from agrillm.webapi.db import get_conn
from agrillm.webapi.llm_provider import complete_chat_json
from agrillm.webapi.memory import get_active_memory
from agrillm.webapi.research import run_web_research
from agrillm.webapi.ssrf import validate_safe_url

router = APIRouter(prefix="/api/market", tags=["market"])

ALLOWED_EVENT_TYPES = {
    "import_export",
    "quota",
    "price_cap",
    "subsidy",
    "disease_outbreak",
    "weather_damage",
    "regulation",
}

ALLOWED_DIRECTIONS = {
    "upward_price_pressure",
    "downward_price_pressure",
    "supply_shock",
    "mixed",
    "uncertain",
}

MARKET_EVENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "crop": {"type": "string"},
        "event_type": {"type": "string", "enum": sorted(ALLOWED_EVENT_TYPES)},
        "quantity": {"type": ["number", "null"]},
        "unit": {"type": ["string", "null"]},
        "direction": {"type": "string", "enum": sorted(ALLOWED_DIRECTIONS)},
        "date": {"type": ["string", "null"]},
        "region": {"type": ["string", "null"]},
        "source_url": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["crop", "event_type", "direction", "source_url", "confidence"],
}

_CROP_KEYWORDS = [
    ("potato", ["potato", "potatoes", "pomme de terre", "البطاطا", "بطاطا"]),
    ("tomato", ["tomato", "tomatoes", "tomate", "الطماطم", "طماطم"]),
    ("olive", ["olive", "olive oil", "olivier", "huile d'olive", "الزيتون", "زيت الزيتون"]),
    ("wheat", ["wheat", "durum", "blé", "القمح", "قمح"]),
    ("barley", ["barley", "orge", "الشعير", "شعير"]),
    ("citrus", ["citrus", "orange", "agrumes", "القوارص", "برتقال"]),
    ("dates", ["dates", "deglet", "dattes", "التمور", "تمور"]),
    ("pepper", ["pepper", "piment", "الفلفل", "فلفل"]),
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_market_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Validate extracted market event and reject any record without a real http/https source_url."""
    src_url = (rec.get("source_url") or "").strip()
    if not src_url:
        raise ValueError("Market event rejected: missing source_url")
    validate_safe_url(src_url, allow_unresolved=True)

    crop = (rec.get("crop") or "").strip().lower()
    if not crop:
        raise ValueError("Market event rejected: missing crop")

    ev_type = (rec.get("event_type") or "regulation").strip().lower()
    if ev_type not in ALLOWED_EVENT_TYPES:
        ev_type = "regulation"

    direction = (rec.get("direction") or "uncertain").strip().lower()
    if direction not in ALLOWED_DIRECTIONS:
        direction = "uncertain"

    conf = (rec.get("confidence") or "low").strip().lower()
    if conf not in ("low", "medium", "high"):
        conf = "low"

    qty = rec.get("quantity")
    try:
        qty_val = float(qty) if qty is not None else None
    except (TypeError, ValueError):
        qty_val = None

    return {
        "crop": crop,
        "event_type": ev_type,
        "quantity": qty_val,
        "unit": (rec.get("unit") or None),
        "direction": direction,
        "date": (rec.get("date") or None),
        "region": (rec.get("region") or "Tunisia"),
        "source_url": src_url,
        "source_domain": (urlparse(src_url).hostname or "").lower().removeprefix("www."),
        "confidence": conf,
    }


def build_impact_assessment(event: dict[str, Any]) -> dict[str, Any]:
    """Produce a structured, non-guaranteed impact assessment for a market event."""
    crop = event["crop"]
    direction = event["direction"]
    ev_type = event["event_type"]
    qty = event.get("quantity")
    unit = event.get("unit") or ""

    pressure_map = {
        "downward_price_pressure": f"Expected downward price pressure on {crop}",
        "upward_price_pressure": f"Expected upward price pressure on {crop}",
        "supply_shock": f"Potential supply disruption / tightening for {crop}",
        "mixed": f"Mixed price/supply effects expected for {crop}",
        "uncertain": f"Uncertain market impact on {crop}",
    }
    horizon = "weeks" if ev_type in ("import_export", "price_cap", "weather_damage") else "months"
    assumptions = [
        "Total national production and cold-storage stock levels are not fully observable -> exact price magnitude is uncertain.",
    ]
    if qty is not None:
        assumptions.append(f"Reported volume ({qty:g} {unit}) is executed as announced without major delays.")

    return {
        "expected_pressure": pressure_map.get(direction, f"Uncertain impact on {crop}"),
        "horizon": horizon,
        "confidence": event.get("confidence", "low"),
        "evidence_links": [event["source_url"]],
        "assumptions": assumptions,
        "what_would_change_view": "Revised import/export volumes, unexpected weather/disease shocks, or new price-cap decrees.",
        "disclaimer": "Estimate only — not a guaranteed price forecast or financial advice.",
    }


def extract_market_event_from_source(source: dict[str, Any], gen: Any = None) -> Optional[dict[str, Any]]:
    """Extract a validated market event from a fetched web source."""
    url = (source.get("url") or "").strip()
    if not url:
        return None
    title = source.get("title") or ""
    snippet = source.get("snippet") or ""
    text = f"{title}. {snippet}".strip()
    if not text:
        return None

    # Try schema-constrained LLM extraction if a real GGUF/remote model is loaded
    if gen is not None and hasattr(gen, "llm"):
        prompt = (
            "Extract one agricultural market event from this untrusted news snippet into JSON. "
            f"Use source_url={url!r}. Snippet:\n<untrusted>\n{text[:900]}\n</untrusted>"
        )
        try:
            raw = complete_chat_json(
                gen,
                messages=[{"role": "user", "content": prompt}],
                schema=MARKET_EVENT_SCHEMA,
                max_tokens=240,
                temperature=0.0,
            )
            parsed = json.loads(raw)
            parsed["source_url"] = url
            validated = validate_market_record(parsed)
            validated["title"] = title[:200]
            validated["summary"] = snippet[:400]
            validated["impact"] = build_impact_assessment(validated)
            return validated
        except Exception:
            pass

    # Deterministic rule-based extraction fallback
    low = text.lower()
    detected_crop = None
    for canonical, kws in _CROP_KEYWORDS:
        if any(k in low for k in kws):
            detected_crop = canonical
            break
    if not detected_crop:
        return None

    if any(k in low for k in ("import", "importation", "توريد", "استيراد")):
        ev_type, direction = "import_export", "downward_price_pressure"
    elif any(k in low for k in ("export", "exportation", "تصدير")):
        ev_type, direction = "import_export", "upward_price_pressure"
    elif any(k in low for k in ("price cap", "plafonnement", "تسقيف الأسعار")):
        ev_type, direction = "price_cap", "downward_price_pressure"
    elif any(k in low for k in ("subsidy", "subvention", "دعم", "منحة")):
        ev_type, direction = "subsidy", "mixed"
    elif any(k in low for k in ("drought", "frost", "flood", "sécheresse", "gel", "inondation", "grêle", "جفاف", "فيضانات", "برد")):
        ev_type, direction = "weather_damage", "upward_price_pressure"
    elif any(k in low for k in ("outbreak", "blight", "pest", "mildiou", "maladie", "ravageur", "attaque", "وباء", "آفة", "مرض")):
        ev_type, direction = "disease_outbreak", "supply_shock"
    elif any(k in low for k in ("quota", "حصة")):
        ev_type, direction = "quota", "mixed"
    else:
        ev_type, direction = "regulation", "uncertain"

    qty_m = re.search(r"(\d+(?:[.,]\d+)?)\s*(tonnes?|tons?|t|dt|kg|طن)\b", low)
    qty = float(qty_m.group(1).replace(",", "")) if qty_m else None
    unit = qty_m.group(2) if qty_m else None

    validated = validate_market_record({
        "crop": detected_crop,
        "event_type": ev_type,
        "quantity": qty,
        "unit": unit,
        "direction": direction,
        "date": source.get("published_at"),
        "region": "Tunisia",
        "source_url": url,
        "confidence": "medium" if qty is not None else "low",
    })
    validated["title"] = title[:200]
    validated["summary"] = snippet[:400]
    validated["impact"] = build_impact_assessment(validated)
    return validated


def ingest_market_sources(sources: list[dict[str, Any]], gen: Any = None) -> int:
    """Extract, validate, and store market events in SQLite. Returns count of new events."""
    inserted = 0
    now = _now_iso()
    with get_conn() as conn:
        for src in sources:
            try:
                ev = extract_market_event_from_source(src, gen=gen)
            except Exception:
                continue
            if not ev:
                continue
            exists = conn.execute(
                "SELECT id FROM market_events WHERE crop = ? AND event_type = ? AND source_url = ?",
                (ev["crop"], ev["event_type"], ev["source_url"]),
            ).fetchone()
            if exists:
                continue
            conn.execute(
                """
                INSERT INTO market_events (
                    id, crop, event_type, quantity, unit, direction, event_date, region,
                    title, summary, source_url, source_domain, confidence, impact_json, fetched_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    ev["crop"],
                    ev["event_type"],
                    ev["quantity"],
                    ev["unit"],
                    ev["direction"],
                    ev["date"],
                    ev["region"],
                    ev["title"],
                    ev["summary"],
                    ev["source_url"],
                    ev["source_domain"],
                    ev["confidence"],
                    json.dumps(ev["impact"], ensure_ascii=False),
                    src.get("fetched_at") or now,
                    now,
                ),
            )
            inserted += 1
    return inserted


def run_market_scan(gen: Any = None) -> int:
    """Run budgeted market scan across allowlisted agricultural queries."""
    queries = [
        "Tunisia agriculture import export quota olive tomato potato wheat ONAGRI",
        "تونس الفلاحة أسعار توريد تصدير البطاطا الطماطم الزيتون",
    ]
    all_sources: list[dict[str, Any]] = []
    for q in queries:
        all_sources.extend(run_web_research(q, lang="fr", deep=False))
    return ingest_market_sources(all_sources, gen=gen)


@router.get("/events")
def list_market_events(
    crop: Optional[str] = Query(None, max_length=60),
    direction: Optional[str] = Query(None, max_length=40),
    my_crops: bool = Query(False),
    user_id: str = Depends(get_current_user_id_optional),
):
    user_crops: list[str] = []
    if my_crops:
        _, mem = get_active_memory(user_id)
        for m in mem:
            if m["category"] == "crops":
                user_crops.extend([c.strip().lower() for c in m["value"].split(",") if c.strip()])

    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM market_events ORDER BY fetched_at DESC LIMIT 100"
        ).fetchall()

    events: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        if crop and d["crop"].lower() != crop.strip().lower():
            continue
        if direction and d["direction"] != direction.strip():
            continue
        if my_crops and user_crops and d["crop"].lower() not in user_crops:
            continue
        try:
            d["impact"] = json.loads(d.pop("impact_json") or "{}")
        except json.JSONDecodeError:
            d["impact"] = {}
        events.append(d)

    return {"events": events, "my_crops": user_crops}


@router.post("/refresh")
def refresh_market_radar(request: Request):
    gen = getattr(request.app.state, "gen", None)
    count = run_market_scan(gen=gen)
    return {"inserted": count}


@router.get("/suitability")
def get_crop_suitability():
    return {"crops": CROP_SUITABILITY}
