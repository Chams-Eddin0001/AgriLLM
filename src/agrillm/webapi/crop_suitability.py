"""Curated Tunisian crop-suitability reference and structured crop-advice template."""

from __future__ import annotations

from typing import Any

CROP_SUITABILITY: list[dict[str, Any]] = [
    {
        "crop": "olive",
        "ar": "الزيتون",
        "fr": "Olivier",
        "regions": ["Sfax", "Kairouan", "Sousse", "Monastir", "Mahdia", "Sidi Bouzid", "Kasserine"],
        "water_need": "low-moderate (rainfed or supplemental drip)",
        "harvest_season": "Oct–Jan",
        "perishability": "low-medium (mill within 24-48h for oil quality)",
        "notes": "Perennial; high drought tolerance, sensitive to waterlogging.",
    },
    {
        "crop": "tomato",
        "ar": "الطماطم",
        "fr": "Tomate",
        "regions": ["Nabeul", "Kairouan", "Sidi Bouzid", "Gafsa", "Bizerte", "Gabès"],
        "water_need": "high (drip irrigation recommended)",
        "harvest_season": "May–Sep (field), year-round (greenhouse)",
        "perishability": "high (3-7 days fresh)",
        "notes": "Sensitive to Tuta absoluta, TYLCV, and summer heatwaves.",
    },
    {
        "crop": "potato",
        "ar": "البطاطا",
        "fr": "Pomme de terre",
        "regions": ["Nabeul", "Bizerte", "Jendouba", "Kairouan", "Sidi Bouzid"],
        "water_need": "moderate-high",
        "harvest_season": "Mar–Jun (spring), Nov–Jan (late season)",
        "perishability": "medium (requires cold storage for longer holding)",
        "notes": "Watch late blight in humid periods and import/storage policy.",
    },
    {
        "crop": "wheat",
        "ar": "القمح",
        "fr": "Blé",
        "regions": ["Béja", "Jendouba", "Bizerte", "Siliana", "Le Kef", "Zaghouan"],
        "water_need": "low-moderate (mostly rainfed in North)",
        "harvest_season": "Jun–Jul",
        "perishability": "low",
        "notes": "Check certified seed availability and yellow rust alerts.",
    },
    {
        "crop": "citrus",
        "ar": "القوارص",
        "fr": "Agrumes",
        "regions": ["Nabeul (Cap Bon)", "Ben Arous", "Bizerte"],
        "water_need": "high (drip/micro-sprinkler)",
        "harvest_season": "Nov–Apr",
        "perishability": "medium",
        "notes": "Monitor water salinity and citrus leafminer.",
    },
    {
        "crop": "pepper",
        "ar": "الفلفل",
        "fr": "Piment / Poivron",
        "regions": ["Nabeul", "Kairouan", "Sidi Bouzid", "Monastir"],
        "water_need": "moderate-high (drip)",
        "harvest_season": "Jun–Oct",
        "perishability": "high",
        "notes": "Vulnerable to Phytophthora root rot if over-irrigated.",
    },
    {
        "crop": "dates",
        "ar": "التمور (دقلة النور)",
        "fr": "Dattes",
        "regions": ["Tozeur", "Kébili", "Gafsa", "Gabès"],
        "water_need": "high (oasis irrigation)",
        "harvest_season": "Oct–Dec",
        "perishability": "low-medium (with cold storage)",
        "notes": "High export value; watch oasis water table and date moth.",
    },
]


def build_crop_advice_guidance(lang: str, memory_items: list[dict[str, Any]]) -> str:
    """
    Provide structured advisory rules for crop/market/cure questions:
    ask missing farm info first, follow Situation -> Evidence -> Impact -> Checks -> Options -> Risks (herding) -> Next step.
    """
    known_keys = {m.get("category") for m in memory_items}
    missing = [k for k in ("governorate", "irrigation", "farm_area") if k not in known_keys]
    missing_hint = f"Missing farm context: {', '.join(missing)}. Ask for missing details before finalizing a crop recommendation." if missing else ""

    if lang == "ar":
        return (
            "عند تقديم نصيحة زراعية أو تسويقية، التزم بهذا القالب:\n"
            "1) الوضع الحالي 2) الأدلة والمصادر 3) الأثر المتوقع (كتقدير وليس كضمان) "
            "4) نقاط للتحقق (تاريخ الجني مقابل السعر المتوقع، الولاية، توفر الماء، التكلفة، سرعة التلف) "
            "5) 2-3 خيارات زراعية مناسبة للمنطقة 6) المخاطر (بما في ذلك خطر القطيع/اندفاع الجميع لنفس المحصول) "
            "7) الخطوة التالية (مراجعة المندوبية الجهوية للتنمية الفلاحية CRDA أو مهندس فلاحي).\n"
            "لا تذكر أي جرعة مبيد إلا من مصدر رسمي مسجل. " + missing_hint
        )
    if lang == "fr":
        return (
            "Pour tout conseil cultural ou de marché, suivez ce modèle :\n"
            "1) Situation 2) Preuves citées 3) Impact attendu (estimation, jamais une garantie) "
            "4) Points à vérifier (date de récolte vs prix attendu, gouvernorat, eau, coût, périssabilité) "
            "5) 2-3 options agronomiques 6) Risques (dont le risque d'effet moutonnier si tous plantent la même culture) "
            "7) Prochaine étape (consulter le CRDA ou un ingénieur agronome).\n"
            "Aucune dose de pesticide sans étiquette officielle. " + missing_hint
        )
    return (
        "When giving crop or market advice, follow this structure:\n"
        "1) Situation 2) Evidence (cited) 3) Expected impact (framed as an estimate, never a guarantee) "
        "4) Things to check (harvest date vs. expected price at harvest, governorate, water, cost, perishability) "
        "5) 2-3 agronomically feasible options 6) Risks (explicitly warn about herding risk when many farmers switch to the same crop) "
        "7) Next step (consult local CRDA / agricultural engineer).\n"
        "Never give pesticide dosages unless quoted from an official label. " + missing_hint
    )
