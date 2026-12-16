"""30-scenario evaluation set checking structured output, citations, and 'unverified' flagging."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agrillm.inference.server import create_app
from agrillm.webapi.market import extract_market_event_from_source
from agrillm.webapi.research import verify_claims_against_sources

SCENARIOS = [
    # 10 English scenarios
    ("en", "potato", "import_export", "downward_price_pressure", "Tunisia imports 20000 tonnes of potatoes.", "20000", "99999"),
    ("en", "olive", "weather_damage", "upward_price_pressure", "Drought cut olive harvest by 15 percent.", "15", "88888"),
    ("en", "tomato", "disease_outbreak", "supply_shock", "Tuta absoluta outbreak affected 300 ha of tomato.", "300", "77777"),
    ("en", "wheat", "subsidy", "mixed", "Government announced 450 TND subsidy for wheat seeds.", "450", "66666"),
    ("en", "citrus", "import_export", "upward_price_pressure", "Citrus exports reached 12000 tonnes.", "12000", "55555"),
    ("en", "dates", "import_export", "upward_price_pressure", "Deglet Nour date exports hit 110000 tonnes.", "110000", "44444"),
    ("en", "pepper", "price_cap", "downward_price_pressure", "Ministry set a price cap of 3200 millimes on pepper.", "3200", "33333"),
    ("en", "barley", "quota", "mixed", "Barley feed quota set at 50000 tonnes.", "50000", "22222"),
    ("en", "potato", "weather_damage", "upward_price_pressure", "Frost damaged 400 ha of early potato.", "400", "11111"),
    ("en", "olive", "regulation", "uncertain", "New olive oil quality regulation published in 2026.", "2026", "12345"),
    # 10 French scenarios
    ("fr", "potato", "import_export", "downward_price_pressure", "Importation de 15000 tonnes de pomme de terre.", "15000", "98765"),
    ("fr", "olive", "import_export", "upward_price_pressure", "Exportation de 180000 tonnes d'huile d'olive.", "180000", "87654"),
    ("fr", "tomato", "disease_outbreak", "supply_shock", "Attaque de mildiou sur 250 ha de tomate.", "250", "76543"),
    ("fr", "wheat", "subsidy", "mixed", "Subvention de 350 dinars par hectare de blé.", "350", "65432"),
    ("fr", "citrus", "weather_damage", "upward_price_pressure", "Sécheresse affectant les agrumes sur 600 ha.", "600", "54321"),
    ("fr", "dates", "import_export", "upward_price_pressure", "Exportation de 95000 tonnes de dattes.", "95000", "43210"),
    ("fr", "pepper", "price_cap", "downward_price_pressure", "Plafonnement du prix du piment à 2800 millimes.", "2800", "32109"),
    ("fr", "barley", "quota", "mixed", "Quota d'orge fixé à 40000 tonnes.", "40000", "21098"),
    ("fr", "tomato", "import_export", "downward_price_pressure", "Importation de 5000 tonnes de concentré de tomate.", "5000", "10987"),
    ("fr", "olive", "regulation", "uncertain", "Nouvelle norme oléicole pour la campagne 2026.", "2026", "99887"),
    # 10 Arabic scenarios
    ("ar", "potato", "import_export", "downward_price_pressure", "توريد 20000 طن من البطاطا لتعديل السوق.", "20000", "88776"),
    ("ar", "olive", "import_export", "upward_price_pressure", "تصدير 160000 طن من زيت الزيتون التونسي.", "160000", "77665"),
    ("ar", "tomato", "disease_outbreak", "supply_shock", "تفشي مرض اللفحة في 180 هكتار من الطماطم.", "180", "66554"),
    ("ar", "wheat", "subsidy", "mixed", "دعم حكومي بقيمة 500 دينار لبذور القمح.", "500", "55443"),
    ("ar", "citrus", "weather_damage", "upward_price_pressure", "جفاف يؤثر على القوارص في 700 هكتار.", "700", "44332"),
    ("ar", "dates", "import_export", "upward_price_pressure", "تصدير 105000 طن من التمور التونسية.", "105000", "33221"),
    ("ar", "pepper", "price_cap", "downward_price_pressure", "تسقيف الأسعار للفلفل عند 3100 مليم.", "3100", "22110"),
    ("ar", "barley", "quota", "mixed", "تحديد حصة الشعير بـ 35000 طن.", "35000", "11009"),
    ("ar", "potato", "disease_outbreak", "supply_shock", "إصابة آفة في 120 هكتار من البطاطا.", "120", "90909"),
    ("ar", "olive", "regulation", "uncertain", "قرار جديد حول موسم الزيتون لسنة 2026.", "2026", "80808"),
]


@pytest.mark.parametrize(
    "lang,expected_crop,expected_type,expected_dir,snippet,verified_num,fake_num",
    SCENARIOS,
)
def test_eval_30_scenarios_structured_citations_and_verification(
    lang, expected_crop, expected_type, expected_dir, snippet, verified_num, fake_num
):
    src = {
        "title": f"ONAGRI {expected_crop} report",
        "url": f"https://onagri.nat.tn/news/{expected_crop}-{expected_type}",
        "domain": "onagri.nat.tn",
        "published_at": "2026-11-25",
        "fetched_at": "2026-12-16T12:00:00Z",
        "snippet": snippet,
    }
    ev = extract_market_event_from_source(src)
    assert ev is not None
    assert ev["crop"] == expected_crop
    assert ev["event_type"] == expected_type
    assert ev["direction"] == expected_dir
    assert ev["source_url"].startswith("https://")
    assert ev["impact"]["expected_pressure"]
    assert ev["impact"]["assumptions"]

    answer = f"Source [1] reports {verified_num}, whereas unverified figure is {fake_num}."
    unverified = verify_claims_against_sources(answer, [src])
    assert fake_num in unverified
    assert verified_num not in unverified
