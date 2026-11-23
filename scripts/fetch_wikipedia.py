"""
Fetch agriculture articles from Wikipedia (ar / fr / en) with real provenance.

For every article this writes:
  data/raw/wikipedia/<lang>/<pageid>.txt          plain text (boilerplate sections removed)
  data/raw/manifest.jsonl                         one line per article: real URL, revision id,
                                                  license, language, crops

Wikipedia text is licensed CC BY-SA (4.0 for current text). The manifest keeps the article URL
and revision id so the attribution required by that license can always be reproduced.

Usage (run it on YOUR machine; it needs internet):
    python scripts/fetch_wikipedia.py --contact you@example.com
    python scripts/fetch_wikipedia.py --contact you@example.com --langs ar fr --max-per-query 5 --dry-run

Then:
    python scripts/ingest_real_data.py
    python scripts/train_tokenizer.py
    python scripts/train.py --config configs/research.json --run-name v1

Wikimedia asks API clients to identify themselves, hence --contact (email or project URL).
The script sleeps between requests; please keep it polite.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

LICENSE = "CC-BY-SA-4.0"
PUBLISHER = "Wikipedia contributors (Wikimedia Foundation)"
MIN_CHARS = 1500

# (search query, crops tag, subject category)
QUERIES: dict[str, list[tuple[str, list[str], str]]] = {
    "en": [
        ("olive", ["olive"], "crop_cultivation"),
        ("olive oil production", ["olive"], "crop_cultivation"),
        ("olive fruit fly", ["olive"], "pest_management"),
        ("durum wheat", ["wheat"], "crop_cultivation"),
        ("wheat rust", ["wheat"], "plant_pathology"),
        ("stripe rust", ["wheat"], "plant_pathology"),
        ("tomato cultivation", ["tomato"], "crop_cultivation"),
        ("Tuta absoluta", ["tomato"], "pest_management"),
        ("tomato diseases", ["tomato"], "plant_pathology"),
        ("potato cultivation", ["potato"], "crop_cultivation"),
        ("late blight", ["potato", "tomato"], "plant_pathology"),
        ("citrus cultivation", ["citrus"], "crop_cultivation"),
        ("Mediterranean fruit fly", ["citrus"], "pest_management"),
        ("citrus diseases", ["citrus"], "plant_pathology"),
        ("drip irrigation", [], "irrigation"),
        ("deficit irrigation", [], "irrigation"),
        ("soil salinity", [], "fertilization_soil"),
        ("soil fertility", [], "fertilization_soil"),
        ("fertilizer", [], "fertilization_soil"),
        ("integrated pest management", [], "pest_management"),
        ("plant pathology", [], "plant_pathology"),
        ("pesticide", [], "pest_management"),
        ("agriculture in Tunisia", [], "general_agriculture"),
        ("organic farming", [], "general_agriculture"),
        ("greenhouse horticulture", [], "crop_cultivation"),
        ("pruning fruit trees", [], "crop_cultivation"),
        ("date palm", [], "crop_cultivation"),
        ("barley cultivation", [], "crop_cultivation"),
        ("Xylella fastidiosa", ["olive"], "plant_pathology"),
        ("drought agriculture", [], "general_agriculture"),
    ],
    "fr": [
        ("olivier", ["olive"], "crop_cultivation"),
        ("huile d'olive", ["olive"], "crop_cultivation"),
        ("mouche de l'olive", ["olive"], "pest_management"),
        ("blé dur", ["wheat"], "crop_cultivation"),
        ("rouille jaune du blé", ["wheat"], "plant_pathology"),
        ("septoriose", ["wheat"], "plant_pathology"),
        ("culture de la tomate", ["tomato"], "crop_cultivation"),
        ("Tuta absoluta", ["tomato"], "pest_management"),
        ("maladies de la tomate", ["tomato"], "plant_pathology"),
        ("pomme de terre culture", ["potato"], "crop_cultivation"),
        ("mildiou de la pomme de terre", ["potato", "tomato"], "plant_pathology"),
        ("agrumes culture", ["citrus"], "crop_cultivation"),
        ("cératite", ["citrus"], "pest_management"),
        ("maladies des agrumes", ["citrus"], "plant_pathology"),
        ("irrigation goutte à goutte", [], "irrigation"),
        ("irrigation déficitaire", [], "irrigation"),
        ("salinisation des sols", [], "fertilization_soil"),
        ("fertilité du sol", [], "fertilization_soil"),
        ("engrais", [], "fertilization_soil"),
        ("lutte intégrée", [], "pest_management"),
        ("phytopathologie", [], "plant_pathology"),
        ("pesticide", [], "pest_management"),
        ("agriculture en Tunisie", [], "general_agriculture"),
        ("agriculture biologique", [], "general_agriculture"),
        ("serre agricole", [], "crop_cultivation"),
        ("taille des arbres fruitiers", [], "crop_cultivation"),
        ("palmier dattier", [], "crop_cultivation"),
        ("orge culture", [], "crop_cultivation"),
        ("Xylella fastidiosa", ["olive"], "plant_pathology"),
        ("sécheresse agriculture", [], "general_agriculture"),
    ],
    "ar": [
        ("زيتون", ["olive"], "crop_cultivation"),
        ("زيت الزيتون", ["olive"], "crop_cultivation"),
        ("ذبابة ثمار الزيتون", ["olive"], "pest_management"),
        ("قمح صلب", ["wheat"], "crop_cultivation"),
        ("صدأ القمح", ["wheat"], "plant_pathology"),
        ("زراعة الطماطم", ["tomato"], "crop_cultivation"),
        ("حفار أوراق الطماطم", ["tomato"], "pest_management"),
        ("أمراض الطماطم", ["tomato"], "plant_pathology"),
        ("زراعة البطاطس", ["potato"], "crop_cultivation"),
        ("اللفحة المتأخرة", ["potato", "tomato"], "plant_pathology"),
        ("حمضيات", ["citrus"], "crop_cultivation"),
        ("ذبابة الفاكهة", ["citrus"], "pest_management"),
        ("الري بالتنقيط", [], "irrigation"),
        ("ملوحة التربة", [], "fertilization_soil"),
        ("خصوبة التربة", [], "fertilization_soil"),
        ("سماد", [], "fertilization_soil"),
        ("المكافحة المتكاملة للآفات", [], "pest_management"),
        ("أمراض النبات", [], "plant_pathology"),
        ("مبيد حشري", [], "pest_management"),
        ("الزراعة في تونس", [], "general_agriculture"),
        ("زراعة عضوية", [], "general_agriculture"),
        ("بيت زجاجي زراعي", [], "crop_cultivation"),
        ("تقليم الأشجار", [], "crop_cultivation"),
        ("نخيل التمر", [], "crop_cultivation"),
        ("شعير", [], "crop_cultivation"),
        ("جفاف", [], "general_agriculture"),
    ],
}

SKIP_SECTIONS = {
    "en": {"references", "external links", "see also", "further reading", "notes", "bibliography",
           "sources", "citations", "footnotes"},
    "fr": {"notes et références", "références", "voir aussi", "liens externes", "bibliographie",
           "notes", "articles connexes", "annexes", "sources"},
    "ar": {"مراجع", "المراجع", "وصلات خارجية", "روابط خارجية", "انظر أيضا", "انظر أيضاً",
           "انظر أيضًا", "هوامش", "ملاحظات", "مصادر", "المصادر", "الهوامش"},
}

HEADING = re.compile(r"^(=+)\s*(.*?)\s*=+\s*$")


def api_get(lang: str, params: dict, ua: str, retries: int = 4) -> dict:
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def search_titles(lang: str, query: str, limit: int, ua: str) -> list[str]:
    data = api_get(lang, {
        "action": "query", "list": "search", "srsearch": query, "srnamespace": 0,
        "srlimit": limit, "format": "json", "formatversion": 2, "utf8": 1,
    }, ua)
    return [hit["title"] for hit in data.get("query", {}).get("search", [])]


def fetch_article(lang: str, title: str, ua: str) -> dict | None:
    data = api_get(lang, {
        "action": "query", "prop": "extracts|revisions|info", "titles": title,
        "explaintext": 1, "redirects": 1, "rvprop": "ids", "inprop": "url",
        "format": "json", "formatversion": 2, "utf8": 1,
    }, ua)
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    p = pages[0]
    revs = p.get("revisions") or [{}]
    return {
        "pageid": p["pageid"],
        "title": p["title"],
        "text": p.get("extract", ""),
        "revid": revs[0].get("revid"),
        "url": p.get("fullurl") or f"https://{lang}.wikipedia.org/?curid={p['pageid']}",
    }


def clean_extract(text: str, lang: str) -> str:
    """Drop References / External links / See also sections; turn '== H ==' into plain 'H'."""
    skip = SKIP_SECTIONS.get(lang, set())
    out: list[str] = []
    skip_level: int | None = None
    for line in text.splitlines():
        m = HEADING.match(line.strip())
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and title.lower() in skip:
                skip_level = level
                continue
            if skip_level is None:
                out.append("")
                out.append(title)
            continue
        if skip_level is None:
            out.append(line.rstrip())
    cleaned = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def load_seen(manifest: Path) -> set[str]:
    seen: set[str] = set()
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                try:
                    seen.add(json.loads(line)["doc_id"].rsplit("-r", 1)[0])
                except (json.JSONDecodeError, KeyError):
                    pass
    return seen


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch agriculture articles from Wikipedia")
    ap.add_argument("--contact", required=True, help="your email or project URL (for the User-Agent)")
    ap.add_argument("--langs", nargs="+", default=["ar", "fr", "en"], choices=sorted(QUERIES))
    ap.add_argument("--max-per-query", type=int, default=8)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--delay", type=float, default=0.6, help="seconds between requests")
    ap.add_argument("--dry-run", action="store_true", help="search only, download nothing")
    args = ap.parse_args()

    ua = f"AgriLLM-research/0.1 ({args.contact})"
    raw_dir = Path(args.raw_dir)
    manifest = raw_dir / "manifest.jsonl"
    raw_dir.mkdir(parents=True, exist_ok=True)
    seen = load_seen(manifest)
    today = date.today().isoformat()

    totals = {lang: {"docs": 0, "chars": 0} for lang in args.langs}

    for lang in args.langs:
        lang_dir = raw_dir / "wikipedia" / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {lang} ===")
        # title -> (crops, category); first query that finds a title wins
        picked: dict[str, tuple[list[str], str]] = {}
        for query, crops, category in QUERIES[lang]:
            try:
                titles = search_titles(lang, query, args.max_per_query, ua)
            except Exception as e:
                print(f"  search failed for {query!r}: {e}")
                continue
            for t in titles:
                picked.setdefault(t, (crops, category))
            time.sleep(args.delay)
        print(f"  {len(picked)} candidate articles")
        if args.dry_run:
            for t in list(picked)[:40]:
                print("   -", t)
            continue

        with open(manifest, "a", encoding="utf-8") as mf:
            for title, (crops, category) in picked.items():
                try:
                    art = fetch_article(lang, title, ua)
                except Exception as e:
                    print(f"  ✗ {title}: {e}")
                    continue
                time.sleep(args.delay)
                if not art:
                    continue
                base_id = f"WIKI-{lang.upper()}-{art['pageid']}"
                if base_id in seen:
                    continue
                text = clean_extract(art["text"], lang)
                if len(text) < MIN_CHARS:
                    continue
                rel = f"wikipedia/{lang}/{art['pageid']}.txt"
                (raw_dir / rel).write_text(text, encoding="utf-8")
                rec = {
                    "file": rel,
                    "doc_id": f"{base_id}-r{art['revid']}",
                    "title": art["title"],
                    "source_id": "SRC-03",
                    "source_url": art["url"],
                    "publisher": PUBLISHER,
                    "license": LICENSE,
                    "language": lang,
                    "crops": crops,
                    "subject_category": category,
                    "collection_date": today,
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()
                seen.add(base_id)
                totals[lang]["docs"] += 1
                totals[lang]["chars"] += len(text)
                print(f"  ✓ {art['title']}  ({len(text):,} chars)")

    print("\nSummary:")
    for lang, t in totals.items():
        print(f"  {lang}: {t['docs']} new articles, {t['chars']:,} chars")
    if not args.dry_run:
        print("Next: python scripts/ingest_real_data.py")


if __name__ == "__main__":
    main()
