"""
AgriLLM Corpus Relevance Filter

Filters fetched Wikipedia articles based on agriculture keyword density (hits per 1,000 words),
title blocklisting for non-agricultural persons/brands/places/entertainment, and caps
article lengths at 30,000 characters (truncated cleanly at a paragraph boundary).

Does NOT modify or delete raw files or the original manifest.
Outputs:
  - Filtered text files: data/raw/wikipedia_filtered/<lang>/<filename>
  - Filtered manifest:   data/raw/manifest.filtered.jsonl
  - Filter evaluation report: data/evaluation/filter_report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Per-language agriculture keywords (covering crops, irrigation, soil, fertilizer,
# pests, plant diseases, harvest, farming, etc.)
KEYWORDS: dict[str, list[str]] = {
    "en": [
        "agriculture", "agricultural", "agronomy", "agronomic", "farming", "farmer", "farm", "crop", "crops",
        "cultivation", "cultivar", "cultivars", "harvest", "harvesting", "tillage", "plowing", "ploughing",
        "irrigation", "irrigated", "drip irrigation", "sprinkler", "drainage", "drought", "saline", "salinity",
        "soil", "soils", "loam", "clay", "silt", "sand", "fertile", "fertility", "humus", "topsoil",
        "fertilizer", "fertilizers", "fertilization", "manure", "compost", "nitrogen", "phosphorus", "potassium", "urea",
        "pest", "pests", "pesticide", "pesticides", "insecticide", "insecticides", "herbicide", "herbicides",
        "fungicide", "fungicides", "pathology", "pathogen", "pathogens", "disease", "diseases",
        "blight", "rust", "mildew", "rot", "canker", "necrosis", "chlorosis", "wilt", "wilting",
        "olive", "olives", "orchard", "orchards", "grove", "groves", "olea", "drupe",
        "wheat", "cereal", "cereals", "grain", "grains", "barley", "rye", "oats", "durum", "triticum",
        "tomato", "tomatoes", "solanum", "lycopersicum", "potato", "potatoes", "tuber", "tubers",
        "citrus", "orange", "oranges", "lemon", "lemons", "clementine", "mandarin", "grapefruit",
        "date palm", "dates", "phoenix dactylifera", "greenhouse", "horticulture", "horticultural",
        "pruning", "grafting", "rootstock", "seedling", "seedlings", "sowing", "seed", "seeds",
        "weed", "weeds", "aphid", "aphids", "whitefly", "whiteflies", "caterpillar", "moth", "weevil",
        "bactrocera", "ceratitis", "tuta", "phytophthora", "puccinia", "xylella", "fusarium", "verticillium",
        "agroecology", "agroecological", "organic farming", "permaculture", "yield", "yields", "botany", "botanical"
    ],
    "fr": [
        "agriculture", "agricole", "agricoles", "agronomie", "agronomique", "agronome",
        "culture", "cultures", "cultivar", "cultivars", "récolte", "récoltes", "labour", "semis",
        "irrigation", "irrigué", "irriguée", "goutte-à-goutte", "arrosage", "drainage", "sécheresse", "salinité",
        "sol", "sols", "limon", "argile", "argileux", "sable", "sableux", "fertile", "fertilité", "humus",
        "engrais", "fertilisation", "fumier", "compost", "azote", "phosphore", "potasse", "potassium", "urée",
        "ravageur", "ravageurs", "parasite", "parasites", "pesticide", "pesticides", "insecticide", "insecticides",
        "herbicide", "herbicides", "fongicide", "fongicides", "phytopathologie", "pathogène", "pathogènes",
        "maladie", "maladies", "mildiou", "rouille", "oïdium", "pourriture", "chancre", "nécrose", "chlorose",
        "flétrissement", "olivier", "oliviers", "olive", "olives", "oliveraie", "oliveraies", "oléiculture",
        "oléicole", "blé", "blés", "céréale", "céréales", "céréalier", "céréalière", "grain", "grains", "orge",
        "tomate", "tomates", "pomme de terre", "pommes de terre", "tubercule", "tubercules",
        "agrume", "agrumes", "oranger", "orangers", "citronnier", "clémentinier",
        "palmier dattier", "dattier", "datte", "dattes", "serre", "horticulture", "horticole", "maraîchage", "maraîcher",
        "taille", "greffe", "greffage", "porte-greffe", "pépinière", "plantation", "verger", "vergers",
        "mauvaise herbe", "adventice", "puceron", "pucerons", "aleurode", "chenille", "teigne",
        "bactrocera", "ceratitis", "tuta", "phytophthora", "puccinia", "xylella", "fusarium",
        "agroécologie", "biologique", "rendement", "rendements", "arboriculture", "arboricole"
    ],
    "ar": [
        "زراعة", "زراعي", "زراعية", "فلاحة", "فلاحي", "فلاحية", "فلاح", "محصول", "محاصيل",
        "غلة", "حصاد", "حرث", "بذر", "غراسة", "شتل", "تقليم", "تطعيم", "أصل",
        "ري", "سقي", "تنقيط", "صرف", "جفاف", "ملوحة", "مائي", "مائية",
        "تربة", "أتربة", "خصوبة", "خصب", "طمي", "صلصال", "رمل", "دبال",
        "سماد", "أسمدة", "تسميد", "عضوي", "عضوية", "نيتروجين", "آزوت", "فوسفور", "بوتاسيوم", "يوريا",
        "آفة", "آفات", "حشرة", "حشرات", "يرقة", "يرقات", "مبيد", "مبيدات", "فطريات", "فطري", "فطرية",
        "بكتيريا", "فيروس", "مرض", "أمراض", "لفحة", "صدأ", "بياض", "عفن", "ذبول", "تبقع", "اصفرار",
        "زيتون", "زيتونة", "كرم", "بستان", "معصرة",
        "قمح", "حبوب", "شعير", "سنبلة", "سنابل",
        "طماطم", "بطاطا", "بطاطس", "درنة", "درنات",
        "حمضيات", "قوارص", "برتقال", "ليمون", "يوسفي",
        "نخيل", "نخلة", "تمر", "تمور", "دقلة", "واحة", "واحات",
        "دفيئة", "بيوت محمية", "بيوت مكيفة", "مشاتل", "مشتل",
        "حشائش", "أعشاب ضارة", "ذبابة", "عثة", "سوسة", "حفار",
        "توتا", "فييتوفثورا", "بوكسينيا", "زيليلا",
        "إنتاجية", "مردود", "بيولوجي", "إنبات", "إزهار", "إثمار"
    ]
}

# Blocklist of known off-topic persons, places, brands, non-agri events, and human medical pages
TITLE_BLOCKLIST: set[str] = {
    # Persons (singers, politicians, historical figures, authors)
    "olivier faure", "olivier de funès", "olivier de kersauson", "olivier dartigolles",
    "olivier, olivier", "franz-olivier giesbert", "olivier galzi", "laurence olivier",
    "fernande olivier", "juste olivier", "olivier panis", "guillaume-antoine olivier",
    "francisco franco", "catherine nakalembe", "margaret newton", "simcha blass",
    "safaa kumari", "hédi mabrouk", "gaëtan dussausaye", "luther burbank", "لوثر بيربانك",
    "ناصيف زيتون", "بياتريس إيرفين", "أشرف سالم زاهر", "مديحة أنور", "قابوس بن سعيد",
    "olive oatman", "olive kitteridge", "olive thomas", "john barleycorn",

    # Places / Communes / Administrative departments
    "essonne", "juvisy-sur-orge", "savigny-sur-orge", "sainte-geneviève-des-bois",
    "viry-châtillon", "athis-mons", "morangis", "épinay-sur-orge", "salins-les-bains",
    "paray-vieille-poste", "chilly-mazarin", "fleury-mérogis", "grigny",
    "notre-dame d'orveau", "monastir, tunisia", "toluca valley", "laikipia county",
    "maasland", "cephalonia", "olive, new york", "olive township",
    "محافظة القطيف", "الزيتون (حي)", "الزيتون (القاهرة)", "حي الزيتون", "أرمناز (إدلب)",
    "سيدي بوزيد (تونس)", "تونس", "tunisie", "tunisia", "koweït", "kuwait",

    # Brands / Companies / Banks / Restaurants
    "olive garden", "olive software", "walmart", "وول مارت", "crédit agricole",

    # Historical / Political / Military / General events
    "protectorat français de tunisie", "histoire de la tunisie", "politique en tunisie",
    "cinéma tunisien", "musique tunisienne", "géographie de la tunisie", "démographie de la tunisie",
    "constitution tunisienne", "président de la république tunisienne", "impôt sécheresse",
    "west fertilizer company explosion", "العدوان الثلاثي", "وفيات سنة 2025", "سنت لينكون",
    "تطبيقات الذكاء الاصطناعي", "ثورة التحرير الجزائرية", "قائمة الاختراعات والاكتشافات الإسرائيلية",

    # Human medical diseases / non-plant conditions
    "hand, foot, and mouth disease", "hand foot and mouth disease", "lymphome", "ammonitida", "ammonoidea",
    "جفاف الجلد التصبغي", "التهاب القرنية والملتحمة الجاف", "جفاف الملتحمة", "شعيرة دموية",
    "drosophila melanogaster", "nāga", "sodium", "greenlanders", "austrothelphusa transversa",
    "bara culture", "list of unusual biological names", "olive (color)", "olive branch",

    # Entertainment / film
    "الهروب (فلم)", "الخطة 9 من الفضاء الخارجي",
}

QUALIFIER_REGEX = re.compile(
    r"\((?:film|chanteur|actrice|acteur|album|chanson|série|commune|arrondissement|département|métro|gare)\)",
    re.IGNORECASE
)


def build_keyword_regexes() -> dict[str, re.Pattern]:
    """Compile optimized regexes for each language with proper word boundaries and Arabic prefixes."""
    en_pat = re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in KEYWORDS["en"]) + r")(?:s|es)?\b",
        re.IGNORECASE
    )
    fr_pat = re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in KEYWORDS["fr"]) + r")(?:s|es|x)?\b",
        re.IGNORECASE
    )
    # For Arabic, handle definite article ال, prefixes (و, ف, ب, ل, ك), and standard plural/feminine suffixes
    ar_patterns = [
        r"(?:\b|\s)(?:و|ف|ب|ل|ك)?(?:ال|لل)?" + re.escape(k) + r"(?:ات|ان|ين|ون|ة|ه|ها|هم|كم|ي)?(?:\b|\s|[.,;:!?\(\)\[\]\"'«»])"
        for k in KEYWORDS["ar"]
    ]
    ar_pat = re.compile("|".join(ar_patterns), re.UNICODE)
    return {"en": en_pat, "fr": fr_pat, "ar": ar_pat}


def is_blocklisted(title: str) -> tuple[bool, str]:
    """Check if title matches blocklist or non-agri qualifier pattern."""
    t_lower = title.lower().strip()
    for b in TITLE_BLOCKLIST:
        if b in t_lower:
            return True, f"blocklist: '{b}'"
    if QUALIFIER_REGEX.search(t_lower):
        return True, "media/admin qualifier"
    return False, ""


def truncate_at_paragraph(text: str, max_chars: int = 30000) -> str:
    """Cap article at max_chars, truncating cleanly at the last paragraph boundary."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_double_nl = cut.rfind("\n\n")
    if last_double_nl > max_chars // 2:
        return cut[:last_double_nl].strip()
    last_single_nl = cut.rfind("\n")
    if last_single_nl > max_chars // 2:
        return cut[:last_single_nl].strip()
    return cut.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Filter raw corpus for agricultural relevance")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--manifest", default="data/raw/manifest.jsonl")
    ap.add_argument("--out-manifest", default="data/raw/manifest.filtered.jsonl")
    ap.add_argument("--out-dir", default="data/raw/wikipedia_filtered")
    ap.add_argument("--report", default="data/evaluation/filter_report.json")
    ap.add_argument("--threshold", type=float, default=20.0,
                    help="Minimum keyword density (hits per 1,000 words)")
    ap.add_argument("--max-chars", type=int, default=30000,
                    help="Maximum character cap per article")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    manifest_path = Path(args.manifest)
    out_manifest_path = Path(args.out_manifest)
    out_dir = Path(args.out_dir)
    report_path = Path(args.report)

    if not manifest_path.exists():
        sys.exit(f"Manifest not found: {manifest_path}")

    regexes = build_keyword_regexes()

    # Load original manifest
    records: list[dict] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    print("=" * 70)
    print("  AgriLLM Corpus Relevance Filter")
    print(f"  Input Manifest:    {manifest_path} ({len(records)} documents)")
    print(f"  Density Threshold: {args.threshold} hits / 1,000 words")
    print(f"  Article Cap:       {args.max_chars:,} characters (truncated at paragraph)")
    print("=" * 70)

    # Score and evaluate all documents
    scored_articles = []
    densities_all = []

    for rec in records:
        lang = rec["language"]
        title = rec["title"]
        file_path = raw_dir / rec["file"]

        if not file_path.exists():
            scored_articles.append({
                "doc_id": rec["doc_id"],
                "title": title,
                "language": lang,
                "status": "dropped",
                "reason": "file_not_found",
                "density": 0.0,
                "words_raw": 0,
                "chars_raw": 0,
                "hits": 0,
                "record": rec,
            })
            continue

        text_raw = file_path.read_text(encoding="utf-8")
        words_raw = len(text_raw.split())
        chars_raw = len(text_raw)

        reg = regexes.get(lang)
        hits = len(reg.findall(text_raw)) if reg else 0
        density = (hits / max(1, words_raw)) * 1000.0
        densities_all.append(density)

        blocked, block_reason = is_blocklisted(title)
        if blocked:
            status = "dropped"
            reason = f"blocked: {block_reason}"
        elif density < args.threshold:
            status = "dropped"
            reason = f"low_density ({density:.1f} < {args.threshold})"
        else:
            status = "kept"
            reason = f"relevant (density {density:.1f} >= {args.threshold})"

        scored_articles.append({
            "doc_id": rec["doc_id"],
            "title": title,
            "language": lang,
            "status": status,
            "reason": reason,
            "density": round(density, 2),
            "words_raw": words_raw,
            "chars_raw": chars_raw,
            "hits": hits,
            "text_raw": text_raw,
            "record": rec,
        })

    # Print density score distribution percentiles
    densities_sorted = sorted(densities_all)
    print("\nScore Distribution (Agriculture Keyword Density per 1,000 words):")
    for p in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]:
        idx = min(len(densities_sorted) - 1, int(len(densities_sorted) * p / 100))
        val = densities_sorted[idx]
        print(f"  Percentile {p:>3}%: {val:>6.2f} hits/1k words")

    # Write kept files and build filtered manifest
    kept_records = []
    filter_report_articles = []

    words_before = Counter()
    words_after = Counter()
    docs_before = Counter()
    docs_after = Counter()

    kept_by_lang: dict[str, list[dict]] = {"ar": [], "fr": [], "en": []}
    dropped_by_lang: dict[str, list[dict]] = {"ar": [], "fr": [], "en": []}

    for item in scored_articles:
        lang = item["language"]
        docs_before[lang] += 1
        words_before[lang] += item["words_raw"]

        if item["status"] == "kept":
            # Truncate at paragraph boundary if above cap
            truncated_text = truncate_at_paragraph(item["text_raw"], max_chars=args.max_chars)
            words_capped = len(truncated_text.split())
            chars_capped = len(truncated_text)

            # Determine destination file path
            original_file = Path(item["record"]["file"])
            dest_rel_path = Path("wikipedia_filtered") / lang / original_file.name
            dest_abs_path = raw_dir / dest_rel_path
            dest_abs_path.parent.mkdir(parents=True, exist_ok=True)
            dest_abs_path.write_text(truncated_text, encoding="utf-8")

            # Update record for filtered manifest
            rec_filtered = dict(item["record"])
            rec_filtered["file"] = str(dest_rel_path)
            kept_records.append(rec_filtered)

            docs_after[lang] += 1
            words_after[lang] += words_capped
            kept_by_lang[lang].append(item)

            filter_report_articles.append({
                "doc_id": item["doc_id"],
                "title": item["title"],
                "language": lang,
                "status": "kept",
                "density": item["density"],
                "reason": item["reason"],
                "words_before": item["words_raw"],
                "words_after": words_capped,
                "chars_before": item["chars_raw"],
                "chars_after": chars_capped,
                "truncated": chars_capped < item["chars_raw"],
            })
        else:
            dropped_by_lang[lang].append(item)
            filter_report_articles.append({
                "doc_id": item["doc_id"],
                "title": item["title"],
                "language": lang,
                "status": "dropped",
                "density": item["density"],
                "reason": item["reason"],
                "words_before": item["words_raw"],
                "words_after": 0,
                "chars_before": item["chars_raw"],
                "chars_after": 0,
                "truncated": False,
            })

    # Write manifest.filtered.jsonl
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest_path, "w", encoding="utf-8") as f:
        for r in kept_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n✓ Wrote filtered manifest: {out_manifest_path} ({len(kept_records)} documents)")

    # Write filter_report.json
    report_data = {
        "summary": {
            "threshold": args.threshold,
            "max_chars": args.max_chars,
            "total_docs_before": len(records),
            "total_docs_after": len(kept_records),
            "total_docs_dropped": len(records) - len(kept_records),
            "retention_rate_pct": round((len(kept_records) / len(records)) * 100, 2),
            "total_words_before": sum(words_before.values()),
            "total_words_after": sum(words_after.values()),
            "by_language": {
                lang: {
                    "docs_before": docs_before[lang],
                    "docs_after": docs_after[lang],
                    "docs_dropped": docs_before[lang] - docs_after[lang],
                    "retention_pct": round((docs_after[lang] / max(1, docs_before[lang])) * 100, 2),
                    "words_before": words_before[lang],
                    "words_after": words_after[lang],
                }
                for lang in ["ar", "fr", "en"]
            }
        },
        "articles": filter_report_articles,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"✓ Wrote filter report:     {report_path}")

    # Print summary before vs after
    print("\n" + "=" * 70)
    print("  SUMMARY: Before vs After")
    print("=" * 70)
    print(f"  TOTAL DOCS:  {len(records)} -> {len(kept_records)} (dropped {len(records) - len(kept_records)} docs, {round((len(records)-len(kept_records))/len(records)*100, 1)}%)")
    print(f"  TOTAL WORDS: {sum(words_before.values()):,} -> {sum(words_after.values()):,}")
    print("\n  Per-Language Counts:")
    for lang in ["ar", "fr", "en"]:
        d_b, d_a = docs_before[lang], docs_after[lang]
        w_b, w_a = words_before[lang], words_after[lang]
        pct = (d_a / max(1, d_b)) * 100
        print(f"    • [{lang.upper()}] Docs: {d_b:>3} -> {d_a:>3} ({pct:5.1f}% kept) | Words: {w_b:>7,} -> {w_a:>7,}")

    # Print 20 dropped and 20 kept titles per language
    for lang in ["ar", "fr", "en"]:
        print("\n" + "-" * 70)
        print(f"  [{lang.upper()}] 20 DROPPED TITLES:")
        print("-" * 70)
        dropped_list = dropped_by_lang[lang][:20]
        for idx, item in enumerate(dropped_list, 1):
            print(f"    {idx:>2}. {item['title'][:40]:<42} | density={item['density']:>5.1f} | {item['reason']}")

        print("\n" + "-" * 70)
        print(f"  [{lang.upper()}] 20 KEPT TITLES:")
        print("-" * 70)
        kept_list = kept_by_lang[lang][:20]
        for idx, item in enumerate(kept_list, 1):
            print(f"    {idx:>2}. {item['title'][:40]:<42} | density={item['density']:>5.1f} | words={item['words_raw']}")

    print("\n" + "=" * 70)
    print("  Relevance Filter Completed Successfully ✓")
    print("=" * 70)


if __name__ == "__main__":
    main()
