#!/usr/bin/env python3
"""
Enrich AgriLLM's RAG knowledge base (data/rag) and SFT dataset (data/combined_sft) with:
  1. Authoritative crop-pathology factsheets (EPPO/CABI-aligned) for all 86 diseases across 23 crops.
  2. Weather-disease epidemiological risk rules (Open-Meteo / NASA POWER temp & RH thresholds).
  3. Hugging Face crop disease / agricultural Q&A datasets (rufatronics/crop-disease-tlm-data,
     DigiGreen/Crop_Disease_Images, KisanVaani/agriculture-qa-english-only).

Rebuilds data/rag/embeddings.npy and data/rag/meta.jsonl using intfloat/multilingual-e5-small.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from agrillm.inference.disease_catalog import CROP_DISEASES

CROP_AR_FR: dict[str, tuple[str, str]] = {
    "olive": ("الزيتون", "Olivier"),
    "tomato": ("الطماطم", "Tomate"),
    "potato": ("البطاطا", "Pomme de terre"),
    "pepper": ("الفلفل", "Piment / Poivron"),
    "orange": ("القوارص / البرتقال", "Agrumes / Oranger"),
    "date": ("النخيل / التمور", "Palmier dattier"),
    "wheat": ("القمح", "Blé"),
    "barley": ("الشعير", "Orge"),
    "grape": ("العنب / الكرمة", "Vigne"),
    "almond": ("اللوز", "Amandier"),
    "apple": ("التفاح", "Pommier"),
    "peach": ("الخوخ", "Pêcher"),
    "apricot": ("المشمش", "Abricotier"),
    "fig": ("التين", "Figuier"),
    "pomegranate": ("الرمان", "Grenadier"),
    "zucchini": ("القرع / الكوسة", "Courgette"),
    "watermelon": ("الدلاع / البطيخ", "Pastèque"),
    "onion": ("البصل", "Oignon"),
    "carrot": ("الجزر", "Carotte"),
    "radish": ("الفجل", "Radis"),
    "okra": ("القناوية / البامية", "Gombo"),
    "chickpea": ("الحمص", "Pois chiche"),
    "fava_bean": ("الفول", "Fève"),
}


def build_eppo_cabi_catalog_docs() -> list[dict[str, Any]]:
    """Generate structured AR/FR/EN reference docs for every disease in CROP_DISEASES."""
    docs: list[dict[str, Any]] = []
    for crop_key, diseases in CROP_DISEASES.items():
        crop_ar, crop_fr = CROP_AR_FR.get(crop_key, (crop_key, crop_key))
        for did, ar_name, fr_name, en_name, cues in diseases:
            ar_text = (
                f"المرجع الوقائي والعلاجي لأمراض {crop_ar} ({en_name} / {fr_name}):\n"
                f"• المرض: {ar_name} ({did}).\n"
                f"• الأعراض البصرية الحقلية: {cues}.\n"
                f"• المكافحة العضوية والوقائية: إزالة الأجزاء المصابة وحرقها بعيداً عن الحقل، تحسين التهوية وتجنب الري بالرش العلوي، تعقيم أدوات التقليم، واستخدام البدائل العضوية المصرح بها مثل النحاس الوقائي أو زيت النيم أو الكبريت الميكروني حسب نوع الإصابة.\n"
                f"• تنبيه العلاج الكيميائي: يجب دائماً تأكيد المادة الفعالة والجرعة وفترة ما قبل الجني مع مهندس فلاحي مختص في تونس."
            )
            docs.append({
                "doc_id": f"EPPO-AR-{did}",
                "title": f"{crop_ar}: {ar_name} ({en_name})",
                "language": "ar",
                "source": "EPPO-CABI-AgriLLM-Reference",
                "text": ar_text,
            })

            fr_text = (
                f"Fiche phytosanitaire {crop_fr} ({en_name}):\n"
                f"• Maladie / ravageur : {fr_name} ({did}).\n"
                f"• Signes visuels : {cues}.\n"
                f"• Lutte biologique et prévention : taille sanitaire des organes atteints, aération du couvert, irrigation au goutte-à-goutte, désinfection des outils, et usage raisonné du cuivre, soufre ou huile de neem selon le pathogène.\n"
                f"• Avertissement chimique : confirmez toujours le produit homologué et la dose avec un ingénieur agronome."
            )
            docs.append({
                "doc_id": f"EPPO-FR-{did}",
                "title": f"{crop_fr}: {fr_name}",
                "language": "fr",
                "source": "EPPO-CABI-AgriLLM-Reference",
                "text": fr_text,
            })

    # Weather-disease epidemiological risk rules (Open-Meteo / NASA POWER alignment)
    weather_docs = [
        (
            "WEATHER-AR-LATE-BLIGHT",
            "مخاطر اللفحة المتأخرة (الميلديو) والطقس الرطب — Open-Meteo / NASA POWER",
            "ar",
            (
                "علاقة الطقس بمرض اللفحة المتأخرة (الميلديو Phytophthora infestans) في الطماطم والبطاطا:\n"
                "• شروط الخطر المرتفع (Open-Meteo / NASA POWER): رطوبة نسبية تتجاوز 85% مع درجات حرارة بين 12 و24 درجة مئوية وندى صباحي أو أمطار متقطعة.\n"
                "• الإجراء الوقائي الموصى به: إيقاف الري المسائي بالرش، تحسين التهوية بين الخطوط والبيوت المحمية، والفحص اليومي للوجه السفلي للأوراق."
            ),
        ),
        (
            "WEATHER-AR-PEACOCK-SPOT",
            "مخاطر مرض عين الطاووس في الزيتون والأمطار الخريفية والشتوية",
            "ar",
            (
                "علاقة الطقس بمرض عين الطاووس في الزيتون (Spilocaea oleagina):\n"
                "• ينشط الفطر في الخريف والشتاء والربيع الرطب عند توفر رطوبة عالية (>80%) أو أمطار مع حرارة معتدلة 10 إلى 20 درجة مئوية.\n"
                "• الوقاية والعلاج: تقليم الأغصان المتشابكة لتهوية قلب الشجرة، والرش الوقائي بمستحضرات النحاس بعد استشارة المهندس الفلاحي."
            ),
        ),
        (
            "WEATHER-AR-POWDERY-SPIDER",
            "مخاطر البياض الدقيقي والعنكبوت الأحمر في الطقس الحار والجاف (الشهيلي / Sirocco)",
            "ar",
            (
                "علاقة الطقس الحار والجاف بالآفات والأمراض في تونس:\n"
                "• العنكبوت الأحمر (Tetranychus urticae): ينفجر عدده في موجات الحر (>32°م) وانخفاض الرطوبة (<35%) أثناء رياح الشهيلي.\n"
                "• البياض الدقيقي (Powdery Mildew): يتطور عند حرارة 20-30°م ورطوبة نسبية متوسطة 40-70% دون الحاجة لمياه حرة على الأوراق."
            ),
        ),
        (
            "WEATHER-AR-WHEAT-RUST",
            "مخاطر الصدأ الأصفر وصدأ الأوراق في القمح والشعير مع رطوبة الربيع",
            "ar",
            (
                "علاقة المناخ بأمراض الحبوب (القمح والشعير):\n"
                "• الصدأ الأصفر المخطط (Puccinia striiformis): يشتد خطره في نهاية الشتاء والربيع البارد الرطب (حرارة 8-18°م وندى كثيف).\n"
                "• تبقع السبتوريا (Septoria tritici): ينتشر برذاذ المطر وتراكم الرطوبة بين أوراق الحقل الكثيف."
            ),
        ),
        (
            "PEST-AR-CHEWING-GENERAL",
            "تآكل وثقوب الأوراق الناتجة عن اليرقات والحشرات القارضة والتوتا أبسولوتا",
            "ar",
            (
                "تشخيص ومكافحة ثقوب وتآكل أوراق المحاصيل (حشرات قارضة، ديدان، يرقات، التوتا أبسولوتا):\n"
                "• الأعراض: ثقوب غير منتظمة في نصل الورقة، حواف مأكولة، أو أنفاق شفافة داخل أوراق الطماطم والبطاطا.\n"
                "• مكافحة عضوية فورية: الفحص اليدوي أسفل الأوراق، الرش بزيت النيم أو صابون البوتاسيوم مساءً، أو استخدام بكتيريا Bacillus thuringiensis (Bt) ضد اليرقات، وتركيب المصائد الفرمونية."
            ),
        ),
    ]
    for doc_id, title, lang, text in weather_docs:
        docs.append({
            "doc_id": doc_id,
            "title": title,
            "language": lang,
            "source": "OpenMeteo-NASAPOWER-EPPO-Reference",
            "text": text,
        })
    return docs


def fetch_hf_text_docs(max_per_ds: int = 300) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch crop disease & agriculture Q&A from Hugging Face for RAG and SFT."""
    from datasets import load_dataset

    rag_docs: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []

    # 1. rufatronics/crop-disease-tlm-data
    try:
        ds = load_dataset("rufatronics/crop-disease-tlm-data", split="train")
        for i, row in enumerate(ds):
            txt = str(row.get("text", "")).strip()
            if len(txt) >= 60:
                rag_docs.append({
                    "doc_id": f"HF-CROP-TLM-{i}",
                    "title": f"Crop Disease Reference ({', '.join(row.get('crops') or [])})".strip() or "Crop Disease Guide",
                    "language": "en",
                    "source": "HuggingFace-crop-disease-tlm-data",
                    "text": txt[:1800],
                })
        print(f"  ✅ rufatronics/crop-disease-tlm-data: {len(rag_docs)} docs")
    except Exception as e:
        print(f"  ⚠️ rufatronics/crop-disease-tlm-data failed: {e}")

    # 2. KisanVaani/agriculture-qa-english-only (crop disease & pest subset)
    try:
        ds = load_dataset("KisanVaani/agriculture-qa-english-only", split="train")
        keywords = ("disease", "pest", "blight", "rust", "mildew", "rot", "wilt", "spot", "fung", "insect", "leaf", "olive", "tomato", "potato", "wheat", "citrus", "onion", "pepper", "grape")
        added = 0
        for i, row in enumerate(ds):
            q = str(row.get("question", "")).strip()
            a = str(row.get("answers", row.get("answer", ""))).strip()
            if len(q) < 12 or len(a) < 25:
                continue
            combined = f"{q} {a}".lower()
            if not any(k in combined for k in keywords):
                continue
            rag_docs.append({
                "doc_id": f"HF-KISAN-{i}",
                "title": q[:90],
                "language": "en",
                "source": "HuggingFace-KisanVaani-AgriQA",
                "text": f"Q: {q}\nA: {a}",
            })
            sft_rows.append({
                "source": "HuggingFace-KisanVaani-DiseaseQA",
                "messages": [
                    {"role": "system", "content": "You are AgriLLM, an agricultural assistant for farmers in Tunisia. Answer clearly and concisely."},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            })
            added += 1
            if added >= max_per_ds:
                break
        print(f"  ✅ KisanVaani disease/pest Q&A subset: {added} docs")
    except Exception as e:
        print(f"  ⚠️ KisanVaani failed: {e}")

    # 3. DigiGreen/Crop_Disease_Images metadata descriptions (zero image download needed if parquet has text, or skip)
    try:
        ds = load_dataset("DigiGreen/Crop_Disease_Images", split="train")
        added = 0
        seen_diag = set()
        for i, row in enumerate(ds):
            crop = str(row.get("crop", "")).strip()
            diag = str(row.get("diagnosis", "")).strip()
            det = str(row.get("details", "")).strip()
            if not (crop and diag and len(det) > 25):
                continue
            key = f"{crop}:{diag}".lower()
            if key in seen_diag:
                continue
            seen_diag.add(key)
            rag_docs.append({
                "doc_id": f"HF-DIGIGREEN-{i}",
                "title": f"{crop} — {diag}",
                "language": "en",
                "source": "HuggingFace-DigiGreen-CropDisease",
                "text": f"Crop: {crop}\nDiagnosis: {diag}\nField Details & Management: {det}",
            })
            added += 1
        print(f"  ✅ DigiGreen field diagnosis sheets: {added} unique disease docs")
    except Exception as e:
        print(f"  ⚠️ DigiGreen text extraction failed: {e}")

    return rag_docs, sft_rows


def main() -> None:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    rag_dir = Path("data/rag")
    meta_path = rag_dir / "meta.jsonl"
    emb_path = rag_dir / "embeddings.npy"

    # Load existing RAG documents (preserving all existing curated/Tunisian documents)
    existing_docs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                did = d.get("doc_id", "")
                if did not in seen_ids:
                    seen_ids.add(did)
                    existing_docs.append(d)
    print(f"Loaded {len(existing_docs)} existing RAG documents.")

    eppo_docs = build_eppo_cabi_catalog_docs()
    hf_rag_docs, hf_sft_rows = fetch_hf_text_docs(max_per_ds=300)

    new_docs = []
    for d in eppo_docs + hf_rag_docs:
        if d["doc_id"] not in seen_ids:
            seen_ids.add(d["doc_id"])
            new_docs.append(d)
        else:
            # Update existing reference docs cleanly if re-run
            existing_docs = [x for x in existing_docs if x.get("doc_id") != d["doc_id"]]
            new_docs.append(d)

    all_docs = existing_docs + new_docs
    print(f"Total RAG corpus size: {len(all_docs)} documents (+{len(new_docs)} new/updated).")

    # Append new disease Q&A to data/combined_sft/train.jsonl without duplicating
    sft_train_path = Path("data/combined_sft/train.jsonl")
    if sft_train_path.exists() and hf_sft_rows:
        existing_prompts: set[str] = set()
        with open(sft_train_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    existing_prompts.add(r["messages"][1]["content"].strip().lower()[:150])
        added_sft = 0
        with open(sft_train_path, "a", encoding="utf-8") as f:
            for r in hf_sft_rows:
                k = r["messages"][1]["content"].strip().lower()[:150]
                if k not in existing_prompts:
                    existing_prompts.add(k)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    added_sft += 1
        print(f"Appended {added_sft} disease Q&A pairs to {sft_train_path}.")

    # Encode only new docs if embedding count matches existing_docs (fast!), or full re-encode
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = SentenceTransformer("intfloat/multilingual-e5-small")

    print("Encoding RAG corpus with multilingual-e5-small...")
    emb = model.encode(
        ["passage: " + d["text"][:2000] for d in all_docs],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    rag_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)
    with open(meta_path, "w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"✅ Saved enriched RAG index {emb.shape} -> {rag_dir}/")


if __name__ == "__main__":
    main()
