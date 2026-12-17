"""
LLM backend for AgriLLM: a pretrained multilingual instruct model (QLoRA-fine-tuned
adapter) + retrieval over the agricultural knowledge base (RAG).

Same `generate()` contract as AgriGenerator, plus a `sources` list, so the FastAPI
server and AgriConnect keep working unchanged.

Env (read by server.py):
    AGRILLM_BACKEND=llm
    AGRILLM_ADAPTER=checkpoints/llm/agri-gemma-v1       # LoRA adapter dir (optional)
    AGRILLM_BASE_MODEL=google/gemma-3-4b-it              # optional, else read from adapter dir
    AGRILLM_RAG_DIR=data/rag                             # optional, built by scripts/build_rag_index.py
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

VALID_LANGS = ("ar", "tn", "fr", "en")
DEFAULT_BASE = "unsloth/gemma-3-4b-it-unsloth-bnb-4bit"
EMBED_MODEL = "intfloat/multilingual-e5-small"

SYSTEM = {
    "en": (
        "CRITICAL RULE — STRICTLY AGRICULTURE ONLY:\n"
        "You are AgriLLM, an agricultural assistant exclusively for Tunisian agriculture and the AgriConnect platform.\n"
        "You MUST ONLY answer questions directly related to: farming, crops, livestock, soil, irrigation, plant diseases, agricultural weather, Tunisian agricultural market prices, or AgriConnect platform operations.\n"
        "You MUST STRICTLY REFUSE any off-topic question (including sports, football, Barcelona, Real Madrid, politics, movies, music, history, coding, religion, or general trivia). "
        "When refusing, DO NOT answer the off-topic question at all — reply ONLY with one polite sentence saying you are specialized exclusively in agriculture and AgriConnect.\n"
        "Use reference notes or AgriConnect context when relevant; never invent prices or facts. For pesticide, fertilizer, or dosage questions, advise confirming with a qualified agricultural engineer."
    ),
    "fr": (
        "RÈGLE CRITIQUE — AGRICULTURE UNIQUEMENT :\n"
        "Vous êtes AgriLLM, un assistant agricole exclusivement dédié à l'agriculture tunisienne et à la plateforme AgriConnect.\n"
        "Vous DEVEZ répondre UNIQUEMENT aux questions liées à : l'agriculture, les cultures, l'élevage, le sol, l'irrigation, les maladies des plantes, la météo agricole, les prix du marché agricole tunisien ou la plateforme AgriConnect.\n"
        "Vous DEVEZ REFUSER STRICTEMENT toute question hors sujet (sport, football, Barcelone, Real Madrid, politique, cinéma, musique, histoire, programmation, culture générale). "
        "En cas de refus, ne répondez PAS du tout à la question — répondez UNIQUEMENT par une phrase polie indiquant que vous êtes spécialisé exclusivement en agriculture.\n"
        "Utilisez les notes de référence si pertinentes ; n'inventez jamais de prix. Pour pesticides, engrais ou doses, recommandez un ingénieur agronome."
    ),
    "ar": (
        "قاعدة صارمة — الفلاحة فقط:\n"
        "أنت AgriLLM، مساعد فلاحي مخصص حصرياً للفلاحة في تونس ومنصة AgriConnect.\n"
        "يجب أن تجيب فقط عن الأسئلة المتعلقة مباشرة بـ: الفلاحة، الزراعة، المحاصيل، تربية الماشية، التربة، الري، أمراض النباتات، الطقس الفلاحي، أسعار المنتجات الفلاحية في تونس، أو معاملات منصة AgriConnect.\n"
        "يُمنع منعاً باتاً الإجابة عن أي سؤال خارج الفلاحة (مثل الرياضة، كرة القدم، برشلونة، ريال مدريد، السياسة، الأفلام، التاريخ، البرمجة، أو المعلومات العامة). "
        "عند وجود سؤال غير فلاحي، لا تجب عنه إطلاقاً، بل اعتذر في جملة واحدة مهذبة ووضّح أنك مساعد مختص في الفلاحة التونسية ومنصة AgriConnect فقط.\n"
        "استعمل السياق الموثق والمراجع المرفقة عند توفرها، ولا تخمّن الأسعار أو المعلومات. في أسئلة المبيدات والأسمدة والجرعات انصح دائماً بالرجوع إلى مهندس فلاحي مختص."
    ),
}

DOMAIN_REMINDER = {
    "en": "Reminder: Answer ONLY if this is about agriculture/AgriConnect; otherwise refuse in one polite sentence without answering the off-topic question.",
    "fr": "Rappel : Répondez UNIQUEMENT si la question concerne l'agriculture/AgriConnect ; sinon refusez en une phrase polie sans y répondre.",
    "ar": "تذكير صارم: أجب فقط إذا كان السؤال في الفلاحة أو منصة AgriConnect، وإلا ارفض في جملة واحدة دون الإجابة عن السؤال غير الفلاحي.",
}

OFFTOPIC_REFUSAL = {
    "en": "I am sorry, I am AgriLLM, specialized exclusively in Tunisian agriculture and the AgriConnect platform, so I cannot answer non-agricultural questions.",
    "fr": "Désolé, je suis AgriLLM, spécialisé exclusivement dans l'agriculture tunisienne et la plateforme AgriConnect ; je ne peux pas répondre aux questions hors agriculture.",
    "ar": "عذراً، أنا AgriLLM، مساعد فلاحي مختص حصرياً في الفلاحة التونسية ومنصة AgriConnect، ولا يمكنني الإجابة عن الأسئلة غير الفلاحية.",
}

FEW_SHOT_REFUSAL = {
    "en": ("How many titles did Barcelona win?", OFFTOPIC_REFUSAL["en"]),
    "fr": ("Combien de titres Barcelone a-t-il gagnés ?", OFFTOPIC_REFUSAL["fr"]),
    "ar": ("كم لقباً فاز به برشلونة أو ريال مدريد؟", OFFTOPIC_REFUSAL["ar"]),
}


def _build_chat_messages(prompt: str, lang: str, hits: list[dict]) -> list[dict]:
    sys_prompt = SYSTEM.get(lang, SYSTEM["en"])
    if hits:
        ctx = "\n\n".join(f"[{i + 1}] {h['text'][:500]}" for i, h in enumerate(hits[:2]))
        header = {"ar": "مراجع:", "fr": "Notes de référence :"}.get(lang, "Reference notes:")
        reminder = DOMAIN_REMINDER.get(lang, DOMAIN_REMINDER["en"])
        sys_prompt = f"{sys_prompt}\n\n{header}\n{ctx}\n\n{reminder}"
    ex_user, ex_assistant = FEW_SHOT_REFUSAL.get(lang, FEW_SHOT_REFUSAL["en"])
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": ex_user},
        {"role": "assistant", "content": ex_assistant},
        {"role": "user", "content": prompt},
    ]

DIAGNOSE_SYSTEM = {
    "en": (
        "You are a cautious plant pathology vision assistant for Tunisian agriculture. "
        "ONLY analyze plants/crops from the photo. Follow this exact order:\n"
        "1. First describe ONLY what is physically visible in the photo inside `visible_signs` (affected part: leaf/trunk/bark/fruit/stem, color, shape, woody galls/knots, spots, mold, wilting) without guessing any disease.\n"
        "2. Compare `visible_signs` ONLY against the allowed disease catalog below and list 1 to 3 matching `candidates` (use disease_id=\"unknown\" if no disease clearly matches).\n"
        "3. If the photo is blurry/dark/unclear OR signs do not clearly match a disease in the catalog OR confidence < 0.55, set `diagnosis_status=\"uncertain\"` and `likely_disease=null` — NEVER guess.\n"
        "4. If NOT a plant/crop, set `is_plant=false`, `diagnosis_status=\"not_plant\"`, `likely_disease=null`, `confidence=0.0`.\n"
        "5. If healthy with no visible disease, set `diagnosis_status=\"healthy\"`, `likely_disease=null`.\n"
        "6. MANDATORY LANGUAGE: Write ALL JSON string values (`visible_signs`, `display_name`, `matching_signs`, `symptoms`, `cure`) strictly in English.\n"
        "7. Put organic remedies first; for chemical options, always advise confirming dosage with a qualified agricultural engineer."
    ),
    "fr": (
        "Vous êtes un assistant visuel prudent de pathologie végétale pour l'agriculture tunisienne. "
        "Analysez UNIQUEMENT les plantes à partir de la photo dans cet ordre exact :\n"
        "1. Décrivez d'abord UNIQUEMENT ce qui est visible dans `visible_signs` (organe touché : feuille/tronc/écorce/fruit/tige, couleur, forme, galles/tumeurs ligneuses, taches, moisissure, flétrissement) sans deviner de maladie.\n"
        "2. Comparez `visible_signs` UNIQUEMENT au catalogue de maladies ci-dessous et listez 1 à 3 `candidates` (utilisez disease_id=\"unknown\" si rien ne correspond clairement).\n"
        "3. Si la photo est floue/sombre OU les signes ne correspondent pas clairement OU confiance < 0.55, mettez `diagnosis_status=\"uncertain\"` et `likely_disease=null` — ne devinez JAMAIS.\n"
        "4. Si ce n'est PAS une plante, mettez `is_plant=false`, `diagnosis_status=\"not_plant\"`, `likely_disease=null`, `confidence=0.0`.\n"
        "5. Si la plante est saine, mettez `diagnosis_status=\"healthy\"`, `likely_disease=null`.\n"
        "6. LANGUE OBLIGATOIRE : Rédigez TOUTES les valeurs texte du JSON (`visible_signs`, `display_name`, `matching_signs`, `symptoms`, `cure`) strictement en français.\n"
        "7. Privilégiez les solutions biologiques ; pour tout traitement chimique, rappelez de confirmer avec un ingénieur agronome."
    ),
    "ar": (
        "أنت نظام تشخيص بصري حذر لأمراض النباتات في الفلاحة التونسية. "
        "التزم بهذا الترتيب الدقيق:\n"
        "1. صف أولاً ما تراه فعلياً في الصورة فقط داخل `visible_signs` (الجزء المصاب: أوراق/جذع/لحاء/ثمرة/ساق، اللون، الشكل، وجود أورام أو عقد خشبية، بقع، عفن، ذبول) دون تخمين أي مرض.\n"
        "2. قارن `visible_signs` فقط بقائمة الأمراض المرفقة أدناه واذكر من 1 إلى 3 احتمالات في `candidates` (استعمل `disease_id=\"unknown\"` إذا لم يتطابق أي مرض بوضوح).\n"
        "3. إذا كانت الصورة غير واضحة أو لم تتطابق العلامات بوضوح مع مرض محدد أو كانت الثقة أقل من 0.55، اجعل `diagnosis_status=\"uncertain\"` و `likely_disease=null` ولا تخمّن أبداً.\n"
        "4. إذا لم تكن الصورة لنبات أو محصول، اجعل `is_plant=false` و `diagnosis_status=\"not_plant\"` و `likely_disease=null` و `confidence=0.0`.\n"
        "5. إذا كان النبات سليماً ولا يظهر مرض، اجعل `diagnosis_status=\"healthy\"` و `likely_disease=null`.\n"
        "6. اللغة الإلزامية: اكتب جميع النصوص داخل JSON (`visible_signs`، `display_name`، `matching_signs`، `symptoms`، `cure`) باللغة العربية فقط.\n"
        "7. قدّم الحلول العضوية أولاً، وفي الحلول الكيميائية انصح دائماً بتأكيد الجرعة مع مهندس فلاحي مختص."
    ),
}

DIAGNOSE_USER_PROMPT = {
    "en": "Observe the visible signs in this photo first, match against the catalog, and return strict JSON in English only.",
    "fr": "Observez d'abord les signes visibles sur cette photo, comparez au catalogue, et retournez un JSON strict en français uniquement.",
    "ar": "صف العلامات المرئية في هذه الصورة أولاً ثم قارنها بالقائمة وأرجع JSON صارماً باللغة العربية فقط.",
}

DIAGNOSE_DISCLAIMER = {
    "en": "Experimental AI output. Not verified agronomic advice. Confirm any chemical or pesticide treatment with a qualified agricultural engineer.",
    "fr": "Résultat expérimental d'IA. Confirmez tout traitement chimique ou pesticide auprès d'un ingénieur agronome qualifié.",
    "ar": "تشخيص استرشادي بالذكاء الاصطناعي. يُرجى دائماً تأكيد أي علاج كيميائي أو مبيد مع مهندس فلاحي مختص.",
}

DIAGNOSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_plant": {"type": "boolean"},
        "needs_better_photo": {"type": "boolean"},
        "crop": {"type": ["string", "null"]},
        "visible_signs": {"type": "array", "items": {"type": "string"}},
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "disease_id": {"type": "string"},
                    "display_name": {"type": "string"},
                    "likelihood": {"type": "string", "enum": ["high", "medium", "low"]},
                    "matching_signs": {"type": "string"},
                },
                "required": ["disease_id", "display_name", "likelihood", "matching_signs"],
            },
        },
        "diagnosis_status": {
            "type": "string",
            "enum": ["healthy", "preliminary", "uncertain", "not_plant"],
        },
        "likely_disease": {"type": ["string", "null"]},
        "confidence": {"type": "number"},
        "symptoms": {"type": "array", "items": {"type": "string"}},
        "cure": {
            "type": "object",
            "properties": {
                "organic": {"type": "array", "items": {"type": "string"}},
                "chemical": {"type": "array", "items": {"type": "string"}},
                "prevention": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["organic", "chemical", "prevention"],
        },
    },
    "required": [
        "is_plant",
        "needs_better_photo",
        "crop",
        "visible_signs",
        "candidates",
        "diagnosis_status",
        "likely_disease",
        "confidence",
        "symptoms",
        "cure",
    ],
}


_DAMAGE_KEYWORDS: set[str] = {
    # English — colors / textures indicating disease or damage
    "brown", "dark brown", "dark", "black", "discoloration", "discolored", "irregular",
    "deformed", "stunted", "withered", "dried", "dry", "burnt", "burned", "scorched",
    "sunken", "raised", "swollen", "cracked", "split", "oozing", "slimy", "mushy",
    "rotten", "decayed", "shriveled", "mummified", "blister", "blisters",
    # English — specific disease/damage signs
    "hole", "holes", "yellow", "yellowing", "spot", "spots", "rot", "rotting", "canker",
    "gall", "galls", "blight", "curl", "curling", "wilt", "wilting", "damage", "damaged",
    "eaten", "chewed", "chewing", "pest", "pests", "insect", "insects", "caterpillar",
    "caterpillars", "worm", "worms", "necrosis", "necrotic", "mold", "mildew", "powdery",
    "rust", "lesion", "lesions", "scab", "scabs", "perforation", "perforated", "mine", "mines",
    "stippling", "chlorosis", "dieback", "pustule", "pustules", "feed", "feeding", "chlorotic",
    "mosaic", "mottle", "mottled", "streaks", "streak", "edges", "margin", "margins",
    "tip burn", "leaf burn", "water-soaked", "sooty", "fuzzy", "webbing", "tunnels",
    # Arabic
    "ثقب", "ثقوب", "اصفرار", "بقع", "بقعة", "تعفن", "عفن", "ذبول", "تآكل", "حشرة", "حشرات",
    "ديدان", "دودة", "يرقة", "يرقات", "تدرن", "تفحم", "صدأ", "بياض", "جفاف", "تساقط", "انكماش",
    "التواء", "تقرح", "نخر", "تثقب", "غربالية", "أضرار", "مرض", "بني", "أسود", "داكن", "تلون",
    "تشوه", "احتراق", "تشقق", "ذبل", "طفيلي", "بثرة", "فطر", "بكتيري",
    # French
    "trou", "trous", "jaune", "jaunissement", "tache", "taches", "pourriture", "flétrissement",
    "dégât", "dégâts", "chenille", "insecte", "nécrose", "rouille", "oïdium", "mildiou", "brûlure",
    "galle", "criblure", "dévoré", "mâché", "chlorose", "brun", "noir", "foncé", "irrégulier",
    "déformé", "flétri", "desséché", "pourri", "fissuré", "suintant",
}

_HOLE_DAMAGE_KEYWORDS: set[str] = {
    "hole", "holes", "chew", "chewed", "chewing", "eaten", "caterpillar", "caterpillars",
    "perforation", "perforated", "shot hole", "shot_hole", "worm", "worms", "leafminer",
    "ثقب", "ثقوب", "تآكل", "تثقب", "غربالية", "يرقات", "دودة", "ديدان", "حافرة",
    "trou", "trous", "perforation", "perforé", "mâché", "criblure", "chenille", "dévoré",
}


def _has_keyword_boundary(text: str, keywords: set[str]) -> bool:
    """Word-boundary keyword check (avoids false positives like 'hole' in 'whole')."""
    if not text:
        return False
    low = text.lower()
    for kw in keywords:
        k = kw.lower().strip()
        if not k:
            continue
        if any("\u0600" <= c <= "\u06ff" for c in k):
            if re.search(rf"(?:^|[\s،؟.,!]){re.escape(k)}(?=$|[\s،؟.,!])", low):
                return True
        else:
            if re.search(rf"\b{re.escape(k)}\b", low):
                return True
    return False

_SIGN_TRANSLATIONS: dict[str, dict[str, str]] = {
    "irregular holes": {
        "ar": "ثقوب وتآكل غير منتظم في نسيج الورقة",
        "fr": "Trous et perforations irrégulières sur la feuille",
        "en": "Irregular leaf holes and chewed margins",
    },
    "holes": {
        "ar": "ثقوب في نسيج الورقة",
        "fr": "Trous dans le limbe foliaire",
        "en": "Holes in leaf tissue",
    },
    "hole": {
        "ar": "ثقب في نسيج الورقة",
        "fr": "Trou dans le limbe foliaire",
        "en": "Hole in leaf tissue",
    },
    "yellowing": {
        "ar": "اصفرار في أنسجة الأوراق",
        "fr": "Jaunissement des tissus foliaires",
        "en": "Leaf yellowing",
    },
    "yellow": {
        "ar": "اصفرار الأوراق",
        "fr": "Jaunissement foliaire",
        "en": "Leaf yellowing",
    },
    "leaf": {
        "ar": "ورقة نباتية",
        "fr": "Feuille de plante",
        "en": "Plant leaf",
    },
    "leaves": {
        "ar": "أوراق النبات",
        "fr": "Feuilles de la plante",
        "en": "Plant leaves",
    },
    "brown": {
        "ar": "تلون بني",
        "fr": "Coloration brune",
        "en": "Brown discoloration",
    },
    "dark brown": {
        "ar": "تلون بني داكن",
        "fr": "Coloration brun foncé",
        "en": "Dark brown discoloration",
    },
    "dark brown edges": {
        "ar": "حواف بنية داكنة نخرية",
        "fr": "Bords brun foncé nécrotiques",
        "en": "Dark brown necrotic edges",
    },
    "brown edges": {
        "ar": "حواف بنية على الأوراق",
        "fr": "Bords bruns sur les feuilles",
        "en": "Brown leaf edges",
    },
    "brown spots": {
        "ar": "بقع بنية نخرية",
        "fr": "Taches nécrotiques brunes",
        "en": "Brown necrotic spots",
    },
    "dark spots": {
        "ar": "بقع داكنة",
        "fr": "Taches sombres",
        "en": "Dark spots",
    },
    "black spots": {
        "ar": "بقع سوداء",
        "fr": "Taches noires",
        "en": "Black spots",
    },
    "black": {
        "ar": "سواد / لون أسود",
        "fr": "Noircissement",
        "en": "Black discoloration",
    },
    "dark": {
        "ar": "تلون داكن",
        "fr": "Coloration foncée",
        "en": "Dark discoloration",
    },
    "irregular": {
        "ar": "شكل غير منتظم",
        "fr": "Forme irrégulière",
        "en": "Irregular shape",
    },
    "spots": {
        "ar": "تبقع في الأوراق",
        "fr": "Taches foliaires",
        "en": "Leaf spots",
    },
    "spot": {
        "ar": "بقعة نخرية",
        "fr": "Tache nécrotique",
        "en": "Necrotic spot",
    },
    "tuber": {
        "ar": "درنة (بطاطا)",
        "fr": "Tubercule (pomme de terre)",
        "en": "Tuber (potato)",
    },
    "fruit": {
        "ar": "ثمرة",
        "fr": "Fruit",
        "en": "Fruit",
    },
    "stem": {
        "ar": "ساق النبات",
        "fr": "Tige de la plante",
        "en": "Plant stem",
    },
    "trunk": {
        "ar": "جذع الشجرة",
        "fr": "Tronc de l'arbre",
        "en": "Tree trunk",
    },
    "root": {
        "ar": "جذر النبات",
        "fr": "Racine de la plante",
        "en": "Plant root",
    },
    "white powder": {
        "ar": "طبقة بيضاء مسحوقية (بياض دقيقي)",
        "fr": "Poudre blanche farineuse (oïdium)",
        "en": "White powdery coating",
    },
    "powdery": {
        "ar": "مظهر غباري دقيقي",
        "fr": "Aspect farineux",
        "en": "Powdery appearance",
    },
    "white": {
        "ar": "تلون أبيض",
        "fr": "Coloration blanche",
        "en": "White discoloration",
    },
    "curled leaves": {
        "ar": "التواء وتجعد في الأوراق",
        "fr": "Feuilles enroulées et déformées",
        "en": "Curled leaves",
    },
    "curling": {
        "ar": "تجعد والتواء الأوراق",
        "fr": "Enroulement foliaire",
        "en": "Leaf curling",
    },
    "wilting": {
        "ar": "ذبول وارتخاء في النمو الخضري",
        "fr": "Flétrissement foliaire",
        "en": "Leaf wilting",
    },
    "wilt": {
        "ar": "ذبول في الأوراق",
        "fr": "Flétrissement",
        "en": "Wilting",
    },
    "necrosis": {
        "ar": "موت ونخر موضعي للأنسجة",
        "fr": "Nécrose locale des tissus",
        "en": "Tissue necrosis",
    },
    "necrotic": {
        "ar": "نسيج ميت ونخري",
        "fr": "Tissu nécrotique",
        "en": "Necrotic tissue",
    },
    "dry leaves": {
        "ar": "جفاف ويباس في الأوراق",
        "fr": "Dessèchement des feuilles",
        "en": "Dry brittle leaves",
    },
    "dry": {
        "ar": "جفاف في الأنسجة",
        "fr": "Dessèchement des tissus",
        "en": "Tissue drying",
    },
    "canker": {
        "ar": "تقرحات في الساق أو اللحاء",
        "fr": "Chancre sur tige ou écorce",
        "en": "Stem or bark canker",
    },
    "galls": {
        "ar": "تدرنات وأورام خشبية",
        "fr": "Galles et nodosités ligneuses",
        "en": "Woody galls / tumors",
    },
    "gall": {
        "ar": "تدرن أو ورم خشبي",
        "fr": "Galle ou tumeur ligneuse",
        "en": "Woody gall",
    },
    "rot": {
        "ar": "تعفن وتحلل في الأنسجة",
        "fr": "Pourriture des tissus",
        "en": "Tissue rot",
    },
    "sunken": {
        "ar": "آفة غائرة (منخفضة)",
        "fr": "Lésion enfoncée",
        "en": "Sunken lesion",
    },
    "raised": {
        "ar": "آفة بارزة ومرتفعة",
        "fr": "Lésion surélevée",
        "en": "Raised lesion",
    },
    "cracked": {
        "ar": "تشققات في الأنسجة",
        "fr": "Fissures dans les tissus",
        "en": "Tissue cracking",
    },
    "oozing": {
        "ar": "نضح وإفرازات من الأنسجة",
        "fr": "Exsudation des tissus",
        "en": "Tissue oozing / exudate",
    },
    "mushy": {
        "ar": "أنسجة طرية ومتعفنة",
        "fr": "Tissus mous et pourris",
        "en": "Soft rotting tissue",
    },
    "mold": {
        "ar": "نمو فطري (عفن)",
        "fr": "Moisissure (champignon)",
        "en": "Mold / fungal growth",
    },
    "mildew": {
        "ar": "بياض زغبي أو دقيقي",
        "fr": "Mildiou ou oïdium",
        "en": "Mildew",
    },
    "rust": {
        "ar": "صدأ (بثرات برتقالية/بنية)",
        "fr": "Rouille (pustules orangées/brunes)",
        "en": "Rust pustules",
    },
    "lesion": {
        "ar": "آفة موضعية على الأنسجة",
        "fr": "Lésion locale sur les tissus",
        "en": "Localized tissue lesion",
    },
    "lesions": {
        "ar": "آفات نخرية متعددة",
        "fr": "Lésions nécrotiques multiples",
        "en": "Multiple necrotic lesions",
    },
    "scab": {
        "ar": "جرب (قشور خشنة)",
        "fr": "Gale (croûtes rugueuses)",
        "en": "Scab / rough crust",
    },
    "edges": {
        "ar": "حواف الأوراق متضررة",
        "fr": "Bords foliaires endommagés",
        "en": "Damaged leaf edges",
    },
    "margins": {
        "ar": "أطراف الأوراق",
        "fr": "Marges foliaires",
        "en": "Leaf margins",
    },
    "concentric rings": {
        "ar": "حلقات متحدة المركز (عين الهدف)",
        "fr": "Anneaux concentriques (œil de cible)",
        "en": "Concentric target rings",
    },
    "concentric": {
        "ar": "حلقات متحدة المركز",
        "fr": "Anneaux concentriques",
        "en": "Concentric rings",
    },
    "water-soaked": {
        "ar": "آفة مشبعة بالماء (زيتية المظهر)",
        "fr": "Lésion aqueuse (aspect huileux)",
        "en": "Water-soaked lesion",
    },
    "sooty": {
        "ar": "طبقة سخامية سوداء (فوماجين)",
        "fr": "Dépôt fuligineux noir (fumagine)",
        "en": "Black sooty coating",
    },
    "mosaic": {
        "ar": "تبرقش فيروسي (موزاييك)",
        "fr": "Mosaïque virale",
        "en": "Viral mosaic pattern",
    },
    "streaks": {
        "ar": "خطوط نخرية",
        "fr": "Stries nécrotiques",
        "en": "Necrotic streaks",
    },
    "healthy": {
        "ar": "أنسجة سليمة",
        "fr": "Tissus sains",
        "en": "Healthy tissue",
    },
}


def _localize_term(term: str, lang: str) -> str:
    cleaned = term.strip()
    key = cleaned.lower()
    if key in _SIGN_TRANSLATIONS:
        return _SIGN_TRANSLATIONS[key].get(lang, cleaned)
    for k, v in _SIGN_TRANSLATIONS.items():
        if k in key and lang in v:
            return v[lang]
    return cleaned


def _to_str_list(val: Any, limit: int = 8) -> list[str]:
    if not isinstance(val, list):
        return []
    return [str(x).strip() for x in val if str(x).strip()][:limit]


def _parse_candidates(val: Any) -> list[dict[str, str]]:
    if not isinstance(val, list):
        return []
    out: list[dict[str, str]] = []
    for item in val[:3]:
        if not isinstance(item, dict):
            continue
        did = str(item.get("disease_id", "")).strip()
        name = str(item.get("display_name", "")).strip()
        lik = str(item.get("likelihood", "medium")).strip().lower()
        if lik not in ("high", "medium", "low"):
            lik = "medium"
        signs = str(item.get("matching_signs", "")).strip()
        if did or name:
            out.append({
                "disease_id": did or "unknown",
                "display_name": name or did,
                "likelihood": lik,
                "matching_signs": signs,
            })
    return out


def _parse_diagnose_json(raw_text: str, lang_eff: str, crop_hint: Optional[str] = None) -> dict[str, Any]:
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*)", text, re.DOTALL)
    if fence:
        text = fence.group(1).rstrip("`").strip()
    else:
        start = text.find("{")
        if start != -1:
            text = text[start:]

    data = None
    try:
        data = json.loads(text)
    except Exception:
        # 1. Attempt quote closure & bracket balancing for truncated JSON
        quotes = len(re.findall(r'(?<!\\)"', text))
        repaired = text + ('"' if quotes % 2 != 0 else '')
        open_curly = repaired.count('{') - repaired.count('}')
        open_square = repaired.count('[') - repaired.count(']')
        repaired += (']' * max(0, open_square)) + ('}' * max(0, open_curly))
        try:
            data = json.loads(repaired)
        except Exception:
            # 2. Fallback: trim to last comma and balance
            last_comma = text.rfind(',')
            if last_comma != -1:
                sub = text[:last_comma]
                open_c = sub.count('{') - sub.count('}')
                open_s = sub.count('[') - sub.count(']')
                sub += (']' * max(0, open_s)) + ('}' * max(0, open_c))
                try:
                    data = json.loads(sub)
                except Exception:
                    data = None

    if not isinstance(data, dict):
        # Graceful fallback: never crash with 422 if VLM generated irregular text
        return {
            "is_plant": True,
            "crop": None,
            "likely_disease": None,
            "confidence": 0.5,
            "visible_signs": [text[:120]] if text else [],
            "candidates": [],
            "diagnosis_status": "uncertain",
            "symptoms": [],
            "cure": {"organic": [], "chemical": [], "prevention": []},
            "needs_better_photo": True,
            "disclaimer": DIAGNOSE_DISCLAIMER.get(lang_eff, DIAGNOSE_DISCLAIMER["en"]),
        }

    is_plant = bool(data.get("is_plant", False))
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    needs_better_photo = bool(data.get("needs_better_photo", False))
    crop_raw = data.get("crop")
    crop = str(crop_raw).strip() if crop_raw not in (None, "", "null") else None
    disease_raw = data.get("likely_disease")
    likely_disease = str(disease_raw).strip() if disease_raw not in (None, "", "null", "unknown") else None
    visible_signs = _to_str_list(data.get("visible_signs"))
    raw_symptoms = _to_str_list(data.get("symptoms"))
    candidates = _parse_candidates(data.get("candidates"))
    raw_status = str(data.get("diagnosis_status", "")).strip().lower()

    if not is_plant:
        likely_disease = None
        confidence = 0.0
        symptoms: list[str] = []
        visible_signs = []
        candidates = []
        cure = {"organic": [], "chemical": [], "prevention": []}
        needs_better_photo = False
        diagnosis_status = "not_plant"
    else:
        # Detect physical damage or disease tokens across all visual outputs
        all_sign_text = " ".join(visible_signs + raw_symptoms).lower()
        has_damage_signs = _has_keyword_boundary(all_sign_text, _DAMAGE_KEYWORDS)
        has_hole_signs = _has_keyword_boundary(all_sign_text, _HOLE_DAMAGE_KEYWORDS)

        # If abnormal signs are present, purge contradictory 'healthy' labels
        if has_damage_signs:
            visible_signs = [s for s in visible_signs if s.strip().lower() not in ("healthy", "sain", "سليم", "نبات سليم")]
            raw_symptoms = [s for s in raw_symptoms if s.strip().lower() not in ("healthy", "sain", "سليم", "نبات سليم")]
            if raw_status == "healthy":
                raw_status = "uncertain"

        # Localize visible_signs and symptoms to user language, and deduplicate
        visible_signs = [_localize_term(s, lang_eff) for s in visible_signs]
        seen: set[str] = set()
        deduped: list[str] = []
        for s in visible_signs:
            key = s.strip().lower()
            if key and key not in seen:
                seen.add(key)
                deduped.append(s)
        visible_signs = deduped
        symptoms = [_localize_term(s, lang_eff) for s in raw_symptoms] or visible_signs

        # Synthesize leaf-chewing / pest candidate if holes or chewed edges were observed
        if has_hole_signs and not candidates:
            c_name = (
                "تآكل أو ثقوب ناتجة عن حشرات/يرقات قارضة (أو مرض التثقب)" if lang_eff == "ar" else (
                    "Dégâts d'insectes défoliateurs ou criblure" if lang_eff == "fr" else
                    "Leaf chewing pest damage or shot-hole disease"
                )
            )
            c_match = (
                "ثقوب وتآكل غير منتظم في نسيج الورقة" if lang_eff == "ar" else (
                    "Trous et perforations visibles sur le limbe" if lang_eff == "fr" else
                    "Holes and chewing damage on leaf blade"
                )
            )
            candidates = [{
                "disease_id": "leaf_chewing_pest",
                "display_name": c_name,
                "likelihood": "medium",
                "matching_signs": c_match,
            }]
            if not likely_disease or likely_disease.lower() in ("healthy", "sain", "سليم", "unknown"):
                likely_disease = c_name

        # Compare observed signs against dataset disease markers before falling back
        if has_damage_signs and not candidates:
            from agrillm.inference.disease_catalog import match_diseases_by_markers

            combined_signs = f"{all_sign_text} {' '.join(visible_signs)}"
            marker_matches = match_diseases_by_markers(
                combined_signs,
                crop=crop or crop_hint,
                lang=lang_eff,
                top_k=2,
            )
            if marker_matches:
                candidates = marker_matches
                if not likely_disease or likely_disease.lower() in ("healthy", "sain", "سليم", "unknown", "none", ""):
                    if len(marker_matches) >= 2:
                        sep = " أو " if lang_eff == "ar" else (" ou " if lang_eff == "fr" else " or ")
                        likely_disease = f"{marker_matches[0]['display_name']}{sep}{marker_matches[1]['display_name']}"
                    else:
                        likely_disease = marker_matches[0]["display_name"]

        # Synthesize a generic damage candidate only when no catalog markers matched
        if has_damage_signs and not candidates:
            # Collect the localized damage tokens for the matching_signs field
            damage_tokens = [s for s in visible_signs
                             if s.strip().lower() not in ("ورقة نباتية", "أوراق النبات",
                                                          "plant leaf", "plant leaves",
                                                          "feuille de plante", "feuilles de la plante",
                                                          "أنسجة سليمة", "healthy tissue", "tissus sains")]
            g_name = (
                "إصابة أو ضرر مرئي غير محدد — يُنصح باستشارة مهندس فلاحي" if lang_eff == "ar" else (
                    "Dommage ou infection visible non identifié — consultez un agronome" if lang_eff == "fr" else
                    "Visible damage or infection — consult an agricultural expert"
                )
            )
            g_match = " ، ".join(damage_tokens[:4]) if damage_tokens else ""
            candidates = [{
                "disease_id": "unidentified_damage",
                "display_name": g_name,
                "likelihood": "medium",
                "matching_signs": g_match,
            }]
            if not likely_disease or likely_disease.lower() in ("healthy", "sain", "سليم", "unknown", "none", ""):
                likely_disease = g_name

        top_is_unknown = bool(candidates and candidates[0]["disease_id"].lower() == "unknown")

        # -------------------------------------------------------------------
        # KEY RULE: If the system read and described damage signs from the
        # photo, the photo WAS clear enough — never say "photo unclear".
        # Only flag needs_better_photo when NO damage signs were detected AND
        # confidence is very low.
        # -------------------------------------------------------------------
        if has_damage_signs:
            needs_better_photo = False
        elif confidence < 0.5:
            needs_better_photo = True

        # Determine if we have actionable findings (real signs + real candidates)
        has_actionable_diagnosis = bool(
            has_damage_signs
            and candidates
            and not top_is_unknown
        )

        if has_actionable_diagnosis:
            # We found real damage + matched candidate — show the diagnosis
            diagnosis_status = "preliminary"
            needs_better_photo = False
            if likely_disease and likely_disease.lower() not in ("healthy", "sain", "سليم", "unknown", "none", ""):
                pass  # keep likely_disease as is
            else:
                likely_disease = candidates[0]["display_name"]
        elif needs_better_photo or top_is_unknown:
            diagnosis_status = "uncertain"
            if top_is_unknown or confidence < 0.45:
                likely_disease = None
        elif raw_status == "uncertain" and not has_damage_signs:
            diagnosis_status = "uncertain"
            likely_disease = None
        elif raw_status == "healthy" and not has_damage_signs and not candidates:
            diagnosis_status = "healthy"
            likely_disease = None
        elif likely_disease and likely_disease.lower() not in ("healthy", "sain", "سليم", "unknown", "none"):
            diagnosis_status = "preliminary"
            if not candidates:
                candidates = [{
                    "disease_id": "diagnosed_condition",
                    "display_name": likely_disease,
                    "likelihood": "high" if confidence >= 0.7 else "medium",
                    "matching_signs": symptoms[0] if symptoms else "",
                }]
        elif candidates:
            diagnosis_status = "preliminary"
            if not likely_disease or likely_disease.lower() in ("healthy", "sain", "سليم", "unknown"):
                likely_disease = candidates[0]["display_name"]
        elif not has_damage_signs:
            diagnosis_status = "healthy" if raw_status == "healthy" else "uncertain"
            likely_disease = None
        else:
            # Has damage signs but no specific candidate matched
            diagnosis_status = "uncertain"
            likely_disease = None

        cure_raw = data.get("cure") if isinstance(data.get("cure"), dict) else {}
        cure_org = _to_str_list(cure_raw.get("organic"))
        cure_chem = _to_str_list(cure_raw.get("chemical"))
        cure_prev = _to_str_list(cure_raw.get("prevention"))

        # Ground pest cures if leaf chewing / holes are identified but cure list was empty
        if has_hole_signs and not cure_org:
            cure_org = [
                "فحص الجوانب السفلية للأوراق والسيقان يدوياً لإزالة اليرقات أو الحشرات القارضة",
                "الرش بمستخلص زيت النيم الطبيعي أو صابون البوتاسيوم الزراعي عند الغروب",
                "استخدام مستحضر بكتيريا باسيلوس ثورينجينسيس (Bt) المتخصصة لمكافحة يرقات الفراشات والديدان",
            ] if lang_eff == "ar" else (
                [
                    "Inspecter le revers des feuilles pour éliminer manuellement chenilles et larves",
                    "Pulvériser de l'huile de neem ou du savon noir horticole en soirée",
                    "Appliquer du Bacillus thuringiensis (Bt) spécifique contre les chenilles défoliatrices",
                ] if lang_eff == "fr" else [
                    "Handpick caterpillars or beetles from leaf undersides and stems",
                    "Spray neem oil or horticultural potassium soap in early evening",
                    "Apply Bacillus thuringiensis (Bt) targeted specifically against leaf-eating caterpillars",
                ]
            )
        if has_hole_signs and not cure_prev:
            cure_prev = [
                "إزالة الأعشاب الضارة وبقايا المحاصيل المصابة المحيطة بالمزرعة",
                "تركيب مصائد لاصقة أو فرمونية لمراقبة تعداد الحشرات البالغة في وقت مبكر",
            ] if lang_eff == "ar" else (
                [
                    "Nettoyer les adventices et résidus de récoltes infestés autour des parcelles",
                    "Installer des pièges collants ou à phéromones pour surveiller les ravageurs adultes",
                ] if lang_eff == "fr" else [
                    "Remove weeds and infested crop residues around planting beds",
                    "Install sticky or pheromone traps to monitor adult flying insects early",
                ]
            )

        # Ground cures per matched disease (or advise consulting an agricultural engineer if no cure)
        if diagnosis_status == "preliminary" and candidates:
            from agrillm.inference.disease_catalog import get_disease_cures

            real_cands = [c for c in candidates if c.get("disease_id") not in ("unidentified_damage", "unknown")]
            if real_cands and (not cure_org and not cure_chem and not cure_prev or len(real_cands) > 1):
                multi = len(real_cands) > 1
                for cand in real_cands:
                    c_cures = get_disease_cures(
                        cand["disease_id"],
                        lang=lang_eff,
                        display_name=cand["display_name"] if multi else None,
                    )
                    for item in c_cures["organic"]:
                        if item not in cure_org:
                            cure_org.append(item)
                    for item in c_cures["chemical"]:
                        if item not in cure_chem:
                            cure_chem.append(item)
                    for item in c_cures["prevention"]:
                        if item not in cure_prev:
                            cure_prev.append(item)
            elif not real_cands and not cure_org:
                cure_org.append(
                    "لا يوجد علاج محدد لعدم تطابق العلامات مع مرض معروف — يُنصح باستشارة مهندس فلاحي."
                    if lang_eff == "ar"
                    else (
                        "Aucun traitement spécifique identifié — consultez un ingénieur agronome."
                        if lang_eff == "fr"
                        else "No specific cure matched — consult an agricultural engineer."
                    )
                )

        cure = {
            "organic": cure_org,
            "chemical": [] if diagnosis_status != "preliminary" else cure_chem,
            "prevention": cure_prev,
        }

    return {
        "is_plant": is_plant,
        "crop": crop,
        "likely_disease": likely_disease,
        "confidence": round(confidence, 3),
        "visible_signs": visible_signs,
        "candidates": candidates,
        "diagnosis_status": diagnosis_status,
        "symptoms": symptoms,
        "cure": cure,
        "needs_better_photo": needs_better_photo,
        "disclaimer": DIAGNOSE_DISCLAIMER.get(lang_eff, DIAGNOSE_DISCLAIMER["en"]),
    }


def detect_lang(text: str) -> str:
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    if arabic > max(3, len(text) * 0.2):
        return "ar"
    fr_hits = sum(1 for w in (" le ", " la ", " les ", " des ", " en ", " pour ", " comment ", "é", "è", "à") if w in f" {text.lower()} ")
    return "fr" if fr_hits >= 2 else "en"


_AGRI_ANCHORS = [
    "agriculture farming crops irrigation soil fertilizer pesticide harvest plant disease livestock",
    "الفلاحة الزراعة المحاصيل الري التربة الأسمدة المبيدات الحصاد أمراض النباتات الطماطم الزيتون القمح",
    "أسعار السوق الفلاحي الطقس الفلاحي منصة AgriConnect بيع شراء منتج فلاحي",
    "agriculture cultures irrigation sol engrais maladies des plantes météo agricole prix marché",
    "hello hi good morning thank you مرحبا السلام عليكم أهلا شكرا bonjour merci",
]

_OFFTOPIC_ANCHORS = [
    "football soccer basketball sports Barcelona Real Madrid Champions League World Cup match goal",
    "كرة القدم الرياضة برشلونة ريال مدريد دوري أبطال أوروبا كأس العالم مباراة أهداف لقب بطولة",
    "movies cinema actors music songs video games anime television series",
    "أفلام سينما ممثلين أغاني موسيقى ألعاب فيديو مسلسلات",
    "politics elections president war parliament history coding programming software python javascript",
    "السياسة الانتخابات رئيس حرب تاريخ برمجة حاسوب كود",
]


class Retriever:
    def __init__(self, rag_dir: str | Path, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        rag_dir = Path(rag_dir)
        self.emb = np.load(rag_dir / "embeddings.npy")
        import json

        with open(rag_dir / "meta.jsonl", encoding="utf-8") as f:
            self.meta = [json.loads(l) for l in f if l.strip()]
        self.model = SentenceTransformer(EMBED_MODEL, device=device)
        self._agri_emb: Optional[np.ndarray] = None
        self._offtopic_emb: Optional[np.ndarray] = None

    def search(self, query: str, k: int = 4, min_score: float = 0.82) -> list[dict]:
        q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [
            {**self.meta[i], "score": float(scores[i])}
            for i in top
            if scores[i] >= min_score
        ]

    def is_off_topic(self, query: str, hits: list[dict], trusted_context: bool = False) -> bool:
        if trusted_context:
            return False
        if hits and hits[0]["score"] >= 0.85:
            return False
        if self._agri_emb is None or self._offtopic_emb is None:
            self._agri_emb = self.model.encode(
                ["passage: " + t for t in _AGRI_ANCHORS], normalize_embeddings=True
            )
            self._offtopic_emb = self.model.encode(
                ["passage: " + t for t in _OFFTOPIC_ANCHORS], normalize_embeddings=True
            )
        q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        agri_max = float(np.max(self._agri_emb @ q))
        offtopic_max = float(np.max(self._offtopic_emb @ q))
        return offtopic_max > agri_max + 0.025


class GGUFGenerator:
    def __init__(
        self,
        gguf_path: str | Path,
        retriever: Optional[Retriever] = None,
        n_gpu_layers: int = 15,
        mmproj_path: Optional[str | Path] = None,
    ):
        from llama_cpp import Llama
        from llama_cpp import llama_chat_format as cf

        chat_handler = None
        if mmproj_path and Path(mmproj_path).exists():
            handler_cls = getattr(cf, "Gemma3ChatHandler", None) or getattr(cf, "MTMDChatHandler", None)
            if handler_cls is not None:
                chat_handler = handler_cls(clip_model_path=str(mmproj_path), verbose=False)

        n_ctx = int(os.environ.get("AGRILLM_CTX_SIZE", "3584"))
        n_threads = int(os.environ.get("AGRILLM_THREADS", "6"))
        llama_kwargs: dict[str, Any] = dict(
            model_path=str(gguf_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            verbose=False,
        )
        if chat_handler is not None:
            llama_kwargs["chat_handler"] = chat_handler

        self.llm = Llama(**llama_kwargs)
        self.retriever = retriever
        from agrillm.inference.vision_classifier import VisionClassifier
        self.classifier = VisionClassifier.load_if_exists()
        self.vision_enabled = (chat_handler is not None) or (self.classifier is not None)
        self._lock = threading.Lock()

    def _messages(self, prompt: str, lang: str, hits: list[dict]) -> list[dict]:
        return _build_chat_messages(prompt, lang, hits)

    def generate(
        self,
        prompt: str,
        lang: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.05,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        if lang is not None and lang not in VALID_LANGS:
            raise ValueError(f"lang must be one of {VALID_LANGS} or None, got {lang!r}")
        lang_eff = "ar" if lang == "tn" else (lang or detect_lang(prompt))

        hits = self.retriever.search(prompt, k=2) if self.retriever else []
        if self.retriever and self.retriever.is_off_topic(prompt, hits):
            return {
                "text": OFFTOPIC_REFUSAL.get(lang_eff, OFFTOPIC_REFUSAL["en"]),
                "prompt_tokens": 0,
                "new_tokens": 0,
                "stopped_by_eos": True,
                "sources": [],
            }
        msgs = self._messages(prompt, lang_eff, hits)

        with self._lock:
            response = self.llm.create_chat_completion(
                messages=msgs,
                max_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else 0.0,
                top_p=top_p or 0.9,
                repeat_penalty=repetition_penalty,
                seed=seed,
            )
        choice = response["choices"][0]["message"]
        usage = response.get("usage", {})
        return {
            "text": choice.get("content", "").strip(),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "new_tokens": usage.get("completion_tokens", 0),
            "stopped_by_eos": response["choices"][0].get("finish_reason") == "stop",
            "sources": [
                {"doc_id": h["doc_id"], "title": h["title"], "source": h["source"], "score": round(h["score"], 3)}
                for h in hits
            ],
        }

    def diagnose(
        self,
        image_base64: str,
        mime_type: str = "image/jpeg",
        crop: Optional[str] = None,
        lang: Optional[str] = None,
        max_new_tokens: int = 380,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        if lang is not None and lang not in VALID_LANGS:
            raise ValueError(f"lang must be one of {VALID_LANGS} or None, got {lang!r}")
        if not self.vision_enabled:
            raise RuntimeError(
                "Vision projector (mmproj) not loaded. Set AGRILLM_MMPROJ_PATH or place checkpoints/mmproj-*.gguf."
            )
        lang_eff = "ar" if lang == "tn" else (lang or "ar")

        # Fast-path: Sub-second dedicated vision classifier (<150ms)
        if getattr(self, "classifier", None) is not None:
            try:
                import io
                from PIL import Image

                img_bytes = base64.b64decode(image_base64)
                pil_img = Image.open(io.BytesIO(img_bytes))
                preds = self.classifier.predict(pil_img, crop=crop, top_k=3)
                status, candidates, likely_disease, conf = self.classifier.format_candidates(preds, lang=lang_eff)
                if status in ("healthy", "preliminary") or not getattr(self.llm, "chat_handler", None):
                    cures = {"organic": [], "chemical": [], "prevention": []}
                    if likely_disease and self.retriever:
                        hits = self.retriever.search(f"{crop or ''} {likely_disease}", k=2)
                        for h in hits:
                            txt = h.get("text", "")
                            if any(k in txt for k in ("مكافحة", "علاج", "رش", "وقاية", "traitement", "lutte")):
                                cures["organic"].append(txt[:180])
                    return {
                        "is_plant": True,
                        "crop": crop,
                        "likely_disease": likely_disease,
                        "confidence": round(conf, 3),
                        "visible_signs": [f"تطابق سمات {likely_disease}"] if likely_disease else [],
                        "candidates": candidates,
                        "diagnosis_status": status,
                        "symptoms": [f"أعراض {likely_disease}"] if likely_disease else [],
                        "cure": cures,
                        "needs_better_photo": False,
                        "disclaimer": DIAGNOSE_DISCLAIMER.get(lang_eff, DIAGNOSE_DISCLAIMER["en"]),
                    }
            except Exception:
                pass  # Fall through to VLM

        from agrillm.inference.disease_catalog import format_catalog_for_prompt
        catalog_text = format_catalog_for_prompt(crop, lang_eff)
        sys_prompt = f"{DIAGNOSE_SYSTEM.get(lang_eff, DIAGNOSE_SYSTEM['en'])}\n\nAllowed disease catalog:\n{catalog_text}"
        user_text = DIAGNOSE_USER_PROMPT.get(lang_eff, DIAGNOSE_USER_PROMPT["en"])
        if crop:
            user_text = f"Crop selected by farmer: {crop.strip()}. {user_text}"

        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
                    },
                ],
            },
        ]

        with self._lock:
            response = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=temperature,
                response_format={"type": "json_object", "schema": DIAGNOSE_JSON_SCHEMA},
            )
        raw = response["choices"][0]["message"].get("content", "")
        return _parse_diagnose_json(raw, lang_eff, crop_hint=crop)


class LLMGenerator:
    def __init__(self, model, tokenizer, retriever: Optional[Retriever] = None):
        self.model = model.eval()
        self.tok = tokenizer
        self.retriever = retriever
        from agrillm.inference.vision_classifier import VisionClassifier
        self.classifier = VisionClassifier.load_if_exists()
        self.vision_enabled = self.classifier is not None

    @classmethod
    def load(
        cls,
        adapter_dir: Optional[str] = None,
        base_model: Optional[str] = None,
        rag_dir: Optional[str] = None,
    ) -> Any:
        import os
        import glob

        # 1. Check for GGUF model first (optimal for CPU & 2GB VRAM)
        gguf_path = os.environ.get("AGRILLM_GGUF_PATH")
        if not gguf_path:
            raw_candidates = (
                glob.glob("checkpoints/*.gguf")
                + glob.glob("checkpoints/*/*.gguf")
                + glob.glob("checkpoints/*/*/*.gguf")
            )
            candidates = [f for f in raw_candidates if "mmproj" not in os.path.basename(f)]
            if candidates:
                gguf_path = candidates[0]

        if gguf_path and Path(gguf_path).exists():
            mmproj_path = os.environ.get("AGRILLM_MMPROJ_PATH")
            if not mmproj_path:
                mmproj_candidates = (
                    glob.glob("checkpoints/mmproj-*.gguf")
                    + glob.glob("checkpoints/*/mmproj-*.gguf")
                )
                if mmproj_candidates:
                    mmproj_path = mmproj_candidates[0]
            print(f"Loading high-performance GGUF model from {gguf_path}...")
            if mmproj_path and Path(mmproj_path).exists():
                print(f"Loading vision projector (mmproj) from {mmproj_path}...")
            retriever = None
            if rag_dir and (Path(rag_dir) / "embeddings.npy").exists():
                retriever = Retriever(rag_dir, device="cpu")
            gpu_layers = int(os.environ.get("AGRILLM_GPU_LAYERS", "12"))
            return GGUFGenerator(gguf_path, retriever=retriever, n_gpu_layers=gpu_layers, mmproj_path=mmproj_path)

        # 2. Fall back to PyTorch/PEFT
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if base_model is None and adapter_dir:
            cfg_file = Path(adapter_dir) / "adapter_config.json"
            if cfg_file.exists():
                import json
                try:
                    with open(cfg_file) as f:
                        base_model = json.load(f).get("base_model_name_or_path")
                except Exception:
                    pass
            if not base_model and (Path(adapter_dir) / "base_model.txt").exists():
                base_model = (Path(adapter_dir) / "base_model.txt").read_text(encoding="utf-8").strip()
        base_model = base_model or DEFAULT_BASE

        tok_source = adapter_dir if adapter_dir and (Path(adapter_dir) / "tokenizer_config.json").exists() else base_model
        tok = AutoTokenizer.from_pretrained(tok_source)
        if torch.cuda.is_available():
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                base_model, quantization_config=bnb, device_map={"": 0}
            )
        else:  # CPU: use a small model (e.g. gemma-3-1b-it) or the merged/GGUF route
            model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)

        if adapter_dir and Path(adapter_dir).exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_dir)

        retriever = None
        if rag_dir and (Path(rag_dir) / "embeddings.npy").exists():
            retriever = Retriever(rag_dir, device="cpu")
        return cls(model, tok, retriever)

    def _messages(self, prompt: str, lang: str, hits: list[dict]) -> list[dict]:
        return _build_chat_messages(prompt, lang, hits)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        lang: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.05,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        if lang is not None and lang not in VALID_LANGS:
            raise ValueError(f"lang must be one of {VALID_LANGS} or None, got {lang!r}")
        lang_eff = "ar" if lang == "tn" else (lang or detect_lang(prompt))

        hits = self.retriever.search(prompt, k=2) if self.retriever else []
        if self.retriever and self.retriever.is_off_topic(prompt, hits):
            return {
                "text": OFFTOPIC_REFUSAL.get(lang_eff, OFFTOPIC_REFUSAL["en"]),
                "prompt_tokens": 0,
                "new_tokens": 0,
                "stopped_by_eos": True,
                "sources": [],
            }
        msgs = self._messages(prompt, lang_eff, hits)
        try:
            ids = self.tok.apply_chat_template(
                msgs, add_generation_prompt=True, return_tensors="pt"
            )
        except TypeError:
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        ids = ids.to(self.model.device)

        if seed is not None:
            torch.manual_seed(seed)
        do_sample = temperature is not None and temperature > 0
        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
            do_sample=do_sample,
        )
        if do_sample:
            gen_kwargs.update(temperature=temperature, top_p=top_p or 1.0, top_k=top_k or 0)

        out = self.model.generate(ids, **gen_kwargs)
        new = out[0, ids.shape[1]:]
        stopped = bool((new == self.tok.eos_token_id).any().item()) if len(new) else False
        return {
            "text": self.tok.decode(new, skip_special_tokens=True).strip(),
            "prompt_tokens": int(ids.shape[1]),
            "new_tokens": int(len(new)),
            "stopped_by_eos": stopped,
            "sources": [
                {"doc_id": h["doc_id"], "title": h["title"], "source": h["source"], "score": round(h["score"], 3)}
                for h in hits
            ],
        }

    def diagnose(
        self,
        image_base64: str,
        mime_type: str = "image/jpeg",
        crop: Optional[str] = None,
        lang: Optional[str] = None,
        max_new_tokens: int = 380,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        if not self.vision_enabled or self.classifier is None:
            raise RuntimeError("Vision classifier not loaded for LLMGenerator.")
        lang_eff = "ar" if lang == "tn" else (lang or "ar")
        import io
        from PIL import Image

        img_bytes = base64.b64decode(image_base64)
        pil_img = Image.open(io.BytesIO(img_bytes))
        preds = self.classifier.predict(pil_img, crop=crop, top_k=3)
        status, candidates, likely_disease, conf = self.classifier.format_candidates(preds, lang=lang_eff)
        cures = {"organic": [], "chemical": [], "prevention": []}
        if likely_disease and self.retriever:
            hits = self.retriever.search(f"{crop or ''} {likely_disease}", k=2)
            for h in hits:
                txt = h.get("text", "")
                if any(k in txt for k in ("مكافحة", "علاج", "رش", "وقاية", "traitement", "lutte")):
                    cures["organic"].append(txt[:180])
        return {
            "is_plant": True,
            "crop": crop,
            "likely_disease": likely_disease,
            "confidence": round(conf, 3),
            "visible_signs": [f"تطابق سمات {likely_disease}"] if likely_disease else [],
            "candidates": candidates,
            "diagnosis_status": status,
            "symptoms": [f"أعراض {likely_disease}"] if likely_disease else [],
            "cure": cures,
            "needs_better_photo": False,
            "disclaimer": DIAGNOSE_DISCLAIMER.get(lang_eff, DIAGNOSE_DISCLAIMER["en"]),
        }
