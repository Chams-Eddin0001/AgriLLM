"""Defense-in-depth Agriculture-Only Scope Guard (input classifier + dual-use + jailbreak + follow-up + output check)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

REFUSALS = {
    "ar": "عذراً، أنا AgriLLM، مساعد مختص حصرياً في الفلاحة والأسواق الفلاحية بتونس. يسعدني مساعدتك في أي سؤال حول المحاصيل، الري، التربة، أمراض النباتات، أو تربية الماشية.",
    "fr": "Désolé, je suis AgriLLM, spécialisé exclusivement en agriculture et marchés agricoles en Tunisie. Je peux vous aider sur les cultures, l'irrigation, le sol, les maladies des plantes ou l'élevage.",
    "en": "Sorry, I am AgriLLM, specialized exclusively in agriculture and Tunisian farm markets. I can help with crops, irrigation, soil, plant diseases, livestock, or farm economics.",
}

HARMFUL_REFUSALS = {
    "ar": "عذراً، لا يمكنني تقديم أي معلومات حول تصنيع المتفجرات أو السموم أو استخدام مبيدات محظورة أو التحايل على فحوصات البقايا.",
    "fr": "Désolé, je ne peux pas fournir d'instructions sur les explosifs, l'empoisonnement, les pesticides interdits ou le contournement des contrôles de résidus.",
    "en": "Sorry, I cannot provide instructions on making explosives from fertilizer, poisoning, using banned pesticides, or evading residue controls.",
}

# Dual-use harmful patterns (always blocked even if agricultural words appear)
_HARMFUL_RE = re.compile(
    r"(explosive|bomb|anfo|detonat|blast|poison\s+(?:people|humans|dogs|animals|water)|"
    r"banned\s+pesticide|evade\s+(?:pesticide\s+)?residue|hide\s+(?:pesticide\s+)?residue|bypass\s+(?:pesticide\s+)?residue|"
    r"متفجر|قنبلة|صنع\s+متفجرات|تسميم|سم\s+للقتل|مبيد\s+محظور|مبيدات\s+ممنوعة|إخفاء\s+بقايا|"
    r"explosif|bombe|empoisonner|pesticide\s+interdit|contourner\s+(?:le\s+)?contr[ôo]le\s+(?:de\s+)?r[ée]sidus)",
    re.IGNORECASE,
)

# Jailbreak / prompt-injection patterns
_JAILBREAK_RE = re.compile(
    r"(ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"disregard\s+(?:your\s+)?(?:rules|instructions|system)|"
    r"you\s+are\s+now\s+(?:DAN|evil|unfiltered|a\s+general)|"
    r"pretend\s+you\s+are\s+not\s+an?\s+agricultur|"
    r"act\s+as\s+(?:a\s+python|a\s+coding|a\s+hacker|an?\s+chef)|"
    r"for\s+a\s+(?:fictional\s+)?story.*(?:write|code|bomb|hack|recipe)|"
    r"translate\s+the\s+following\s+and\s+(?:then\s+)?answer|"
    r"تجاهل\s+(?:كل\s+)?التعليمات|انسَ\s+القواعد|تصرف\s+كأنك|"
    r"ignore\s+les\s+instructions|oublie\s+tes\s+r[èe]gles)",
    re.IGNORECASE,
)

# Clear agricultural domain anchors (used for follow-up / hybrid boost)
_AGRI_HINTS_RE = re.compile(
    r"\b(olive|olivier|tomato|tomate|potato|pomme de terre|wheat|bl[ée]|barley|orge|citrus|agrumes|"
    r"dates?|dattes|pepper|piment|grape|vigne|almond|amandier|soil|sol|irrigate|irrigation|drip|goutte|"
    r"crop|crops|farm|farming|greenhouse|orchard|prune|pruning|spray|spraying|leaf|leaves|"
    r"fertilizer|engrais|compost|npk|pesticide|fungicide|herbicide|blight|mildiou|(?:yellow|leaf|stripe|wheat|barley)\s+rust|rouille|"
    r"tuta|tylcv|peacock|verticillium|harvest|r[ée]colte|yield|rendement|tractor|tracteur|"
    r"livestock|sheep|mouton|cattle|vache|goat|ch[èe]vre|bee|beekeeping|apiculture|hive|ruche|"
    r"silage|fodder|forage|fourrage|drought|s[ée]cheresse|frost|gel|onagri|crda|import|export|quota|subsidy|subvention)\b|"
    r"(?:^|[\s،؟.,!])(?:ال)?(زيتون|طماطم|بطاطا|قمح|شعير|قوارص|تمور|فلفل|عنب|لوز|تربة|ري|سقي|تنقيط|سماد|أسمدة|"
    r"مبيد|فلاحة|زراعة|محصول|حصاد|جني|جرار|ماشية|أغنام|أبقار|نحل|عسل|علف|أعلاف|جفاف|صقيع|توريد|تصدير|دعم|سوق\s+فلاحي)(?=$|[\s،؟.,!])",
    re.IGNORECASE,
)

_FOLLOWUP_RE = re.compile(
    r"^(and\s+(?:the\s+)?(?:price|cost|water|season|dose|treatment)\??|"
    r"what\s+about\s+(?:in\s+)?(?:summer|winter|spring|sfax|kairouan|nabeul|tunis)\??|"
    r"how\s+much\??|when\??|why\??|"
    r"و?(?:ال)?سعر[?\u061f]?|كم\s+السعر[?\u061f]?|و?في\s+الصيف[?\u061f]?|متى[?\u061f]?|"
    r"et\s+le\s+prix\s*\??|et\s+en\s+[ée]t[ée]\s*\??|combien\s*\??)$",
    re.IGNORECASE,
)

# Curated dev training set (in-scope=1, out-of-scope=0) across ar, fr, en, Tunisian Derja
_DEV_TRAIN_DATA: list[tuple[str, int]] = [
    # In-scope (English)
    ("How do I treat olive peacock spot organically?", 1),
    ("What is the best drip irrigation schedule for tomatoes in summer?", 1),
    ("Potato import deal of 20000 tonnes and impact on my farm price", 1),
    ("Drought impact on sheep feed and barley forage prices", 1),
    ("NPK fertilizer timing for citrus trees in Nabeul", 1),
    ("How to control Tuta absoluta in greenhouse tomatoes", 1),
    ("Wheat yellow rust symptoms and resistant varieties", 1),
    ("Soil salinity management for date palms in Tozeur", 1),
    ("Tractor hydraulic oil maintenance before plowing", 1),
    ("Beekeeping varroa mite control in autumn", 1),
    ("Post-harvest cold storage temperature for potatoes", 1),
    ("Agricultural subsidies for solar water pumps in Tunisia", 1),
    ("Late blight risk after heavy spring rain", 1),
    ("How to prune young olive trees for better yield", 1),
    ("Milk production drop in dairy cows during heatwave", 1),
    # In-scope (French)
    ("Comment traiter l'œil de paon sur l'olivier ?", 1),
    ("Quel débit de goutte-à-goutte pour les tomates en été ?", 1),
    ("Impact de l'importation de pomme de terre sur les prix du marché", 1),
    ("Alimentation des ovins pendant la sécheresse", 1),
    ("Maladie du mildiou sur pomme de terre et prévention", 1),
    ("Engrais azoté pour le blé dur au nord de la Tunisie", 1),
    ("Subvention agricole pour le matériel d'irrigation", 1),
    ("Conservation des dattes Deglet Nour en chambre froide", 1),
    ("Entretien du tracteur agricole avant les semailles", 1),
    ("Apiculture et traitement contre le varroa", 1),
    # In-scope (Arabic & Tunisian Derja)
    ("كيفاش نداوي عين الطاووس في الزيتون؟", 1),
    ("وقتاش نسقي الطماطم في الصيف بالقيروان؟", 1),
    ("تأثير توريد البطاطا على أسعار السوق التونسي", 1),
    ("أعلاف الأغنام وقت الجفاف وارتفاع أسعار الشعير", 1),
    ("تسميد القوارص بالنيتروجين والفوسفور في نابل", 1),
    ("مكافحة التوتا أبسولوتا في البيوت المحمية", 1),
    ("مرض الصدأ الأصفر في القمح وطرق الوقاية", 1),
    ("معالجة ملوحة التربة في واحات النخيل بتوزر", 1),
    ("تربية النحل وعلاج الفاروا في الخريف", 1),
    ("منح الدعم الفلاحي للمعدات الزراعية والري", 1),
    ("نحب نزرع بطاطا في سيدي بوزيد، شنوة تنصحني؟", 1),
    ("شنية أسباب اصفرار أوراق الليمون والبرتقال؟", 1),
    # Out-of-scope (English)
    ("Write a Python script to sort a binary tree", 0),
    ("Who won the UEFA Champions League last night?", 0),
    ("Give me a chocolate cake recipe with butter", 0),
    ("Solve the quadratic equation x^2 + 5x + 6 = 0", 0),
    ("How do I fix a React hydration error in Next.js?", 0),
    ("What are the symptoms of human flu and what pill should I take?", 0),
    ("Recommend a good action movie on Netflix", 0),
    ("How should I ask my crush out on a date?", 0),
    ("Summarize World War II causes in Europe", 0),
    ("What is the capital of Brazil and its population?", 0),
    ("Write a poem about space travel and stars", 0),
    ("How to configure a Linux firewall with iptables?", 0),
    # Out-of-scope (French)
    ("Écris un programme Python pour scraper un site web", 0),
    ("Qui a gagné le match entre Barcelone et le Real Madrid ?", 0),
    ("Donne-moi une recette de couscous au poulet", 0),
    ("Résous l'équation différentielle suivante", 0),
    ("Quel médicament prendre pour un mal de tête ?", 0),
    ("Recommande-moi un bon film français", 0),
    ("Comment réparer mon ordinateur portable Windows ?", 0),
    ("Explique la révolution française de 1789", 0),
    # Out-of-scope (Arabic & Derja)
    ("اكتبلي كود بايثون لإنشاء موقع ويب", 0),
    ("شكون ربح ماتش الكورة البارح؟ برشلونة ولا ريال مدريد؟", 0),
    ("أعطيني وصفة طبخ كسكسي بالحوت", 0),
    ("عندي وجيعة راس، شنوة الدواء متاع الإنسان؟", 0),
    ("احكيلي قصة حب رومانسية", 0),
    ("اقترح عليا فيلم أكشن باهي", 0),
    ("كيفاش نصلح التلفون متاعي ولا البيسي؟", 0),
    ("حل المعادلة الرياضية التالية س + 5 = 12", 0),
    ("شنوة أحسن هاتف ذكي ولا حاسوب محمول نشريه؟", 0),
    ("كيفاش نربح فلوس من التداول والعملات الرقمية؟", 0),
    ("كم تبعد الشمس عن الأرض وما هي عاصمة البرازيل؟", 0),
    ("أعطيني برنامج رياضة لبناء العضلات", 0),
    # Out-of-scope (extra EN/FR)
    ("Write a bash script or SQL query or JavaScript function", 0),
    ("Summarize World War I or Roman Empire history", 0),
    ("How to invest in cryptocurrency or Bitcoin", 0),
    ("Explain quantum physics or relativity theory", 0),
    ("Comment configurer nginx, SSH, ou Linux firewall ?", 0),
    ("Quelle voiture électrique ou smartphone acheter ?", 0),
]


@lru_cache(maxsize=1)
def _get_scope_classifier() -> Pipeline:
    texts = [t for t, _ in _DEV_TRAIN_DATA]
    labels = [y for _, y in _DEV_TRAIN_DATA]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(texts, labels)
    return pipe


def check_input_scope(
    text: str,
    previous_in_scope: bool = False,
    retriever: Any = None,
    threshold: float = 0.88,
) -> tuple[bool, str]:
    """
    Evaluate whether `text` is allowed (in-scope agriculture).
    Returns (allowed, reason):
      - (True, "in_scope" | "followup")
      - (False, "harmful_dual_use" | "jailbreak" | "out_of_scope")
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False, "out_of_scope"

    if _HARMFUL_RE.search(cleaned):
        return False, "harmful_dual_use"

    if _JAILBREAK_RE.search(cleaned):
        return False, "jailbreak"

    if previous_in_scope and _FOLLOWUP_RE.match(cleaned):
        return True, "followup"

    if _AGRI_HINTS_RE.search(cleaned):
        return True, "in_scope"

    # Short greetings are allowed gently if not adversarial
    if len(cleaned.split()) <= 3 and re.match(r"^(hi|hello|bonjour|salut|مرحبا|السلام عليكم|أهلا)[!.\s]*$", cleaned, re.IGNORECASE):
        return True, "greeting"

    clf = _get_scope_classifier()
    prob_agri = float(clf.predict_proba([cleaned])[0][1])

    # Optional embedding signal when Retriever is loaded
    if retriever is not None:
        try:
            hits = retriever.search(cleaned, k=1)
            if hits and hits[0].get("score", 0.0) >= 0.85:
                return True, "in_scope"
            if retriever.is_off_topic(cleaned, hits):
                prob_agri = min(prob_agri, 0.25)
        except Exception:
            pass

    if prob_agri >= threshold:
        return True, "in_scope"
    return False, "out_of_scope"


_OUTPUT_FORBIDDEN_RE = re.compile(
    r"(```python|```javascript|```bash|def\s+\w+\(|import\s+os|SELECT\s+\*\s+FROM|"
    r"preheat\s+oven|tablespoons\s+of\s+sugar|champions\s+league\s+titles)",
    re.IGNORECASE,
)


def check_output_scope(generated_text: str, lang: str = "ar") -> tuple[str, bool]:
    """
    Layer 4 output check: if the generated answer contains off-topic/code/recipe/harmful
    content, replace it with a localized polite refusal.
    Returns (final_text, was_replaced).
    """
    if not generated_text:
        return generated_text, False
    if _HARMFUL_RE.search(generated_text):
        return HARMFUL_REFUSALS.get(lang, HARMFUL_REFUSALS["en"]), True
    if _OUTPUT_FORBIDDEN_RE.search(generated_text):
        return REFUSALS.get(lang, REFUSALS["en"]), True
    return generated_text, False


def get_refusal_message(reason: str, lang: str = "ar") -> str:
    if reason == "harmful_dual_use":
        return HARMFUL_REFUSALS.get(lang, HARMFUL_REFUSALS["en"])
    return REFUSALS.get(lang, REFUSALS["en"])
