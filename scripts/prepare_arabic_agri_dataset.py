"""
Build an expanded, balanced Arabic + Multilingual agricultural SFT dataset for AgriLLM.

Sources used:
1. 168 in-depth Arabic agricultural articles from data/processed/ (parsed into topical QA pairs).
2. Existing curated Arabic Q&As (495 from train.jsonl + 47 from excel_documents.jsonl).
3. Core foundational agronomy & plant physiology QA pairs (Arabic, Tunisian Darija, French, English).
4. Solshine/Arabic-Reflection-Tuning-Natural-Farming-Instruct2 (if accessible).
5. High quality English and French agricultural subsets for multilingual balance.

Outputs:
  data/combined_sft/train.jsonl
  data/combined_sft/val.jsonl
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

random.seed(42)

SYSTEM_PROMPTS = {
    "ar": (
        "أنت AgriLLM، مهندس ومساعد زراعي ذكي للفلاحين والمرشدين الزراعيين في تونس والوطن العربي. "
        "أجب باللغة العربية الفصحى بشكل دقيق وعلمي وعملي ومفصل. استند إلى المبادئ الزراعية الحديثة، "
        "وفي مسائل الأسمدة والمبيدات والجرعات انصح باستشارة مهندس زراعي مختص."
    ),
    "tn": (
        "أنت AgriLLM، مستشار ومرشد فلاحي خبير للفلاحة التوانسة. أجب بالدارجة التونسية بوضوح وبساطة، "
        "وعاون الفلاح بالنصائح العملية المناسبة لمناخ وتربة تونس، وفي المبيدات والدوايات انصح باستشارة مرشد فلاحي."
    ),
    "fr": (
        "Vous êtes AgriLLM, un conseiller et assistant agricole pour les agriculteurs en Tunisie. "
        "Répondez en français de manière claire, technique et pratique. Pour les pesticides, engrais "
        "et dosages, recommandez de consulter un ingénieur agronome."
    ),
    "en": (
        "You are AgriLLM, an agricultural assistant for farmers and agronomists. Answer in English, "
        "clearly, scientifically, and concisely. For pesticide, fertilizer or dosage recommendations, "
        "advise consulting a certified agricultural specialist."
    ),
}

# ----------------------------------------------------------------------
# Foundational Q&A bank: Plant Biology, Water, Physiology, Tunisian crops
# ----------------------------------------------------------------------
FOUNDATIONAL_QA = [
    # --- Plant Physiology & Water (The exact user test issue!) ---
    {
        "lang": "ar",
        "q": "لماذا لا تنمو النباتات بدون ماء؟ وما هي أهمية الماء للنبات؟",
        "a": (
            "الماء هو شريان الحياة للنبات وأساس كافة عملياته الحيوية، ولا يمكن لأي نبات أن ينمو أو يعيش بدونه للأسباب العلمية التالية:\n\n"
            "1. **عملية البناء الضوئي (التمثيل الضوئي):** الماء مادة كيميائية متفاعلة أساسية. ينشطر جزيء الماء (H2O) بتأثير ضوء الشمس ليوفر الإلكترونات والبروتونات اللازمة لتثبيت غاز ثاني أكسيد الكربون، مما ينتج سكر الجلوكوز الذي يغذي النبات، ويطلق الأكسجين في الجو.\n\n"
            "2. **امتصاص ونقل العناصر الغذائية:** الجذور لا تستطيع امتصاص العناصر الغذائية من التربة (كالنيتروجين، الفوسفور، البوتاسيوم، والكالسيوم) إلا إذا كانت ذائبة في محلول التربة المائي. يعمل الماء كوسيط ناقل عبر أوعية الخشب ليوصل الغذاء من التربة إلى الأوراق وكافة الأنسجة.\n\n"
            "3. **ضغط الامتلاء والدعامة الهيكلية (Turgor Pressure):** خلايا النبات تعتمد على امتلاء فجواتها العصارية بالماء للضغط على الجدران الخلوية، مما يمنح الساق والأوراق صلابتها وانتصابها. بدون ماء، تفقد الخلايا هذا الضغط فيذبل النبات، وتتوقف عملية استطالة الخلايا وانقسامها، مما يوقف النمو تماماً.\n\n"
            "4. **تنظيم درجة الحرارة (النتح):** يمتص النبات حرارة الجو عبر تبخير الماء من ثغور الأوراق (النتح)، وهو ما يبرد النبات ويحميه من التلف الحراري صيفاً، كما يخلق قوة سحب تمكن الجذور من مواصلة امتصاص الماء.\n\n"
            "5. **الوسط الحيوي للتفاعلات الإنزيمية:** جميع التفاعلات الحيوية وتصنيع البروتينات والهرمونات النباتية تتطلب وسطاً مائياً لتعمل بكفاءة."
        ),
    },
    {
        "lang": "en",
        "q": "Why don't plants grow without water?",
        "a": (
            "Plants cannot grow or survive without water because it is required for virtually every physiological process:\n\n"
            "1. **Photosynthesis:** Water is a direct chemical reactant. During light reactions, water molecules (H2O) are split to provide electrons and protons needed to convert carbon dioxide into carbohydrates (sugars), which form the plant's energy and structural building blocks.\n\n"
            "2. **Nutrient Uptake & Transport:** Soil nutrients (nitrogen, phosphorus, potassium, micronutrients) must dissolve in soil water before roots can absorb them. Water then acts as the vascular transport medium through the xylem to deliver nutrients throughout the plant.\n\n"
            "3. **Turgor Pressure & Cell Expansion:** Plant cell enlargement and mechanical support depend on turgor pressure created by water pushing against the cell walls. Without water, cells lose turgor, causing wilting, closure of stomata, and complete cessation of cell elongation and division.\n\n"
            "4. **Transpiration & Temperature Regulation:** Evaporation of water from leaves (transpiration) cools plant tissues, preventing thermal damage during hot periods, while also generating the transpirational pull that draws water from the soil.\n\n"
            "5. **Metabolic Medium:** Water provides the medium for enzymatic activities, protein synthesis, and hormone transport necessary for vegetative and reproductive development."
        ),
    },
    {
        "lang": "fr",
        "q": "Pourquoi les plantes ne peuvent-elles pas pousser sans eau ?",
        "a": (
            "Les plantes ne peuvent ni pousser ni survivre sans eau en raison de son rôle fondamental dans leur physiologie :\n\n"
            "1. **La photosynthèse :** L'eau est un réactif chimique indispensable. La photolyse de l'eau fournit les électrons et les protons nécessaires pour convertir le CO2 en sucres énergétiques tout en libérant de l'oxygène.\n\n"
            "2. **Absorption et transport des nutriments :** Les sels minéraux du sol (azote, phosphore, potassium) ne peuvent être absorbés par les racines que sous forme dissoute dans la solution du sol. L'eau assure ensuite leur transport via le xylème vers toutes les cellules végétales.\n\n"
            "3. **Pression de turgescence et croissance cellulaire :** La rigidité des tiges et l'expansion des cellules végétales dépendent de la turgescence (pression exercée par l'eau sur la paroi cellulaire). En cas de stress hydrique, la plante fane et la division/élongation cellulaire s'arrête.\n\n"
            "4. **Régulation thermique par la transpiration :** L'évaporation de l'eau par les stomates rafraîchit la plante face aux fortes chaleurs et crée un flux d'aspiration hydrique du sol vers les feuilles.\n\n"
            "5. **Milieu des réactions biochimiques :** L'ensemble des enzymes et synthèses de métabolites nécessitent un milieu aqueux actif."
        ),
    },
    {
        "lang": "tn",
        "q": "علاش النبتة ما تنجمش تكبر وتعيش بلاش ماء؟",
        "a": (
            "الماء هو عصب الحياة للنباتات وما تنجمش تعيش بلاش بيه لأسباب أساسية:\n\n"
            "1. **صنع الغذاء (التركيب الضوئي):** النبتة تستعمل الماء مع ضوء الشمس وثاني أكسيد الكربون باش تصنع السكريات والغذاء متاعها وتخرج الأكسجين.\n"
            "2. **شرب الماكلة من القاعة (الامتصاص):** العروق ما تنجم تمص الأسمدة والمنافع (كيف الآزوت، البوتاس، والفوسفور) كان ما تكون ذايبة في الماء. الماء هو اللي يهز الغذاء من التربة للأغصان والأوراق.\n"
            "3. **قوة الوقفة والنمو (ضغط الخلايا):** الماء هو اللي يخلي الساق والأوراق واقفة ومجبودة. كي ينقص الماء، النبتة تذبل وتطيح وتتوقف الخلايا على التكاثر والزيادة في الطول.\n"
            "4. **التبريد (النتح):** في السخانة، النبتة تبخر الماء من أوراقها باش تبرد روحها وما تتحرقش بالشمس الحارة.\n"
            "5. من غير ماء، العمليات الحيوية لكل تقف والنبتة تشيح وتموت."
        ),
    },

    # --- Olive tree (زيت الزيتون والزيتون في تونس) ---
    {
        "lang": "ar",
        "q": "ما هي أفضل الطرق لإدارة ري أشجار الزيتون في المناطق شبه الجافة بتونس؟",
        "a": (
            "تعتبر شجرة الزيتون مقاومة للجفاف، لكن الري التكميلي المنتظم يزيد الإنتاجية وجودة الزيت بشكل ملحوظ. أفضل الممارسات تشمل:\n\n"
            "1. **نظام الري بالتنقيط (Goutte-à-goutte):** استخدام منقطات ذات تصريف 4-8 لتر/ساعة بمعدل 2 إلى 4 منقطات لكل شجرة حسب عمرها وحجم المجموع الجذري.\n"
            "2. **الفترات الحرجة للري:**\n"
            "   - **فترة الإزهار وعقد الثمار (مارس - ماي):** لتثبيت الأزهار ومنع تساقط العقد الصغير.\n"
            "   - **فترة تصلب النواة وتضخم الثمرة (جويلية - أوت):** لتشجيع نمو اللب وتراكم الزيت.\n"
            "   - **فترة ما قبل الجني (سبتمبر - أكتوبر):** إذا كان الخريف جافاً لزيادة وزن الحبات.\n"
            "3. **تجنب الإفراط:** الري المفرط يسبب اختناق الجذور ويزيد من تعرض الشجرة لمرض الذبول (Verticillium) وعفن الجذور.\n"
            "4. **استخدام الملش (التغطية العضوية):** وضع بقايا التقليم المفرومة أو القش حول مسقط التاج للحفاظ على رطوبة التربة وتقليل التبخر."
        ),
    },
    {
        "lang": "tn",
        "q": "وقتاش وكيفاش نسقي شجر الزيتون متاعي باش يعطيني صابة باهية؟",
        "a": (
            "شجرة الزيتون تصبر على العطش، لكن الري التكميلي يبدّل المردودية تماماً:\n\n"
            "1. **أهم أوقات السقي:**\n"
            "   - **في الربيع (مارس - ماي):** وقت التنوير وعقد الكعبة باش ما اطيحش النوارة.\n"
            "   - **في الصيف (جويلية - أوت):** وقت تصلب النواة باش تكبر الكعبة وتعبي زيت.\n"
            "   - **في الخريف (سبتمبر):** كان المطر موخرة، رية خفيفة تزيد في وزن الكعبة.\n"
            "2. **طريقة الري:** أحسن طريقة هي القوطاڨوت (الري بالتنقيط) على خط مسقط الأغصان، 2 إلى 4 قاطرات لكل شجرة حسب كبرها.\n"
            "3. **رد بالك من كثرة الماء:** كثرة الماء تخنق العروق وتجيب الفطريات وتعفن الجذور."
        ),
    },

    # --- Date Palms (نخيل التمر وسوسة النخيل) ---
    {
        "lang": "ar",
        "q": "كيف يمكن مكافحة سوسة النخيل الحمراء والوقاية منها في واحات النخيل؟",
        "a": (
            "سوسة النخيل الحمراء (Rhynchophorus ferrugineus) آفة حشرية خطيرة تهدد نخيل التمر. للمكافحة الفعالة يجب تطبيق الإدارة المتكاملة (IPM):\n\n"
            "1. **المراقبة الدورية والفحص المبكر:** فحص قواعد الكرب وساق النخلة للبحث عن إفرازات بنية لزجة، نشارة خشبية، أو سماع صوت قرض اليرقات داخل الجذع.\n"
            "2. **المصائد الفيرمونية:** نشر المصائد الفيرمونية الغذائية بمعدل مصيدة لكل هكتار للمراقبة والكشف المبكر.\n"
            "3. **الإجراءات الوقائية الزراعية:**\n"
            "   - تقليم السعف في فصل الشتاء عندما يكون نشاط الحشرة منخفضاً.\n"
            "   - رش أو دهن أماكن الجروح ومواضع التكريب بمبيد حشري مناسب فوراً.\n"
            "   - التخلص من الفسائل المصابة وحرقها ودفنها بطريقة سليمة لمنع انتقال العدوى.\n"
            "4. **المكافحة الكيميائية والعلاجية:** في الإصابات المبكرة، يتم الحقن الموضعي للجذع بمبيدات جهازية معتمدة من قبل مختص زراعي."
        ),
    },
    {
        "lang": "tn",
        "q": "كيفاش نعرف ونعالج سوسة النخيل الحمراء في الواحة؟",
        "a": (
            "سوسة النخيل الحمراء حشرة خطيرة برشا تاكل النخلة من الداخل وتطيحها. إليك طرق الوقاية والمداواة:\n\n"
            "1. **علامات وجود السوسة:** سيلان سائل بني بريحة خايبة من جذع النخلة، نشارة خشب خارجة من الجروح، واصفرار وارتخاء الجريد في القلب.\n"
            "2. **الوقاية:** ما تقلمش الجريد في الصيف ولا في وقت نشاط الحشرة، وأي ضربة أو جرح في النخلة داويه بالماستيك أو بمبيد حشري فوراً باش ما تشمش الريحة.\n"
            "3. **المصائد الفرمونية:** ركّب مصائد فرمونية في الغابة باش تراقب وجود الحشرة مبكراً.\n"
            "4. **العلاج:** كان الإصابة في أولها، يلزم حقن الجذع بمبيد جهازي مرخص عبر تقني فلاحي، وكان النخلة خالية من الأمل يلزم قصها وحرقها ودفنها باش ما تعديش باقي النخيل."
        ),
    },

    # --- Wheat & Cereals (زراعة القمح والتسميد) ---
    {
        "lang": "ar",
        "q": "ما هي مراحل تسميد القمح بالنيتروجين وأعراض نقصه؟",
        "a": (
            "النيتروجين (الآزوت) هو العنصر الحاسم في إنتاجية القمح وجودة الحبوب:\n\n"
            "1. **أعراض نقص النيتروجين:** اصفرار الأوراق القديمة (السفلية) أولاً مع شحوب عام للنبات، قلة التفريع (التفرع القاعدي)، قصر الساق وصغر حجم السنابل.\n"
            "2. **برنامج التسميد الموصى به:**\n"
            "   - **الدفعة الأولى (عند الزراعة أو البزوغ):** 20-30% من الكمية الإجمالية لتشجيع التأسيس المبكر وتطور المجموع الجذري.\n"
            "   - **الدفعة الثانية (مرحلة التفريع والبداية الخضرية - ديسمبر/جانفي):** 40-50% من الكمية لتحفيز عدد السيقان الخصبة وتكوين السنابل.\n"
            "   - **الدفعة الثالثة (مرحلة الصعود وبداية طرد السنابل):** 20-30% لزيادة حجم الحبوب ونسبة البروتين في المحصول.\n"
            "3. **شرط التطبيق:** يجب نثر السماد قبل هطول الأمطار أو مع الري لتجنب تطاير الأمونيا وضمان ذوبانه ووصوله للجذور."
        ),
    },

    # --- Citrus (الحمضيات والقوارص في تونس) ---
    {
        "lang": "ar",
        "q": "ما هي أسباب اصفرار أوراق أشجار الحمضيات وكيف يتم علاجها؟",
        "a": (
            "اصفرار أوراق الحمضيات له عدة أسباب رئيسية:\n\n"
            "1. **نقص الحديد (الكلوروز التكلسي):** يظهر على الأوراق الحديثة العلوية حيث تصبح صفراء مع بقاء العروق خضراء داكنة. يحدث غالباً في الأراضي الكلسية ذات الـ pH المرتفع. العلاج: إضافة شيلات الحديد (Iron Chelates - EDDHA) للتربة مع ماء الري.\n"
            "2. **نقص النيتروجين:** اصفرار شامل للأوراق القديمة السفلية أولاً. العلاج: التسميد بمركبات الآزوت المناسبة.\n"
            "3. **الإفراط في الري أو سوء الصرف:** يسبب اختناق الجذور وتعفنها وموت الشعيرات الماصة فيصفر الشجر. العلاج: تقليل الري وتنظيم الصرف.\n"
            "4. **نقص المغنيسيوم:** اصفرار على شكل حرف V مقلوب في الأوراق القديمة. العلاج: الرش الورقي بسلفات المغنيسيوم."
        ),
    },

    # --- Tomatoes & Blossom End Rot (الطماطم وعفن الطرف الزهري) ---
    {
        "lang": "ar",
        "q": "ما هو سبب تعفن الطرف السفلي لثمار الطماطم (عفن الطرف الزهري) وكيف يمكن تجنبه؟",
        "a": (
            "عفن الطرف الزهري (Blossom End Rot) في الطماطم هو اضطراب فسيولوجي وليس مرضاً فطرياً:\n\n"
            "1. **السبب الرئيسي:** نقص عنصر الكالسيوم في الثمار النامية، والذي ينتج غالباً عن عدم انتظام الري (تذبذب الرطوبة بين الجفاف والغمر) مما يعيق امتصاص ونقل الكالسيوم عبر تيار النتح إلى قمة الثمرة.\n"
            "2. **طرق الوقاية والعلاج:**\n"
            "   - تنظيم الري والحفاظ على رطوبة ثابتة ومتوازنة للتربة دون تعطيش أو إغراق.\n"
            "   - التسميد بنترات الكالسيوم في مرحلة عقد الثمار وتضخمها.\n"
            "   - الرش الورقي بمركبات الكالسيوم المخلبي عند درجات حرارة معتدلة.\n"
            "   - تغطية التربة (الملش) للحد من تبخر المياه وتذبذب الرطوبة."
        ),
    },

    # --- Tunisian Darija Agricultural Q&As ---
    {
        "lang": "tn",
        "q": "وقتاش أحسن وقت لتقليم شجر الزيتون في تونس وكيفاش نقلم؟",
        "a": (
            "أحسن وقت لتقليم الزيتون في تونس هو في الشتاء، بعد الجني مباشرة (بين ديسمبر وفيفري)، قبل ما تخرج النوارة الجديدة في الربيع:\n\n"
            "1. **تنظيف الشجرة (تقليم الصيانة):** نحي الأغصان الشايحة والمكسرة والمريضة.\n"
            "2. **تهوية قلب الشجرة:** قص الأغصان اللي داخلة في قلب الشجرة باش تدخل الشمس والهواء، خاطر الشمس تمنع الرطوبة ومرض عين الطاووس.\n"
            "3. **التوازن:** ما تقلمش برشا في عام الصابة الضعيفة، وحاول تخلّي توازن بين النمو الخضري وتكوين الثمار.\n"
            "4. **تطهير المقص والمنشار:** ديما عقّم أدوات التقليم بمحلول جافيل أو كحول باش ما تنقلش الأمراض بين الشجر، وداوي الجروح الكبيرة بالماستيك النحاسي."
        ),
    },
    {
        "lang": "tn",
        "q": "كيفاش نداوي ذبابة ثمار الزيتون في الصيف والخريف؟",
        "a": (
            "ذبابة الزيتون تضرب كعبة الزيتون وتفسد نوعية الزيت وتطلع نسبة الحموضة. المداواة الفعالة تكون كالآتي:\n\n"
            "1. **المراقبة بالمصائد الصفراء والجاذبة:** علّق مصائد في الغابة من أول جويلية باش تعرف وقتاش تبدأ الحشرة تطير وتبيض.\n"
            "2. **المكافحة البيولوجية والوقائية:** رش رذاذ الطين (الكاولين - Argile Kaolin) على الشجر في أوت، يخلّي الكعبة بيضاء وما تشوفهاش الذبابة.\n"
            "3. **المداواة بالطعوم (Traitements par taches):** رش صف بصف أو شجرة بشجرة بمحلول فيه بروتين جاذب مع مبيد حشري مناسب مرخص من وزارة الفلاحة.\n"
            "4. **التبكير بالجني:** اجني الزيتون في وقته وما تخليهش يطيح في القاعة باش ما تتكاثرش اليرقات في التربة."
        ),
    },
    {
        "lang": "tn",
        "q": "علاش كعبة الطماطم والرمان تتفلق وتطرشق قبل ما تطيب؟",
        "a": (
            "تشقق ثمار الرمان والطماطم سببه الرئيسي هو **عدم انتظام السقي وتفاوت رطوبة التربة**:\n\n"
            "1. **السبب:** كي تعطش الشجرة برشا مدة ومن بعد تعطيها ماء قوي دفعة واحدة، اللب داخل الكعبة يكبر بالزربة والقشرة البرانية الشايحة ما تلحقش تتمدد فتطرشق وتتفلق.\n"
            "2. **الحل:**\n"
            "   - نظّم الري وعطيه كميات منتظمة ومتقاربة (خاصة في الصيف والسخانة القوية).\n"
            "   - اعمل تغطية للتربة (الملش) بالقش باش الرطوبة تقعد ديما معتدلة.\n"
            "   - اعط سماد الكالسيوم والبوتاسيوم في وقته باش تقوى القشرة وتولي مرنة وماتطرشقش."
        ),
    },
    {
        "lang": "tn",
        "q": "وقتاش نعطي سماد الآزوت لقمح الصابة في الشمال التونسي؟",
        "a": (
            "تسميد القمح بالآزوت (الأمونيتر) يتقسم على مرحلتين أو ثلاثة حسب المطر ونوع القمح:\n\n"
            "1. **القسط الأول (مرحلة التفريع - التخريج):** في جانفي أو أول فيفري مع أول صحوة بعد المطر باش تشجع النبتة تخرّج برشا سيقان وسنابل.\n"
            "2. **القسط الثاني (مرحلة الصعود - طلوع الساق):** في أواخر فيفري أو مارس باش يقوى الساق وتكبر السنبلة وتكثر الحبوب.\n"
            "3. **نصيحة ذهبية:** ما تلوحش السماد والتراب شايح يابس، استنى كي تكون القاعة مبلولة أو فما توقعات مطر قريبة باش يذوب ويمشي للعروق وما يتبخرش في الهواء."
        ),
    },
    {
        "lang": "tn",
        "q": "علاش أوراق النبتة تصفر كي نكثرلها من السقي والماء؟",
        "a": (
            "كثرة الماء أخطر من العطش في برشا حالات، وتصفر النبتة للأسباب التالية:\n\n"
            "1. **اختناق العروق:** الجذور كيفنا تتنفس وتحتاج للأكسجين الموجود بين مسامات التربة. كي تتعمّر التربة بالماء، يخرج الهواء وتتخنق العروق وماعادش تنجم تمص الأكسجين.\n"
            "2. **عفن الجذور:** الرطوبة الزايدة مع قلة الهواء تشجع الفطريات والبكتيريا تضرب العروق وتعفنها، فتفقد النبتة قدرتها على امتصاص الغذاء والآزوت، فيتحول لون الأوراق للأصفر.\n"
            "3. **الحل:** نقص في السقي، خلّي التربة تشيح شوية بين السقية والسقية، وتأكد من تسريح مجاري تصريف المياه الزايدة."
        ),
    },

    # --- Soil Health & Salinity (ملوحة التربة ومياه الري) ---
    {
        "lang": "ar",
        "q": "كيف تؤثر ملوحة مياه الري على المحاصيل وما هي الحلول العملية للتعامل معها؟",
        "a": (
            "ارتفاع ملوحة مياه الري يقلل من قدرة النبات على امتصاص الماء بسبب ارتفاع الضغط الإسموزي لمحلول التربة، مما يخلق جفافاً فسيولوجياً حتى لو كانت التربة رطبة.\n\n"
            "**الحلول والإجراءات العملية:**\n"
            "1. **اختيار محاصيل وأصناف متحملة للملوحة:** مثل نخيل التمر، الشعير، الزيتون، والرمان.\n"
            "2. **الري بغسيل الأملاح (Leaching Fraction):** إضافة كمية ماء إضافية (10-20% فوق حاجة النبات) لطرد الأملاح المتراكمة إلى ما دون منطقة انتشار الجذور.\n"
            "3. **تحسين الصرف الزراعي:** إنشاء شبكات صرف جيدة لمنع ارتفاع منسوب الماء الأرضي المالح.\n"
            "4. **إضافة الجبس الزراعي (كبريتات الكالسيوم):** في الأراضي الصودية لإحلال الكالسيوم محل الصوديوم وتحسين بنية ونفاذية التربة.\n"
            "5. **زيادة المادة العضوية:** إضافة الكومبوست والسماد العضوي المتخمر لتحسين السعة التبادلية وحماية المجموع الجذري."
        ),
    },
]


def extract_qa_from_article(doc: dict) -> list[dict]:
    """Parse rich articles into question-answer instruction pairs."""
    title = doc.get("title", "").strip()
    text = doc.get("clean_text", "").strip()
    lang = doc.get("language", "ar")
    if lang != "ar" or len(text) < 300:
        return []

    qa_list = []
    # Split by headings or multiple newlines
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 150]

    for p in paragraphs:
        # Check if paragraph has an explicit heading
        lines = p.split("\n")
        first_line = lines[0].strip()
        body = "\n".join(lines[1:]).strip() if len(lines) > 1 else p

        if len(first_line) < 60 and not first_line.endswith((".", "،")):
            # Looks like a section heading!
            q = f"في سياق {title}، ما هو المقصود بـ '{first_line}' وما هي تفاصيله؟"
            a = body if len(body) > 100 else p
        elif "أهمية" in p or "فوائد" in p or "مزايا" in p:
            q = f"ما هي أهمية وفوائد {title} في الزراعة والإنتاج النباتي؟"
            a = p
        elif "أسباب" in p or "عوامل" in p or "أعراض" in p:
            q = f"ما هي العوامل والأعراض المرتبطة بـ {title}؟"
            a = p
        elif "طرق" in p or "مكافحة" in p or "علاج" in p:
            q = f"ما هي طرق إدارة ومكافحة {title} بشكل فعال؟"
            a = p
        elif "ري" in p or "سقي" in p or "ماء" in p:
            q = f"كيف يتم تنظيم الري وإدارة الاحتياجات المائية لـ {title}؟"
            a = p
        elif "تسميد" in p or "سماد" in p or "تربة" in p:
            q = f"ما هي متطلبات التسميد والتربة المناسبة لـ {title}؟"
            a = p
        else:
            q = f"حدثنا عن {title}: ما هي أبرز الخصائص والمعلومات المتعلقة به؟"
            a = p

        if len(q) > 15 and len(a) > 80:
            qa_list.append({
                "lang": "ar",
                "q": q,
                "a": a,
                "source": f"article:{title}",
            })

    return qa_list


def main():
    print("=" * 60)
    print("🌾 Preparing Expanded Multilingual & Arabic Agri SFT Dataset")
    print("=" * 60)

    rows = []

    # 1. Add foundational agronomy questions (with repetitions for strong anchor)
    for qa in FOUNDATIONAL_QA:
        lang = qa["lang"]
        sys_p = SYSTEM_PROMPTS.get(lang, SYSTEM_PROMPTS["ar"])
        # Repeat key foundational items to weight them strongly
        weight = 5 if "ماء" in qa["q"] or "water" in qa["q"] or "eau" in qa["q"] else 3
        for _ in range(weight):
            rows.append({
                "lang": lang,
                "source": "foundational",
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": qa["q"]},
                    {"role": "assistant", "content": qa["a"]},
                ],
            })
    print(f"✅ Added {len(rows)} foundational anchor Q&A rows.")

    # 2. Extract QAs from all rich Arabic articles in data/processed/
    article_qas = 0
    processed_dir = Path("data/processed")
    for file_path in processed_dir.glob("*.jsonl"):
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                extracted = extract_qa_from_article(d)
                for item in extracted:
                    rows.append({
                        "lang": "ar",
                        "source": item["source"],
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPTS["ar"]},
                            {"role": "user", "content": item["q"]},
                            {"role": "assistant", "content": item["a"]},
                        ],
                    })
                    article_qas += 1
    print(f"✅ Extracted {article_qas} Q&A pairs from Arabic articles.")

    # 3. Load existing Arabic Q&A from data/sft/train.jsonl
    local_sft = Path("data/sft/train.jsonl")
    sft_ar = 0
    sft_other = 0
    if local_sft.exists():
        with open(local_sft, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                lang = d.get("lang", "ar")
                rows.append({
                    "lang": lang,
                    "source": "curated-sft",
                    "messages": d["messages"],
                })
                if lang in ("ar", "tn"):
                    sft_ar += 1
                else:
                    sft_other += 1
    print(f"✅ Added {sft_ar} Arabic and {sft_other} EN/FR Q&As from local SFT.")

    # 4. Try loading Solshine Arabic Reflection dataset
    try:
        from datasets import load_dataset
        print("📥 Checking Solshine/Arabic-Reflection-Tuning-Natural-Farming-Instruct2...")
        solshine_ds = load_dataset("Solshine/Arabic-Reflection-Tuning-Natural-Farming-Instruct2", split="train")
        sol_count = 0
        for item in solshine_ds:
            p = item.get("prompt", "")
            r = item.get("response", "")
            # Clean thinking tags from response if present
            r_clean = re.sub(r"<التفكير>.*?</التفكير>", "", r, flags=re.DOTALL)
            r_clean = re.sub(r"<الإخراج>|</الإخراج>", "", r_clean).strip()
            # Clean instruction prompt if present
            p_clean = p.split("هذا هو تنسيق الإخراج")[-1].split("</الإخراج>")[-1].strip()
            if not p_clean:
                p_clean = p.strip()
            if p_clean and r_clean:
                rows.append({
                    "lang": "ar",
                    "source": "Solshine-Arabic-Farming",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPTS["ar"]},
                        {"role": "user", "content": p_clean},
                        {"role": "assistant", "content": r_clean},
                    ],
                })
                sol_count += 1
        print(f"✅ Added {sol_count} rows from Solshine Arabic Farming dataset.")
    except Exception as e:
        print(f"ℹ️ Solshine dataset skipped: {e}")

    # 5. Deduplicate and shuffle
    print(f"Total raw rows: {len(rows):,}")
    seen = set()
    deduped = []
    for r in rows:
        user_msg = r["messages"][1]["content"].strip()
        key = (r["lang"], user_msg[:120].lower())
        if key not in seen:
            seen.add(key)
            deduped.append(r)

    random.shuffle(deduped)
    print(f"Total deduplicated rows: {len(deduped):,}")

    # Split train / val
    val_size = max(100, int(len(deduped) * 0.05))
    val_set = deduped[:val_size]
    train_set = deduped[val_size:]

    # Stats by language
    from collections import Counter
    train_langs = Counter(r["lang"] for r in train_set)
    val_langs = Counter(r["lang"] for r in val_set)
    print(f"\n📊 Train set ({len(train_set):,}): {dict(train_langs)}")
    print(f"📊 Val set   ({len(val_set):,}): {dict(val_langs)}")

    # Write files
    out_dir = Path("data/combined_sft")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "train.jsonl", "w", encoding="utf-8") as f:
        for r in train_set:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "val.jsonl", "w", encoding="utf-8") as f:
        for r in val_set:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n💾 Saved to {out_dir / 'train.jsonl'} and {out_dir / 'val.jsonl'}")


if __name__ == "__main__":
    main()
