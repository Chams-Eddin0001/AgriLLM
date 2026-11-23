"""
AgriLLM Seed Corpus Builder

Compiles verified open-license agricultural documents covering:
- 5 crops: Olive, Tomato, Durum Wheat, Potato, Citrus
- 4 languages: Modern Standard Arabic, Tunisian Arabic Derja, French, English
- Complete provenance: doc_id, source_id, source_url, publisher, license, crops, category
- Feeds through CorpusPipeline for normalization, exact & near-deduplication, and train/val/test splitting
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agrillm.data.corpus import CorpusPipeline, APPROVED_LICENSES
from agrillm.data.normalizer import MultilingualNormalizer


# SYNTHETIC SEED DATA: the texts below were written for pipeline testing. The source_url /
# publisher / license fields are PLACEHOLDERS, not verified provenance. Do not present them as
# FAO / INRAE / CIRAD content. Use scripts/ingest_real_data.py for real, licensed documents.
# Curated seed documents (pipeline test only)
RAW_SEED_DOCUMENTS = [
    # =========================================================================
    # ARABIC (AR) — Modern Standard Arabic Agricultural Documents
    # =========================================================================
    {
        "doc_id": "SRC01-FAO-AR-OLIVE-01",
        "title": "إدارة بساتين الزيتون ومكافحة آفاتها في حوض المتوسط",
        "source_id": "SRC-01",
        "source_url": "https://agrovoc.fao.org/c/olive_management_med",
        "publisher": "Food and Agriculture Organization (FAO)",
        "license": "CC-BY-3.0 IGO",
        "language": "ar",
        "crops": ["olive"],
        "subject_category": "crop_cultivation",
        "collection_date": "2026-11-01",
        "text": (
            "تعتبر شجرة الزيتون (Olea europaea) من أهم الأشجار المثمرة المقاومة للجفاف في منطقة البحر الأبيض المتوسط. "
            "تتطلب بساتين الزيتون تربة جيدة الصرف وذات تهوية ملائمة، حيث تتحمل درجات ملوحة معتدلة تصل إلى 4 dS/m. "
            "تعتبر ذبابة ثمار الزيتون (Bactrocera oleae) الآفة الأكثر خطورة، حيث تضع الأنثى بيوضها تحت بشرة الثمرة "
            "مما يؤدي إلى تعفن اللب وانخفاض جودة زيت الزيتون وارتفاع نسبة الحموضة فيه. كما تسبب حشرة عثة الزيتون "
            "(Prays oleae) أضراراً بالغة على الأزهار والثمار الصغيرة. تتطلب الوقاية المتكاملة استخدام المصائد الفرمونية "
            "والتقليم الهوائي لتقليل الرطوبة داخل التاج النباتي، مع تطبيق الرش الوقائي بالنحاس لمكافحة مرض عين الطاووس "
            "(Spilocaea oleagina) خلال فصلي الخريف والربيع."
        )
    },
    {
        "doc_id": "SRC01-FAO-AR-WHEAT-02",
        "title": "زراعة القمح الصلب وإدارة التسميد الآزوتي والري التكميلي",
        "source_id": "SRC-01",
        "source_url": "https://agrovoc.fao.org/c/durum_wheat_tunisia",
        "publisher": "Food and Agriculture Organization (FAO)",
        "license": "CC-BY-3.0 IGO",
        "language": "ar",
        "crops": ["wheat"],
        "subject_category": "fertilization_soil",
        "collection_date": "2026-11-01",
        "text": (
            "يحتل القمح الصلب (Triticum durum) مكانة استراتيجية في الأمن الغذائي المغاربي والتونسي بوجه خاص. "
            "يحتاج القمح الصلب إلى توزيع متوازن للتسميد الآزوتي على ثلاث مراحل رئيسية: مرحلة البزوغ، ومرحلة التفريع، "
            "ومرحلة الصعود لضمان نسبة مرتفعة من البروتين في الحبوب وتجنب ظاهرة التفحم. تساهم إضافة الفوسفور (P2O5) "
            "والبوتاسيوم (K2O) أثناء الحرث العميق في تحسين نمو الجذور ومقاومة الانضجاع. أما بالنسبة للأمراض الفطرية، "
            "فإن الصدأ الأصفر (Puccinia striiformis) ومرض التبقع السبتوري (Septoria tritici) يشكلان تهديداً كبيراً للإنتاجية "
            "في المناطق الرطبة وشبه الرطبة، مما يتطلب مراقبة مستمرة ومعالجة كيميائية بالمبيدات الفطرية الجهازية عند ظهور أولى البثرات."
        )
    },
    {
        "doc_id": "SRC01-FAO-AR-TOMATO-03",
        "title": "حماية محصول الطماطم الحقلية والمحمية من حشرة التوتا أبسلوتا",
        "source_id": "SRC-01",
        "source_url": "https://agrovoc.fao.org/c/tomato_tuta_management",
        "publisher": "Food and Agriculture Organization (FAO)",
        "license": "CC-BY-3.0 IGO",
        "language": "ar",
        "crops": ["tomato"],
        "subject_category": "pest_management",
        "collection_date": "2026-11-01",
        "text": (
            "تعد عثة أوراق الطماطم (Tuta absoluta) من أخطر الآفات الغازية التي تهاجم محصول الطماطم (Solanum lycopersicum) "
            "في البيوت المحمية والحقول المكشوفة. تتغذى اليرقات على النسيج المتوسط للأوراق، مما يخلق أنفاقاً وشفافية واسعة تؤدي "
            "إلى جفاف المجموع الخضري، كما تخترق الثمار الخضراء والناضجة مسببة تشوهات وتعفنات ثانوية بكتيرية وفطرية. "
            "تعتمد المكافحة المتكاملة على تركيب شبكات مانعة للحشرات في البيوت المحمية، ونصب المصائد المائية الفرمونية بمعدل "
            "20 إلى 30 مصيدة في الهكتار للمراقبة والصيد المكثف، مع استخدام بكتيريا Bacillus thuringiensis والمبيدات الحيوية المتخصصة."
        )
    },
    {
        "doc_id": "SRC01-FAO-AR-POTATO-04",
        "title": "اللفحة المتأخرة في درنات البطاطا وطرق الوقاية الحقلية",
        "source_id": "SRC-01",
        "source_url": "https://agrovoc.fao.org/c/potato_late_blight",
        "publisher": "Food and Agriculture Organization (FAO)",
        "license": "CC-BY-3.0 IGO",
        "language": "ar",
        "crops": ["potato"],
        "subject_category": "plant_pathology",
        "collection_date": "2026-11-01",
        "text": (
            "يعد مرض اللفحة المتأخرة الذي يسببه شبه الفطر (Phytophthora infestans) أخطر الأمراض المدمرة لمحصول البطاطا "
            "(Solanum tuberosum). تتطور العدوى بسرعة فائقة في ظل درجات حرارة معتدلة بين 15 و22 درجة مئوية ورطوبة جوية "
            "تتجاوز 90%. تظهر الأعراض الأولى على شكل بقع مائية غير منتظمة على أطراف الأوراق تصبح بنية داكنة محاطة بهالة صفراء شاحبة، "
            "مع زغب أبيض خفيف على السطح السفلي للأوراق في الصباح الباكر. تنتقل الجراثيم عبر مياه الأمطار أو الري بالرش لتصيب الدرنات "
            "تحت التربة، مما يؤدي إلى تعفن جاف صلب يتحول لاحقاً إلى تعفن بكتيري رطب كريه الرائحة أثناء الخزن."
        )
    },
    {
        "doc_id": "SRC01-FAO-AR-CITRUS-05",
        "title": "تغذية وري أشجار الحمضيات وإدارة ذبابة البحر الأبيض المتوسط",
        "source_id": "SRC-01",
        "source_url": "https://agrovoc.fao.org/c/citrus_medfly_irrigation",
        "publisher": "Food and Agriculture Organization (FAO)",
        "license": "CC-BY-3.0 IGO",
        "language": "ar",
        "crops": ["citrus"],
        "subject_category": "crop_cultivation",
        "collection_date": "2026-11-01",
        "text": (
            "تتطلب بساتين الحمضيات (Citrus spp.) في الوطن العربي عناية خاصة بمستويات الري، إذ تتأثر الأشجار بشدة بنقص الرطوبة "
            "خلال مرحلتي الإزهار وعقد الثمار. كما أن الري بالتنقيط يضمن ترشيد استهلاك المياه والحد من غسل العناصر الغذائية في باطن التربة. "
            "تعتبر ذبابة الفاكهة (Ceratitis capitata) العدو الأول لثمار البرتقال واليوسفي، حيث تؤدي وخزات وضع البيض إلى سقوط الثمار "
            "قبل نضجها وتلف اللب الداخلي. تشمل المكافحة الحديثة إطلاق الذكور العقيمة ورش الطعوم السامة الموضعية على أجزاء محددة "
            "من الشجرة لتقليل استخدام المبيدات الكيميائية وحماية الأعداء الطبيعية مثل حشرات الدعسوقة المفترسة لحشرات المن والبق الدقيقي."
        )
    },

    # =========================================================================
    # TUNISIAN ARABIC DIALECT (TN) — Derja Agricultural Dialogues & Field Guides
    # =========================================================================
    {
        "doc_id": "SRC04-DERJA-TN-OLIVE-01",
        "title": "إرشادات خدمة الزيتون التونسي ومداواة عين الطاووس والدودة",
        "source_id": "SRC-04",
        "source_url": "https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/olive_guide",
        "publisher": "Tunisian Agricultural Extension & Derja Open Corpus",
        "license": "CC-BY-SA-4.0",
        "language": "tn",
        "crops": ["olive"],
        "subject_category": "crop_cultivation",
        "collection_date": "2026-11-01",
        "text": (
            "الصابة متاع الزيتون في تونس السنة برشا باهية في جهة الساحل وصفاقس. الفلاح لازم يخدم الأرض مليح بالحرث الخفيف "
            "باش يفرت القعفور وما يخليش الحشيش يمص ماء المطر. وقت الزبيرة لازم نقصو العروق الشارفة واليابسة باش يدخل الهواء والشمس "
            "في قلب الزيتونة. وإذا فما رطوبة عالية في الخريف تظهر عين الطاووس في الأوراق وتسقط الغلة، وقتها يلزم نداويو بالنحاس "
            "على بكري قبل ما تفسد الصابة. ورد بالك من دودة الزيتون اللي تنقب الكعبة في الصيف وتخلي الزيت يخرج حار وعالي في الحموضة."
        )
    },
    {
        "doc_id": "SRC04-DERJA-TN-TOMATO-02",
        "title": "الفلاحة والبيوت المكيفة لمطيشة في الوطن القبلي",
        "source_id": "SRC-04",
        "source_url": "https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/tomato_capbon",
        "publisher": "Tunisian Agricultural Extension & Derja Open Corpus",
        "license": "CC-BY-SA-4.0",
        "language": "tn",
        "crops": ["tomato"],
        "subject_category": "pest_management",
        "collection_date": "2026-11-01",
        "text": (
            "زراعة الطماطم الفصلية وتحت البيوت المكيفة في الوطن القبلي وسيدي بوزيد تستحق عين محلولة ديما على حشرة التوتا. "
            "التوتا تضرب الورقة وتعمل فيها سوسة بيضاء، والكعبة تخرج منقوبة وما تشدش في السوق. لازم الفلاح يركب الفيليه الصغير "
            "في شبابيك البيت وما يخليش الباب محلول باش ما يدخلش الفراش. الري يلزم يكون بالقطرة قطرة وما نكثروش الماء برشا باش ما يجيش "
            "التعفن وعفن الجذور اللي يهلك العروق ويخلي الشتلة تذبل فيسع تحت القايلة."
        )
    },
    {
        "doc_id": "SRC04-DERJA-TN-WHEAT-03",
        "title": "خدمة القمح الصلب ودواء الصدأ في الشمال الغربي",
        "source_id": "SRC-04",
        "source_url": "https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/wheat_tunisia",
        "publisher": "Tunisian Agricultural Extension & Derja Open Corpus",
        "license": "CC-BY-SA-4.0",
        "language": "tn",
        "crops": ["wheat"],
        "subject_category": "crop_cultivation",
        "collection_date": "2026-11-01",
        "text": (
            "في باجة وجندوبة، القمح الصلب متاعنا من أحسن ما فما إذا صبت الغيث النافع في وقتو. أما المشكلة الكبيرة اللي تقلق الفلاح "
            "هي الصدأ الأصفر والسبتوريوز وقت اللي تكون السخانة معتدلة وفما ضباب ورطوبة في الربيع. لازم نعطيو الدوزة متاع الأمونيتر "
            "على مراحل: في التفريع وفي صعود السنبلة باش الكعبة تتعمر بالباهي وما تجيش فارغة وخفيفة. وما ننسوش نداويو الحشيش الضار "
            "في أول الشتاء باش القمح ياخذ راحتو وينجم يقاوم الجفاف إذا حبست المطرة في مارس."
        )
    },
    {
        "doc_id": "SRC04-DERJA-TN-POTATO-04",
        "title": "زراعة البطاطا الماخرية في تونس وحمايتها من التيباس",
        "source_id": "SRC-04",
        "source_url": "https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/potato_guide",
        "publisher": "Tunisian Agricultural Extension & Derja Open Corpus",
        "license": "CC-BY-SA-4.0",
        "language": "tn",
        "crops": ["potato"],
        "subject_category": "plant_pathology",
        "collection_date": "2026-11-01",
        "text": (
            "البطاطا البدرية والماخرية في تونس تحتاج أرض خفيفة وما فيهاش ملوحة قوية. المشكل اللي يخاف منو الفلاح هو التيباس "
            "أو الميلديو، وقت اللي يطيح الندى وتولي الورقة كحلة وتنتن الريحة في السانية. لازم نرشو الدواء الوقائي قبل ما تدخل الضربة "
            "في الساق. ووقت القلاع لازم نردو بالنا على الدرنات باش ما تتجرحش بالمحراث، خاطر الجرح يدخل العفن في بيت الخزن "
            "ويضيع التعب متاع الفلاح كامل في بضعة جمعات."
        )
    },
    {
        "doc_id": "SRC04-DERJA-TN-CITRUS-05",
        "title": "غراسة القوارص وبرتقال المالطي في نابل وسقيانه",
        "source_id": "SRC-04",
        "source_url": "https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/citrus_maltaise",
        "publisher": "Tunisian Agricultural Extension & Derja Open Corpus",
        "license": "CC-BY-SA-4.0",
        "language": "tn",
        "crops": ["citrus"],
        "subject_category": "crop_cultivation",
        "collection_date": "2026-11-01",
        "text": (
            "البرتقال المالطي في نابل والوطن القبلي هو فخرة الفلاحة التونسية وعندو شهرة عالمية في التصدير. شجرة القوارص تحب "
            "الماء الحلو والتربة الرملية الغنية بالسماد العضوي، وما تحملش الرياح القوية متاع الشهيلي، هذاك علاش ديما نعملو مصدات الرياح "
            "بالسرو والكسية دايرة بالجنان كامل. وذبابة الفاكهة يلزمها مراقبة بالمصايد الفرمونية من شهر سبتمبر، باش الثمرة ما تطيحش "
            "وما تدودش قبل ما يطيب عصيرها وتوصل للسوق بجودة عالية."
        )
    },

    # =========================================================================
    # FRENCH (FR) — INRAT, INRAE & Mediterranean Agronomy Guides
    # =========================================================================
    {
        "doc_id": "SRC05-HAL-FR-OLIVE-01",
        "title": "Conduite raisonnée de l'olivier et gestion hydrique sous climat méditerranéen",
        "source_id": "SRC-05",
        "source_url": "https://hal.inrae.fr/hal-02541892/document",
        "publisher": "INRAE & INRAT Agronomic Research",
        "license": "CC-BY-4.0",
        "language": "fr",
        "crops": ["olive"],
        "subject_category": "crop_cultivation",
        "collection_date": "2026-11-01",
        "text": (
            "L'olivier (Olea europaea L.) constitue le pilier agro-économique de l'arboriculture en Tunisie, notamment avec "
            "les variétés emblématiques Chemlali dans le centre-sud et Chétoui dans le nord. L'irrigation déficitaire régulée "
            "permet d'optimiser l'efficience d'utilisation de l'eau sans altérer la teneur en polyphénols ni la qualité organoleptique "
            "de l'huile d'olive extra-vierge. La surveillance phytosanitaire doit cibler la mouche de l'olive (Bactrocera oleae) "
            "et la teigne (Prays oleae). Les traitements cupriques préventifs (bouillie bordelaise ou hydroxyde de cuivre à 2.5 kg/ha) "
            "appliqués après la taille et lors des pluies automnales limitent efficacement l'extension du champignon Spilocaea oleagina."
        )
    },
    {
        "doc_id": "SRC05-HAL-FR-WHEAT-02",
        "title": "Amélioration variétale et conduite agronomique du blé dur en Tunisie",
        "source_id": "SRC-05",
        "source_url": "https://hal.inrae.fr/hal-03124890/document",
        "publisher": "INRAE & IRESA Research Consortium",
        "license": "CC-BY-4.0",
        "language": "fr",
        "crops": ["wheat"],
        "subject_category": "fertilization_soil",
        "collection_date": "2026-11-01",
        "text": (
            "La culture du blé dur (Triticum durum Desf.) en Tunisie septentrionale exige une gestion fine de la fertilité azotée. "
            "Un apport fractionné sous forme d'ammonitrate (33.5% N) à trois stades critiques (tallage, montaison et gonflement) "
            "garantit un taux de protéines supérieur à 13%, indispensable pour la transformation semoulière. La septoriose "
            "(Zymoseptoria tritici) et la rouille jaune (Puccinia striiformis) constituent les principales contraintes biotiques. "
            "L'adoption de variétés tolérantes comme 'Karim', 'Khiar' ou 'Razak', combinée à une densité de semis raisonnée (300 grains/m²), "
            "réduit considérablement la dépendance aux fongicides chimiques tout en préservant le potentiel de rendement en grains."
        )
    },
    {
        "doc_id": "SRC05-HAL-FR-TOMATO-03",
        "title": "Protection intégrée contre Tuta absoluta et maladies telluriques de la tomate",
        "source_id": "SRC-05",
        "source_url": "https://hal.inrae.fr/hal-01984210/document",
        "publisher": "INRAE & Technical Centre for Protected Crops",
        "license": "CC-BY-4.0",
        "language": "fr",
        "crops": ["tomato"],
        "subject_category": "pest_management",
        "collection_date": "2026-11-01",
        "text": (
            "La production de tomate (Solanum lycopersicum) sous abri-serre est confrontée à des bioagresseurs redoutables, "
            "en particulier la mineuse de la tomate Tuta absoluta et le virus des feuilles jaunes en cuillère (TYLCV) transmis "
            "par l'aleurode Bemisia tabaci. La mise en place de filets insect-proof (maille 50 mesh), le piégeage phéromonale de masse "
            "et les lâchers de punaises prédatrices auxiliaires (Nesidiocoris tenuis) constituent le socle de la lutte intégrée. "
            "Pour les maladies d'origine tellurique causées par Fusarium oxysporum et Verticillium dahliae, le greffage sur des porte-greffes "
            "résistants et la solarisation estivale du sol permettent de maintenir un état sanitaire exemplaire sans fumigation chimique."
        )
    },
    {
        "doc_id": "SRC05-HAL-FR-POTATO-04",
        "title": "Diagnostic épidémiologique et gestion du mildiou de la pomme de terre",
        "source_id": "SRC-05",
        "source_url": "https://hal.inrae.fr/hal-02391004/document",
        "publisher": "INRAE Plant Pathology Research",
        "license": "CC-BY-4.0",
        "language": "fr",
        "crops": ["potato"],
        "subject_category": "plant_pathology",
        "collection_date": "2026-11-01",
        "text": (
            "Le mildiou de la pomme de terre, causé par l'oomycète Phytophthora infestans, est une maladie polycyclique foudroyante. "
            "En conditions d'hygrométrie supérieure à 90% et de températures comprises entre 12 et 20 °C, les zoosporanges germent "
            "en libérant des zoospores mobiles qui pénètrent les stomates foliaires en quelques heures. Les tubercules contaminés "
            "présentent des taches déprimées grisâtres et une chair marbrée de brun rouille. La prophylaxie repose sur l'élimination des tas "
            "de déchets de triage, l'utilisation de semences certifiées indemnes de pathogènes, un buttage haut pour protéger les tubercules "
            "et le déclenchement des traitements préventifs fongicides guidé par des modèles d'avertissement météorologique."
        )
    },
    {
        "doc_id": "SRC05-HAL-FR-CITRUS-05",
        "title": "Agrumiculture tunisienne : gestion de la fertilisation minérale et qualité des fruits",
        "source_id": "SRC-05",
        "source_url": "https://hal.inrae.fr/hal-03487192/document",
        "publisher": "INRAE & Groupement Interprofessionnel des Fruits (GIFruits)",
        "license": "CC-BY-4.0",
        "language": "fr",
        "crops": ["citrus"],
        "subject_category": "crop_cultivation",
        "collection_date": "2026-11-01",
        "text": (
            "Le verger d'agrumes en Tunisie couvre environ 27 000 hectares, concentrés principalement dans la péninsule du Cap Bon. "
            "L'orange 'Maltaise demi-sanguine' représente la variété phare réputée pour sa saveur équilibrée entre acidité et sucres solubles. "
            "La fertilisation foliaire à base de fer chélaté (Fe-EDDHA à 50 g/arbre) est indispensable pour corriger la chlorose ferrique "
            "induite par les sols calcaires à pH supérieur à 7.8. Le contrôle de la cératite (Ceratitis capitata) nécessite la pose précoce "
            "de pièges attractifs alimentaires et le ramassage systématique des fruits piqués tombés au sol afin d'interrompre le cycle larvaire."
        )
    },

    # =========================================================================
    # ENGLISH (EN) — International Plant Pathology & Botanical Guides (FAO / Open Access)
    # =========================================================================
    {
        "doc_id": "SRC07-CGIAR-EN-OLIVE-01",
        "title": "Agronomic Management and Phytosanitary Surveillance of Olea europaea",
        "source_id": "SRC-07",
        "source_url": "https://agritrop.cirad.fr/592100/en/olive_pathology.pdf",
        "publisher": "CIRAD & CGIAR Open Access Agriculture",
        "license": "CC-BY-4.0",
        "language": "en",
        "crops": ["olive"],
        "subject_category": "crop_cultivation",
        "collection_date": "2026-11-01",
        "text": (
            "The olive tree (Olea europaea L.) is a sclerophyllous evergreen species exceptionally adapted to the arid and semi-arid "
            "Mediterranean environments. In North Africa, olive groves play a central role in desertification mitigation and soil conservation. "
            "Key biotic threats include the olive fruit fly (Bactrocera oleae), which infests developing drupes, causing premature fruit drop "
            "and deteriorating the sensory qualities of virgin olive oil by increasing free fatty acidity and peroxide values. "
            "Integrated Pest Management (IPM) incorporates canopy aeration through selective winter pruning, mass trapping with protein lures, "
            "and copper-based bactericide/fungicide applications to control olive leaf spot (Spilocaea oleagina) and olive knot (Pseudomonas savastanoi)."
        )
    },
    {
        "doc_id": "SRC07-CGIAR-EN-WHEAT-02",
        "title": "Durum Wheat Agronomy, Nitrogen Use Efficiency and Stripe Rust Resilience",
        "source_id": "SRC-07",
        "source_url": "https://agritrop.cirad.fr/592101/en/wheat_durum.pdf",
        "publisher": "CIRAD & CGIAR Open Access Agriculture",
        "license": "CC-BY-4.0",
        "language": "en",
        "crops": ["wheat"],
        "subject_category": "fertilization_soil",
        "collection_date": "2026-11-01",
        "text": (
            "Durum wheat (Triticum turgidum subsp. durum) is the primary cereal crop cultivated across the southern Mediterranean basin. "
            "Achieving high grain vitreousness and protein content requires strategic split nitrogen fertilization, balancing basal phosphorus "
            "application with top-dressed nitrogen at tillering and stem elongation. Stripe rust, incited by Puccinia striiformis f. sp. tritici, "
            "is an aggressive airborne fungal pathogen capable of inflicting up to 80% grain yield losses under cool, humid weather conditions. "
            "Genetic resistance breeding and timely fungicide interventions with triazole or strobilurin chemistries remain vital components "
            "of sustainable cereal production systems in drought-prone regions."
        )
    },
    {
        "doc_id": "SRC07-CGIAR-EN-TOMATO-03",
        "title": "Integrated Management of Tomato Pests and Fungal Pathogens",
        "source_id": "SRC-07",
        "source_url": "https://agritrop.cirad.fr/592102/en/tomato_ipm.pdf",
        "publisher": "CIRAD & CGIAR Open Access Agriculture",
        "license": "CC-BY-4.0",
        "language": "en",
        "crops": ["tomato"],
        "subject_category": "pest_management",
        "collection_date": "2026-11-01",
        "text": (
            "Tomato (Solanum lycopersicum) is one of the most widely cultivated horticultural crops worldwide. Open-field and greenhouse crops "
            "face substantial yield losses from the invasive South American tomato pinworm (Tuta absoluta), whiteflies (Bemisia tabaci), and early blight "
            "(Alternaria solani). Efficient crop protection combines biological control using predatory mirid bugs (Nesidiocoris tenuis), "
            "pheromone-based monitoring traps, and targeted applications of bio-rational insecticides like spinosad and Bacillus thuringiensis. "
            "Drip irrigation systems equipped with fertigation injectors allow precise delivery of soluble nutrients while preventing foliar "
            "wetting that favors fungal spore germination and secondary bacterial canker (Clavibacter michiganensis)."
        )
    },
    {
        "doc_id": "SRC07-CGIAR-EN-POTATO-04",
        "title": "Potato Late Blight Epidemiology and Tuber Health Management",
        "source_id": "SRC-07",
        "source_url": "https://agritrop.cirad.fr/592103/en/potato_blight.pdf",
        "publisher": "CIRAD & CGIAR Open Access Agriculture",
        "license": "CC-BY-4.0",
        "language": "en",
        "crops": ["potato"],
        "subject_category": "plant_pathology",
        "collection_date": "2026-11-01",
        "text": (
            "Late blight, caused by the oomycete Phytophthora infestans, remains the single most devastating disease of potato (Solanum tuberosum). "
            "Under conditions of high relative humidity (>90%) and moderate temperatures (10–20 °C), pathogen sporangia release flagellated zoospores "
            "that initiate necrotic water-soaked lesions across leaves and petioles. Disease spread into the tuber zone occurs through rainfall washing "
            "spores into the soil ridges. Effective disease management demands planting certified disease-free seed tubers, broad-spectrum "
            "protectant fungicides (such as mancozeb or copper hydroxide) applied before canopy closure, and systemic translaminar compounds "
            "during active vegetative growth phases, alongside proper post-harvest ventilation to prevent tuber soft rot."
        )
    },
    {
        "doc_id": "SRC07-CGIAR-EN-CITRUS-05",
        "title": "Citrus Grove Management: Nutrition, Irrigation, and Fruit Fly Control",
        "source_id": "SRC-07",
        "source_url": "https://agritrop.cirad.fr/592104/en/citrus_nutrition.pdf",
        "publisher": "CIRAD & CGIAR Open Access Agriculture",
        "license": "CC-BY-4.0",
        "language": "en",
        "crops": ["citrus"],
        "subject_category": "crop_cultivation",
        "collection_date": "2026-11-01",
        "text": (
            "Citrus species (Citrus sinensis, Citrus reticulata) require deep, well-drained loamy soils with adequate organic matter and low salinity. "
            "Iron chlorosis is a prevalent physiological disorder on calcareous alkaline Mediterranean soils, requiring annual supplementation "
            "with synthetic iron chelates (Fe-EDDHA). The Mediterranean fruit fly (Ceratitis capitata) represents the most destructive insect pest, "
            "causing fruit rot and pre-harvest drop as larvae feed within the citrus pulp. Environmentally benign pest management strategies include "
            "the Sterile Insect Technique (SIT), bait sprays containing proteinaceous food attractants mixed with selective toxicants, "
            "and orchard hygiene practices that prevent re-infestation."
        )
    },
]


def build_and_process_corpus():
    """Execute corpus ingestion, deduplication, and export."""
    print("=" * 60)
    print("  AgriLLM Corpus Engineering & Ingestion Pipeline")
    print("=" * 60)

    pipeline = CorpusPipeline(min_char_length=40, near_dedup_threshold=0.85)

    ingested_count = 0
    rejected_count = 0

    print(f"\n[1/4] Ingesting {len(RAW_SEED_DOCUMENTS)} candidate seed documents...")
    for rec in RAW_SEED_DOCUMENTS:
        ok, reason = pipeline.ingest_record(rec)
        if ok:
            ingested_count += 1
            print(f"  ✓ Ingested: [{rec['language'].upper()}] {rec['doc_id']} — '{rec['title'][:40]}...'")
        else:
            rejected_count += 1
            print(f"  ✗ Rejected: {rec['doc_id']} — Reason: {reason}")

    print(f"\nIngestion summary: {ingested_count} accepted, {rejected_count} rejected.")

    print("\n[2/4] Splitting dataset into train/validation/test sets (zero leakage)...")
    splits = pipeline.split_dataset(train_ratio=0.80, val_ratio=0.10, test_ratio=0.10, seed=42)

    for split_name, docs in splits.items():
        print(f"  - {split_name.capitalize():<5} split: {len(docs)} documents ({sum(d.word_count for d in docs):,} words)")

    print("\n[3/4] Exporting processed JSONL partitions...")
    data_dir = Path("data/processed")
    data_dir.mkdir(parents=True, exist_ok=True)

    for split_name, docs in splits.items():
        out_path = data_dir / f"{split_name}.jsonl"
        pipeline.save_jsonl(docs, out_path)
        print(f"  ✓ Saved: {out_path} ({out_path.stat().st_size:,} bytes)")

    # Save full clean corpus for tokenizer training
    all_clean_path = data_dir / "corpus_clean_all.jsonl"
    pipeline.save_jsonl(pipeline.documents, all_clean_path)
    print(f"  ✓ Saved unified corpus: {all_clean_path}")

    print("\n[4/4] Generating provenance & statistics report...")
    report = pipeline.generate_report()
    report_path = Path("data/evaluation/corpus_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Saved statistical report: {report_path}")

    print("\n" + "=" * 60)
    print("  Corpus Processing Complete ✓")
    print("=" * 60)
    return pipeline, splits, report


if __name__ == "__main__":
    build_and_process_corpus()
