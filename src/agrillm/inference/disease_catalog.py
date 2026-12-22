"""
Curated multi-crop plant disease catalog for Tunisian agriculture.

Covers the 21 crops in AgriConnect's CANONICAL_PRODUCTS so the vision prompt
can inject either a focused per-crop disease list (when the farmer selects a
crop) or a compact multi-crop reference (when auto-detecting).
"""

from __future__ import annotations

from typing import Optional

# Each entry: (disease_id, ar_name, fr_name, en_name, visual_cues)
CROP_DISEASES: dict[str, list[tuple[str, str, str, str, str]]] = {
    "olive": [
        ("olive_knot", "سل الزيتون", "Tuberculose de l'olivier", "Olive knot (Pseudomonas savastanoi)", "rough woody galls/tumors/knots on trunk, branches, or twigs"),
        ("olive_peacock_spot", "عين الطاووس", "Œil de paon", "Olive peacock spot (Spilocaea oleagina)", "circular dark/brown spots with yellow halo on upper leaf surface"),
        ("olive_aculus_olearius", "حلم براعم وأوراق الزيتون (أكولوس)", "Acariose de l'olivier (Aculus olearius)", "Olive leaf & bud mite (Aculus olearius)", "leaf curling/distortion, silvery-bronze russeting on undersides, stunted shoots"),
        ("olive_verticillium_wilt", "ذبول الفرتيسيليوم", "Verticilliose", "Verticillium wilt", "sudden branch dieback, rolled dry leaves, no woody bark galls"),
        ("olive_bark_canker", "تقرح لحاء الزيتون", "Chancre de l'écorce", "Bark canker", "sunken cracked bark lesions, necrosis, or oozing without rounded woody galls"),
        ("olive_sooty_mold", "العفن الهبابي (الفوماجين)", "Fumagine", "Sooty mold", "black powdery/sooty coating on leaves and twigs"),
        ("olive_anthracnose", "أنثراكنوز الزيتون (تعفن الثمار)", "Anthracnose de l'olivier", "Olive anthracnose (Colletotrichum)", "circular sunken rotting spots on fruit causing softening and mummification"),
        ("olive_fruit_fly", "ذبابة ثمار الزيتون", "Mouche de l'olive", "Olive fruit fly damage (Bactrocera oleae)", "small puncture sting marks on fruit turning brown with internal maggot tunnels"),
    ],
    "tomato": [
        ("tomato_early_blight", "اللفحة المبكرة", "Alternariose", "Early blight", "brown concentric target-ring spots on older lower leaves"),
        ("tomato_late_blight", "اللفحة المتأخرة (الميلديو)", "Mildiou", "Late blight (Phytophthora)", "water-soaked dark/greasy blotches on leaves/stems/fruit, white mold underneath"),
        ("tomato_tylcv", "تجعد واصفرار الأوراق الفيروسي", "TYLCV (enroulement)", "Tomato yellow leaf curl virus", "upward curling, yellowing, stunted small top leaves"),
        ("tomato_mosaic_virus", "فيروس موزاييك الطماطم (ToMV)", "Virus de la mosaïque de la tomate (ToMV)", "Tomato mosaic virus (ToMV)", "light and dark green mottling/mosaic on leaves with fern-like distortion"),
        ("tomato_leaf_mold", "عفن أوراق الطماطم", "Cladosporiose de la tomate", "Tomato leaf mold (Passalora fulva)", "pale yellow spots on upper leaf with olive-brown velvety mold underneath"),
        ("tomato_target_spot", "التبقع الحلقي (تارغت سبوت)", "Tache cible de la tomate", "Tomato target spot (Corynespora)", "small necrotic spots expanding into concentric dark-brown target rings with yellow halo"),
        ("tomato_tuta_absoluta", "حافرة أنفاق الطماطم (التوتا)", "Tuta absoluta", "Tuta absoluta leafminer", "irregular transparent blotch mines inside leaves and pinholes in fruit"),
        ("tomato_blossom_end_rot", "عفن الطرف الزهري", "Nécrose apicale", "Blossom-end rot", "dark sunken leathery patch at the bottom of the tomato fruit"),
        ("tomato_septoria", "تبقع الأوراق السبتوري", "Septoriose de la tomate", "Septoria leaf spot", "small circular grey spots with dark borders and tiny black specks on leaves"),
        ("tomato_bacterial_spot", "التبقع البكتيري", "Tache bactérienne", "Bacterial spot (Xanthomonas)", "small dark greasy scabby spots on foliage and raised scabs on fruit"),
        ("tomato_spider_mites", "العنكبوت الأحمر (الحلم)", "Tétranyque tisserand", "Two-spotted spider mites", "fine yellowish stippling/speckling on leaves with fine webbings"),
    ],
    "potato": [
        ("potato_late_blight", "اللفحة المتأخرة (الميلديو)", "Mildiou de la pomme de terre", "Late blight", "dark water-soaked leaf lesions with pale border and white fuzz underneath"),
        ("potato_early_blight", "اللفحة المبكرة", "Alternariose", "Early blight", "dark brown spots with concentric rings on older leaves"),
        ("potato_scab", "جرب البطاطا", "Gale commune", "Common scab", "rough corky raised or pitted scabs on tuber skin"),
        ("potato_blackleg", "الساق السوداء", "Jambe noire", "Blackleg", "black slimy stem rot near soil line with yellowing leaves"),
        ("potato_virus_y", "فيروس موزاييك البطاطا (PVY)", "Virus Y de la pomme de terre", "Potato virus Y (PVY)", "mottled crinkled leaves with necrotic streaks along veins"),
        ("potato_rhizoctonia", "الريزوكتونيا (القشرة السوداء)", "Rhizoctone brun", "Rhizoctonia (Black scurf)", "black dirt-like sclerotia lumps adhering firmly to tuber skin"),
    ],
    "pepper": [
        ("pepper_bacterial_spot", "التبقع البكتيري", "Tache bactérienne", "Bacterial leaf spot", "small dark water-soaked spots turning brown/scabby on leaves and fruit"),
        ("pepper_powdery_mildew", "البياض الدقيقي", "Oïdium", "Powdery mildew", "white powdery patches on leaf undersides and yellowing upper surface"),
        ("pepper_anthracnose", "الأنثراكنوز", "Anthracnose", "Anthracnose", "sunken circular dark lesions with concentric spore rings on ripe fruit"),
        ("pepper_phytophthora", "ذبول وتعفن الجذور", "Phytophthora", "Phytophthora blight", "sudden plant wilting and dark stem collar rot"),
        ("pepper_mosaic_virus", "فيروس الموزاييك", "Mosaïque du piment", "Pepper mosaic virus", "mottled green mosaic, distorted twisted leaves and deformed fruit"),
    ],
    "orange": [
        ("citrus_leafminer", "حافرة أوراق القوارص", "Mineuse des agrumes", "Citrus leafminer", "silvery serpentine winding tunnels on young distorted leaves"),
        ("citrus_sooty_mold", "العفن الهبابي", "Fumagine", "Sooty mold", "black soot-like film on leaves and fruit"),
        ("citrus_gummosis", "التصمغ (الغموز)", "Gommose", "Phytophthora gummosis", "amber/brown gum exudate oozing from cracked trunk bark"),
        ("citrus_canker", "تقرح القوارص البكتيري", "Chancre bactérien des agrumes", "Citrus canker", "raised corky circular pustules with oily yellow halos on leaves and fruit"),
        ("citrus_black_spot", "التبقع الأسود", "Tache noire des agrumes", "Citrus black spot", "circular sunken dark red/brown lesions with black borders on fruit rind"),
        ("citrus_greening_hlb", "اخضرار القوارص (HLB)", "Huanglongbing (verdissement des agrumes)", "Citrus greening (HLB)", "asymmetrical blotchy yellow mottling across leaf veins and lopsided bitter fruit"),
        ("citrus_melanose", "ميلانوز القوارص", "Mélanose des agrumes", "Citrus melanose", "tiny dark brown raised pinpoint spots giving a sandpaper texture on leaves/fruit"),
        ("citrus_anthracnose", "أنثراكنوز القوارص", "Anthracnose des agrumes", "Citrus anthracnose", "brown-black necrotic blotches on leaves and twig dieback"),
        ("citrus_bacterial_blight", "اللفحة البكتيرية للقوارص", "Brûlure bactérienne des agrumes", "Citrus bacterial blight", "water-soaked dark spots and necrosis along leaf margins"),
        ("citrus_mite", "حلم القوارص", "Acarien des agrumes", "Citrus mite", "silvery or bronzed stippling and distortion on leaves"),
        ("citrus_spider_mite", "العنكبوت الأحمر على القوارص", "Tétranyque des agrumes", "Citrus spider mite", "fine yellow stippling, bronzing, and webbing on leaves"),
        ("citrus_curl_leaf", "تجعد أوراق القوارص", "Enroulement foliaire des agrumes", "Citrus leaf curl", "curled/cupped distorted young leaves often linked to sap-sucking pests or stress"),
        ("citrus_curl_virus", "فيروس تجعد أوراق القوارص", "Virus d'enroulement des agrumes", "Citrus curl virus", "severe upward/downward leaf curling with chlorotic mosaic"),
        ("citrus_nutrient_deficiency", "نقص العناصر الغذائية في القوارص", "Carence nutritionnelle des agrumes", "Citrus nutrient deficiency", "interveinal chlorosis or uniform yellowing without necrotic pustules"),
        ("citrus_dry_leaf", "جفاف أوراق القوارص", "Dessèchement foliaire des agrumes", "Citrus dry leaf", "parched brittle brown/tan leaf margins and dried lamina"),
        ("citrus_tristeza_chlorosis", "اصفرار / تريستيزا", "Tristeza / Chlorose", "Citrus tristeza or chlorosis", "interveinal leaf yellowing, chlorosis, and twig dieback"),
    ],
    "date": [
        ("date_bayoud", "مرض البيوض", "Bayoud", "Bayoud disease (Fusarium)", "one-sided whitening and drying of palm fronds from base upward"),
        ("date_black_scorch", "اللفحة السوداء", "Pourriture noire", "Black scorch", "charred blackening and distortion of young fronds and heart"),
        ("date_rpw", "سوسة النخيل الحمراء", "Charançon rouge", "Red palm weevil damage", "wilting crown, chewed fibers, oozing fermented sap at trunk base"),
        ("date_graphiola", "التبقع الغرافيولي", "Faux charbon", "Graphiola leaf spot", "tiny dark pustules with yellow spores on older pinnae"),
        ("date_khamedj", "خامج الطلع (تعفن العراجين)", "Khamedj", "Inflorescence rot (Khamedj)", "brown rusty rotting patches on spathes and flower clusters"),
        ("date_palm_white_scale", "القشرة البيضاء للنخيل (البارلاتوريا)", "Cochenille blanche du palmier dattier", "Date palm white scale (Parlatoria blanchardi)", "dense white-grey crusty scale insects encrusting fronds and pinnae"),
        ("date_palm_brown_spots", "تبقع السعف البني", "Taches brunes du palmier dattier", "Date palm brown leaf spots", "scattered dark brown necrotic spots or streaks on palm leaflets"),
    ],
    "wheat": [
        ("wheat_yellow_rust", "الصدأ الأصفر (المخطط)", "Rouille jaune (striée)", "Stripe / Yellow rust", "yellow-orange pustules arranged in parallel stripes along leaf veins"),
        ("wheat_leaf_rust", "الصدأ البرتقالي (صدأ الأوراق)", "Rouille brune", "Leaf rust", "scattered small orange-brown pustules on upper leaf surface"),
        ("wheat_brown_rust", "الصدأ البني للقمح", "Rouille brune du blé", "Wheat brown rust", "scattered reddish-brown pustules on upper leaf surface"),
        ("wheat_septoria", "تبقع السبتوريا", "Septoriose", "Septoria leaf blotch", "tan elongated blotches speckled with tiny black fruiting dots"),
        ("wheat_smut", "التفحم السائب", "Charbon nu", "Loose smut", "ear/head replaced by black powdery spore mass"),
        ("wheat_powdery_mildew", "البياض الدقيقي للقمح", "Oïdium du blé", "Wheat powdery mildew", "white-grey powdery patches covering leaves and sheaths"),
        ("wheat_mildew", "البياض الدقيقي للقمح", "Oïdium du blé", "Wheat powdery mildew", "white-grey powdery patches covering leaves and sheaths"),
        ("wheat_fusarium_head_blight", "لفحة السنابل الفيوزارية", "Fusariose de l'épi", "Fusarium head blight", "bleached prematurely white spikelets with pink/salmon spore paste"),
    ],
    "barley": [
        ("barley_powdery_mildew", "البياض الدقيقي", "Oïdium", "Powdery mildew", "white fluffy fungal patches on leaves"),
        ("barley_net_blotch", "التبقع الشبكي", "Helminthosporiose", "Net blotch", "brown net-like longitudinal and cross streaks on leaves"),
        ("barley_rust", "صدأ الشعير", "Rouille de l'orge", "Barley rust", "small orange-brown pustules on leaves"),
        ("barley_scald", "تبقع الحروق (سكالد)", "Rhynchosporiose (échaudage)", "Barley scald", "oval grey-green water-soaked lesions with dark brown margins"),
    ],
    "grape": [
        ("grape_downy_mildew", "البياض الزغبي (الميلديو)", "Mildiou de la vigne", "Grape downy mildew", "yellow translucent oil spots on upper leaf surface with white down underneath"),
        ("grape_powdery_mildew", "البياض الدقيقي (الأوديوم)", "Oïdium de la vigne", "Grape powdery mildew", "powdery white-grey coating on leaves and berries with split fruit"),
        ("grape_black_rot", "العفن الأسود", "Black rot de la vigne", "Grape black rot", "circular reddish-brown leaf spots and shriveled black mummified berries"),
        ("grape_esca", "مرض الإسكا", "Esca de la vigne", "Esca (tiger stripe)", "tiger-stripe leaf yellowing/browning between veins with apoplexy dieback"),
        ("grape_leaf_blight", "لفحة أوراق العنب (إيزاريوبسيس)", "Brûlure des feuilles de la vigne (Isariopsis)", "Grape leaf blight (Isariopsis leaf spot)", "irregular dark red-brown blotches coalescing on mature grape leaves"),
    ],
    "almond": [
        ("almond_monilia", "المونيليا (تعفن الأزهار والثمار)", "Moniliose de l'amandier", "Almond monilia / blossom blight", "wilting withered brown flowers and gum exudate on young twigs"),
        ("almond_shot_hole", "التثقب (الغربالية)", "Criblure de l'amandier", "Shot-hole disease", "small reddish-brown spots dropping out into perforations on leaves"),
        ("almond_rust", "صدأ اللوز", "Rouille de l'amandier", "Almond rust", "yellow spots on upper leaf surface and brown spore pustules underneath"),
        ("almond_crown_gall", "التدرن التاجي", "Galle du collet", "Crown gall", "rough swollen woody galls on root collar and lower stem"),
    ],
    "apple": [
        ("apple_scab", "جرب التفاح", "Tavelure du pommier", "Apple scab", "olive-brown velvety spots on leaves and corky scabs on fruit"),
        ("apple_black_rot", "العفن الأسود للتفاح (بقعة عين الضفدع)", "Pourriture noire du pommier (Black rot)", "Apple black rot (Frogeye leaf spot)", "circular purple-bordered brown leaf spots (frogeye) and firm black fruit rot"),
        ("apple_cedar_rust", "صدأ التفاح والأرز", "Rouille grillagée / du cèdre du pommier", "Cedar apple rust", "bright yellow-orange leaf spots with tiny black dots and spore tubes underneath"),
        ("apple_powdery_mildew", "البياض الدقيقي", "Oïdium", "Powdery mildew", "white powdery coating on shoots and curled young leaves"),
        ("apple_fire_blight", "اللفحة النارية", "Feu bactérien", "Fire blight", "blackened shepherd's-crook shoots looking scorched by fire"),
    ],
    "peach": [
        ("peach_leaf_curl", "تجعد أوراق الخوخ", "Cloque du pêcher", "Peach leaf curl", "thickened puckered curled reddish/yellowish leaves"),
        ("peach_brown_rot", "التعفن البني (المونيليا)", "Moniliose", "Brown rot", "soft brown rot on fruit with tan/grey concentric spore tufts"),
        ("peach_bacterial_spot", "التبقع البكتيري للخوخ", "Tache bactérienne du pêcher", "Peach bacterial spot (Xanthomonas)", "small angular water-soaked/purple-brown leaf spots often dropping out and pitted fruit lesions"),
        ("peach_shot_hole", "التثقب (الغربالية)", "Criblure", "Shot-hole disease", "small round necrotic spots dropping out to leave holes"),
    ],
    "apricot": [
        ("apricot_monilia", "المونيليا", "Moniliose", "Brown rot / Monilia", "blossom blight and rotting fruit with grey-tan fungal tufts"),
        ("apricot_shot_hole", "التثقب", "Criblure", "Shot-hole", "reddish-brown leaf spots leaving round holes"),
    ],
    "fig": [
        ("fig_mosaic", "تبرقش التين الفيروسي", "Mosaïque du figuier", "Fig mosaic virus", "pale yellow-green mottled mosaic patches and deformed leaves"),
        ("fig_rust", "صدأ التين", "Rouille du figuier", "Fig rust", "small yellowish-brown pustules on leaf undersides causing leaf drop"),
    ],
    "pomegranate": [
        ("pomegranate_fruit_rot", "تعفن الثمار (ألترناريا)", "Pourriture du fruit", "Alternaria / Heart rot", "external dark spots or blackened dry internal arils"),
        ("pomegranate_bacterial_blight", "اللفحة البكتيرية", "Brûlure bactérienne", "Bacterial blight", "dark oily angular spots with cracking on fruit rind"),
    ],
    "zucchini": [
        ("cucurbit_powdery_mildew", "البياض الدقيقي", "Oïdium", "Powdery mildew", "white talcum-like powder on upper leaf surfaces"),
        ("cucurbit_downy_mildew", "البياض الزغبي", "Mildiou", "Downy mildew", "angular yellow spots bounded by leaf veins, grey fuzz underneath"),
        ("cucurbit_mosaic", "الفيروس / التبرقش", "Mosaïque", "Mosaic virus", "mottled green-yellow blistered leaves and bumpy fruit"),
    ],
    "watermelon": [
        ("watermelon_fusarium", "ذبول الفيوزاريوم", "Fusariose", "Fusarium wilt", "wilting vines starting from one runner, brown vascular streaks"),
        ("watermelon_anthracnose", "الأنثراكنوز", "Anthracnose", "Anthracnose", "dark sunken lesions on fruit rind and irregular brown leaf spots"),
        ("watermelon_powdery_mildew", "البياض الدقيقي", "Oïdium", "Powdery mildew", "white powdery fungal growth on leaves and stems"),
    ],
    "onion": [
        ("onion_downy_mildew", "البياض الزغبي", "Mildiou de l'oignon", "Downy mildew", "pale elongated patches with violet-grey fuzz on tubular leaves"),
        ("onion_purple_blotch", "التبقع الأرجواني", "Alternariose (tache pourpre)", "Purple blotch", "purple-brown sunken oval lesions with yellow halo on leaves"),
    ],
    "carrot": [
        ("carrot_alternaria", "لفحة الأوراق (ألترناريا)", "Alternariose", "Alternaria leaf blight", "dark brown-black irregular spots with yellow margin on foliage"),
        ("carrot_powdery_mildew", "البياض الدقيقي", "Oïdium", "Powdery mildew", "white dusty coating on leaves"),
    ],
    "radish": [
        ("radish_white_rust", "الصدأ الأبيض", "Rouille blanche", "White rust", "chalky white blister-like pustules on leaf undersides"),
        ("radish_alternaria", "التبقع الأسود", "Alternariose", "Alternaria leaf spot", "dark circular spots with concentric rings on leaves"),
    ],
    "okra": [
        ("okra_powdery_mildew", "البياض الدقيقي", "Oïdium", "Powdery mildew", "white powdery patches on leaves"),
        ("okra_yellow_vein", "اصفرار العروق الفيروسي", "Mosaïque des nervures", "Yellow vein mosaic virus", "bright yellow network of veins contrasting with green tissue"),
    ],
    "chickpea": [
        ("chickpea_ascochyta", "لفحة الأسكوكيتا", "Ascochytose", "Ascochyta blight", "circular brown spots with concentric rings of black dots on leaves/pods"),
        ("chickpea_fusarium", "الذبول", "Fusariose", "Fusarium wilt", "drooping yellowing leaflets and brown root xylem"),
    ],
    "fava_bean": [
        ("fava_chocolate_spot", "التبقع البني (الشوكولاتة)", "Tache chocolat", "Chocolate spot (Botrytis)", "reddish-brown circular spots on leaves/stems merging into black blight"),
        ("fava_rust", "صدأ الفول", "Rouille de la fève", "Fava bean rust", "rust-brown pustules surrounded by yellow halos on leaves"),
        ("fava_orobanche", "الهالوك", "Orobanche", "Broomrape parasite", "leafless pale/purplish parasitic stalks emerging near bean roots"),
    ],
}

_CROP_ALIASES: dict[str, str] = {
    "زيتون": "olive", "olivier": "olive", "olive": "olive", "olives": "olive",
    "طماطم": "tomato", "tomate": "tomato", "tomates": "tomato", "tomato": "tomato",
    "بطاطا": "potato", "pomme de terre": "potato", "pommes de terre": "potato", "potato": "potato",
    "فلفل": "pepper", "piment": "pepper", "poivron": "pepper", "pepper": "pepper",
    "برتقال": "orange", "قوارص": "orange", "orange": "orange", "citrus": "orange", "agrumes": "orange",
    "تمر": "date", "تمور": "date", "نخيل": "date", "datte": "date", "dattes": "date", "date": "date",
    "قمح": "wheat", "blé": "wheat", "blé dur": "wheat", "wheat": "wheat",
    "شعير": "barley", "orge": "barley", "barley": "barley",
    "تفاح": "apple", "pomme": "apple", "apple": "apple",
    "خوخ": "peach", "pêche": "peach", "peach": "peach",
    "مشمش": "apricot", "abricot": "apricot", "apricot": "apricot",
    "تين": "fig", "كرموس": "fig", "figue": "fig", "fig": "fig",
    "رمان": "pomegranate", "grenade": "pomegranate", "pomegranate": "pomegranate",
    "قرع": "zucchini", "كوسة": "zucchini", "courgette": "zucchini", "zucchini": "zucchini",
    "دلاع": "watermelon", "بطيخ": "watermelon", "pastèque": "watermelon", "watermelon": "watermelon",
    "بصل": "onion", "oignon": "onion", "oignons": "onion", "onion": "onion",
    "جزر": "carrot", "سفنارية": "carrot", "carotte": "carrot", "carottes": "carrot", "carrot": "carrot",
    "فجل": "radish", "radis": "radish", "radish": "radish",
    "قناوية": "okra", "بامية": "okra", "gombo": "okra", "okra": "okra",
    "حمص": "chickpea", "pois chiche": "chickpea", "chickpea": "chickpea",
    "فول": "fava_bean", "fève": "fava_bean", "fava_bean": "fava_bean", "fava bean": "fava_bean",
    "عنب": "grape", "كرمة": "grape", "vigne": "grape", "raisin": "grape", "grape": "grape",
    "لوز": "almond", "amande": "almond", "amandier": "almond", "almond": "almond",
}


def normalize_crop_key(crop: Optional[str]) -> Optional[str]:
    if not crop:
        return None
    c = crop.strip().lower()
    if c in CROP_DISEASES:
        return c
    return _CROP_ALIASES.get(c)


def format_catalog_for_prompt(crop: Optional[str], lang: str) -> str:
    """Return a concise reference list of allowed diseases for the given crop or all crops."""
    key = normalize_crop_key(crop)
    idx = 1 if lang == "ar" else (2 if lang == "fr" else 3)

    chewing_label = (
        "تآكل وثقوب ناتجة عن حشرات/يرقات قارضة" if lang == "ar"
        else ("Dégâts d'insectes défoliateurs ou trous" if lang == "fr" else "Leaf chewing pests / caterpillars")
    )

    if key and key in CROP_DISEASES:
        lines = [f"- {did} ({row[idx]}): {row[4]}" for row in CROP_DISEASES[key] for did in (row[0],)]
        lines.append(f"- leaf_chewing_pest ({chewing_label}): holes, eaten leaf margins, or ragged chewed leaf blade")
        lines.append("- healthy: no visible disease or pest damage signs")
        lines.append("- unknown: signs do not clearly match any listed disease")
        return "\n".join(lines)

    # Compact multi-crop overview (under 260 tokens)
    lines = []
    for crop_key, diseases in CROP_DISEASES.items():
        summary = ", ".join(f"{row[0]} ({row[idx]})" for row in diseases[:4])
        lines.append(f"* {crop_key}: {summary}")
    lines.append(f"* General/foliar: leaf_chewing_pest ({chewing_label}), shot_hole (التثقب), foliar_chlorosis (اصفرار ونقص عناصر)")
    lines.append("* Also allow: healthy, unknown")
    return "\n".join(lines)


# Viral, viroid, or systemic vascular diseases with no direct curative spray
_INCURABLE_DISEASE_IDS: set[str] = {
    "tomato_tylcv",
    "tomato_mosaic_virus",
    "potato_virus_y",
    "pepper_mosaic_virus",
    "citrus_tristeza_chlorosis",
    "citrus_greening_hlb",
    "citrus_curl_virus",
    "date_bayoud",
    "olive_verticillium_wilt",
    "fig_mosaic",
    "cucurbit_mosaic",
    "okra_yellow_vein",
    "chickpea_fusarium",
    "watermelon_fusarium",
    "grape_esca",
}

# Newly added v3 catalog entries flagged for agronomist verification (review_required: true)
REVIEW_REQUIRED_DISEASES: set[str] = {
    "olive_aculus_olearius",
    "tomato_mosaic_virus",
    "tomato_leaf_mold",
    "tomato_target_spot",
    "citrus_greening_hlb",
    "citrus_melanose",
    "citrus_anthracnose",
    "citrus_bacterial_blight",
    "citrus_mite",
    "citrus_spider_mite",
    "citrus_curl_leaf",
    "citrus_curl_virus",
    "citrus_nutrient_deficiency",
    "citrus_dry_leaf",
    "date_palm_white_scale",
    "date_palm_brown_spots",
    "wheat_brown_rust",
    "wheat_mildew",
    "grape_leaf_blight",
    "apple_black_rot",
    "apple_cedar_rust",
    "peach_bacterial_spot",
}


def is_review_required(disease_id: str) -> bool:
    return disease_id in REVIEW_REQUIRED_DISEASES

# Multilingual symptom/marker synonyms -> canonical English visual_cues tokens
_MARKER_SYNONYMS: dict[str, tuple[str, ...]] = {
    "بني": ("brown",),
    "بنية": ("brown",),
    "داكن": ("dark",),
    "داكنة": ("dark",),
    "أسود": ("black", "dark"),
    "سوداء": ("black", "dark"),
    "سواد": ("black", "sooty"),
    "أصفر": ("yellow", "yellowing"),
    "صفراء": ("yellow", "yellowing"),
    "اصفرار": ("yellow", "yellowing", "chlorosis"),
    "أبيض": ("white",),
    "بيضاء": ("white",),
    "بياض": ("white", "powdery"),
    "برتقالي": ("orange",),
    "أرجواني": ("purple",),
    "بقع": ("spots", "spot", "patches", "lesions"),
    "بقعة": ("spots", "spot", "lesions"),
    "تبقع": ("spots", "spot", "blotch"),
    "دائرية": ("circular",),
    "دائري": ("circular",),
    "حلقات": ("concentric", "rings"),
    "متحدة": ("concentric",),
    "هالة": ("halo",),
    "دقيقي": ("powdery",),
    "مسحوق": ("powdery", "dusty"),
    "زغبي": ("down", "fuzz", "downy"),
    "وبر": ("fuzz", "down"),
    "تجعد": ("curl", "curled", "crinkled"),
    "التفاف": ("curled", "rolled"),
    "ذبول": ("wilting", "wilt", "drooping"),
    "جفاف": ("dry", "dieback"),
    "يباس": ("dieback", "dry"),
    "تعفن": ("rot", "rotting"),
    "عفن": ("rot", "mold", "rotting"),
    "عقد": ("knots", "galls"),
    "أورام": ("galls", "tumors"),
    "تدرن": ("galls", "gall"),
    "تدرنات": ("galls", "tumors"),
    "تقرح": ("canker", "cracked"),
    "تشقق": ("cracked", "cracking"),
    "تصمغ": ("gum", "oozing"),
    "صمغ": ("gum", "exudate"),
    "نزيز": ("oozing", "exudate"),
    "ثقوب": ("holes", "pinholes", "perforations"),
    "تآكل": ("chewed", "holes"),
    "أنفاق": ("tunnels", "mines", "serpentine"),
    "بثور": ("pustules",),
    "صدأ": ("rust", "pustules"),
    "موزاييك": ("mosaic", "mottled"),
    "تبرقش": ("mosaic", "mottled"),
    "غائر": ("sunken",),
    "غائرة": ("sunken",),
    "مائي": ("water-soaked", "greasy"),
    "مائية": ("water-soaked", "greasy"),
    "زيتي": ("oily", "greasy"),
    "جرب": ("scab", "scabs", "corky"),
    "نخر": ("necrosis", "necrotic"),
    "خطوط": ("stripes", "streaks"),
    "مخطط": ("stripes", "stripe"),
    "ثمرة": ("fruit",),
    "ثمار": ("fruit", "berries"),
    "درنة": ("tuber",),
    "درنات": ("tuber",),
    "جذع": ("trunk",),
    "لحاء": ("bark",),
    "أغصان": ("branches", "twigs"),
    "ساق": ("stem",),
    "ورقة": ("leaf", "leaves"),
    "أوراق": ("leaves", "leaf", "foliage"),
    "عروق": ("veins",),
    "نهايات": ("margins", "border"),
    "حواف": ("margins", "border"),
    # French terms
    "taches": ("spots", "spot", "lesions"),
    "brunes": ("brown",),
    "brun": ("brown",),
    "noires": ("black", "dark"),
    "noir": ("black", "dark"),
    "jaune": ("yellow", "yellowing"),
    "jaunissement": ("yellowing", "chlorosis"),
    "blanche": ("white",),
    "blanc": ("white",),
    "poudre": ("powdery",),
    "duvet": ("down", "fuzz"),
    "enroulement": ("curl", "curled"),
    "flétrissement": ("wilting", "wilt"),
    "pourriture": ("rot", "rotting"),
    "galles": ("galls", "knots"),
    "tumeurs": ("tumors", "galls"),
    "chancre": ("canker",),
    "gomme": ("gum", "exudate"),
    "trous": ("holes", "perforations"),
    "galeries": ("tunnels", "mines"),
    "pustules": ("pustules",),
    "mosaïque": ("mosaic", "mottled"),
    "aqueux": ("water-soaked",),
    "nécrose": ("necrosis", "necrotic"),
    "tubercule": ("tuber",),
    "écorce": ("bark",),
    "tronc": ("trunk",),
}

_STOP_TOKENS = {
    "on", "in", "of", "or", "and", "with", "the", "a", "an", "to", "from",
    "at", "by", "into", "plant", "leaf", "leaves", "surface", "upper", "lower",
}

_HIGH_SIGNAL_TOKENS = {
    "galls", "tumors", "knots", "concentric", "halo", "powdery", "water-soaked",
    "curl", "curled", "mosaic", "mottled", "pustules", "canker", "sooty",
    "scab", "scabs", "sunken", "stippling", "webbings", "tunnels", "mines",
    "serpentine", "gum", "oozing", "exudate", "shepherd", "chocolate", "purple",
    "tiger-stripe", "blossom-end", "leathery", "mummified", "bleaching",
}


def _extract_marker_tokens(text: str) -> set[str]:
    import re as _re

    low = text.lower()
    tokens = set(_re.findall(r"[a-z]{3,}", low))
    for k, vals in _MARKER_SYNONYMS.items():
        if k in low:
            tokens.update(vals)
    return tokens - _STOP_TOKENS


def match_diseases_by_markers(
    signs_text: str,
    crop: Optional[str] = None,
    lang: str = "ar",
    top_k: int = 2,
) -> list[dict[str, str]]:
    """
    Compare observed visual signs against CROP_DISEASES visual_cues markers.
    Returns 1 disease if clearly specific, or up to top_k diseases when markers
    are similar across multiple diseases.
    """
    import re as _re

    query_tokens = _extract_marker_tokens(signs_text)
    if not query_tokens:
        return []

    crop_key = normalize_crop_key(crop)
    search_crops = [crop_key] if (crop_key and crop_key in CROP_DISEASES) else list(CROP_DISEASES.keys())
    idx = 1 if lang == "ar" else (2 if lang == "fr" else 3)

    scored: list[tuple[float, tuple[str, str, str, str, str], list[str]]] = []
    for ck in search_crops:
        for row in CROP_DISEASES[ck]:
            cues_tokens = set(_re.findall(r"[a-z]{3,}", row[4].lower())) - _STOP_TOKENS
            overlap = sorted(query_tokens & cues_tokens)
            if not overlap:
                continue
            score = sum(2.0 if tok in _HIGH_SIGNAL_TOKENS else 1.0 for tok in overlap)
            if crop_key and ck == crop_key:
                score += 0.5
            if score >= 2.0:
                scored.append((score, row, overlap))

    if not scored:
        return []

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score = scored[0][0]
    results: list[dict[str, str]] = []
    for i, (sc, row, overlap) in enumerate(scored[:top_k]):
        if i > 0 and sc < best_score * 0.70:
            break
        results.append({
            "disease_id": row[0],
            "display_name": row[idx],
            "likelihood": "high" if (i == 0 and sc >= 4.0) else "medium",
            "matching_signs": f"{row[4]} ({', '.join(overlap[:4])})",
        })
    return results


def get_disease_cures(
    disease_id: str,
    lang: str = "ar",
    display_name: Optional[str] = None,
) -> dict[str, list[str]]:
    """
    Return grounded organic, chemical-advisory, and prevention steps for a disease_id.
    If the disease has no direct cure (viral / vascular), explicitly advise consulting
    an agricultural engineer.
    """
    prefix = f"[{display_name}] " if display_name else ""
    did = disease_id.lower()

    if did in _INCURABLE_DISEASE_IDS or "virus" in did or "mosaic" in did or "tylcv" in did or "wilt" in did:
        if lang == "ar":
            return {
                "organic": [f"{prefix}لا يوجد علاج شافٍ مباشر لهذا المرض (فيروسي/وعائي) — يُنصح باستشارة مهندس فلاحي لتأكيد التشخيص، واقتلاع النباتات المصابة بشدة وحرقها لمنع العدوى."],
                "chemical": [],
                "prevention": [f"{prefix}مكافحة الحشرات الناقلة (الذبابة البيضاء/المن) مبكراً واستخدام شتلات معتمدة ومقاومة مع استشارة مهندس فلاحي."],
            }
        if lang == "fr":
            return {
                "organic": [f"{prefix}Aucun traitement curatif direct n'existe pour cette maladie (virale/vasculaire) — consultez un ingénieur agronome et arrachez les plants sévèrement atteints."],
                "chemical": [],
                "prevention": [f"{prefix}Contrôler précocement les insectes vecteurs (aleurodes/pucerons) et utiliser des plants certifiés résistants."],
            }
        return {
            "organic": [f"{prefix}No direct curative treatment exists for this disease (viral/vascular) — consult an agricultural engineer and remove severely infected plants to stop spread."],
            "chemical": [],
            "prevention": [f"{prefix}Control insect vectors early and plant certified resistant varieties after consulting an agricultural engineer."],
        }

    if any(k in did for k in ("pest", "mite", "leafminer", "tuta", "fly", "rpw", "aculus", "white_scale")):
        if lang == "ar":
            return {
                "organic": [f"{prefix}الرش بزيت النيم أو صابون البوتاسيوم الزراعي عند الغروب، أو استخدام بكتيريا Bt ضد اليرقات."],
                "chemical": [f"{prefix}في حال شدة الإصابة، استشر مهندساً فلاحياً لاختيار مبيد حشري/أكاروسي مرخص والالتزام بفترة ما قبل الجني."],
                "prevention": [f"{prefix}تركيب مصائد فرمونية ولاصقة ومراقبة الجوانب السفلية للأوراق بانتظام."],
            }
        if lang == "fr":
            return {
                "organic": [f"{prefix}Pulvériser de l'huile de neem ou du savon noir horticole en soirée, ou du Bacillus thuringiensis (Bt) contre les chenilles."],
                "chemical": [f"{prefix}En cas de forte infestation, consultez un ingénieur agronome pour un insecticide/acaricide homologué."],
                "prevention": [f"{prefix}Installer des pièges à phéromones ou collants et inspecter régulièrement le revers des feuilles."],
            }
        return {
            "organic": [f"{prefix}Apply neem oil or horticultural potassium soap in the evening, or Bacillus thuringiensis (Bt) for caterpillars."],
            "chemical": [f"{prefix}If infestation is severe, consult an agricultural engineer for an approved insecticide/miticide and pre-harvest interval."],
            "prevention": [f"{prefix}Use sticky or pheromone traps and inspect leaf undersides regularly."],
        }

    if any(k in did for k in ("knot", "bacterial", "canker", "fire_blight", "blackleg", "gummosis")):
        if lang == "ar":
            return {
                "organic": [f"{prefix}تقليم وإزالة الأجزاء المصابة وحرقها بعيداً عن الحقل، وتعقيم أدوات التقليم، ثم الرش الوقائي بمستحضر نحاسي عضوي (أوكسي كلوريد النحاس) حسب توجيه مهندس فلاحي."],
                "chemical": [f"{prefix}استشر مهندساً فلاحياً لتحديد الرش النحاسي أو العلاجي المناسب وتجنب الرش أثناء الإزهار أو الحرارة المرتفعة."],
                "prevention": [f"{prefix}تجنب الجروح أثناء التقليم أو الجني، وتجنب الري بالرش العلوي، وتحسين تصريف التربة."],
            }
        if lang == "fr":
            return {
                "organic": [f"{prefix}Tailler et brûler les parties atteintes, désinfecter les outils de taille et appliquer un traitement cuprique préventif après avis d'un ingénieur agronome."],
                "chemical": [f"{prefix}Consultez un ingénieur agronome pour confirmer la formulation cuprique et la dose adaptée."],
                "prevention": [f"{prefix}Éviter les blessures de taille, proscrire l'irrigation par aspersion et améliorer le drainage."],
            }
        return {
            "organic": [f"{prefix}Prune and burn infected parts away from the field, disinfect tools, and apply preventive copper spray after consulting an agricultural engineer."],
            "chemical": [f"{prefix}Consult an agricultural engineer to confirm the appropriate copper or bactericide schedule."],
            "prevention": [f"{prefix}Avoid pruning wounds during wet weather, avoid overhead irrigation, and improve soil drainage."],
        }

    if did in ("citrus_nutrient_deficiency", "citrus_dry_leaf", "citrus_curl_leaf"):
        if lang == "ar":
            return {
                "organic": [f"{prefix}فحص رطوبة التربة والتهوية والبحث عن حشرات ماصة (من أو أكاروس) قبل أي تدخل، وتحسين المادة العضوية."],
                "chemical": [f"{prefix}استشر مهندساً فلاحياً لإجراء تحليل أوراق/تربة قبل إضافة أي سماد أو مبيد."],
                "prevention": [f"{prefix}انتظام الري وتجنب الإجهاد المائي والتسميد المتوازن."],
            }
        if lang == "fr":
            return {
                "organic": [f"{prefix}Vérifier l'humidité du sol, l'absence de ravageurs piqueurs-suceurs et enrichir en matière organique."],
                "chemical": [f"{prefix}Consultez un ingénieur agronome pour un diagnostic foliaire/sol avant tout apport."],
                "prevention": [f"{prefix}Maintenir une irrigation régulière et une fertilisation équilibrée."],
            }
        return {
            "organic": [f"{prefix}Check soil moisture and inspect undersides for sap-sucking pests before intervening; support soil organic matter."],
            "chemical": [f"{prefix}Consult an agricultural engineer for leaf/soil diagnostics before applying fertilizers or sprays."],
            "prevention": [f"{prefix}Maintain regular irrigation and balanced crop nutrition."],
        }

    # Default: fungal foliar / fruit / rust / mildew diseases
    if lang == "ar":
        return {
            "organic": [f"{prefix}إزالة الأوراق أو الثمار المصابة بشدة، وتحسين التهوية، والرش الوقائي بالكبريت الميكروني (للبياض/الصدأ) أو النحاس العضوي أو بيكربونات البوتاسيوم."],
            "chemical": [f"{prefix}عند انتشار البقع، استشر مهندساً فلاحياً لاختيار مبيد فطري مرخص (مع التناوب بين المواد الفعالة لتجنب المقاومة)."],
            "prevention": [f"{prefix}تجنب الري العلوي والري مساءً، وتقليل الكثافة النباتية، وتطبيق الدورة الزراعية."],
        }
    if lang == "fr":
        return {
            "organic": [f"{prefix}Retirer les feuilles/fruits très atteints, aérer la végétation et appliquer du soufre micronisé (oïdium/rouille) ou du cuivre homologué."],
            "chemical": [f"{prefix}En cas d'extension, consultez un ingénieur agronome pour un fongicide adapté en alternant les matières actives."],
            "prevention": [f"{prefix}Éviter l'irrigation par aspersion le soir, espacer les plants et pratiquer la rotation culturale."],
        }
    return {
        "organic": [f"{prefix}Remove heavily infected leaves/fruit, improve airflow, and apply micronized sulfur (mildew/rust) or approved organic copper."],
        "chemical": [f"{prefix}If spreading, consult an agricultural engineer for a registered fungicide and rotate active ingredients."],
        "prevention": [f"{prefix}Avoid overhead evening watering, maintain plant spacing, and practice crop rotation."],
    }
