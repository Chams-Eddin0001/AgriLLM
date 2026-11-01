# AgriLLM — Data Acquisition & Corpus Engineering Plan

**Version:** 1.0  
**Phase:** Phase 2 — Corpus Engineering & Tokenizer Development  
**Author:** AgriLLM Research Team  
**Status:** Ready for Human Review & Sign-Off  

---

## 1. Executive Summary & Strategy

AgriLLM requires a balanced, high-quality multilingual corpus specifically tailored to agricultural knowledge in North Africa and internationally, with a strong focus on Tunisian agriculture.

Because we are training our own tokenizer and decoder-only model from scratch:
1. **The Tokenizer Corpus** must represent the target vocabulary distribution across all 4 languages (Arabic, Tunisian Derja, French, English) and specialized agricultural terminology.
2. **The Pretraining Corpus** will expand upon this seed corpus to supply sufficient tokens for autoregressive pretraining.
3. **No Private or Unlicensed Data** will be ingested. Every document must have a documented source URL, license, language tag, and SHA-256 fingerprint.

---

## 2. Target Crops & Agronomic Knowledge Taxonomy

The initial corpus collection prioritizes five strategic crops critical to Tunisian and Mediterranean agriculture:

```mermaid
flowchart TD
    A["AgriLLM Core Agricultural Scope"] --> B["Olive (الزيتون / Olivier)"]
    A --> C["Tomato (الطماطم / Tomate)"]
    A --> D["Wheat (القمح / Blé)"]
    A --> E["Potato (البطاطا / Pomme de terre)"]
    A --> F["Citrus (القوارص / Agrumes)"]

    B --> B1["Bactrocera oleae (ذباب الزيتون), Prays oleae (عثة الزيتون), Spilocaea oleagina (عين الطاووس), Xylella fastidiosa"]
    C --> C1["Tuta absoluta (حفارة الطماطم), Phytophthora infestans (اللفحة المتأخرة), Tomato Yellow Leaf Curl Virus (TYLCV)"]
    D --> D1["Puccinia striiformis (الصدأ الأصفر), Septoria tritici (تبقع الأوراق), Mycosphaerella graminicola"]
    E --> E1["Phytophthora infestans, Phthorimaea operculella (فراشة درنات البطاطا), Scab (الجرب)"]
    F --> F1["Ceratitis capitata (ذبابة الفاكهة), Citrus tristeza virus (CTV), Mal secco (مرض السيكو)"]
```

### Knowledge Domains:
1. **Biology & Cultivar Taxonomy**: Varieties suited to Tunisia (e.g., Chemlali and Chétoui olives; Karim, Khiar, and Razak durum wheat; Maltaise orange).
2. **Pathology & Phytosanitary Protection**: Symptoms, causal agents (fungal, bacterial, viral, nematode, insect), life cycles, and integrated pest management (IPM).
3. **Soil & Fertilization**: Alkaline/calcareous soils, organic matter deficits, salinity tolerance, macronutrients (N, P, K), micronutrients (Fe, Zn, B).
4. **Hydraulics & Irrigation**: Drip irrigation (*goutte-à-goutte*), deficit irrigation (*irrigation déficitaire*), water salinity thresholds ($dS/m$).
5. **Local Practices & Seasonal Calendar**: Ploughing, pruning (*taille*), flowering, fruit set, harvesting, storage, and regional governorates (Cap Bon, Medjerda Valley, Sahel, Sfax, Sidi Bouzid).

---

## 3. Language Balance & Target Distribution

To ensure balanced representation in the tokenizer and language model, the corpus is structured around a target distribution:

| Language | Code | Target Tokenizer Ratio | Scope & Role |
|---|---|---|---|
| **Modern Standard Arabic** | `ar` | 35% | Formal agricultural scientific literature, FAO guides, national extension bulletins. |
| **Tunisian Arabic Dialect** | `aeb` / `ar-TN` | 20% | Farmer terminology, dialectal pest names, local cultivation practices, field Q&A. |
| **French** | `fr` | 25% | Tunisian technical sheets (INRAT, INRAT/IRESA bulletins), INRAE agronomic research, Mediterranean agronomical papers. |
| **English** | `en` | 20% | International plant pathology taxonomy (APS, CABI open summaries), scientific botanical descriptions, FAO global standards. |

---

## 4. Candidate Data Sources Matrix

Every source has been evaluated for license status, language availability, and direct relevance:

| Source ID | Source Name & Institution | URL / Repository | Primary Language(s) | License Status | Relevance & Content |
|---|---|---|---|---|---|
| `SRC-01` | **FAO AGROVOC Multilingual Thesaurus** | `agrovoc.fao.org` | AR, FR, EN | CC BY 3.0 IGO | 40,000+ aligned agricultural concepts; perfect for tokenizer vocabulary alignment. |
| `SRC-02` | **Agridata / data.gov.tn** | `agridata.tn`, `data.gov.tn` | FR, AR | Open Government Data (Tunisia) | Official Tunisian agricultural statistics, production areas, governorate distributions. |
| `SRC-03` | **Wikipedia Agricultural Subsets** | Wikimedia Dumps / API | AR, FR, EN | CC BY-SA 4.0 / CC BY-SA 3.0 | Curated Wikipedia articles strictly covering the 5 target crops, botany, diseases, soils, and irrigation. |
| `SRC-04` | **Tunisian Derja Open Corpora** | `hamzabouajila/tunisian-derja-unified-raw-corpus`, `Syrinesmati/tunisian-dialect-corpus` | Tunisian Arabic (`aeb`) | CC BY-SA 4.0 / Open Research | Authentic dialectal texts to train tokenizer subwords on Tunisian morphology and phonology. |
| `SRC-05` | **Open-Access Agricultural Research Papers** | HAL-INRAE, Zenodo (`zenodo.org`), OpenDOAR | FR, EN | CC BY / Etalab 2.0 / Open Access | Full-text open agronomic papers covering Mediterranean olive, cereal, and citrus pathology. |
| `SRC-06` | **Tunisian Extension Factsheets (Fiches Techniques)** | INRAT, IRESA, CTV (Centres Techniques) | FR, AR | Public Institutional (Pending formal review in `HUMAN_TASKS.md`) | Crop management guides for olive pruning, durum wheat fertilization, citrus protection. |
| `SRC-07` | **Open Food & Agricultural Terminology (NALT, CGIAR)** | `agritrop.cirad.fr`, CGIAR Open Data | EN, FR | CC BY 4.0 | Agricultural taxonomy, pest classifications, soil categorization. |

---

## 5. Text Normalization & Cleaning Pipeline Architecture

Multilingual agricultural text requires careful text cleaning to avoid vocabulary fragmentation:

```mermaid
flowchart LR
    Raw["Raw Document"] --> Extract["Text Extraction (PDF / HTML / Text / JSON)"]
    Extract --> LangDet["Language Identification (AR, TN, FR, EN)"]
    LangDet --> Norm["Script-Specific Normalization"]
    Norm --> Dedup["Deduplication (Exact & MinHash SHA-256)"]
    Dedup --> Filter["Quality & Length Filtering"]
    Filter --> Clean["Clean Processed Corpus (JSONL)"]
```

### A. Arabic Normalization Rules (`normalize_arabic`):
- **Diacritics (Tashkeel)**: Strip short vowels (Fatha, Damma, Kasra, Sukun, Tanwin, Shadda optional) for standard vocabulary learning, but preserve hamza distinctions where phonemically critical.
- **Tatweel (Kashida)**: Remove elongation characters (`ـ` / `\u0640`).
- **Alef Normalization**: Standardize variants (`أ`, `إ`, `آ` $\rightarrow$ `ا`) or keep standardized representation to prevent vocabulary explosion while maintaining readability.
- **Yaa / Alef Maqsura**: Normalize final `ى` and `ي` according to dialectal rules.
- **Taa Marbuta**: Preserve `ة` distinct from `ه` (essential in agricultural terms like `تربة`, `زراعة`, `حشرة`).

### B. Tunisian Dialect Handling:
- Retain Arabic script representation of Derja.
- Separate code-switched Latin/Arabizi into a dedicated normalization pass; prioritize standard Arabic script for the core tokenizer.
- Preserve dialectal affixes (e.g., progressive `قاعد`, negation `ما...ش`, future `باش`).

### C. French Normalization Rules:
- **Strictly preserve all accents**: `é, è, ê, ë, à, â, î, ï, ô, ù, û, ç, œ, æ`. Normalizing accents away ruins technical French agronomic terms (e.g., *blé*, *sécheresse*, *bactériose*).
- Normalize typographic quotes (`« », “ ”`) to standard quotes.
- Standardize elision apostrophes (`l'olivier`, `d'irrigation`).

### D. English Normalization Rules:
- Unicode quotation mark and hyphen normalization (convert en-dash `–` and em-dash `—` to standard ASCII hyphens or uniform tokens).
- Retain scientific binomial nomenclature intact (e.g., *Phytophthora infestans*, *Olea europaea*).

---

## 6. Document Provenance & Metadata Schema

Every document ingested into `data/raw/` and processed into `data/processed/` must conform to the following JSONL metadata schema:

```json
{
  "doc_id": "SRC01-AGROVOC-AR-00042",
  "source_id": "SRC-01",
  "source_url": "https://agrovoc.fao.org/...",
  "publisher": "Food and Agriculture Organization (FAO)",
  "license": "CC BY 3.0 IGO",
  "language": "ar",
  "subject_category": "plant_pathology",
  "crops": ["olive", "citrus"],
  "publication_date": "2024-01-15",
  "collection_date": "2026-11-01",
  "processing_status": "clean",
  "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "text": "مرض تبقع عين الطاووس في الزيتون يتسبب فيه الفطر Spilocaea oleagina..."
}
```

---

## 7. Tokenizer Training Specifications

- **Algorithm**: Byte-Pair Encoding (BPE) via HuggingFace `tokenizers`.
- **Target Vocabulary Size**: 8,000 tokens (for experimental/research baseline).
- **Byte Fallback**: Enabled (ensures zero unknown-token errors on out-of-vocabulary UTF-8 characters).
- **Special Tokens**:
  - `<pad>`: Padding token (ID: 0)
  - `<unk>`: Unknown token (ID: 1)
  - `<bos>`: Beginning of sequence (ID: 2)
  - `<eos>`: End of sequence (ID: 3)
  - `<ar>`: Language indicator: Modern Standard Arabic (ID: 4)
  - `<tn>`: Language indicator: Tunisian Derja (ID: 5)
  - `<fr>`: Language indicator: French (ID: 6)
  - `<en>`: Language indicator: English (ID: 7)
  - `<crop>`: Domain concept indicator (ID: 8)
- **Evaluation Criteria**:
  1. *Round-trip exact reconstruction* (`decode(encode(text)) == text`).
  2. *Fertility rate* (tokens per word): target $\le 2.0$ for English/French, $\le 2.5$ for Arabic and Tunisian Derja.
  3. *Unknown token rate*: 0% (due to byte-level BPE fallback).

---

## 8. Immediate Implementation Steps for Phase 2

1. **Step 1**: Implement text cleaning and normalization modules in `src/agrillm/data/normalizer.py`.
2. **Step 2**: Implement the JSONL metadata writer and deduplication logic in `src/agrillm/data/corpus.py`.
3. **Step 3**: Curate a high-density, multi-language seed corpus (Arabic, Tunisian Derja, French, English) covering the 5 target crops.
4. **Step 4**: Implement the BPE tokenizer training and evaluation pipeline in `src/agrillm/tokenizer/bpe_tokenizer.py`.
5. **Step 5**: Execute unit and evaluation tests in `tests/test_tokenizer.py` and `tests/test_normalizer.py`.
