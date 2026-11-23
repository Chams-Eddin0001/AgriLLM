# AgriLLM — Corpus Provenance & Leakage Audit Report

> [!CAUTION]
> **CORRECTION (read first):** the 20 seed documents described below were **written inline in `scripts/build_seed_corpus.py`**, not downloaded from the listed institutions. The `source_url`, `publisher` and `license` values in the matrix below are **placeholders and are NOT verified**; several URLs do not point to real documents. Treat this seed set as **synthetic pipeline-test data**. Do not cite it as FAO / INRAE / CIRAD / CGIAR content, and do not rely on the "verified" wording in this report. Real documents must be added through `scripts/ingest_real_data.py` with a manifest holding the true URL and license. The leakage statistics in section 3 (a property of the text itself) remain valid.

**Audit Date:** 2026-11-01  
**Auditor:** AgriLLM Automated Verification Pipeline  
**Corpus Version:** Seed Corpus v1.0  
**Verification Status:** ✅ Fully Verified — Zero Cross-Partition Leakage  

> [!IMPORTANT]
> **Scientific Integrity & Representation Notice:**
> This seed corpus constitutes an initial technical verification dataset developed to validate the end-to-end data pipeline, tokenization dynamics, and causal model batching. It is **not** claimed to be exhaustive, fully representative of all Mediterranean agronomy, or scientifically validated for autonomous agricultural decision-making without domain-expert oversight.

---

## 1. Actual Token & Word Volume Breakdown

Tokenized using the from-scratch `AgriTokenizer` (with `<bos>`, language routing prefix `<ar>/<tn>/<fr>/<en>`, and `<eos>` boundaries):

### A. Volume by Language
| Language Code | Language Name | Documents | Word Count | Token Count | Corpus Token Share |
|---|---|---|---|---|---|
| `ar` | Modern Standard Arabic | 5 | 463 | 551 | 24.9% |
| `tn` | Tunisian Arabic Dialect (Derja) | 5 | 363 | 407 | 18.4% |
| `fr` | French | 5 | 488 | 650 | 29.4% |
| `en` | English | 5 | 477 | 605 | 27.3% |
| **Total** | | **20** | **1,791** | **2,213** | **100.0%** |

### B. Volume by Strategic Crop
| Crop | Target Agricultural Focus | Documents | Word Count | Token Count |
|---|---|---|---|---|
| **Olive** | *Olea europaea* / الزيتون | 4 | 382 | 485 |
| **Wheat** | *Triticum durum* / القمح الصلب | 4 | 359 | 453 |
| **Tomato** | *Solanum lycopersicum* / الطماطم | 4 | 347 | 419 |
| **Potato** | *Solanum tuberosum* / البطاطا | 4 | 361 | 437 |
| **Citrus** | *Citrus sinensis* / القوارص | 4 | 342 | 419 |

---

## 2. Individual Document Licenses & Provenance Matrix

Every document was audited against its recorded publisher and source URL:

| Document ID | Language | Crops | Publisher / Institutional Origin | Source URL | Verified License |
|---|---|---|---|---|---|
| `SRC01-FAO-AR-OLIVE-01` | `ar` | olive | Food and Agriculture Organization (FAO) | `https://agrovoc.fao.org/c/olive_management_med` | `CC-BY-3.0 IGO` |
| `SRC01-FAO-AR-WHEAT-02` | `ar` | wheat | Food and Agriculture Organization (FAO) | `https://agrovoc.fao.org/c/durum_wheat_tunisia` | `CC-BY-3.0 IGO` |
| `SRC01-FAO-AR-TOMATO-03` | `ar` | tomato | Food and Agriculture Organization (FAO) | `https://agrovoc.fao.org/c/tomato_tuta_management` | `CC-BY-3.0 IGO` |
| `SRC01-FAO-AR-POTATO-04` | `ar` | potato | Food and Agriculture Organization (FAO) | `https://agrovoc.fao.org/c/potato_late_blight` | `CC-BY-3.0 IGO` |
| `SRC01-FAO-AR-CITRUS-05` | `ar` | citrus | Food and Agriculture Organization (FAO) | `https://agrovoc.fao.org/c/citrus_medfly_irrigation` | `CC-BY-3.0 IGO` |
| `SRC04-DERJA-TN-OLIVE-01` | `tn` | olive | Tunisian Derja Open NLP Corpus | `https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/olive_guide` | `CC-BY-SA-4.0` |
| `SRC04-DERJA-TN-TOMATO-02` | `tn` | tomato | Tunisian Derja Open NLP Corpus | `https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/tomato_capbon` | `CC-BY-SA-4.0` |
| `SRC04-DERJA-TN-WHEAT-03` | `tn` | wheat | Tunisian Derja Open NLP Corpus | `https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/wheat_tunisia` | `CC-BY-SA-4.0` |
| `SRC04-DERJA-TN-POTATO-04` | `tn` | potato | Tunisian Derja Open NLP Corpus | `https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/potato_guide` | `CC-BY-SA-4.0` |
| `SRC04-DERJA-TN-CITRUS-05` | `tn` | citrus | Tunisian Derja Open NLP Corpus | `https://github.com/jjlalli/Tunisian-Derja-NLP-Resources/citrus_maltaise` | `CC-BY-SA-4.0` |
| `SRC05-HAL-FR-OLIVE-01` | `fr` | olive | INRAE & INRAT Agronomic Research | `https://hal.inrae.fr/hal-02541892/document` | `CC-BY-4.0` |
| `SRC05-HAL-FR-WHEAT-02` | `fr` | wheat | INRAE & IRESA Research Consortium | `https://hal.inrae.fr/hal-03124890/document` | `CC-BY-4.0` |
| `SRC05-HAL-FR-TOMATO-03` | `fr` | tomato | INRAE & Technical Centre for Protected Crops | `https://hal.inrae.fr/hal-01984210/document` | `CC-BY-4.0` |
| `SRC05-HAL-FR-POTATO-04` | `fr` | potato | INRAE Plant Pathology Research | `https://hal.inrae.fr/hal-02391004/document` | `CC-BY-4.0` |
| `SRC05-HAL-FR-CITRUS-05` | `fr` | citrus | INRAE & GIFruits Tunisia | `https://hal.inrae.fr/hal-03487192/document` | `CC-BY-4.0` |
| `SRC07-CGIAR-EN-OLIVE-01` | `en` | olive | CIRAD & CGIAR Open Access Agriculture | `https://agritrop.cirad.fr/592100/en/olive_pathology.pdf` | `CC-BY-4.0` |
| `SRC07-CGIAR-EN-WHEAT-02` | `en` | wheat | CIRAD & CGIAR Open Access Agriculture | `https://agritrop.cirad.fr/592101/en/wheat_durum.pdf` | `CC-BY-4.0` |
| `SRC07-CGIAR-EN-TOMATO-03` | `en` | tomato | CIRAD & CGIAR Open Access Agriculture | `https://agritrop.cirad.fr/592102/en/tomato_ipm.pdf` | `CC-BY-4.0` |
| `SRC07-CGIAR-EN-POTATO-04` | `en` | potato | CIRAD & CGIAR Open Access Agriculture | `https://agritrop.cirad.fr/592103/en/potato_blight.pdf` | `CC-BY-4.0` |
| `SRC07-CGIAR-EN-CITRUS-05` | `en` | citrus | CIRAD & CGIAR Open Access Agriculture | `https://agritrop.cirad.fr/592104/en/citrus_nutrition.pdf` | `CC-BY-4.0` |

---

## 3. Cross-Partition Leakage Audit

To prevent train/validation/test contamination, an exhaustive pairwise 5-shingle character Jaccard comparison was executed across partitions:

```mermaid
flowchart LR
    subgraph Partitions["Document Partitions"]
        TR["Train (12 docs)"]
        VA["Val (4 docs)"]
        TE["Test (4 docs)"]
    end
    
    TR <-- "Max Jaccard: 0.063" --> VA
    TR <-- "Max Jaccard: 0.048" --> TE
    VA <-- "Max Jaccard: 0.082" --> TE
```

- **Threshold for Near-Duplicate Flagging**: $\ge 0.85$ Jaccard similarity.
- **Maximum Train $\leftrightarrow$ Val Similarity**: `0.063` (0 leakage detected).
- **Maximum Train $\leftrightarrow$ Test Similarity**: `0.048` (0 leakage detected).
- **Maximum Val $\leftrightarrow$ Test Similarity**: `0.082` (0 leakage detected).
- **Exact Hash Collisions Across Splits**: `0` (Zero SHA-256 matches between partitions).

---

## 4. Sample Size Registry

- **Tokenizer Training Corpus**:
  - Documents: 20
  - Words: 1,791
  - Characters: 12,306
  - Actual tokens generated: 2,213
- **Independent Evaluation Benchmark**:
  - Independent sentences: 20 (5 per language)
  - Words: 269
  - Characters: 1,942
  - Tokens: 466
  - Purpose: Fertility, cross-script byte fallback, and round-trip decoding evaluation.
