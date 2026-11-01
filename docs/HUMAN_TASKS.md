# AgriLLM — Human-in-the-Loop Task Registry

This document lists all tasks, decisions, permissions, and contacts that strictly require human intervention, judgment, or authorization. The automated engineering agent will **never** execute these tasks, contact third parties, or accept legal terms on your behalf.

---

## 1. Dataset Permissions & Institutional Agreements

The following repositories and datasets require human verification of terms of use, licensing confirmation, or formal written permission before inclusion in training sets:

| Target Resource / Institution | Material Description | Action Required by You | Status |
|---|---|---|---|
| **IRESA (Institution de la Recherche et de l'Enseignement Supérieur Agricoles - Tunisia)** | Institutional research repository, theses, scientific technical sheets (*fiches techniques*) | Review open-access policies at [iresa.agrinet.tn](http://www.iresa.agrinet.tn). Determine if automated text mining requires prior authorization. | 🟡 Pending review |
| **INRAT (Institut National de la Recherche Agronomique de Tunisie)** | Crop-specific technical guides (olive, durum wheat, citrus, date palm, tomato diseases) | Verify copyright notices on INRAT publications and technical bulletins. | 🟡 Pending review |
| **ONAGRI (Observatoire National de l'Agriculture - Tunisia)** | Agricultural statistics, seasonal crop bulletins, phytosanitary alerts | Review terms of service for downloading agricultural bulletins and circulars. | 🟡 Pending review |
| **FAO Document Repository (Food and Agriculture Organization)** | Open access technical reports, AGROVOC multilingual thesaurus, crop ecological manuals | Confirm CC BY-NC-SA or CC BY 3.0 IGO status for selected publications. Note non-commercial clauses. | 🟢 Open Access (verify CC variant) |
| **CABI (Centre for Agriculture and Bioscience International)** | Plantwise crop disease factsheets | Check open-access vs subscription boundaries on factsheets. Obtain explicit permission if scraping. | 🔴 High-priority verification |
| **INRAE (Institut National de Recherche pour l'Agriculture, l'Alimentation et l'Environnement - France)** | Agronomic research publications (Data INRAE, Hal-INRAE) | Confirm Etalab 2.0 or CC BY licensing for harvested papers and open datasets. | 🟢 Open Access (verify per-doc) |

---

## 2. Documents Requiring Expert Agricultural Validation

Automated scrapers or public web corpora may contain contradictory or outdated agronomic recommendations. The following document domains must be reviewed by you or domain experts before entering the fine-tuning/evaluation stages:

1. **Chemical Pesticide & Fungicide Dosages**:
   - Any dosage rates, active ingredient restrictions, or withholding periods (PHI - Pre-Harvest Intervals) must be cross-checked against the official Tunisian homologation catalog (*Catalogue des Produits Phytosanitaires Homologués en Tunisie*).
   - Automated generation of chemical mixing advice carries safety risks; an agricultural engineer must review all symptom-to-treatment mapping tables.

2. **Fertilization & Irrigation Schedules**:
   - Nitrogen/Phosphorus/Potassium (NPK) ratios specific to Tunisian alkaline/calcareous soils and saline water conditions (e.g., Medjerda valley vs. Central/Southern Tunisia) must be reviewed.

3. **Tunisian Dialect Agricultural Terminology**:
   - Dialectal terms (Derja) for diseases, weeds, and tree parts (e.g., "الزبوج" for wild olive, "الدودة" for borer larvae, "عين الطاووس" for peacock spot *Spilocaea oleagina*, "التيباس" for blight) must be validated by native agriculturalists.

---

## 3. Potential Agricultural Experts & Institutions to Contact

When you decide to request dataset permissions, domain-expert interviews, or validation of AgriLLM outputs, here is the curated contact and institution list for Tunisia:

### Tunisian National Institutions:
- **INRAT** (Institut National de la Recherche Agronomique de Tunisie)
  - Location: Rue Hédi Karray, Ariana, Tunisia
  - Scope: Field crops (durum wheat), olive arboriculture, plant pathology.
- **IRESA** (Institution de la Recherche et de l'Enseignement Supérieur Agricoles)
  - Website: `www.iresa.agrinet.tn`
  - Scope: Coordinates all agricultural higher education institutions and laboratories in Tunisia.
- **INAT** (Institut National Agronomique de Tunisie)
  - Location: 43 Avenue Charles Nicolle, Tunis
  - Scope: Agronomic engineering, plant protection, water & soil resources.
- **Institut de l'Olivier** (Sfax & Zarzis)
  - Scope: Olive tree cultivation, irrigation, pest management (*Prays oleae*, *Bactrocera oleae*), oil quality.
- **DGPCQPA** (Direction Générale de la Protection et du Contrôle de la Qualité des Produits Agricoles)
  - Scope: Official phytosanitary regulations, quarantine pests (*Xylella fastidiosa* surveillance).

### International Organizations with Tunisian Offices:
- **FAO Tunisia Office** (Bureau Sous-Régional de la FAO pour l'Afrique du Nord, Tunis)
  - Scope: Water scarcity programs, cereal resilience, agro-ecological transition.
- **ICARDA** (International Center for Agricultural Research in the Dry Areas)
  - Regional office in Tunis / Ariana.
  - Scope: Drought-tolerant barley and wheat varieties suited to North Africa.

---

## 4. Human Approval Checkpoints

Before moving between project phases, explicit human approval is logged here:

- [x] **Mission 1 Initial Audit & Architecture**: Approved on 2026-11-01.
- [x] **Git Repository Initialization**: Approved on 2026-11-01 (commit `625852d`).
- [ ] **Data Acquisition Plan Approval**: Pending your review of `docs/DATA_ACQUISITION_PLAN.md`.
- [ ] **Corpus Seed Ingestion Approval**: Pending inspection of seed documents and license clearance.
- [ ] **Tokenizer Vocabulary Review**: Pending verification of tokenizer vocabulary on Arabic/Derja/French/English samples.
