# AgriLLM Vision v3 Remediation & Dataset Report

## 1. Root-Cause Verification (What Was Verified vs. Nuanced)

All seven points in the problem statement were verified against the original codebase before any changes were made:

1. **Wrong training label mappings — VERIFIED (with one nuance):**
   - `notebooks/train_plant_classifier.ipynb` (`EXACT_MAP`) and `scripts/prepare_multi_crop_dataset.py` (`DATASET_CLASS_MAPPING`) both mapped:
     - `Apple___Black_rot` -> `apple_fire_blight`
     - `Apple___Cedar_apple_rust` -> `apple_powdery_mildew` (and PlantDoc `Apple rust leaf` -> `apple_powdery_mildew` in `EXACT_MAP`)
     - `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` -> `grape_downy_mildew`
     - `Peach___Bacterial_spot` -> `peach_shot_hole`
     - `Orange___Haunglongbing_(Citrus_greening)` / `Citrus___Greening` -> `citrus_tristeza_chlorosis`
   - `EXACT_MAP` in `notebooks/train_plant_classifier.ipynb` also mapped `Tomato___Leaf_Mold` -> `tomato_septoria` and `Tomato___Target_Spot` -> `tomato_early_blight` (these two were omitted from `DATASET_CLASS_MAPPING` in `prepare_multi_crop_dataset.py`).
   - In `notebooks/train_plant_classifier.ipynb` cell 3, AgML `leaf blight` mapped to `potato_early_blight` and `anthracnose` mapped to `pepper_anthracnose` regardless of crop (and the cell even had an indentation bug in the `try` block around `agml_ds`).

2. **Almost no field photos reached training — VERIFIED:**
   - In `notebooks/train_plant_classifier.ipynb` cell 3, `PlantVillage` (`BrandonFors/Plant-Diseases-PlantVillage-Dataset`) was iterated first and capped at `MAX_PER_CLASS = 900`, followed by `AgML`, and only then `PlantDoc-Dataset`. Because `save_image()` returned early whenever `class_counts[canonical_cls] >= MAX_PER_CLASS`, every class already filled to 900 by PlantVillage/AgML skipped PlantDoc images.

3. **Classifier missing Tunisian crops & `unknown` class — PARTIALLY VERIFIED (nuance found):**
   - The active checkpoint (`checkpoints/vision_classifier.onnx`, `checkpoints/vision_classifier_classes.json`, 28 classes, 224px MobileNetV3-Large) had **no olive, date palm, wheat, or `unknown` class**.
   - **Nuance**: It *did* contain 3 citrus classes (`citrus_gummosis`, `citrus_leafminer`, `citrus_tristeza_chlorosis`), mapped under `"orange"` in `crop_map`, though it lacked `citrus_healthy`, `citrus_canker`, `citrus_black_spot`, etc.

4. **Inflated 99.14% val accuracy (`val_top1: 0.9914`) — VERIFIED:**
   - `notebooks/train_plant_classifier.ipynb` cell 4 used image-level `random_split(full_ds, [train_size, val_size])` rather than splitting by `leaf_grouping`, putting different photographs/orientations of the same physical leaf in both train and val.

5. **Preprocessing center-crop & missing EXIF transpose — VERIFIED:**
   - `src/agrillm/inference/vision_classifier.py` (`preprocess_image`) resized the shorter side to 224 and center-cropped without calling `ImageOps.exif_transpose()`, risking cropping peripheral lesions and mis-orienting mobile portrait photos.

6. **App-side gating, crop fallback, keyword overrides, swallowed errors, missing engine tag — VERIFIED:**
   - `VisionClassifier.format_candidates` returned `"healthy"` whenever `top_prob >= 0.60` without checking total disease probability mass.
   - `VisionClassifier.predict` checked `if crop_indices: valid_indices = crop_indices`, silently falling back to all 28 classes when a selected crop had no classes in the model.
   - `_parse_diagnose_json` in `src/agrillm/inference/llm_backend.py` allowed `has_actionable_diagnosis` / keyword heuristics to overwrite `diagnosis_status` from `"uncertain"` to `"preliminary"` and synthesize a `likely_disease`.
   - `GGUFGenerator.diagnose` wrapped the classifier fast-path in `except Exception: pass` and omitted `engine` and `top_probabilities` from responses.

7. **Broken retrain pipeline — VERIFIED:**
   - `notebooks/retrain_plant_vision.ipynb` passed `--data_dir data/vision_datasets/v2` (user submissions only, without base data).
   - `scripts/vision_registry.py` (`should_promote`) returned `True` when `current_metrics is None`, auto-promoting with no baseline champion.
   - `scripts/export_vision_dataset.py` used `r.get("user_label") or r.get("predicted_label")`, allowing uncorrected wrong predictions to become training labels.
   - `scripts/prepare_multi_crop_dataset.py` unconditionally overwrote `checkpoints/vision_classifier_classes.json`.

---

## 2. Environment & GPU Decision

- **Local machine**: NVIDIA GeForce MX450 (2 GB VRAM, CUDA driver 550.163.01), `.venv` has CPU-only PyTorch (`2.15.0+cpu`, `torch.cuda.is_available() == False`), and `torchvision` is not installed in `.venv`.
- **Decision**: Per Phase 0 instructions, **no training was run locally**. All training, temperature calibration, ONNX export, and parity checks are implemented in `scripts/train_vision_classifier.py` and packaged for **Google Colab (T4/A100 GPU)** in `notebooks/train_vision_v3_colab.ipynb`.
- **Backup**: Active checkpoints were backed up untouched to `checkpoints/vision_backup_20261218/`.

---

## 3. Data Inventory & Scope Decisions

Full scan results over 179,477 images (0 corrupt) are recorded in [VISION_DATA_INVENTORY.md](file:///home/kali/Desktop/projects/AgriLLM/docs/VISION_DATA_INVENTORY.md).

### Excluded Raw Sources
- **Augmented / duplicate lab folders**: `archive(1)` (175,767), `plant-diseases-dataset` (83,092), `Apple_Disease_Dataset` (9,721), `archive(8)/CitrusLeafPathology-14-Aug` (8,273), `archive(11)/date palm data` (2,631 nested duplicate), and augmented variants in `train/` (only un-augmented `IMG_*` originals from `Citrus_Canker_Diseases_Leaf_Orange` and `Young_Healthy_Leaf_Orange` were kept).
- **Out-of-scope crops (not in `disease_catalog.py`)**:
  - `banana leaf disease dataset` (7,393 images) -> **Out of scope**
  - `EggplantLeaf-ImageDataset` (1,338 images) -> **Out of scope**
- **Ambiguous Date Palm classes (`palm/Palm Leaves Dataset`)**:
  - Kept `Healthy` (800 raw images).
  - Excluded `Bug` (600), `Dubas` (800, files named `Mixed(...)`), and `Honey` (800) due to ambiguous/mixed symptom definitions lacking clean one-to-one catalog classes.
- **PlantDoc Corn classes**: Excluded (`Corn_*` not in `CROP_DISEASES`).

### `unknown` Class Composition & Sources
- **Out-of-scope PlantDoc field leaves**: Blueberry, Cherry, Raspberry, Soybean, Strawberry (451 deduplicated field images).
- **Non-plant images (399 images cached in `data/processed/nonplant_cache/`)**:
  - `timm/oxford-iiit-pet` (CC BY-SA 4.0) — animals
  - `ethz/food101` (Research & Open Use) — food/fruit/plates
  - `Bingsu/Human_Action_Recognition` — people/hands/everyday scenes
  - `zh-plus/tiny-imagenet` — buildings, vehicles, objects, scenes
  - Recorded with URLs and licenses in `data/vision_dataset_v3/SOURCES.md`.

---

## 4. Dataset v3 Summary (`data/vision_dataset_v3/` & `data/vision_frozen_test/`)

Built via `configs/vision_label_map.yaml` and `scripts/build_vision_dataset.py` (512px max side, EXIF-transposed RGB):
- **Classes**: `53` canonical classes (never merging distinct diseases).
- **Total images in `data/vision_dataset_v3/`**: `22,999` (`15,053` **field** + `7,946` **lab**).
- **Frozen field test (`data/vision_frozen_test/`)**: `2,153` **field-only** images (identical to the `field` subset of `test/`).
- **Deduplication**: Removed `4,338` exact SHA1 duplicates, `1,386` Roboflow augmentation duplicates, `1,336` exact dHash duplicates, and `32,050` excess PlantVillage lab images (capped at ~300/class by whole `leaf_grouping` clusters).
- **Leakage check**: Group-aware split (`leaf_grouping/leaf-map.json` + 64-bit dHash Hamming<=3 clusters) verified at **0 group leakage** across `train` / `val` / `test`.
- **Note on lab-only classes**: `apple_black_rot` (305 lab), `grape_esca` (300 lab), `grape_leaf_blight` (300 lab), `peach_bacterial_spot` (303 lab), `potato_healthy` (152 lab), and `tomato_target_spot` (300 lab) have 0 field photos in the downloaded archives (`frozen_field_test = 0` for those 6 classes). `tomato_spider_mites` has only 2 field photos (1 in frozen test).
- **User photo drop-in folder**: Created `data/vision_user_photos/<class>/` with a `README.md`.

---

## 5. Measured Baseline Metrics (Old 28-Class Model on Frozen Field Test)

Because no v3 model has been trained yet (CPU-only local environment), **only the existing 28-class model (`checkpoints/vision_backup_20261218/vision_classifier.onnx`) was evaluated**:

| Evaluation Split | Domain | Samples | Top-1 Acc | Macro-F1 | Diseased -> Healthy (Top-1) | Diseased -> Healthy (Gated >=0.85) | Unknown Rejection Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Old model on overlapping 20 classes | **field** | 419 | 0.2339 | 0.1721 | 0.1124 | 0.0000 | — |
| Old model on full frozen field test | **field** | 2,153 | 0.0455 | 0.0463 | 0.0835 | 0.0000 | 0.9766 (via `uncertain` gating) |
| Old model on full v3 test (field + lab) | **field + lab** | 3,314 | 0.2761 | 0.2529 | 0.0507 | 0.0000 | 0.9766 |
| Old model on v3 test (lab subset) | **lab** | 1,161 | 0.7037 | — | — | — | — |

> **Key takeaway**: Even on the 20 overlapping classes, the old model achieves **70.37% on lab test images** vs. only **23.39% (macro-F1 0.1721) on real field images**, confirming severe lab-to-field overfitting and label-mapping drift. (Note: v3 candidate metrics will be populated after running `notebooks/train_vision_v3_colab.ipynb` on a Colab GPU.)

---

## 6. App, Catalog & Retrain Pipeline Fixes

- **Shared preprocessing** (`src/agrillm/inference/vision_preprocess.py`): `EXIF transpose -> RGB -> pad_to_square -> resize 224 -> ImageNet normalize` + horizontal-flip TTA (`preprocess_image_tta`) + training augmentations (`RandomResizedCrop(0.35–1.0)`, flips, rotation, ColorJitter, blur, JPEG compression, `RandomErasing`, `composite_segmented_leaf`).
- **Config-driven thresholds** (`configs/vision_thresholds.json`): `temperature: 1.35`, `healthy_min_prob: 0.85`, `healthy_max_disease_sum: 0.12`, `preliminary_min_prob: 0.65`, `preliminary_min_margin: 0.15`, `unknown_min_prob: 0.40`, `use_tta: true`.
- **Classifier & API behavior** (`vision_classifier.py`, `llm_backend.py`, `server.py`, `uploads.py`):
  - Returns `engine` (`"classifier"`, `"vlm"`, or `"unavailable"`) and `top_probabilities` (top 3) in diagnosis payloads; logs classifier exceptions via `logger.exception` instead of `except Exception: pass`.
  - `"healthy"` requires `p(healthy) >= healthy_min_prob` AND `sum(p_disease) <= healthy_max_disease_sum`.
  - `unknown` or low-confidence predictions return `diagnosis_status="uncertain"`, `likely_disease=None`, `needs_better_photo=True`, and actionable photo guidance.
  - Unsupported crop filter no longer falls back silently to all classes; returns `"crop not supported by the photo classifier"` (or uses VLM strictly for labeled visual description with `diagnosis_status="uncertain"`, `likely_disease=null`).
  - `_parse_diagnose_json` removes keyword-heuristic promotion to `preliminary`/`healthy` (heuristics may add `low`-likelihood suggestions only), improves truncated-JSON repair, and raises default VLM `max_new_tokens` from `380` to `768`.
- **Catalog** (`src/agrillm/inference/disease_catalog.py`): Added all new v3 classes (olive mite, tomato mosaic/leaf mold/target spot, citrus HLB/melanose/anthracnose/bacterial blight/mites/curl/deficiency/dry leaf, date palm white scale/brown spots, wheat brown rust/mildew, grape leaf blight, apple black rot/cedar rust, peach bacterial spot) in Arabic, French, and English with conservative cures and `REVIEW_REQUIRED_DISEASES` flagging (`review_required: true` on candidates).
- **Retrain pipeline**:
  - `scripts/prepare_multi_crop_dataset.py` reads `configs/vision_label_map.yaml` and writes to `checkpoints/candidates/<version>/`.
  - `scripts/export_vision_dataset.py` exports verified `user_label` only (no fallback to `predicted_label`).
  - `scripts/vision_registry.py` never auto-promotes without a baseline; gates promotion on frozen field `macro_f1` AND `diseased_as_healthy_rate` + per-class recall check.
  - `scripts/retrain_vision_v3.py` & `notebooks/retrain_plant_vision.ipynb` merge base v3 + verified user submissions, register baseline champion first, and evaluate on `data/vision_frozen_test/`.

---

## 7. Known Weaknesses

1. **Colab GPU step still pending**: Local machine has CPU-only PyTorch / 2 GB MX450, so the v3 model has not been trained yet.
2. **Few field photos for 7 classes**: `apple_black_rot`, `grape_esca`, `grape_leaf_blight`, `peach_bacterial_spot`, `potato_healthy`, `tomato_target_spot` (0 field images) and `tomato_spider_mites` (2 field images) rely on PlantVillage lab photos until Tunisian field photos are added in `data/vision_user_photos/`.
3. **Small `olive_knot` sample size**: Only 38 unique images exist across raw archives (`26 train / 6 val / 6 frozen test`).
4. **Pre-existing unrelated test failure**: `tests/test_webapi_p7.py::test_offline_market_ingestion_and_radar_filters` (`assert 1 == 2`) failed on the full pytest run prior to final test-file edits (unrelated to vision).

---

## 8. Commands for Colab Training, Promotion & Rollback

### Step A: Package Dataset v3 for Google Colab
```bash
zip -rq vision_dataset_v3.zip data/vision_dataset_v3 data/vision_frozen_test
# Upload vision_dataset_v3.zip to Google Drive: MyDrive/AgriLLM/vision_dataset_v3.zip
# Open notebooks/train_vision_v3_colab.ipynb in Google Colab (T4 GPU) and run all cells.
```

### Step B: Review Candidate Metrics & Promote Locally
After copying `vision_v3/` outputs from Drive into `checkpoints/candidates/vision_v3/`:
```bash
cat checkpoints/candidates/vision_v3/eval_report.json
.venv/bin/python scripts/promote_vision_candidate.py \
  --candidate checkpoints/candidates/vision_v3 \
  --version vision_v3
```

### Step C: One-Command Rollback (if needed)
```bash
.venv/bin/python scripts/promote_vision_candidate.py \
  --rollback checkpoints/vision_backup_20261218
```
