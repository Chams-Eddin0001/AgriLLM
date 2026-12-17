# AgriLLM Plant-Vision Pipeline & Continuous Improvement

## 1. Current Model Audit (`checkpoints/vision_classifier.onnx`)
- **Classes (28 classes across 8 crop groups + general)**:
  - `apple_fire_blight`, `apple_healthy`, `apple_powdery_mildew`, `apple_scab`
  - `citrus_gummosis`, `citrus_leafminer`, `citrus_tristeza_chlorosis`
  - `cucurbit_powdery_mildew`
  - `grape_black_rot`, `grape_downy_mildew`, `grape_esca`, `grape_healthy`
  - `leaf_chewing_pest` (general)
  - `peach_healthy`, `peach_shot_hole`
  - `pepper_anthracnose`, `pepper_bacterial_spot`, `pepper_healthy`
  - `potato_early_blight`, `potato_healthy`, `potato_late_blight`
  - `tomato_bacterial_spot`, `tomato_early_blight`, `tomato_healthy`, `tomato_late_blight`, `tomato_septoria`, `tomato_spider_mites`, `tomato_tylcv`
- **Reported Validation Accuracy (`checkpoints/vision_classifier_classes.json`)**: `val_top1 = 0.9914` (measured on the validation split of the base training dataset).
- **Training Datasets & Licenses**:
  - **PlantVillage** (Hughes & Salathé): **CC0 1.0 Universal (Public Domain)** — lab/controlled-background leaf images.
  - **Additional crop datasets** referenced in `scripts/prepare_multi_crop_dataset.py` (Olive Tree Disease, Wheat/Barley Rust, Citrus/Date Palm): licenses vary by upstream Kaggle/Roboflow/academic source and must be verified per download before redistributing weights or datasets.
- **Known Weakness (Lab-to-Field Domain Gap)**:
  - Models trained predominantly on clean, uniform-background lab images (PlantVillage) achieve >99% validation accuracy on held-out lab splits but generalize poorly to real Tunisian field photos with variable lighting, soil/sky backgrounds, shadows, multiple overlapping leaves, and camera motion blur.

## 2. Inference Fixes Implemented
- **Word-boundary disease heuristics** (`_has_keyword_boundary` in `src/agrillm/inference/llm_backend.py`): prevents substring false positives (e.g. `"hole"` matching `"whole"`).
- **Temperature scaling** (`temperature = 1.35` default in `VisionClassifier.predict`): softens overconfident softmax probabilities before thresholding.
- **Confidence & Non-plant Gating**: explicitly supports `not_plant`, `healthy`, `preliminary`, and `uncertain` (`"uncertain, please send a clearer photo or ask an engineer"`), returning top-3 candidates with a mandatory agricultural-engineer disclaimer.

## 3. Opt-In Data Engine & Active Learning
- After each diagnosis, the user can mark **Correct** or **Wrong**, optionally enter the right label, and **opt-in** (`consent_to_train`, **OFF by default**) to share the EXIF-stripped photo.
- Consented samples are stored in `vision_submissions` with `review_status = 'pending'`.
- **Admin Review (`/admin/vision`)**: restricted to `admin_users` (never `user_metadata`), sorted by active learning priority (user-disagreed + lowest-confidence samples first).
- **Safety Rule**: Unreviewed (`pending`) or `rejected` samples are **never** used for training. Account or photo deletion excludes removed photos from all future exports.

## 4. Retraining, Promotion Gate & Rollback
1. **Export verified dataset**:
   ```bash
   PYTHONPATH=src .venv/bin/python scripts/export_vision_dataset.py --version v2 --out_dir data/vision_datasets
   ```
2. **Train & evaluate on frozen held-out test set** (or run `notebooks/retrain_plant_vision.ipynb` on Colab/Kaggle):
   ```bash
   PYTHONPATH=.:src .venv/bin/python scripts/train_vision_classifier.py \
     --data_dir data/vision_datasets/v2 \
     --test_dir data/vision_frozen_test \
     --epochs 12 --version v2
   ```
   - Uses field-style augmentations (`RandomResizedCrop`, flips, rotation, affine, color jitter) and inverse-frequency class weights.
   - Outputs `vision_classifier_metrics.json` with overall accuracy, per-class precision/recall, confusion matrix, and Expected Calibration Error (ECE).
   - **Promotion Gate**: A candidate model is promoted to `checkpoints/vision_classifier.onnx` **only** if it beats the current active model on the frozen test set with no per-class recall regression > 2%.
3. **One-Command Rollback**:
   ```bash
   PYTHONPATH=. .venv/bin/python scripts/vision_registry.py rollback --version v1
   ```
