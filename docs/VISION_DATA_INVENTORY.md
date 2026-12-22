# Vision Data Inventory (Phase 0)

- **GPU / CUDA check**: `torch=2.15.0+cpu, cuda_available=False`. Host has NVIDIA GeForce MX450 (2 GB VRAM, driver 550.163.01), while `.venv` has CPU-only PyTorch (`2.15.0+cpu`). Because 2 GB VRAM + CPU-only PyTorch is insufficient for full multi-class training, training is prepared for **Google Colab (T4/A100 GPU)**.
- **Zip archives**: All 16 `.zip` files in `new files/` are already extracted into matching directories (plus `archive(5).zip` -> `train/`, `archive(4).zip` -> `Wheat Disease Dataset/`, `archive(2).zip` -> `dataset/`, `archive(10).zip` -> `Citrus Leaf Disease Image/`, `archive(12).zip` -> `palm/`, `archive(7).zip` -> `banana leaf disease dataset/`, `archive(6).zip` -> `plant-diseases-dataset/`, `archive(9).zip` -> `Apple_Disease_Dataset/`).

## Excluded Datasets (Augmented / Duplicate Lab Data)

| Folder | Description | Status | Image Count |
|---|---|---|---|
| `archive(1)` | New Plant Diseases Dataset (Augmented PlantVillage) | EXCLUDED | 175,767 |
| `plant-diseases-dataset` | Plant Diseases Dataset (Augmented/Dup PlantVillage) | EXCLUDED | 83,092 |
| `Apple_Disease_Dataset` | Apple Disease Dataset (Augmented) | EXCLUDED | 9,721 |
| `archive(8)/CitrusLeafPathology-14-Aug` | CitrusLeafPathology-14-Aug (Augmented) | EXCLUDED | 8,273 |
| `archive(11)/date palm data` | archive(11) nested duplicate of Date Palm data | EXCLUDED | 2,631 |

## Scanned Datasets Summary

| Dataset | Folder | Role | Total Files | Corrupt | Unique SHA1 | Within-Dataset SHA1 Dups | Within-Dataset dHash Dups |
|---|---|---|---:|---:|---:|---:|---:|
| PlantDoc (archive 13 flat) | `archive(13)` | field | 2,248 | 0 | 2,238 | 4 | 6 |
| PlantDoc (archive 14 train/test) | `archive(14)` | field | 2,922 | 0 | 2,916 | 1 | 1 |
| Olive (archive 3 Roboflow) | `archive(3)` | field | 3,649 | 0 | 3,649 | 0 | 1 |
| Olive (dataset train/test) | `dataset` | field | 3,400 | 0 | 3,306 | 9 | 16 |
| Citrus (CitrusLeafPathology-14) | `archive(8)/CitrusLeafPathology-14/CitrusLeafPathology-14` | field | 4,247 | 0 | 3,365 | 882 | 1,067 |
| Citrus (Citrus Leaf Disease Image) | `Citrus Leaf Disease Image` | field | 607 | 0 | 607 | 0 | 0 |
| Citrus (archive 5 orange leaf sets) | `train` | field_augmented_mix | 38,432 | 0 | 38,432 | 0 | 30,372 |
| Wheat Disease Dataset | `Wheat Disease Dataset` | field | 999 | 0 | 999 | 0 | 0 |
| Date Palm (archive 11) | `archive(11)/Date Palm data` | field | 2,631 | 0 | 2,628 | 3 | 218 |
| Date Palm (Palm Leaves Dataset) | `palm/Palm Leaves Dataset` | field | 3,000 | 0 | 2,937 | 63 | 321 |
| PlantVillage (raw/color) | `PlantVillage-Dataset-master/raw/color` | lab | 54,305 | 0 | 54,284 | 21 | 22 |
| PlantVillage (raw/segmented) | `PlantVillage-Dataset-master/raw/segmented` | lab | 54,306 | 0 | 54,285 | 21 | 1,086 |
| Banana (Out of Scope) | `banana leaf disease dataset` | out_of_scope | 7,393 | 0 | 7,040 | 353 | 433 |
| Eggplant (Out of Scope) | `EggplantLeaf-ImageDataset` | out_of_scope | 1,338 | 0 | 1,337 | 1 | 524 |

## Cross-Dataset Overlap (Exact SHA1 & Perceptual dHash)

| Dataset A | Dataset B | Shared Exact SHA1s | Shared dHash Buckets |
|---|---|---:|---:|
| Banana (Out of Scope) | Citrus (CitrusLeafPathology-14) | 0 | 1 |
| Banana (Out of Scope) | Citrus (archive 5 orange leaf sets) | 0 | 1 |
| Banana (Out of Scope) | Date Palm (Palm Leaves Dataset) | 0 | 6 |
| Banana (Out of Scope) | Date Palm (archive 11) | 0 | 1 |
| Banana (Out of Scope) | PlantDoc (archive 13 flat) | 0 | 1 |
| Banana (Out of Scope) | PlantDoc (archive 14 train/test) | 0 | 1 |
| Banana (Out of Scope) | PlantVillage (raw/color) | 0 | 3 |
| Banana (Out of Scope) | PlantVillage (raw/segmented) | 0 | 5 |
| Citrus (Citrus Leaf Disease Image) | Date Palm (Palm Leaves Dataset) | 0 | 1 |
| Citrus (CitrusLeafPathology-14) | Citrus (archive 5 orange leaf sets) | 0 | 18 |
| Citrus (CitrusLeafPathology-14) | Date Palm (Palm Leaves Dataset) | 0 | 1 |
| Citrus (CitrusLeafPathology-14) | PlantVillage (raw/color) | 0 | 1 |
| Citrus (CitrusLeafPathology-14) | PlantVillage (raw/segmented) | 0 | 63 |
| Citrus (archive 5 orange leaf sets) | Olive (archive 3 Roboflow) | 0 | 3 |
| Citrus (archive 5 orange leaf sets) | Olive (dataset train/test) | 0 | 3 |
| Citrus (archive 5 orange leaf sets) | PlantVillage (raw/segmented) | 0 | 2 |
| Date Palm (Palm Leaves Dataset) | PlantVillage (raw/color) | 0 | 2 |
| Date Palm (Palm Leaves Dataset) | PlantVillage (raw/segmented) | 0 | 3 |
| Date Palm (archive 11) | PlantVillage (raw/color) | 0 | 1 |
| Date Palm (archive 11) | PlantVillage (raw/segmented) | 0 | 1 |
| Olive (archive 3 Roboflow) | Olive (dataset train/test) | 2,117 | 2,077 |
| PlantDoc (archive 13 flat) | PlantDoc (archive 14 train/test) | 1,809 | 1,797 |
| PlantDoc (archive 13 flat) | PlantVillage (raw/color) | 0 | 1 |
| PlantDoc (archive 13 flat) | PlantVillage (raw/segmented) | 0 | 1 |
| PlantDoc (archive 14 train/test) | PlantVillage (raw/color) | 0 | 1 |
| PlantDoc (archive 14 train/test) | PlantVillage (raw/segmented) | 0 | 1 |
| PlantVillage (raw/color) | PlantVillage (raw/segmented) | 0 | 1,470 |

## Per-Dataset & Per-Class Breakdown

### PlantDoc (archive 13 flat) (`archive(13)` — field)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Apple Scab Leaf` | 78 | 0 | 115x85 | 5184x5184 | 78 | 77 |
| `Apple leaf` | 77 | 0 | 440x331 | 3940x5312 | 77 | 77 |
| `Apple rust leaf` | 76 | 0 | 155x150 | 5312x4016 | 76 | 76 |
| `Bell_pepper leaf` | 49 | 0 | 230x286 | 3264x3888 | 49 | 49 |
| `Bell_pepper leaf spot` | 54 | 0 | 202x166 | 3366x4000 | 54 | 54 |
| `Blueberry leaf` | 97 | 0 | 335x300 | 5616x3744 | 96 | 96 |
| `Cherry leaf` | 45 | 0 | 350x300 | 5184x3264 | 45 | 44 |
| `Corn Gray leaf spot` | 61 | 0 | 200x191 | 5184x3456 | 61 | 61 |
| `Corn leaf blight` | 174 | 0 | 188x185 | 4608x5184 | 174 | 173 |
| `Corn rust leaf` | 102 | 0 | 185x200 | 3264x4272 | 102 | 102 |
| `Peach leaf` | 101 | 0 | 375x363 | 3387x3264 | 101 | 101 |
| `Potato leaf early blight` | 106 | 0 | 225x150 | 4000x3000 | 106 | 106 |
| `Potato leaf late blight` | 97 | 0 | 250x195 | 5760x3840 | 97 | 96 |
| `Raspberry leaf` | 111 | 0 | 400x335 | 3872x3264 | 111 | 110 |
| `Soyabean leaf` | 54 | 0 | 317x280 | 5184x4320 | 54 | 54 |
| `Squash Powdery mildew leaf` | 120 | 0 | 189x225 | 4320x4000 | 120 | 118 |
| `Strawberry leaf` | 84 | 0 | 450x335 | 5184x3456 | 84 | 84 |
| `Tomato Early blight leaf` | 75 | 0 | 150x150 | 3872x2978 | 75 | 73 |
| `Tomato Septoria leaf spot` | 138 | 0 | 143x137 | 6000x4000 | 137 | 133 |
| `Tomato leaf` | 54 | 0 | 401x273 | 4000x3888 | 54 | 54 |
| `Tomato leaf bacterial spot` | 96 | 0 | 150x150 | 4000x3264 | 96 | 96 |
| `Tomato leaf late blight` | 100 | 0 | 225x154 | 4416x3370 | 100 | 99 |
| `Tomato leaf mosaic virus` | 44 | 0 | 130x69 | 3648x2736 | 44 | 44 |
| `Tomato leaf yellow virus` | 69 | 0 | 115x159 | 4320x3405 | 68 | 68 |
| `Tomato mold leaf` | 79 | 0 | 115x85 | 6000x6000 | 79 | 79 |
| `Tomato two spotted spider mites leaf` | 2 | 0 | 960x720 | 960x720 | 2 | 2 |
| `grape leaf` | 53 | 0 | 400x448 | 4000x3264 | 53 | 53 |
| `grape leaf black rot` | 52 | 0 | 220x152 | 4160x3120 | 52 | 52 |

### PlantDoc (archive 14 train/test) (`archive(14)` — field)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Apple_Scab_Leaf` | 93 | 0 | 115x85 | 5184x5184 | 93 | 92 |
| `Apple_leaf` | 88 | 0 | 300x300 | 3940x3054 | 88 | 88 |
| `Apple_rust_leaf` | 106 | 0 | 155x150 | 5184x4016 | 106 | 106 |
| `Bell_pepper_leaf` | 42 | 0 | 230x286 | 2400x2400 | 42 | 42 |
| `Bell_pepper_leaf_spot` | 83 | 0 | 202x166 | 3000x3832 | 83 | 83 |
| `Blueberry_leaf` | 117 | 0 | 335x300 | 5616x3744 | 116 | 116 |
| `Cherry_leaf` | 57 | 0 | 350x300 | 5184x3456 | 57 | 56 |
| `Corn_Gray_leaf_spot` | 67 | 0 | 200x191 | 5184x3456 | 67 | 67 |
| `Corn_leaf_blight` | 194 | 0 | 188x185 | 4608x5184 | 194 | 193 |
| `Corn_rust_leaf` | 117 | 0 | 185x200 | 3264x4272 | 117 | 117 |
| `Peach_leaf` | 112 | 0 | 375x363 | 5472x3648 | 112 | 112 |
| `Potato_leaf_early_blight` | 171 | 0 | 225x150 | 4000x2992 | 171 | 171 |
| `Potato_leaf_late_blight` | 208 | 0 | 250x195 | 3284x3000 | 208 | 207 |
| `Raspberry_leaf` | 119 | 0 | 400x333 | 3872x3264 | 119 | 118 |
| `Soyabean_leaf` | 65 | 0 | 317x280 | 5184x4320 | 65 | 65 |
| `Squash_Powdery_mildew_leaf` | 130 | 0 | 189x225 | 4320x4000 | 130 | 128 |
| `Strawberry_leaf` | 96 | 0 | 450x335 | 5184x3456 | 96 | 96 |
| `Tomato_Early_blight_leaf` | 88 | 0 | 150x150 | 3872x2978 | 88 | 86 |
| `Tomato_Septoria_leaf_spot` | 157 | 0 | 143x137 | 5808x4000 | 157 | 155 |
| `Tomato_leaf` | 52 | 0 | 300x273 | 3872x2592 | 52 | 52 |
| `Tomato_leaf_bacterial_spot` | 110 | 0 | 150x150 | 4000x3264 | 110 | 110 |
| `Tomato_leaf_late_blight` | 111 | 0 | 225x154 | 4416x3370 | 111 | 108 |
| `Tomato_leaf_mosaic_virus` | 54 | 0 | 130x69 | 3648x2736 | 54 | 54 |
| `Tomato_leaf_yellow_virus` | 238 | 0 | 115x159 | 1600x1462 | 238 | 238 |
| `Tomato_mold_leaf` | 91 | 0 | 115x85 | 6000x6000 | 91 | 91 |
| `Tomato_two_spotted_spider_mites_leaf` | 2 | 0 | 960x720 | 960x720 | 2 | 2 |
| `grape_leaf` | 75 | 0 | 384x384 | 4000x3200 | 75 | 75 |
| `grape_leaf_black_rot` | 79 | 0 | 150x150 | 3439x3109 | 79 | 79 |

### Olive (archive 3 Roboflow) (`archive(3)` — field)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Aculus olearius` | 418 | 0 | 256x256 | 800x600 | 418 | 414 |
| `healthy` | 2,167 | 0 | 256x256 | 800x600 | 2,167 | 2,158 |
| `knot disease` | 38 | 0 | 168x121 | 3024x4032 | 38 | 38 |
| `olive peacock spot` | 1,026 | 0 | 800x600 | 800x600 | 1,026 | 1,012 |

### Olive (dataset train/test) (`dataset` — field)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Healthy` | 1,050 | 0 | 800x600 | 800x600 | 972 | 882 |
| `aculus_olearius` | 890 | 0 | 800x600 | 800x600 | 876 | 861 |
| `olive_peacock_spot` | 1,460 | 0 | 800x600 | 800x600 | 1,458 | 1,419 |

### Citrus (CitrusLeafPathology-14) (`archive(8)/CitrusLeafPathology-14/CitrusLeafPathology-14` — field)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Anthracnose` | 116 | 0 | 1000x1000 | 1000x1000 | 107 | 105 |
| `Bacterial Blight` | 180 | 0 | 1000x1000 | 1000x1000 | 105 | 105 |
| `Black Spot` | 336 | 0 | 256x256 | 256x256 | 169 | 169 |
| `Citrus Canker` | 516 | 0 | 256x256 | 1000x1000 | 360 | 359 |
| `Citrus Mite` | 100 | 0 | 640x480 | 640x480 | 89 | 89 |
| `Curl Leaf` | 398 | 0 | 640x480 | 700x700 | 377 | 342 |
| `Curl Virus` | 184 | 0 | 1000x1000 | 1000x1000 | 106 | 102 |
| `Deficiency Leaf` | 258 | 0 | 1000x1000 | 1000x1000 | 191 | 191 |
| `Dry leaf` | 305 | 0 | 640x480 | 1000x1000 | 304 | 303 |
| `Greening` | 359 | 0 | 256x256 | 256x256 | 204 | 201 |
| `Healthy` | 631 | 0 | 640x480 | 1000x1000 | 631 | 565 |
| `Melanose` | 137 | 0 | 256x256 | 1890x1417 | 130 | 128 |
| `Sooty Mould` | 541 | 0 | 700x700 | 1000x1000 | 478 | 430 |
| `Spider Mite` | 186 | 0 | 1000x1000 | 1000x1000 | 114 | 114 |

### Citrus (Citrus Leaf Disease Image) (`Citrus Leaf Disease Image` — field)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Black spot` | 169 | 0 | 256x256 | 256x256 | 169 | 169 |
| `Canker` | 163 | 0 | 256x256 | 256x256 | 163 | 163 |
| `Greening` | 204 | 0 | 256x256 | 256x256 | 204 | 204 |
| `Healthy` | 58 | 0 | 256x256 | 256x256 | 58 | 58 |
| `Melanose` | 13 | 0 | 256x256 | 1890x1417 | 13 | 13 |

### Citrus (archive 5 orange leaf sets) (`train` — field_augmented_mix)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Citrus_Canker_Diseases_Leaf_Orange` | 11,248 | 0 | 256x256 | 256x256 | 11,248 | 2,044 |
| `Citrus_Nutrient_Deficiency_Yellow_Leaf_Orange` | 12,800 | 0 | 256x256 | 256x256 | 12,800 | 2,620 |
| `Healthy_Leaf_Orange` | 6,384 | 0 | 256x256 | 256x256 | 6,384 | 1,684 |
| `Multiple_Diseases_Leaf_Orange` | 4,800 | 0 | 256x256 | 256x256 | 4,800 | 849 |
| `Young_Healthy_Leaf_Orange` | 3,200 | 0 | 256x256 | 256x256 | 3,200 | 507 |

### Wheat Disease Dataset (`Wheat Disease Dataset` — field)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `BrownRust` | 128 | 0 | 567x319 | 709x1260 | 128 | 128 |
| `Healthy` | 122 | 0 | 567x319 | 709x1260 | 122 | 122 |
| `Mildew` | 161 | 0 | 709x478 | 850x1261 | 161 | 161 |
| `Septoria` | 349 | 0 | 709x471 | 738x1066 | 349 | 349 |
| `YellowRust` | 239 | 0 | 709x399 | 709x1065 | 239 | 239 |

### Date Palm (archive 11) (`archive(11)/Date Palm data` — field)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `brown spots` | 470 | 0 | 192x192 | 350x350 | 470 | 448 |
| `healthy` | 1,203 | 0 | 192x192 | 350x350 | 1,202 | 1,052 |
| `white scale` | 958 | 0 | 192x192 | 350x350 | 956 | 913 |

### Date Palm (Palm Leaves Dataset) (`palm/Palm Leaves Dataset` — field)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Bug` | 600 | 0 | 892x892 | 896x896 | 541 | 501 |
| `Dubas` | 800 | 0 | 892x892 | 896x896 | 797 | 755 |
| `Healthy` | 800 | 0 | 896x896 | 896x896 | 800 | 707 |
| `Honey` | 800 | 0 | 892x892 | 1792x1792 | 799 | 735 |

### PlantVillage (raw/color) (`PlantVillage-Dataset-master/raw/color` — lab)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Apple___Apple_scab` | 630 | 0 | 256x256 | 256x256 | 630 | 630 |
| `Apple___Black_rot` | 621 | 0 | 256x256 | 256x256 | 621 | 621 |
| `Apple___Cedar_apple_rust` | 275 | 0 | 256x256 | 256x256 | 275 | 275 |
| `Apple___healthy` | 1,645 | 0 | 256x256 | 256x256 | 1,638 | 1,638 |
| `Blueberry___healthy` | 1,502 | 0 | 256x256 | 256x256 | 1,502 | 1,502 |
| `Cherry_(including_sour)___Powdery_mildew` | 1,052 | 0 | 256x256 | 256x256 | 1,052 | 1,052 |
| `Cherry_(including_sour)___healthy` | 854 | 0 | 256x256 | 256x256 | 854 | 854 |
| `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 513 | 0 | 256x256 | 256x256 | 513 | 513 |
| `Corn_(maize)___Common_rust_` | 1,192 | 0 | 256x256 | 256x256 | 1,192 | 1,189 |
| `Corn_(maize)___Northern_Leaf_Blight` | 985 | 0 | 256x256 | 256x256 | 985 | 984 |
| `Corn_(maize)___healthy` | 1,162 | 0 | 256x256 | 256x256 | 1,162 | 1,161 |
| `Grape___Black_rot` | 1,180 | 0 | 256x256 | 256x256 | 1,180 | 1,180 |
| `Grape___Esca_(Black_Measles)` | 1,383 | 0 | 256x256 | 256x256 | 1,383 | 1,383 |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | 1,076 | 0 | 256x256 | 256x256 | 1,076 | 1,076 |
| `Grape___healthy` | 423 | 0 | 256x256 | 256x256 | 423 | 423 |
| `Orange___Haunglongbing_(Citrus_greening)` | 5,507 | 0 | 256x256 | 256x256 | 5,507 | 5,507 |
| `Peach___Bacterial_spot` | 2,297 | 0 | 256x256 | 256x256 | 2,297 | 2,297 |
| `Peach___healthy` | 360 | 0 | 256x256 | 256x256 | 360 | 360 |
| `Pepper,_bell___Bacterial_spot` | 997 | 0 | 256x256 | 256x256 | 997 | 997 |
| `Pepper,_bell___healthy` | 1,478 | 0 | 256x256 | 256x256 | 1,478 | 1,478 |
| `Potato___Early_blight` | 1,000 | 0 | 256x256 | 256x256 | 1,000 | 1,000 |
| `Potato___Late_blight` | 1,000 | 0 | 256x256 | 256x256 | 1,000 | 1,000 |
| `Potato___healthy` | 152 | 0 | 256x256 | 256x256 | 152 | 152 |
| `Raspberry___healthy` | 371 | 0 | 256x256 | 256x256 | 371 | 371 |
| `Soybean___healthy` | 5,090 | 0 | 256x256 | 256x256 | 5,090 | 5,090 |
| `Squash___Powdery_mildew` | 1,835 | 0 | 256x256 | 256x256 | 1,835 | 1,835 |
| `Strawberry___Leaf_scorch` | 1,109 | 0 | 256x256 | 256x256 | 1,109 | 1,108 |
| `Strawberry___healthy` | 456 | 0 | 256x256 | 256x256 | 456 | 456 |
| `Tomato___Bacterial_spot` | 2,127 | 0 | 256x256 | 256x256 | 2,127 | 2,127 |
| `Tomato___Early_blight` | 1,000 | 0 | 256x256 | 256x256 | 1,000 | 1,000 |
| `Tomato___Late_blight` | 1,909 | 0 | 256x256 | 256x256 | 1,901 | 1,899 |
| `Tomato___Leaf_Mold` | 952 | 0 | 256x256 | 256x256 | 952 | 952 |
| `Tomato___Septoria_leaf_spot` | 1,771 | 0 | 256x256 | 256x256 | 1,771 | 1,771 |
| `Tomato___Spider_mites Two-spotted_spider_mite` | 1,676 | 0 | 256x256 | 256x256 | 1,676 | 1,676 |
| `Tomato___Target_Spot` | 1,404 | 0 | 256x256 | 256x256 | 1,404 | 1,404 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 5,357 | 0 | 256x256 | 256x256 | 5,357 | 5,356 |
| `Tomato___Tomato_mosaic_virus` | 373 | 0 | 256x256 | 256x256 | 373 | 373 |
| `Tomato___healthy` | 1,591 | 0 | 256x256 | 256x256 | 1,585 | 1,585 |

### PlantVillage (raw/segmented) (`PlantVillage-Dataset-master/raw/segmented` — lab)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Apple___Apple_scab` | 630 | 0 | 256x256 | 256x256 | 630 | 630 |
| `Apple___Black_rot` | 621 | 0 | 256x256 | 256x256 | 621 | 620 |
| `Apple___Cedar_apple_rust` | 275 | 0 | 256x256 | 256x256 | 275 | 274 |
| `Apple___healthy` | 1,645 | 0 | 256x256 | 256x256 | 1,638 | 1,637 |
| `Blueberry___healthy` | 1,502 | 0 | 256x256 | 256x256 | 1,502 | 1,496 |
| `Cherry_(including_sour)___Powdery_mildew` | 1,052 | 0 | 256x256 | 256x256 | 1,052 | 1,040 |
| `Cherry_(including_sour)___healthy` | 854 | 0 | 256x256 | 256x256 | 854 | 841 |
| `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 513 | 0 | 256x256 | 256x256 | 513 | 513 |
| `Corn_(maize)___Common_rust_` | 1,192 | 0 | 256x256 | 256x256 | 1,192 | 1,188 |
| `Corn_(maize)___Northern_Leaf_Blight` | 985 | 0 | 256x256 | 256x256 | 985 | 983 |
| `Corn_(maize)___healthy` | 1,162 | 0 | 256x256 | 256x256 | 1,162 | 1,160 |
| `Grape___Black_rot` | 1,180 | 0 | 256x256 | 256x256 | 1,180 | 1,180 |
| `Grape___Esca_(Black_Measles)` | 1,384 | 0 | 256x256 | 256x256 | 1,384 | 1,383 |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | 1,076 | 0 | 256x256 | 256x256 | 1,076 | 1,076 |
| `Grape___healthy` | 423 | 0 | 256x256 | 256x256 | 423 | 423 |
| `Orange___Haunglongbing_(Citrus_greening)` | 5,507 | 0 | 256x256 | 256x256 | 5,507 | 5,385 |
| `Peach___Bacterial_spot` | 2,297 | 0 | 256x256 | 466x512 | 2,297 | 2,249 |
| `Peach___healthy` | 360 | 0 | 256x256 | 256x256 | 360 | 357 |
| `Pepper,_bell___Bacterial_spot` | 997 | 0 | 256x256 | 256x256 | 997 | 997 |
| `Pepper,_bell___healthy` | 1,478 | 0 | 256x256 | 256x256 | 1,478 | 1,473 |
| `Potato___Early_blight` | 1,000 | 0 | 256x256 | 256x256 | 1,000 | 1,000 |
| `Potato___Late_blight` | 1,000 | 0 | 256x256 | 256x256 | 1,000 | 1,000 |
| `Potato___healthy` | 152 | 0 | 256x256 | 256x256 | 152 | 152 |
| `Raspberry___healthy` | 371 | 0 | 256x256 | 256x256 | 371 | 370 |
| `Soybean___healthy` | 5,090 | 0 | 256x256 | 256x256 | 5,090 | 5,070 |
| `Squash___Powdery_mildew` | 1,835 | 0 | 256x256 | 256x256 | 1,835 | 1,835 |
| `Strawberry___Leaf_scorch` | 1,109 | 0 | 256x256 | 470x512 | 1,109 | 1,109 |
| `Strawberry___healthy` | 456 | 0 | 256x256 | 256x256 | 456 | 456 |
| `Tomato___Bacterial_spot` | 2,127 | 0 | 256x256 | 256x256 | 2,127 | 2,121 |
| `Tomato___Early_blight` | 1,000 | 0 | 256x256 | 256x256 | 1,000 | 1,000 |
| `Tomato___Late_blight` | 1,909 | 0 | 256x256 | 256x256 | 1,901 | 1,886 |
| `Tomato___Leaf_Mold` | 952 | 0 | 256x256 | 256x256 | 952 | 948 |
| `Tomato___Septoria_leaf_spot` | 1,771 | 0 | 256x256 | 256x256 | 1,771 | 1,766 |
| `Tomato___Spider_mites Two-spotted_spider_mite` | 1,676 | 0 | 256x256 | 335x512 | 1,676 | 1,633 |
| `Tomato___Target_Spot` | 1,404 | 0 | 256x256 | 256x256 | 1,404 | 1,402 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 5,357 | 0 | 256x256 | 256x256 | 5,357 | 5,348 |
| `Tomato___Tomato_mosaic_virus` | 373 | 0 | 256x256 | 256x256 | 373 | 370 |
| `Tomato___healthy` | 1,591 | 0 | 256x256 | 256x256 | 1,585 | 1,465 |

### Banana (Out of Scope) (`banana leaf disease dataset` — out_of_scope)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Cordana` | 742 | 0 | 224x224 | 640x640 | 738 | 687 |
| `Healthy` | 2,002 | 0 | 150x113 | 640x640 | 1,988 | 1,957 |
| `Panama Disease` | 1,122 | 0 | 288x288 | 1024x768 | 1,122 | 1,110 |
| `Yellow and Black Sigatoka` | 3,527 | 0 | 150x113 | 1024x1024 | 3,192 | 3,191 |

### Eggplant (Out of Scope) (`EggplantLeaf-ImageDataset` — out_of_scope)

| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |
|---|---:|---:|---|---|---:|---:|
| `Healthy` | 267 | 0 | 4000x6000 | 4000x6000 | 267 | 167 |
| `Insect Pest` | 189 | 0 | 3456x5184 | 4000x6000 | 189 | 128 |
| `Leaf Spot` | 232 | 0 | 4000x4000 | 6000x6000 | 232 | 125 |
| `Mosaic Virus` | 189 | 0 | 3456x5184 | 4000x6000 | 189 | 123 |
| `Small Leaf` | 225 | 0 | 3456x5184 | 4000x6000 | 225 | 139 |
| `Wilt` | 236 | 0 | 4000x6000 | 4000x6000 | 235 | 132 |

## Corrupt / Unreadable Files

None detected.
