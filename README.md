# AI-Based Early Detection of Pancreatic Cancer from CT Scans

An end-to-end **medical imaging & radiomics research pipeline** for pancreatic segmentation, tumor mass localization, 3D physical volumetry, radiomics risk classification, and exploratory radiogenomic/immunotherapy modeling on abdominal portal-venous CT scans.

---

## Architecture

```text
CT Volume (.nii.gz, Hounsfield Units + NIfTI Affine/Spacing)
        │
        ▼
Abdominal Soft-Tissue HU Windowing [-100, +240 HU] & 2.5D Slab Extraction [z-1, z, z+1]
        │
        ▼
2.5D / 3-Class ResNet34 U-Net (Dice + Focal Loss, Leakage-Free Patient Splits)
        │
        ▼
Aligned 3D NIfTI Masks (Pancreas + Tumor) & True Physical Volumetry (mm³ / mL)
        │
        ▼
3D Radiomics Extraction (PyRadiomics YAML + Pure-NumPy 3D Shape/First-Order/GLCM Engine)
        │
        ▼
Cross-Validated Calibrated XGBoost Pipeline (GroupKFold by Patient ID)
        │
        ▼
Structured Cancer Risk & Exploratory Immunotherapy Research Report (JSON)
```

---

## Key Capabilities & Engineering Highlights

* **Physically Calibrated CT Preprocessing:** Fixed abdominal soft-tissue Hounsfield Unit windowing (`[-100, 240] HU`) across volumes rather than per-slice min-max scaling, preserving soft-tissue contrast in the presence of bone or stents.
* **2.5D Volumetric Context & Leakage-Free Splits:** Extracts 3-slice slabs (`[z-1, z, z+1]`) matching pretrained ImageNet RGB encoders natively, samples negative slices to suppress out-of-organ false positives, and partitions `train` / `val` / `test` strictly by **patient ID**.
* **Imbalance-Aware Segmentation:** Trains binary or unified 3-class (`0`: background, `1`: pancreas, `2`: tumor) U-Nets with **Dice + Focal / Weighted Cross-Entropy Loss**, `CosineAnnealingLR`, CUDA AMP mixed precision, and validation **Dice / IoU** checkpointing.
* **NIfTI Spatial Fidelity:** Reconstructs 3D segmentation masks preserving the input scan's NIfTI `affine` and `header`, computing physical lesion volume (`mL`) directly from header voxel spacing (`header.get_zooms()`).
* **Dual-Engine 3D Radiomics & Grouped CV:** Supports standardized **PyRadiomics** (`1×1×1 mm` B-spline resampling, `binWidth: 25`) with a built-in **pure-NumPy 3D shape/intensity/GLCM fallback** (compatible out-of-the-box with Python 3.12+ without C compilers), paired with a patient-grouped (`GroupKFold`) `scikit-learn` + `XGBoost` pipeline.

---

## Project Structure

```text
pancreatic-cancer-detection/
├── config.py                                       # Central paths, HU windowing, 2.5D slabs, patient splits
├── data_processing/
│   ├── preprocess_dataset.py                       # NIfTI -> HU-windowed 2.5D PNGs + manifest.csv + splits.json
│   └── create_tumor_dataset.py                     # Tumor-specific slice dataset builder
├── training/
│   ├── dataset.py                                  # CTSegmentationDataset / PancreasDataset (2.5D & 2D)
│   ├── tumor_dataset.py                            # TumorDataset wrapper
│   ├── metrics.py                                  # Dice, IoU, Sensitivity, Specificity & DiceFocalLoss
│   ├── train_unet.py                               # Unified pancreas / tumor / 3-class U-Net trainer
│   ├── train_tumor_unet.py                         # Tumor U-Net CLI entrypoint
│   ├── predict.py                                  # Single-slice inference & overlay export
│   └── test_loader.py                              # Dataset sanity checker
├── inference/
│   ├── analyze_ct_volume.py                        # Full 3D CT segmentation, physical volume (mL) & NIfTI export
│   ├── visualize_segmentation.py                   # Whole-pancreas + tumor HU-windowed slice overlay
│   └── visualize_tumor.py                          # Peak-area tumor lesion visualization
├── radiomics_pipeline/
│   ├── radiomics_params.yaml                       # Standardized PyRadiomics extraction config
│   ├── radiomics_feature_extraction.py             # Cohort & single-scan 3D radiomics extractor
│   ├── train_xgboost.py                            # GroupKFold cross-validated Scaler + XGBoost trainer
│   └── predict_cancer_risk.py                      # Calibrated risk probability inference
├── immunotherapy/
│   ├── tme_score.py                                # Z-scored / calibrated TME stromal hostility proxy
│   ├── antigen_predictor.py                        # Exploratory CAR-T target hypothesis ranking
│   ├── crs_risk.py                                 # Preclinical CRS research signal estimation
│   └── immune_pipeline.py                          # Research report orchestrator
├── pipeline/
│   └── full_pipeline.py                            # End-to-end single-CT (--ct) or batch-CSV (--csv) CLI
├── tests/
│   └── test_pipeline.py                            # Automated regression & unit test suite
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Create a virtual environment & install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
```

### 2. Dataset layout

Download the **Medical Segmentation Decathlon — Task07_Pancreas** dataset from <https://medicaldecathlon.com/> and place it under `data/Task07_Pancreas/`:

```text
data/
├── Task07_Pancreas/
│   ├── imagesTr/      # pancreas_001.nii.gz ...
│   └── labelsTr/      # pancreas_001.nii.gz (0=BG, 1=pancreas, 2=tumor)
└── Healthy_Controls/  # Optional external normal pancreas CTs (e.g., NIH Pancreas-CT)
    ├── images/
    └── masks/
```

---

## How to Run

All scripts run cleanly from the repository root with configurable CLI arguments (`--help` on any script):

### 1. Preprocess 3D CT scans into HU-windowed 2.5D slices & patient splits
```bash
python data_processing/preprocess_dataset.py
python data_processing/create_tumor_dataset.py
```

### 2. Train segmentation models (binary cascade or unified 3-class U-Net)
```bash
# Option A: Train pancreas + tumor U-Nets
python training/train_unet.py --task pancreas --epochs 25
python training/train_tumor_unet.py --epochs 25

# Option B: Train a single unified 3-class U-Net (0=BG, 1=pancreas, 2=tumor)
python training/train_unet.py --task multiclass --epochs 30
```

### 3. Run 3D CT volume segmentation & physical tumor volumetry
```bash
python inference/analyze_ct_volume.py --ct data/Task07_Pancreas/imagesTr/pancreas_001.nii.gz
```

### 4. Extract 3D radiomics & train cross-validated XGBoost classifier
```bash
python radiomics_pipeline/radiomics_feature_extraction.py
python radiomics_pipeline/train_xgboost.py
```

### 5. Run the full end-to-end pipeline (raw CT scan → JSON report)
```bash
# Single 3D CT scan end-to-end
python pipeline/full_pipeline.py --ct data/Task07_Pancreas/imagesTr/pancreas_001.nii.gz

# Or batch evaluation across extracted radiomics CSV
python pipeline/full_pipeline.py --csv processed_dataset/radiomics_features.csv
```

### 6. Run automated tests
```bash
pytest -v
# or without pytest installed:
python -m unittest discover -s tests -v
```

---

## Optional: Purging Historical Binary Bloat Before Pushing

Dataset PNGs (`tumor_dataset/`), virtual environment files (`medical_env/`), and `.pth` checkpoints are now untracked and ignored in `.gitignore`. If you also want to strip their ~448 MB footprint from **past** Git commits before pushing to GitHub, run [`git-filter-repo`](https://github.com/newren/git-filter-repo):

```bash
pip install git-filter-repo
git filter-repo --invert-paths --path medical_env --path tumor_dataset --path training/models
```

---

## Disclaimer

This repository is strictly for **computational research and educational purposes**. It is **not a medical device** and must **never** be used for clinical diagnosis, prognosis, or treatment selection.

## Author

**Sijumary Johnson** — <sijumary20cool@gmail.com>
