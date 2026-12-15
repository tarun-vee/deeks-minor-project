# TerrainMatch — Interactive Research Dashboard

**Application:** TerrainMatch (*Terrain Intelligence & GPS-Denied Localization Research Platform*)  
**Research Project:** Deep-Learning Based Terrain Profile Matching for Robust GPS-Denied Navigation

---

## Overview

TerrainMatch is a local Streamlit + Plotly dashboard covering all verified artifacts from **Phases 1 through 6** across **8 interactive sections**:

1. **Overview (`1. Overview`):** Verified Candidate D dataset scope, Phases 1–6 pipeline status, Phase 6 headline findings, Copernicus GLO-30 DSM metadata, and explicit simulation limitations.
2. **Terrain Dataset Explorer (`2. Terrain Dataset Explorer`):** Interactive downsampled DEM heatmaps (`region2_masked.tif` and `region2_utm.tif`), the 12 Candidate D `700 × 700` geographic blocks, and split-level elevation/roughness distributions.
3. **Elevation Profile Explorer (`3. Elevation Profile Explorer`):** 64-sample (`3,780 m`) 1D elevation trajectories across Train/Val/Test, 8-heading compass (`0°–315°`), and raw/demeaned/residual comparisons.
4. **Noise Analysis (`4. Noise Analysis`):** Interactive inspection of all 18 precomputed conditions in `region2_conditions.npz` (clean, Gaussian noise, sparsification, bias, drift, combined) with residual plots and RMSE/MAE/max-deviation metrics.
5. **Baseline Performance (`5. Baseline Performance`):** Phase 4 conventional benchmark tables, automated observations, and interactive plots from `results/baseline_val.csv` and `results/baseline_test.csv`.
6. **CNN Models (`6. CNN Models`):** Phase 5 standalone Classification CNN (`414,357` params, 4,565 location cells, epoch 15) and Contrastive CNN (`117,632` params, symmetric InfoNCE `T = 0.1`, epoch 3), encoder architecture diagram, 4 online augmentations, and 15-epoch loss/validation curves from `results/training/*.csv`.
7. **Model Evaluation (`7. Model Evaluation`):** Complete Phase 6 6-method comparison (`mse_raw`, `mse_demean`, `ncc`, `mad_demean`, `cnn_cls`, `cnn_con`) across all 18 conditions and both Validation and Test splits using `results/phase6/*.csv`, robustness sweeps, generalization parity, inference speed comparison, and verified findings.
8. **Matching Demo (`8. Matching Demo`):** Live Top-5 retrieval against 295,704 clean database profiles supporting all 4 conventional metrics (`src/baselines.py`) and both trained 1D CNN encoders (`src/evaluate_cnn.py` with cached per-split DB embeddings).

---

## Setup & Launch (Windows 11 PowerShell)

1. From the project root (`tan_project/`), activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell execution policy blocks activation, run in the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

2. Ensure dependencies are installed (`requirements.txt` already includes `streamlit==1.67.0`, `plotly==7.2.0`, `torch==2.15.0`):

```powershell
pip install -r requirements.txt
```

3. Launch the dashboard:

```powershell
streamlit run app.py
```

Or launch directly with the virtual environment Python without activating:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit (default `http://localhost:8501`).

---

## Required Project Artifacts (Strictly Read-Only)

- `configs/project_config.json`
- `data/processed/region2_utm.tif` and `data/processed/region2_masked.tif`
- `data/processed/region2_blocks.json` and active `region2_b*.npy` files
- `data/processed/region2_dataset.npz` and `data/processed/region2_conditions.npz`
- `results/baseline_val.csv` and `results/baseline_test.csv`
- `models/cls.pt` and `models/con.pt`
- `results/training/cls_history.csv` and `results/training/con_history.csv`
- `results/phase6/cnn_val.csv`, `cnn_test.csv`, `comparison_val.csv`, `comparison_test.csv`, and `summary_metrics.csv`

No source datasets, trained checkpoints, or evaluation CSVs are modified when running TerrainMatch.
