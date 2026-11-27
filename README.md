# Deep-Learning Based Terrain Profile Matching for Robust GPS-Denied Navigation

M.Tech Minor Project investigating whether lightweight 1D convolutional neural networks—trained with supervised location-cell classification or symmetric InfoNCE contrastive learning—improve terrain-profile localization in GPS-denied environments compared with conventional DEM correlation baselines.

## Current Project Status

- **Implemented:** Phase 1 environment setup and documentation, Phase 2 DEM preprocessing cleanup and Candidate D (`candidate_d_v1`) geographic splitting (`6` train / `3` val / `3` test), Phase 3 symmetric `[MARGIN, size - MARGIN)` trajectory generation (`region2_dataset.npz`) and independent-seed noise condition generation (`region2_conditions.npz`), and Phase 4 full `3,000`-query conventional baseline benchmarks (`results/baseline_val.csv`, `results/baseline_test.csv`, `results/figures/`).
- **Pending:** **CNN model development (`src/cnn_utils.py`, `src/train.py`)**, **CNN comparative evaluation (`src/evaluate_cnn.py`)**, ablation studies, and final report/demonstration.
- **Important:** No CNN models or trained checkpoints exist in the repository yet.

## Dataset Description

- **Primary Dataset (`region2`):** Copernicus DEM GLO-30 covering ~97.6 km × 99.6 km of coastal Karnataka and the Western Ghats (`74.60°–75.50° E`, `13.00°–13.90° N`, `3240 × 3240` pixels, `EPSG:4326`), reprojected to `EPSG:32643` at `30 m` resolution and partitioned into `12` spatially separated `700 × 700` pixel blocks (`6` train, `3` val, `3` test) with `128`-pixel (`3,840 m`) gaps.
- **Debugging Dataset (`region1`):** Smaller ~12.4 km × 8.8 km inland Copernicus GLO-30 subset (`413 × 286` pixels) retained for quick testing.
- See [data/DATASET_METADATA.md](data/DATASET_METADATA.md) for complete verified raster metadata, NPZ array shapes, and data lineage.

## Directory Structure

```text
tan_project/
|-- .venv/                          # Local Python 3.13 virtual environment
|-- configs/
|   |-- project_config.json         # Established project paths and terrain-matching parameters
|-- data/
|   |-- DATASET_METADATA.md         # Verified DEM metadata, processed inventory, and lineage
|   |-- raw/                        # Original Copernicus GLO-30 GeoTIFFs (region1.tif, region2.tif)
|   |-- processed/                  # Projected/masked DEMs, block splits, dataset & condition NPZs
|-- results/                        # Intermediate baseline CSV and DEM/split diagnostic PNGs
|-- src/
|   |-- check_environment.py        # Phase 1 read-only environment & PyTorch verification script
|   |-- inspect_dem.py              # Region1 GeoTIFF inspection helper (config-driven, __main__ guarded)
|   |-- dem_utils.py                # Shared config loader and UTM reprojection utilities (no side effects on import)
|   |-- process_regions.py          # Reprojects region1 & region2 to auto-UTM 30 m
|   |-- mask_sea.py                 # Connected-component sea masking for region2_utm.tif
|   |-- make_splits.py              # Geographic 700x700 block splitting (Candidate D joint terrain balance)
|   |-- trajectories.py             # Profile sampling (64 x 60 m) and 120 m reference DB builder
|   |-- noise.py                    # Noise, bias, drift, and sparsification condition generator
|   |-- baselines.py                # Conventional matching (MSE raw/demean, NCC, MAD demean)
|-- requirements.txt                # Pinned direct dependencies
|-- README.md
```

## Environment Setup & Dependency Installation

### 1. Create and Activate Virtual Environment (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation due to execution policy, use a temporary process-scoped bypass in the current terminal without changing global security settings:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Install Core Dependencies

Standard installation (CPU PyTorch baseline on Windows):

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional GPU installation: `torch==2.15.0` from standard PyPI defaults to CPU execution on Windows. If you have an NVIDIA GPU and wish to install CUDA-enabled PyTorch for later CNN training, install `torch` from PyTorch's CUDA wheel index before/after installing the remaining dependencies (e.g., `pip install torch --index-url https://download.pytorch.org/whl/cu128`, choosing the CUDA wheel tag supported by your driver). CPU execution remains the baseline requirement.

### 3. Verify Environment

Run the Phase 1 verification script (read-only; does not modify datasets or results):

```powershell
.\.venv\Scripts\python.exe src\check_environment.py
```

## Existing Pipeline Scripts

Run all commands from the project root (`tan_project/`). Note: `src/check_environment.py` (Phase 1), `src/make_splits.py` (Phase 2 Stage B), `src/trajectories.py`, `src/noise.py` (Phase 3), and `src/baselines.py` / `src/plot_baselines.py` (Phase 4) have been executed and verified against `configs/project_config.json`.

| Script | Purpose | Command (from project root) |
|---|---|---|
| `src/check_environment.py` | Verify Python, core imports, PyTorch tensor op, CUDA status | `.\.venv\Scripts\python.exe src\check_environment.py` |
| `src/process_regions.py` | Reproject raw DEMs to auto-UTM 30 m (`region*_utm.tif` + PNGs) | `.\.venv\Scripts\python.exe src\process_regions.py` |
| `src/mask_sea.py` | Mask sea/estuaries in `region2_utm.tif` (`region2_masked.tif`) | `.\.venv\Scripts\python.exe src\mask_sea.py` |
| `src/make_splits.py` | Create `700×700` blocks (`128` px gap), `region2_blocks.json` & `.npy`s | `.\.venv\Scripts\python.exe src\make_splits.py` |
| `src/trajectories.py` | Build `region2_dataset.npz` (train, val/test queries & DBs) | `.\.venv\Scripts\python.exe src\trajectories.py` |
| `src/noise.py` | Generate `region2_conditions.npz` (clean, noise, sparsity, bias, drift) | `.\.venv\Scripts\python.exe src\noise.py` |
| `src/baselines.py` | Evaluate `mse_raw`, `mse_demean`, `ncc`, `mad_demean` -> `results/baseline_test.csv` | `.\.venv\Scripts\python.exe src\baselines.py` |

## Expected Data Artifacts

- `data/processed/region2_utm.tif`, `region2_masked.tif`
- `data/processed/region2_blocks.json` and 12 active `region2_b*_*.npy` arrays
- `data/processed/region2_dataset.npz` (`100,000` train profiles, `3,000` val queries, `295,704` val DB, `3,000` test queries, `295,704` test DB)
- `data/processed/region2_conditions.npz` (`36` pre-degraded `(3000, 64)` query arrays across val/test with independent split seeds)
- `results/baseline_val.csv` and `results/baseline_test.csv` (`72` rows each: `18` conditions × `4` algorithms × `3,000` queries on Candidate D)
- `results/figures/01..05*.png` (Phase 4 baseline comparison and robustness plots)

## Research Methodology Overview

1. **Conventional Baselines (Partially Evaluated):** Raw MSE, Demeaned MSE, NCC, and Demeaned MAD matching against the full `120 m`-stride reference database with `150 m` localization tolerance.
2. **Standalone 1D CNN (Pending):** Lightweight 1D CNN trained with cross-entropy over `500 m` location cells producing `64`-D L2-normalized embeddings for cosine-similarity retrieval.
3. **Contrastive 1D CNN (Pending):** Same 1D CNN encoder trained with symmetric InfoNCE (`temperature=0.1`) using two independently augmented profile views and in-batch negatives.

## Known Limitations

- Copernicus GLO-30 is a Digital Surface Model (includes canopy/structures), not a bare-earth terrain model.
- Evaluation currently covers a single ~100 km × 100 km geographic region (`region2`).
- Localization accuracy uses position error (`<= 150 m`, coupled to the `120 m` database stride) and does not penalize heading mismatch.
- Phase 2 Candidate D (`candidate_d_v1`) balances roughness and elevation across splits (`train` `5.57`, `val` `5.40`, `test` `5.13 m/px`), and Phase 3 `region2_dataset.npz` / `region2_conditions.npz` are synchronized with Candidate D; `results/baseline_test.csv` still reflects the pre-Phase-3 Candidate A split and must be regenerated in Phase 4.
- Symmetric `[MARGIN, size - MARGIN)` sampling (`[128, 572)`) eliminates heading skew across all 8 directions (`12.50%` uniform DB) while confining profile start coordinates to the interior `13.32 km × 13.32 km` of each `21 km × 21 km` block (profile endpoints still traverse the outer border).

## Attribution

Copernicus DEM GLO-30 (c) DLR e.V.

#   d e e k s - m i n o r - p r o j e c t  
 