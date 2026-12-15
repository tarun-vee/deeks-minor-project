# PHASE 5 — CNN MODEL DEVELOPMENT AND TRAINING REPORT

**Project:** Deep-Learning Based Terrain Profile Matching for Robust GPS-Denied Navigation  
**Phase:** Phase 5 — 1D CNN Model Development and Training (Candidate D Dataset)  
**Status:** COMPLETE (Phase 6 Evaluation Not Started)

---

## 1. Files Created and Modified

### New Source, Test, Model, and Log Files Created
| File | Size (bytes) | Purpose |
|---|---:|---|
| `src/models/__init__.py` | 370 | Package exports (`TerrainEncoder1D`, `TerrainClassifier`, `TerrainContrastiveModel`, `symmetric_infonce_loss`) |
| `src/models/encoder.py` | 2,079 | Shared 3-block `TerrainEncoder1D` architecture (`64 -> 128x8 -> 64` L2-normalized embedding) |
| `src/models/classifier.py` | 935 | Model A (`TerrainClassifier`): shared encoder + linear classification head (`64 -> 4565`) |
| `src/models/contrastive.py` | 1,727 | Model B (`TerrainContrastiveModel`) and `symmetric_infonce_loss` (`temperature=0.1`) |
| `src/train_utils.py` | 7,212 | Deterministic seeding, 500 m cell label mapping, vectorized training augmentations, train/val data loading, offline encoding, validation retrieval, and checkpoint saving |
| `src/train_classifier.py` | 6,467 | CLI/script for 15-epoch Classification CNN training |
| `src/train_contrastive.py` | 6,220 | CLI/script for 15-epoch Contrastive CNN training |
| `tests/test_models.py` | 6,466 | 10 unit/integration verification checks for architecture, losses, augmentations, determinism, checkpoints, and data separation |
| `models/cls.pt` | 1,742,677 | Best Classification CNN checkpoint (`weights_only=True` compatible, selected at epoch 15) |
| `models/con.pt` | 481,962 | Best Contrastive CNN checkpoint (`weights_only=True` compatible, selected at epoch 3) |
| `results/training/cls_history.csv` | 2,098 | Per-epoch training & validation metrics for Model A (`cls`) |
| `results/training/con_history.csv` | 2,357 | Per-epoch training & validation metrics for Model B (`con`) |

### Existing Files Modified
- **None.** No Phase 1–4 scripts, datasets, split configs, baseline CSVs, dashboard files, or `requirements.txt` were modified. Because no existing files were edited, no pre-edit file overwrites occurred; SHA-256 verification of all protected Phase 2–4 artifacts confirms exact preservation.

---

## 2. Exact Model Architecture

### Shared Encoder (`TerrainEncoder1D`)
- **Input:** `(B, 64)` terrain elevation profile in metres (`float32`).
- **Input Normalization:** Per-profile zero-mean, fixed-scale standardization `(x - x.mean(dim=1, keepdim=True)) / 50.0`, reshaped to `(B, 1, 64)`.
- **Convolutional Backbone (`self.features`):**
  1. **Block 1:** `Conv1d(1, 32, kernel_size=5, padding=2)` -> `BatchNorm1d(32)` -> `ReLU(inplace=True)` -> `MaxPool1d(kernel_size=2)` -> `(B, 32, 32)`
  2. **Block 2:** `Conv1d(32, 64, kernel_size=5, padding=2)` -> `BatchNorm1d(64)` -> `ReLU(inplace=True)` -> `MaxPool1d(kernel_size=2)` -> `(B, 64, 16)`
  3. **Block 3:** `Conv1d(64, 128, kernel_size=5, padding=2)` -> `BatchNorm1d(128)` -> `ReLU(inplace=True)` -> `MaxPool1d(kernel_size=2)` -> `(B, 128, 8)`
- **Flatten & Projection:** `torch.flatten(..., start_dim=1)` -> `(B, 1024)` -> `Linear(1024, 64)`.
- **Output Normalization:** `F.normalize(emb, p=2, dim=-1)` yielding unit-norm `(B, 64)` embeddings (`||z||_2 = 1.0`).
- **Encoder Parameter Count:** `117,632` trainable parameters.

### Model A — Classification 1D CNN (`TerrainClassifier`)
- **Structure:** `self.encoder` (`TerrainEncoder1D`) followed by `self.head = nn.Linear(64, 4565)`.
- **Forward Pass:** Training uses logits `(B, 4565)` with `nn.CrossEntropyLoss()`. Retrieval uses `encode(x)` returning L2-normalized `(B, 64)` embeddings.
- **Total Parameter Count:** `414,357` parameters (`117,632` encoder + `296,725` linear head).

### Model B — Contrastive 1D CNN (`TerrainContrastiveModel`)
- **Structure:** `self.encoder` (`TerrainEncoder1D`).
- **Forward Pass:** Two independently augmented views `(x1, x2)` -> L2-normalized `(z1, z2)` of shape `(B, 64)`.
- **Loss (`symmetric_infonce_loss`):** Cosine similarity logits `logits = (z1 @ z2.T) / 0.1`; symmetric cross-entropy `0.5 * (CE(logits, targets) + CE(logits.T, targets))` over diagonal positive pairs `(i, i)` with `255` in-batch negatives per view (`drop_last=False`, final partial batch has `159` negatives).
- **Total Parameter Count:** `117,632` parameters.

---

## 3. Data Arrays, Geographic Split, and Location-Cell Labels

### Candidate D Split Used
Loaded via `src/train_utils.py:load_training_and_val_data()` from `data/processed/region2_dataset.npz` and `data/processed/region2_conditions.npz` (Candidate D blocks from `region2_blocks.json`: Train = `b00, b03, b04, b07, b08, b11`; Validation = `b01, b06, b10`; Test = `b02, b05, b09`):

| Role | Source File & Key | Shape | Dtype | Notes |
|---|---|---:|---|---|
| Training profiles | `region2_dataset.npz["train_X"]` | `(100000, 64)` | `float32` | Gradient training only |
| Training coordinates | `region2_dataset.npz["train_xy"]` | `(100000, 2)` | `float32` | Used only to derive 500 m cell labels |
| Val query profiles (`sigma=5 m`) | `region2_conditions.npz["val_sigma5"]` | `(3000, 64)` | `float32` | Checkpoint selection query set |
| Val query coordinates | `region2_dataset.npz["val_q_xy"]` | `(3000, 2)` | `float32` | Retrieval localization ground truth |
| Val database profiles | `region2_dataset.npz["val_db_X"]` | `(295704, 64)` | `float32` | Clean validation reference database |
| Val database coordinates | `region2_dataset.npz["val_db_xy"]` | `(295704, 2)` | `float32` | Retrieved match coordinates |

- **Test Set Isolation:** Neither `test_q_X`, `test_db_X`, nor any `test_*` condition in `region2_conditions.npz` is loaded or accessed anywhere in Phase 5 training or validation scripts.
- **500 m Location-Cell Label Mapping (`build_cell_labels`):**
  - Derived strictly from `train_xy` (`min=[3840.1912, 28680.371]`, `max=[91679.8, 91679.734]`).
  - Cell indices computed as `grid_coords = np.floor(train_xy / 500.0).astype(np.int64)`, deduplicated lexicographically via `np.unique(grid_coords, axis=0, return_inverse=True)`.
  - Produces **`4,565` unique 500 m location classes** (`min_count = 1`, `median_count = 23.0`, `max_count = 41`).

---

## 4. Training Configuration & Augmentation Methodology

### Shared Training Hyperparameters
| Parameter | Model A (`cls`) | Model B (`con`) |
|---|---|---|
| Optimizer | `Adam` (`lr = 0.001`) | `Adam` (`lr = 0.001`) |
| LR Scheduler | `CosineAnnealingLR(T_max=15)` | `CosineAnnealingLR(T_max=15)` |
| Batch Size | `256` (`391` steps/epoch) | `256` (`391` steps/epoch) |
| Epochs | `15` | `15` |
| Random Seed | `0` (Python, NumPy, PyTorch, DataLoader, aug RNGs) | `0` (Python, NumPy, PyTorch, DataLoader, aug RNGs) |
| Loss Function | `nn.CrossEntropyLoss()` (`4565` classes) | `symmetric_infonce_loss(temperature=0.1)` |
| Checkpoint Criterion | Best `val_top1_sigma5` (`val_db`, `tol = 150.0 m`) | Best `val_top1_sigma5` (`val_db`, `tol = 150.0 m`) |

### Online Training Augmentation (`augment_profiles_batch`)
Applied identically to both models during training without mutating `train_X` (Model A uses `seed + 100` for single augmented view `x_aug`; Model B uses independent streams `seed + 100` and `seed + 200` for two views `x1, x2`):
- **Gaussian noise:** `sigma ~ U(0, 20.0)` m, additive `N(0, sigma^2)` per sample.
- **Constant elevation bias:** `bias_std ~ U(0, 20.0)` m, additive `N(0, bias_std^2)` per profile.
- **Linear elevation drift:** `drift_std ~ U(0, 20.0)` m, additive `N(0, drift_std^2) * linspace(0, 1, 64)`.
- **Random sparsification + linear interpolation:** `keep_prob ~ U(0.25, 1.0)`, endpoints index `0` and `63` retained, missing intermediate points piecewise linearly interpolated in vectorized PyTorch (`cummax`/`cummin`).
- Kept strictly separate from precomputed `region2_conditions.npz` evaluation splits.

---

## 5. Per-Epoch Training and Validation Metrics

### Model A — Classification 1D CNN (`results/training/cls_history.csv`)
| Epoch | LR | Train Loss | Train Cell Acc | Val Top-1 (`sigma=5m`) | Val Top-5 (`sigma=5m`) | Val Median Err (m) | Val Mean Err (m) | Best | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | 0.000989 | 8.2808 | 0.0008 | 0.5000 | 0.6650 | 150.03 | 11,846.45 | Yes | 21.79 |
| 2 | 0.000957 | 8.0253 | 0.0015 | 0.4650 | 0.6440 | 299.81 | 11,591.61 | No | 23.10 |
| 3 | 0.000905 | 7.8643 | 0.0029 | 0.4517 | 0.6237 | 632.56 | 12,895.80 | No | 21.05 |
| 4 | 0.000835 | 7.7464 | 0.0029 | 0.4850 | 0.6600 | 184.25 | 11,991.02 | No | 22.01 |
| 5 | 0.000750 | 7.6582 | 0.0035 | 0.5117 | 0.6907 | 132.38 | 11,524.50 | Yes | 20.36 |
| 6 | 0.000655 | 7.5892 | 0.0039 | 0.5310 | 0.7143 | 115.89 | 11,016.82 | Yes | 19.52 |
| 7 | 0.000552 | 7.5339 | 0.0043 | 0.5880 | 0.7597 | 92.50 | 8,964.54 | Yes | 19.45 |
| 8 | 0.000448 | 7.4900 | 0.0046 | 0.6040 | 0.7707 | 88.63 | 8,927.46 | Yes | 19.86 |
| 9 | 0.000345 | 7.4531 | 0.0053 | 0.6153 | 0.7950 | 84.81 | 8,436.59 | Yes | 19.36 |
| 10 | 0.000250 | 7.4250 | 0.0059 | 0.6293 | 0.8037 | 81.70 | 8,171.96 | Yes | 19.05 |
| 11 | 0.000165 | 7.4036 | 0.0063 | 0.6367 | 0.8043 | 79.97 | 8,177.29 | Yes | 23.13 |
| 12 | 0.000095 | 7.3900 | 0.0066 | 0.6417 | 0.8100 | 79.56 | 7,654.80 | Yes | 21.53 |
| 13 | 0.000043 | 7.3805 | 0.0067 | 0.6410 | 0.8120 | 79.12 | 7,879.55 | No | 19.87 |
| 14 | 0.000011 | 7.3744 | 0.0070 | 0.6433 | 0.8150 | 79.17 | 7,924.79 | Yes | 21.02 |
| 15 | 0.000000 | 7.3723 | 0.0068 | **0.6440** | **0.8133** | **79.21** | **7,824.50** | **Yes** | 20.46 |

- **Selected Checkpoint:** Epoch 15 (`val_top1_sigma5 = 0.6440`, `val_top5_sigma5 = 0.8133`, `val_median_err_m = 79.21 m`).

### Model B — Contrastive 1D CNN (`results/training/con_history.csv`)
| Epoch | LR | Train Loss | Train Pair Acc | Val Top-1 (`sigma=5m`) | Val Top-5 (`sigma=5m`) | Val Median Err (m) | Val Mean Err (m) | Best | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | 0.000989 | 1.0715 | 0.7930 | 0.9483 | 0.9933 | 49.97 | 1,200.41 | Yes | 27.13 |
| 2 | 0.000957 | 0.9363 | 0.8085 | 0.9543 | 0.9917 | 50.01 | 1,067.88 | Yes | 33.83 |
| 3 | 0.000905 | 0.9121 | 0.8120 | **0.9560** | **0.9927** | **49.69** | **1,009.26** | **Yes** | 29.13 |
| 4 | 0.000835 | 0.8986 | 0.8136 | 0.9497 | 0.9927 | 49.92 | 1,096.82 | No | 24.39 |
| 5 | 0.000750 | 0.8892 | 0.8147 | 0.9537 | 0.9923 | 49.86 | 1,078.99 | No | 23.15 |
| 6 | 0.000655 | 0.8815 | 0.8145 | 0.9520 | 0.9940 | 49.97 | 1,061.56 | No | 24.24 |
| 7 | 0.000552 | 0.8713 | 0.8165 | 0.9510 | 0.9937 | 49.99 | 1,052.21 | No | 29.44 |
| 8 | 0.000448 | 0.8681 | 0.8163 | 0.9533 | 0.9930 | 49.82 | 952.37 | No | 23.59 |
| 9 | 0.000345 | 0.8580 | 0.8183 | 0.9513 | 0.9933 | 49.87 | 996.65 | No | 25.74 |
| 10 | 0.000250 | 0.8549 | 0.8183 | 0.9540 | 0.9947 | 49.87 | 959.37 | No | 23.72 |
| 11 | 0.000165 | 0.8512 | 0.8189 | 0.9527 | 0.9937 | 49.85 | 1,038.56 | No | 23.65 |
| 12 | 0.000095 | 0.8461 | 0.8205 | 0.9530 | 0.9923 | 50.00 | 1,028.72 | No | 23.43 |
| 13 | 0.000043 | 0.8404 | 0.8203 | 0.9523 | 0.9930 | 49.92 | 984.19 | No | 25.91 |
| 14 | 0.000011 | 0.8412 | 0.8203 | 0.9520 | 0.9927 | 49.94 | 973.87 | No | 22.81 |
| 15 | 0.000000 | 0.8360 | 0.8211 | 0.9517 | 0.9930 | 49.91 | 961.44 | No | 23.66 |

- **Selected Checkpoint:** Epoch 3 (`val_top1_sigma5 = 0.9560`, `val_top5_sigma5 = 0.9927`, `val_median_err_m = 49.69 m`).

---

## 6. Checkpoint Locations, Sizes, and Reload Verification

| Artifact | Path | Size (bytes) | SHA-256 | Keys / Reload Verified (`weights_only=True`) |
|---|---|---:|---|---|
| Classification checkpoint | `models/cls.pt` | 1,742,677 | `67F10D246EBB61FE407BD43F08F8706C5AB2799E62500DCEFC19CA428642D87E` | Keys: `model_state_dict`, `encoder_state_dict`, `metadata`; reloaded `414,357` params; dummy `(4, 64)` -> `(4, 64)` unit norm (`1.0`) |
| Contrastive checkpoint | `models/con.pt` | 481,962 | `619025934A8B7ACB4AAAC6BC11049D472CBC2E5637615B6631B4F04D0E7C0417` | Keys: `model_state_dict`, `encoder_state_dict`, `metadata`; reloaded `117,632` params; dummy `(4, 64)` -> `(4, 64)` unit norm (`1.0`) |
| Classification log | `results/training/cls_history.csv` | 2,098 | `E3B46083BB50A95984DC8A432E5299BE6D0B7A4C1AD6739D68EA0E7E1190A8C2` | 15 epochs + header verified |
| Contrastive log | `results/training/con_history.csv` | 2,357 | `57540AE2291CC6EB7301C64118E7502654448C089F568A7501A07F474DF53641` | 15 epochs + header verified |

---

## 7. Tests Executed and Verified Results

1. **Phase 5 Model & Training Unit Suite** (`.\.venv\Scripts\python.exe -m tests.test_models`) — **PASSED (exit 0)** after training completion:
   - `PASS 1&2: Encoder dimensions (128x8->64), L2 normalization, and 117,632 params`
   - `PASS 3: Classifier output dims and CrossEntropyLoss backward pass`
   - `PASS 4&5: Symmetric InfoNCE positive pairs, in-batch negatives, and exact loss check`
   - `PASS 6&7: Augmentation shape, non-mutation, and seed reproducibility`
   - `PASS 8&9: Same-seed training determinism and weights_only checkpoint save/reload`
   - `PASS 10: Train/Val data separation (>=3840 m) and deterministic 4,565 cell labels`
2. **Phase 4 Baseline Regression Suite** (`.\.venv\Scripts\python.exe -m tests.test_baselines`) — **PASSED (exit 0)** after training completion:
   - `PASS mathematical definitions, ranking directions, and zero-variance tests`
   - `PASS dataset integrity, no-mutation, brute-force match, and full-DB chunk invariance`
3. **1-Epoch Smoke Training Test** (`max_batches=10` to temporary outputs prior to full training) — **PASSED**:
   - Classification smoke: `12.19 s`, `val_top1_sigma5 = 0.8590`.
   - Contrastive smoke: `13.43 s`, `val_top1_sigma5 = 0.8977`.
4. **Full 15-Epoch Training Run** (`.\.venv\Scripts\python.exe -m src.train_classifier` followed by `.\.venv\Scripts\python.exe -m src.train_contrastive`) — **PASSED (exit 0)**.

---

## 8. Hardware and Execution Timing

- **Environment:** Windows 11, `.venv` Python `3.13.14`, PyTorch `2.15.0+cpu`, CUDA available: `False`.
- **CPU Threading:** `os.cpu_count() = 12`; training scripts explicitly set `torch.set_num_threads(12)`.
- **Full 15-Epoch Wall-Clock Training Time (including per-epoch `val_db` encoding & retrieval over `295,704` profiles):**
  - Model A (`TerrainClassifier`): **`311.6 s`** (~`20.8 s`/epoch avg)
  - Model B (`TerrainContrastiveModel`): **`383.8 s`** (~`25.6 s`/epoch avg)

---

## 9. Observations, Limitations, and Methodological Notes

- **Why Validation Cross-Entropy Is Not Computed:** Validation blocks (`b01, b06, b10`) are geographically disjoint from training blocks (`b00, b03, b04, b07, b08, b11`) by `>= 3,840 m`, so validation queries do not belong to any of the `4,565` training 500 m location cells. Accordingly, both models use the exact same validation retrieval criterion (`val_sigma5` vs. `val_db_X`, `tol = 150.0 m`) for consistent, leak-free checkpoint selection.
- **Classification CNN Fine-Grained Softmax Difficulty:** With `4,565` classes over L2-normalized `64`-D embeddings (`||z||_2 = 1.0`, unscaled linear logits without logit temperature scaling), cross-entropy loss decays slowly (`8.2808 -> 7.3723`) and validation `sigma=5 m` Top-1 retrieval plateaus at `0.6440` vs. Contrastive CNN's `0.9560`. Because the specification required `L2-normalize the final 64-dimensional embedding` and standard `CrossEntropyLoss` + linear classification head without inventing extra scaling hyperparameters, this behavior is preserved faithfully as implemented.
- **Augmentation Implementation:** `src/train_utils.py:augment_profiles_batch` implements vectorized PyTorch GPU/CPU-compatible Gaussian noise, bias, drift, and random sparsification matching the degradation families of `src/noise.py` without invoking `src/noise.py`'s per-profile Python loops or altering `src/noise.py`.
- **Execution Working Directory Note:** `tests/test_models.py` uses package imports (`from src...`) and should be run from the workspace root as `python -m tests.test_models`.

---

## 10. SHA-256 Integrity Verification (Protected Phase 2–4 Artifacts)

All protected Phase 2–4 files match their pre-Phase-5 SHA-256 digests byte-for-byte:

| Protected Artifact | Size (bytes) | Pre-Phase-5 & Post-Phase-5 SHA-256 (Identical) | Status |
|---|---:|---|---|
| `data/processed/region2_blocks.json` | 2,315 | `B89AF9C2F1342FE5463A16B6225CDBE509869DD2E73978550DBC87E3CBB4EEC9` | INTACT |
| `data/processed/region2_dataset.npz` | 195,279,294 | `416FFDD6F12C7B056C61F665C3F6670829539D8B916032DAE0E61EDCAD6A0EF2` | INTACT |
| `data/processed/region2_conditions.npz` | 27,657,142 | `B4750700AEEEC5C50B69674CDA4F58E6495EDFF49D90477ED6F596A11A85970F` | INTACT |
| `src/baselines.py` | 9,161 | `C3737E5402FE696FECDEBC2B3C625B46F0C2B2388225412B27A1B0C77F65BA33` | INTACT |
| `src/trajectories.py` | 6,559 | `F15D700B399118232E8CC1BA46E993B11476E2D21664C6AAE0E8343156F04B74` | INTACT |
| `src/noise.py` | 5,913 | `EA88E7DFBB68EFA5864AF45BEA7567E6B84A7C86CC66CD24330E0FB8281BB9E0` | INTACT |
| `results/baseline_val.csv` | 18,381 | `C6441700F915BAEEF815C02BCFE98D1A1A6DECE800F5E5C0B9826DB4CD6DF242` | INTACT |
| `results/baseline_test.csv` | 18,292 | `83A9F92F3AB0869824CE12386CF1A0EBAAB100205560FEA9769DC3F7B923EE88` | INTACT |

---

## 11. Scope Confirmation

**Phase 6 has NOT been started.** No test-set evaluation (`test_q_X`, `test_db_X`, or `test_*` noise conditions) has been executed with either trained CNN model, no Phase 6 comparison CSVs or figures have been generated, and no Phase 7 ablations or Phase 8 reports have been started.
