# PHASE 6 — CNN EVALUATION AND COMPARISON REPORT

**Project:** Deep-Learning Based Terrain Profile Matching for Robust GPS-Denied Navigation  
**Phase:** Phase 6 — CNN Evaluation and Comparison with Conventional Baselines (Candidate D Dataset)  
**Status:** COMPLETE (Phase 7 Ablations Not Started)

---

## 1. Executive Summary & Methodology

Phase 6 evaluates the two Phase 5 trained 1D CNN encoders—**Model A (`cnn_cls`)** loaded from `models/cls.pt` and **Model B (`cnn_con`)** loaded from `models/con.pt`—against the four Phase 4 conventional baselines (`mse_raw`, `mse_demean`, `ncc`, `mad_demean`) across all **18** degradation conditions on the Candidate D **Validation** and **Test** splits (`3,000` queries × `295,704` clean reference DB profiles per split).

### Evaluation Protocol (`src/evaluate_cnn.py`)
1. **Immutable Checkpoint Loading:** Loaded both checkpoints with `torch.load(..., map_location="cpu", weights_only=True)`, verified `encoder_state_dict` equality against `model.encoder.state_dict()`, froze parameters (`requires_grad=False`), and forced `.eval()`. Weights were never retrained or altered.
2. **Offline Database Encoding:** Encoded `val_db_X` and `test_db_X` (`295,704 × 64`) once per model/split (`encode_profiles`, `batch_size=2048`), storing unit-norm `64`-D float32 embeddings in memory strictly separated by split (`db_prep_time_s` recorded separately).
3. **Degraded Query Retrieval:** For each of the 18 conditions in `region2_conditions.npz` (`val_*` vs `val_db_X`; `test_*` vs `test_db_X`), timed query encoding plus chunked cosine similarity retrieval (`retrieve_cosine_topk`, `q_chunk=250`, `db_chunk=32768`, merging running Top-5 via `src.baselines._merge_topk`).
4. **Identical Metric Definitions:** Reused `src.baselines.compute_metrics` and `src.baselines.detrended_std` with `tol_m = 150.0 m`, UTM Euclidean localization error $\| \mathbf{xy}_{\text{db}}[\text{pred}] - \mathbf{xy}_{\text{q}} \|_2$, and clean-query roughness tertiles (`flat`, `moderate`, `rugged`).
5. **Immutable Baseline Comparison:** Combined `results/phase6/cnn_{val,test}.csv` with untouched `results/baseline_{val,test}.csv` into `results/phase6/comparison_{val,test}.csv` and `results/phase6/summary_metrics.csv`.

---

## 2. Checkpoint Verification & Dataset Inventory

### Trained Checkpoints Evaluated (Untouched Weights)
| Model Key | Checkpoint Path | Size (bytes) | SHA-256 | Selected Epoch | Saved Val Top-1 (`sigma5`) | Embedding / Total Params |
|---|---|---:|---|---:|---:|---:|
| `cnn_cls` | `models/cls.pt` | 1,742,677 | `67F10D246EBB61FE407BD43F08F8706C5AB2799E62500DCEFC19CA428642D87E` | 15 | 0.6440 | `64`-D / `414,357` (enc: `117,632`) |
| `cnn_con` | `models/con.pt` | 481,962 | `619025934A8B7ACB4AAAC6BC11049D472CBC2E5637615B6631B4F04D0E7C0417` | 3 | 0.9560 | `64`-D / `117,632` |

### Datasets and 18 Conditions Verified
- **Dataset (`data/processed/region2_dataset.npz`):** `val_q_X`/`val_q_xy` `(3000, 64)`/`(3000, 2)`, `val_db_X`/`val_db_xy` `(295704, 64)`/`(295704, 2)`; `test_q_X`/`test_q_xy` `(3000, 64)`/`(3000, 2)`, `test_db_X`/`test_db_xy` `(295704, 64)`/`(295704, 2)`. Training arrays (`train_X`, `train_xy`) were never accessed during evaluation.
- **Conditions (`data/processed/region2_conditions.npz`, 36 keys = 18 per split × 3,000 queries):** `clean`, `sigma0`, `sigma1`, `sigma2`, `sigma5`, `sigma10`, `sigma20`, `keep100`, `keep75`, `keep50`, `keep25`, `bias0`, `bias5`, `bias20`, `drift0`, `drift5`, `drift20`, `combined`.

---

## 3. Validation Results (`results/phase6/cnn_val.csv`, N = 3,000 Queries)

| Condition | `cnn_cls` Top-1 | `cnn_cls` Top-5 | `cnn_cls` Med / P90 (m) | `cnn_cls` Flat / Mod / Rug | `cnn_con` Top-1 | `cnn_con` Top-5 | `cnn_con` Med / P90 (m) | `cnn_con` Flat / Mod / Rug |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 0.8040 | 0.9107 | 57.5 / 8,123.1 | 0.697 / 0.826 / 0.889 | **0.9777** | **0.9960** | 49.1 / 79.2 | 0.965 / 0.983 / 0.985 |
| `sigma0` | 0.8040 | 0.9107 | 57.5 / 8,123.1 | 0.697 / 0.826 / 0.889 | **0.9777** | **0.9960** | 49.1 / 79.2 | 0.965 / 0.983 / 0.985 |
| `sigma1` | 0.7907 | 0.9067 | 58.1 / 8,647.7 | 0.683 / 0.803 / 0.886 | **0.9770** | **0.9960** | 49.2 / 79.3 | 0.964 / 0.981 / 0.986 |
| `sigma2` | 0.7767 | 0.8933 | 59.7 / 9,405.6 | 0.633 / 0.815 / 0.882 | **0.9760** | **0.9947** | 49.2 / 80.0 | 0.963 / 0.979 / 0.986 |
| `sigma5` | 0.6440 | 0.8133 | 79.2 / 32,352.8 | 0.395 / 0.717 / 0.820 | **0.9560** | **0.9927** | 49.7 / 88.0 | 0.914 / 0.975 / 0.979 |
| `sigma10` | 0.4170 | 0.6000 | 1,682.0 / 63,406.6 | 0.135 / 0.417 / 0.699 | **0.8257** | **0.9380** | 56.2 / 7,074.4 | 0.593 / 0.920 / 0.964 |
| `sigma20` | 0.1797 | 0.3127 | 6,942.0 / 69,504.7 | 0.022 / 0.139 / 0.378 | **0.5030** | **0.6783** | 142.9 / 65,795.9 | 0.126 / 0.545 / 0.838 |
| `keep100` | 0.8040 | 0.9107 | 57.5 / 8,123.1 | 0.697 / 0.826 / 0.889 | **0.9777** | **0.9960** | 49.1 / 79.2 | 0.965 / 0.983 / 0.985 |
| `keep75` | 0.7613 | 0.8907 | 60.9 / 11,044.1 | 0.633 / 0.790 / 0.861 | **0.9707** | **0.9967** | 49.4 / 80.5 | 0.952 / 0.975 / 0.985 |
| `keep50` | 0.5820 | 0.7637 | 94.2 / 38,007.2 | 0.453 / 0.564 / 0.729 | **0.9317** | **0.9830** | 51.6 / 97.6 | 0.905 / 0.934 / 0.956 |
| `keep25` | 0.1993 | 0.3630 | 6,845.9 / 68,526.0 | 0.115 / 0.186 / 0.297 | **0.4927** | **0.6847** | 174.1 / 45,360.1 | 0.406 / 0.476 / 0.596 |
| `bias0` | 0.7683 | 0.8907 | 59.9 / 9,929.5 | 0.630 / 0.794 / 0.881 | **0.9750** | **0.9940** | 49.2 / 79.9 | 0.961 / 0.979 / 0.985 |
| `bias5` | 0.7653 | 0.8893 | 59.9 / 9,930.1 | 0.618 / 0.805 / 0.873 | **0.9753** | **0.9963** | 49.2 / 80.2 | 0.956 / 0.982 / 0.988 |
| `bias20` | 0.7717 | 0.8977 | 59.7 / 9,612.9 | 0.638 / 0.801 / 0.876 | **0.9733** | **0.9953** | 49.2 / 80.0 | 0.958 / 0.980 / 0.982 |
| `drift0` | 0.7737 | 0.8923 | 60.1 / 9,627.4 | 0.631 / 0.809 / 0.881 | **0.9750** | **0.9967** | 49.2 / 79.2 | 0.959 / 0.982 / 0.984 |
| `drift5` | 0.7170 | 0.8510 | 67.3 / 11,774.9 | 0.501 / 0.773 / 0.877 | **0.9727** | **0.9953** | 49.3 / 80.2 | 0.953 / 0.980 / 0.985 |
| `drift20` | 0.4873 | 0.6247 | 178.0 / 60,361.0 | 0.218 / 0.503 / 0.741 | **0.8543** | **0.9307** | 53.1 / 6,088.1 | 0.730 / 0.880 / 0.953 |
| `combined` | 0.4313 | 0.6083 | 1,463.4 / 63,113.2 | 0.171 / 0.456 / 0.667 | **0.8143** | **0.9330** | 57.1 / 8,548.6 | 0.630 / 0.883 / 0.930 |

---

## 4. Test Results (`results/phase6/cnn_test.csv`, N = 3,000 Queries)

| Condition | `cnn_cls` Top-1 | `cnn_cls` Top-5 | `cnn_cls` Med / P90 (m) | `cnn_cls` Flat / Mod / Rug | `cnn_con` Top-1 | `cnn_con` Top-5 | `cnn_con` Med / P90 (m) | `cnn_con` Flat / Mod / Rug |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 0.7427 | 0.8470 | 59.5 / 18,288.1 | 0.576 / 0.736 / 0.917 | **0.9670** | **0.9933** | 48.2 / 78.2 | 0.942 / 0.973 / 0.986 |
| `sigma0` | 0.7427 | 0.8470 | 59.5 / 18,288.1 | 0.576 / 0.736 / 0.917 | **0.9670** | **0.9933** | 48.2 / 78.2 | 0.942 / 0.973 / 0.986 |
| `sigma1` | 0.7367 | 0.8453 | 59.9 / 19,815.2 | 0.571 / 0.724 / 0.916 | **0.9647** | **0.9930** | 48.2 / 79.0 | 0.935 / 0.974 / 0.985 |
| `sigma2` | 0.6987 | 0.8250 | 64.4 / 23,706.9 | 0.482 / 0.708 / 0.906 | **0.9613** | **0.9923** | 48.3 / 79.7 | 0.930 / 0.968 / 0.986 |
| `sigma5` | 0.5630 | 0.7120 | 94.3 / 27,844.7 | 0.263 / 0.542 / 0.884 | **0.9137** | **0.9837** | 49.8 / 105.8 | 0.809 / 0.951 / 0.981 |
| `sigma10` | 0.3530 | 0.4930 | 4,550.1 / 31,706.5 | 0.070 / 0.273 / 0.716 | **0.7300** | **0.8723** | 60.1 / 22,991.0 | 0.408 / 0.802 / 0.979 |
| `sigma20` | 0.1537 | 0.2697 | 8,614.4 / 35,883.8 | 0.004 / 0.076 / 0.381 | **0.4003** | **0.5433** | 4,510.0 / 32,608.0 | 0.045 / 0.297 / 0.859 |
| `keep100` | 0.7427 | 0.8470 | 59.5 / 18,288.1 | 0.576 / 0.736 / 0.917 | **0.9670** | **0.9933** | 48.2 / 78.2 | 0.942 / 0.973 / 0.986 |
| `keep75` | 0.6927 | 0.8227 | 65.6 / 23,116.1 | 0.487 / 0.687 / 0.904 | **0.9573** | **0.9920** | 48.5 / 81.4 | 0.925 / 0.964 / 0.983 |
| `keep50` | 0.5183 | 0.6780 | 124.7 / 29,324.6 | 0.325 / 0.476 / 0.754 | **0.8903** | **0.9657** | 51.1 / 1,999.1 | 0.811 / 0.895 / 0.965 |
| `keep25` | 0.1563 | 0.2793 | 8,074.5 / 34,239.5 | 0.066 / 0.109 / 0.294 | **0.4193** | **0.6270** | 2,835.5 / 32,206.3 | 0.299 / 0.379 / 0.580 |
| `bias0` | 0.7073 | 0.8307 | 63.8 / 23,950.5 | 0.510 / 0.708 / 0.905 | **0.9623** | **0.9917** | 48.2 / 79.5 | 0.927 / 0.975 / 0.985 |
| `bias5` | 0.7047 | 0.8340 | 63.0 / 22,262.7 | 0.506 / 0.703 / 0.906 | **0.9623** | **0.9910** | 48.4 / 79.8 | 0.932 / 0.969 / 0.986 |
| `bias20` | 0.7070 | 0.8300 | 62.9 / 22,062.7 | 0.505 / 0.709 / 0.908 | **0.9603** | **0.9910** | 48.3 / 81.2 | 0.926 / 0.969 / 0.986 |
| `drift0` | 0.6993 | 0.8203 | 64.2 / 24,679.4 | 0.483 / 0.713 / 0.902 | **0.9593** | **0.9930** | 48.2 / 80.3 | 0.922 / 0.971 / 0.985 |
| `drift5` | 0.6383 | 0.7633 | 74.5 / 25,948.5 | 0.358 / 0.647 / 0.910 | **0.9543** | **0.9910** | 48.6 / 81.8 | 0.910 / 0.967 / 0.986 |
| `drift20` | 0.4023 | 0.5223 | 3,156.2 / 31,881.7 | 0.120 / 0.318 / 0.769 | **0.8097** | **0.9037** | 53.8 / 14,103.2 | 0.634 / 0.825 / 0.970 |
| `combined` | 0.3477 | 0.4993 | 4,629.1 / 31,684.8 | 0.080 / 0.274 / 0.689 | **0.7243** | **0.8757** | 60.9 / 23,080.6 | 0.450 / 0.782 / 0.940 |

---

## 5. Summary Comparison Against Conventional Baselines (`results/phase6/summary_metrics.csv`)

### Test Set Summary (Top-1 Accuracy Unless Noted, N = 3,000 Queries)
| Algorithm | `clean` | `sigma5` | `sigma10` | `sigma20` | `keep50` | `keep25` | `bias20` | `drift20` | `combined` | Mean Top-1 (18) | Mean Top-5 (18) | Query Time (ms/q) | DB Prep (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mse_raw` | **0.9940** | **0.9880** | **0.9400** | **0.6640** | **0.9613** | **0.5940** | 0.4777 | 0.6627 | 0.7500 | **0.8817** | 0.9223 | 2.738 | 0.26 |
| `mse_demean` | 0.9827 | 0.9623 | 0.8223 | 0.5013 | 0.8847 | 0.3520 | **0.9823** | 0.7863 | **0.7517** | 0.8803 | **0.9281** | 2.673 | 0.26 |
| `ncc` | 0.9507 | 0.9157 | 0.7617 | 0.4327 | 0.7770 | 0.2290 | 0.9497 | 0.7530 | 0.6413 | 0.8286 | 0.8907 | 0.678 | 0.26 |
| `mad_demean` | 0.9830 | 0.9527 | 0.7860 | 0.4467 | 0.9053 | 0.3877 | 0.9807 | 0.7647 | 0.7430 | 0.8765 | 0.9254 | 7.202 | 0.26 |
| `cnn_cls` | 0.7427 | 0.5630 | 0.3530 | 0.1537 | 0.5183 | 0.1563 | 0.7070 | 0.4023 | 0.3477 | 0.5726 | 0.6981 | 0.415 | 6.45 |
| `cnn_con` | 0.9670 | 0.9137 | 0.7300 | 0.4003 | 0.8903 | 0.4193 | 0.9603 | **0.8097** | 0.7243 | 0.8595 | 0.9270 | **0.411** | 6.39 |

### Validation Set Summary (`results/phase6/summary_metrics.csv`)
| Algorithm | `clean` | `sigma5` | `sigma10` | `sigma20` | `keep50` | `keep25` | `bias20` | `drift20` | `combined` | Mean Top-1 (18) | Mean Top-5 (18) | Query Time (ms/q) | DB Prep (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mse_raw` | **0.9943** | **0.9923** | **0.9710** | **0.7763** | **0.9770** | **0.6527** | 0.5073 | 0.7133 | 0.8113 | 0.9039 | 0.9402 | 2.700 | 0.21 |
| `mse_demean` | 0.9850 | 0.9727 | 0.8993 | 0.6067 | 0.9207 | 0.4110 | 0.9807 | 0.8297 | **0.8313** | **0.9044** | 0.9462 | 2.693 | 0.21 |
| `ncc` | 0.9547 | 0.9237 | 0.8163 | 0.5097 | 0.8143 | 0.2683 | 0.9527 | 0.8017 | 0.6923 | 0.8484 | 0.9074 | 0.696 | 0.21 |
| `mad_demean` | 0.9843 | 0.9710 | 0.8647 | 0.5543 | 0.9303 | 0.4423 | **0.9830** | 0.8120 | 0.8227 | 0.9003 | 0.9443 | 7.089 | 0.21 |
| `cnn_cls` | 0.8040 | 0.6440 | 0.4170 | 0.1797 | 0.5820 | 0.1993 | 0.7717 | 0.4873 | 0.4313 | 0.6376 | 0.7739 | **0.420** | 6.56 |
| `cnn_con` | 0.9777 | 0.9560 | 0.8257 | 0.5030 | 0.9317 | 0.4927 | 0.9733 | **0.8543** | 0.8143 | 0.8948 | **0.9496** | 0.427 | 6.29 |

---

## 6. Key Analytical & Generalization Findings

1. **Contrastive vs. Classification CNN:** `cnn_con` outperforms `cnn_cls` on every single condition across both splits (`0.9670` vs `0.7427` Test `clean`; `0.8595` vs `0.5726` Test 18-condition mean Top-1; `0.7243` vs `0.3477` Test `combined`), demonstrating that contrastive InfoNCE embeddings over geographic profiles generalize cleanly to unseen terrain blocks, whereas 4,565-way softmax over training cells does not.
2. **Contrastive CNN vs. Conventional Methods:**
   - **Linear Drift (`drift20`):** `cnn_con` ranks **1st overall** on both Validation (`0.8543`) and Test (`0.8097`), outperforming every baseline including `mse_demean` (`0.7863` Test) and `mse_raw` (`0.6627` Test).
   - **Scale/Mean-Invariant Matching vs. `ncc`:** Because `TerrainEncoder1D` subtracts each profile's mean internally, `cnn_con` preserves full bias invariance (`bias20 = 0.9603` vs `mse_raw`'s collapse to `0.4777`) and beats `ncc` on nearly every condition (Test 18-condition mean Top-1 `0.8595` vs `0.8286`, `keep25` `0.4193` vs `0.2290`, `combined` `0.7243` vs `0.6413`).
   - **Where Raw/Demeaned Pointwise Baselines Remain Stronger:** `mse_raw` still leads on clean/Gaussian/50%-sparse queries because absolute elevation provides strong global disambiguation when unbiased, and `mse_demean` leads slightly under `bias20` (`0.9823` vs `0.9603`), `sigma20` among demeaned methods (`0.5013` vs `0.4003`), and Test `combined` (`0.7517` vs `0.7243`). Note `cnn_con` still achieves competitive Test Top-5 (`0.9270` mean vs `mse_demean` `0.9281`; Validation #1 Top-5 `0.9496`).
3. **Validation-to-Test Generalization:** Every method shows lower accuracy on Test than Validation (mean condition shift: `ncc` `-1.99 pp`, `mse_raw` `-2.21 pp`, `mad_demean` `-2.38 pp`, `mse_demean` `-2.41 pp`, `cnn_con` `-3.53 pp`, `cnn_cls` `-6.50 pp`). Since conventional baselines also shift by ~`2.0–2.4 pp`, roughly `~2 pp` reflects intrinsic difficulty of the Test geographic blocks, leaving ~`1.3 pp` additional generalization gap for `cnn_con` and ~`4.3 pp` for `cnn_cls`.
4. **Best & Worst Conditions (Test Split):**
   - `cnn_cls`: Best = `clean`/`sigma0`/`keep100` (`0.7427`, med `59.5 m`); Worst = `sigma20` (`0.1537`, med `8,614.4 m`).
   - `cnn_con`: Best = `clean`/`sigma0`/`keep100` (`0.9670`, med `48.2 m`); Worst = `sigma20` (`0.4003`, med `4,510.0 m`).
   - `mse_raw`: Best = `clean`/`sigma0` (`0.9940`); Worst = `bias20` (`0.4777`).
   - `mse_demean`, `ncc`, `mad_demean`: Worst = `keep25` (`0.3520`, `0.2290`, `0.3877`).
5. **CPU Inference Speed (12 Threads, 295,704 DB Profiles):**
   - Query retrieval (query encoding + chunked cosine search) averages **`0.411 ms/query`** for `cnn_con` and **`0.415 ms/query`** for `cnn_cls` on Test—making both CNNs **1.65× faster** than `ncc` (`0.678 ms/query`), **~6.5× faster** than `mse_demean`/`mse_raw` (`2.673`/`2.738 ms/query`), and **17.5× faster** than `mad_demean` (`7.202 ms/query`). Offline DB encoding adds a one-time cost of `6.29–6.56 s` per split (vs `0.21–0.26 s` for baseline tensor prep).

---

## 7. Generated Output Files and Figures

### CSV Outputs (`results/phase6/`)
- `results/phase6/cnn_val.csv` (`36` rows)
- `results/phase6/cnn_test.csv` (`36` rows)
- `results/phase6/comparison_val.csv` (`108` rows)
- `results/phase6/comparison_test.csv` (`108` rows)
- `results/phase6/summary_metrics.csv` (`12` rows)

### Figures (`results/phase6/figures/`)
1. `01_top1_accuracy_conditions.png` (`82,617` B) — Test Top-1 across all 18 conditions.
2. `02_top5_accuracy_conditions.png` (`83,074` B) — Test Top-5 across all 18 conditions.
3. `03_median_localization_error.png` (`80,438` B) — Test median error (log scale) across all 18 conditions.
4. `04_p90_localization_error.png` (`81,031` B) — Test P90 error (log scale) across all 18 conditions.
5. `05_clean_condition_comparison.png` (`138,906` B) — Clean Test Top-1/Top-5, roughness breakdown, and median error.
6. `06_robustness_curves.png` (`338,895` B) — 2×2 noise severity robustness sweeps (`sigma`, `keep%`, `bias`, `drift`).
7. `07_val_vs_test_generalization.png` (`156,976` B) — Val vs. Test summary comparison and 18×6 parity scatter.
8. `08_inference_time_comparison.png` (`115,532` B) — Mean query inference latency and offline DB prep time.

---

## 8. Statistical Verification, Tests, and Protected File Integrity

- **Unit & Regression Suites Executed After All Code Changes (All Exited `0`):**
  - `.\.venv\Scripts\python.exe -m tests.test_phase6` — **PASSED** (checkpoint loading & `eval()`/`requires_grad=False`, unit-norm finite embeddings, non-mutation, brute-force cosine parity, Phase 5 retrieval parity, 36-row smoke schema match).
  - `.\.venv\Scripts\python.exe -m tests.test_models` — **PASSED**.
  - `.\.venv\Scripts\python.exe -m tests.test_baselines` — **PASSED**.
- **Output Statistical Verification:** Confirmed `comparison_val.csv` (`108` rows), `comparison_test.csv` (`108` rows), `summary_metrics.csv` (`12` rows), `18` unique conditions × `6` algorithms, `3,000` queries, `295,704` DB rows, `0` NaN/missing values.
- **Protected Artifact SHA-256 Verification (All 19 Checked Files Unchanged Byte-for-Byte):**
  - `data/processed/region2_blocks.json`: `B89AF9C2F1342FE5463A16B6225CDBE509869DD2E73978550DBC87E3CBB4EEC9`
  - `data/processed/region2_dataset.npz`: `416FFDD6F12C7B056C61F665C3F6670829539D8B916032DAE0E61EDCAD6A0EF2`
  - `data/processed/region2_conditions.npz`: `B4750700AEEEC5C50B69674CDA4F58E6495EDFF49D90477ED6F596A11A85970F`
  - `src/baselines.py`: `C3737E5402FE696FECDEBC2B3C625B46F0C2B2388225412B27A1B0C77F65BA33`
  - `src/trajectories.py`: `F15D700B399118232E8CC1BA46E993B11476E2D21664C6AAE0E8343156F04B74`
  - `src/noise.py`: `EA88E7DFBB68EFA5864AF45BEA7567E6B84A7C86CC66CD24330E0FB8281BB9E0`
  - `results/baseline_val.csv`: `C6441700F915BAEEF815C02BCFE98D1A1A6DECE800F5E5C0B9826DB4CD6DF242`
  - `results/baseline_test.csv`: `83A9F92F3AB0869824CE12386CF1A0EBAAB100205560FEA9769DC3F7B923EE88`
  - `models/cls.pt`: `67F10D246EBB61FE407BD43F08F8706C5AB2799E62500DCEFC19CA428642D87E`
  - `models/con.pt`: `619025934A8B7ACB4AAAC6BC11049D472CBC2E5637615B6631B4F04D0E7C0417`
  - `src/models/encoder.py`: `E6DD2FAFDB3A8156883E6106F167524448AB053FBA7F61FD9054A451E2D3BFAE`
  - `src/models/classifier.py`: `272FFCBA6019A4679C9E3CE803E8AD7BBCCFCE4478B7B2CDD230A14E4027ECDA`
  - `src/models/contrastive.py`: `60FAF2B6FA920E4B1FCB7AFB1EAEC125D169F858E64096B8DE45E19BEA2D6510`
  - `src/train_utils.py`: `BAEE19E9140F57D9C8EBF66F1577DE760CF1975DBF98E43A14EF3ADA3291C25A`
  - `src/train_classifier.py`: `AA3D5F4B08146F58632C4C35BA231DE47CDFAE6038C72815B65BEA3C3ECB7D57`
  - `src/train_contrastive.py`: `382796D57AD193E2C98721022D39178B326D51F1A8E758F443A1AEAD985690FC`
  - `results/training/cls_history.csv`: `E3B46083BB50A95984DC8A432E5299BE6D0B7A4C1AD6739D68EA0E7E1190A8C2`
  - `results/training/con_history.csv`: `57540AE2291CC6EB7301C64118E7502654448C089F568A7501A07F474DF53641`
  - `app.py`: `30CCBE197ADFB4428121E30128AF35CD7932743ECBB0FE5E276192D975A4A6BE`

---

## 9. Dashboard Integration Assessment & Scope Confirmation

- **Dashboard Changes Required (Reported Only — Not Implemented):** To surface Phase 6 CNN metrics and live retrieval in the existing Streamlit app (`app.py`, `dashboard/`), `dashboard/baseline_performance.py` would load `results/phase6/comparison_{val,test}.csv` and `summary_metrics.csv`; `dashboard/matching_demo.py` would add `cnn_cls`/`cnn_con` using cached `load_cnn_encoder`, `encode_profiles`, and `retrieve_cosine_topk` from `src/evaluate_cnn.py`; and `dashboard/overview.py` would update the deep-learning pipeline status card. All dashboard files remain unmodified.
- **Scope Confirmation:** **Phase 7 has NOT been started.** No ablation experiments, retraining, or Phase 8 final thesis/report compilation have been executed.
