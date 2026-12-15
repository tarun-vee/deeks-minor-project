# TERRAINMATCH DASHBOARD — PHASE 5 & 6 INTEGRATION REPORT

**Project:** Deep-Learning Based Terrain Profile Matching for Robust GPS-Denied Navigation  
**Application:** TerrainMatch (Streamlit + Plotly Research Dashboard)  
**Scope:** Dashboard upgrade integrating Phase 5 (CNN Models) and Phase 6 (Model Evaluation & Live CNN Matching Demo) across 8 navigation sections.

---

## 1. Files Created, Modified, and Untouched

### Created Files
| File | Purpose |
|---|---|
| `dashboard/cnn_models.py` | Page 6 (`6. CNN Models`): Model A & B architecture flow, checkpoint metadata, 4 training augmentations, and interactive Phase 5 epoch training/validation curves |
| `dashboard/model_evaluation.py` | Page 7 (`7. Model Evaluation`): Phase 6 6-method overall summary, interactive 18-condition comparison, 2×2 robustness sweeps, Val vs Test generalization, CPU inference latency, and verified findings |
| `tests/test_dashboard.py` | Verification suite testing data loaders, checkpoint metadata, CNN retrieval parity against `src/evaluate_cnn.py`, all 6 Matching Demo algorithms, and Streamlit `AppTest` rendering across all 8 pages |
| `DASHBOARD_PHASE6_INTEGRATION_REPORT.md` | Complete implementation and verification report for the upgraded dashboard |

### Modified Files
| File | Summary of Changes |
|---|---|
| `app.py` | Extended sidebar navigation to the 8 ordered sections (`1. Overview` through `8. Matching Demo`) and updated research scope description to Phases 1–6 |
| `dashboard/overview.py` | Updated pipeline status (Phases 1–6 Completed, Phase 7+ Pending), added dynamic Phase 6 headline metrics/findings, and added the simulation/field-validation limitation statement |
| `dashboard/matching_demo.py` | Added `cnn_cls` and `cnn_con` alongside all 4 conventional metrics; distinguishes cosine similarity (explicitly noted as uncalibrated, not a probability) from NCC and MSE/MAD distances |
| `dashboard/utils/formatters.py` | Added `BASELINE_ALGOS`, `CNN_ALGOS`, `ALL_ALGOS`, plus labels and colors for `cnn_cls` and `cnn_con` |
| `dashboard/utils/data_loader.py` | Added cached loaders (`get_training_history`, `get_checkpoint_info`, `get_phase6_results`) and resource caches (`get_cnn_encoder`, `get_cnn_db_embeddings`) without modifying weights |
| `dashboard/utils/metrics.py` | Extended `run_single_query_match` to execute CNN query encoding (`encode_profiles`) and chunked cosine retrieval (`retrieve_cosine_topk`) via cached DB embeddings |
| `dashboard/utils/visualizations.py` | Refactored grouped condition bar helper to avoid duplication and added `plot_cnn_training_curves`, `plot_all_methods_clean_comparison`, `plot_all_methods_robustness_sweeps`, `plot_val_vs_test_generalization`, and `plot_inference_times` |
| `DASHBOARD_README.md` | Documented all 8 sections, upgraded artifact requirements, and Windows PowerShell launch commands |

### Protected & Untouched Files
- Existing dashboard pages `dashboard/dataset_explorer.py`, `dashboard/profile_explorer.py`, `dashboard/noise_analysis.py`, `dashboard/baseline_performance.py`, and `.streamlit/config.toml` remain unchanged.
- All Phase 1–6 data, model, training, and evaluation artifacts (`data/processed/*`, `models/cls.pt`, `models/con.pt`, `src/*`, `results/baseline_*.csv`, `results/training/*.csv`, `results/phase6/*.csv`) remain byte-for-byte untouched.

---

## 2. Features Implemented

1. **8-Section Navigation (`app.py`):** Retained all 6 original sections and inserted `6. CNN Models` and `7. Model Evaluation`, placing the upgraded demo at `8. Matching Demo`.
2. **CNN Models (`dashboard/cnn_models.py`):**
   - Model A card: `TerrainClassifier` (`414,357` trainable params: `117,632` encoder + linear head over `4,565` 500 m location cells), Cross-Entropy Loss, selected checkpoint at **Epoch 15** (`64.40%` Val Top-1 @ `σ=5 m`).
   - Model B card: `TerrainContrastiveModel` (`117,632` params), Symmetric InfoNCE (`T = 0.1`), in-batch negatives over two views, selected checkpoint at **Epoch 3** (`95.60%` Val Top-1 @ `σ=5 m`).
   - Structured architecture diagram showing `64` samples → `(x - mean)/50.0 m` → `Conv1D(32, 64, 128)` + BN + ReLU + MaxPool → Flatten (`1,024`) → Linear (`64`) → L2 norm, plus Model A classification head branch.
   - Online training augmentation summary (Gaussian noise, elevation bias, linear drift, random sparsification).
   - Interactive 2×2 Plotly training charts (`cls_history.csv`, `con_history.csv`) with best-epoch star markers and expandable raw CSV tables.
3. **Model Evaluation (`dashboard/model_evaluation.py`):**
   - **A. Overall Comparison:** Validation vs. Test toggle, KPI highlights, and 6-method summary table loaded from `summary_metrics.csv`.
   - **B. Condition-Wise Comparison:** Interactive Split, Metric (`Top-1`, `Top-5`, `Median Error`, `P90 Error`), Algorithm multiselect, and all `18` Noise Conditions from `comparison_{val,test}.csv`.
   - **C. Robustness Sweeps:** 2×2 severity curves (`Gaussian`, `Sparsification`, `Bias`, `Drift`), clean-condition multi-panel breakdown, and `combined` degradation summary.
   - **D. Validation vs. Test Generalization:** Parity scatter (`18 × 6`), Val-to-Test delta table, and holdout test discipline note.
   - **E. Inference Performance:** Offline DB preparation/encoding time (`s`) vs. online query retrieval latency (`ms/query`) and speedups relative to Demeaned MSE.
   - **F. Research Findings:** Verified Test Mean Top-1 summary (`mse_raw` `88.17%`, `mse_demean` `88.03%`, `ncc` `82.86%`, `mad_demean` `87.65%`, `cnn_cls` `57.26%`, `cnn_con` `85.95%`) loaded dynamically from `summary_metrics.csv`.
4. **Upgraded Matching Demo (`dashboard/matching_demo.py`):**
   - Supports all 6 methods (`mse_raw`, `mse_demean`, `ncc`, `mad_demean`, `cnn_cls`, `cnn_con`) on clean `val` or `test` DBs (`295,704` profiles).
   - Uses `@st.cache_resource` (`get_cnn_encoder`, `get_cnn_db_embeddings`) so `val_db_X` / `test_db_X` are encoded at most once per model & split.
   - Identical preprocessing (`(x - mean)/50.0 m` via `src/evaluate_cnn.py:encode_profiles`) and `retrieve_cosine_topk` retrieval.
   - Explicitly identifies cosine similarity `[-1, 1]` as uncalibrated (not a probability).
5. **Upgraded Overview (`dashboard/overview.py`):**
   - Reflects Phases 1–6 completion, `6` matched algorithms, `18` conditions, dynamic best clean Top-1 KPI, headline Phase 6 findings, and the explicit simulation/field-validation limitation.

---

## 3. Data Sources and Verified Schemas Used

- `results/training/cls_history.csv` (`15` rows): `epoch, lr, train_loss, train_cell_acc, val_top1_sigma5, val_top5_sigma5, val_median_err_m, val_mean_err_m, is_best, epoch_time_s`
- `results/training/con_history.csv` (`15` rows): `epoch, lr, train_loss, train_pair_acc, val_top1_sigma5, val_top5_sigma5, val_median_err_m, val_mean_err_m, is_best, epoch_time_s`
- `results/phase6/cnn_val.csv`, `cnn_test.csv` (`36` rows each) and `comparison_val.csv`, `comparison_test.csv` (`108` rows each): `split, condition, algorithm, n_queries, db_size, tol_m, top1_accuracy, top5_accuracy, mean_localization_error_m, median_localization_error_m, rmse_localization_error_m, p90_localization_error_m, top1_flat, top1_moderate, top1_rugged, total_runtime_s, avg_query_runtime_ms, db_prep_time_s`
- `results/phase6/summary_metrics.csv` (`12` rows): `split, algorithm, clean_top1, clean_top5, clean_median_err_m, sigma5_top1, sigma10_top1, sigma20_top1, keep50_top1, keep25_top1, bias20_top1, drift20_top1, combined_top1, combined_top5, combined_median_err_m, combined_p90_err_m, mean_top1_all18, mean_top5_all18, mean_query_runtime_ms, db_prep_time_s`
- `models/cls.pt` and `models/con.pt` (`weights_only=True`, `.eval()`, `requires_grad=False`)

---

## 4. Tests Executed and Actual Results

All test suites ran after the final code edit and exited with code **`0`**:
1. `.\.venv\Scripts\python.exe -m tests.test_dashboard` — **PASSED**:
   - `PASS 1: Data loaders, checkpoint metadata, CNN retrieval parity, and all 6 Matching Demo algos`
   - `PASS 2: Streamlit AppTest rendered all 8 pages + CNN Matching Demo cleanly without exceptions`
   - `ALL DASHBOARD PHASE 6 INTEGRATION TESTS PASSED`
2. `.\.venv\Scripts\python.exe -m tests.test_phase6` — **PASSED** (`ALL PHASE 6 UNIT & SCHEMA TESTS PASSED`).
3. `.\.venv\Scripts\python.exe -m tests.test_models` — **PASSED** (`ALL PHASE 5 MODEL & TRAINING UNIT TESTS PASSED`).
4. `.\.venv\Scripts\python.exe -m tests.test_baselines` — **PASSED** (`ALL PHASE 4 BASELINE TESTS PASSED`).

---

## 5. Runtime Verification (Streamlit Server Startup)

Verified live Streamlit server launch (`.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8511 --server.headless true`) and HTTP probe in the same Windows PowerShell command before terminating cleanly:
- `STREAMLIT_HTTP_STATUS: health=200 index=200 body=ok`

---

## 6. Protected Artifact Integrity Verification (SHA-256)

All checked protected Phase 2–6 artifacts and untouched dashboard/config files retained identical byte sizes and SHA-256 hashes:

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `data/processed/region2_blocks.json` | 2,315 | `B89AF9C2F1342FE5463A16B6225CDBE509869DD2E73978550DBC87E3CBB4EEC9` |
| `data/processed/region2_dataset.npz` | 195,279,294 | `416FFDD6F12C7B056C61F665C3F6670829539D8B916032DAE0E61EDCAD6A0EF2` |
| `data/processed/region2_conditions.npz` | 27,657,142 | `B4750700AEEEC5C50B69674CDA4F58E6495EDFF49D90477ED6F596A11A85970F` |
| `src/baselines.py` | 9,161 | `C3737E5402FE696FECDEBC2B3C625B46F0C2B2388225412B27A1B0C77F65BA33` |
| `src/trajectories.py` | 6,559 | `F15D700B399118232E8CC1BA46E993B11476E2D21664C6AAE0E8343156F04B74` |
| `src/noise.py` | 5,913 | `EA88E7DFBB68EFA5864AF45BEA7567E6B84A7C86CC66CD24330E0FB8281BB9E0` |
| `src/models/encoder.py` | 2,079 | `E6DD2FAFDB3A8156883E6106F167524448AB053FBA7F61FD9054A451E2D3BFAE` |
| `src/models/classifier.py` | 935 | `272FFCBA6019A4679C9E3CE803E8AD7BBCCFCE4478B7B2CDD230A14E4027ECDA` |
| `src/models/contrastive.py` | 1,727 | `60FAF2B6FA920E4B1FCB7AFB1EAEC125D169F858E64096B8DE45E19BEA2D6510` |
| `src/train_utils.py` | 7,212 | `BAEE19E9140F57D9C8EBF66F1577DE760CF1975DBF98E43A14EF3ADA3291C25A` |
| `src/train_classifier.py` | 6,467 | `AA3D5F4B08146F58632C4C35BA231DE47CDFAE6038C72815B65BEA3C3ECB7D57` |
| `src/train_contrastive.py` | 6,220 | `382796D57AD193E2C98721022D39178B326D51F1A8E758F443A1AEAD985690FC` |
| `src/evaluate_cnn.py` | 12,904 | `0FE67D7AA282FAE59C9DEBE445B98D7654E97330AC7BA43EAA2AE68BF0D0E987` |
| `models/cls.pt` | 1,742,677 | `67F10D246EBB61FE407BD43F08F8706C5AB2799E62500DCEFC19CA428642D87E` |
| `models/con.pt` | 481,962 | `619025934A8B7ACB4AAAC6BC11049D472CBC2E5637615B6631B4F04D0E7C0417` |
| `results/baseline_val.csv` | 18,381 | `C6441700F915BAEEF815C02BCFE98D1A1A6DECE800F5E5C0B9826DB4CD6DF242` |
| `results/baseline_test.csv` | 18,292 | `83A9F92F3AB0869824CE12386CF1A0EBAAB100205560FEA9769DC3F7B923EE88` |
| `results/training/cls_history.csv` | 2,098 | `E3B46083BB50A95984DC8A432E5299BE6D0B7A4C1AD6739D68EA0E7E1190A8C2` |
| `results/training/con_history.csv` | 2,357 | `57540AE2291CC6EB7301C64118E7502654448C089F568A7501A07F474DF53641` |
| `results/phase6/cnn_val.csv` | 9,000 | `80225587F02756A5B53EF62ADB5283137FC7B608B32515A4FAE4E20F6D5097D8` |
| `results/phase6/cnn_test.csv` | 9,233 | `51EE92AC4B75E06F00102A9D054062BDCEB32BAB1D83244970EAAA19E11D0515` |
| `results/phase6/comparison_val.csv` | 27,109 | `3E60305B2F33A8B9CBBAB97C9A59FB1A89D336F2F4352EF84ADDC66D871B5BE6` |
| `results/phase6/comparison_test.csv` | 27,253 | `B5633C36441E1DD7B22B84218615055A6AC1D5F475A7BB80219D3CF93FA0CBEE` |
| `results/phase6/summary_metrics.csv` | 4,010 | `7DD8B84DBA7479A27F6F9A6B231BAF093FC2697E93D4BB8C040D281BC6C3DD8D` |
| `.streamlit/config.toml` | 182 | `5A719F6C1B697A696F07E96ABD479FE6CCD9C064A8717C266BFDD11B0A6CD5DC` |
| `dashboard/dataset_explorer.py` | 3,284 | `5CD9708C8149001733D171F88E4C264A26C0D4271E425AEE0969D492A65CABCE` |
| `dashboard/profile_explorer.py` | 4,493 | `8CA2986B9E26FB3DADABC5D17CC1024F0378750C3CC2E8A23F54A91425BB04F6` |
| `dashboard/noise_analysis.py` | 2,627 | `0E801E6374DA4040F26785103B8F707533BFA56FEE9CBEF5BD0AECCD831397B2` |
| `dashboard/baseline_performance.py` | 4,804 | `1BB5A73E2389B9AC9A184ED45A408DC9CE28741DD594AAE3EF708CCC6F57FEE0` |

---

## 7. Remaining Limitations

1. **First-time DB embedding cache warmup:** When first selecting `cnn_cls` or `cnn_con` on a split in `8. Matching Demo`, encoding all `295,704` database profiles takes ~`6–8 s` on CPU; subsequent queries on that cached `(model, split)` execute in `< 20 ms`.
2. **Research scope limitation:** As stated in `dashboard/overview.py`, experiments use Copernicus GLO-30 DSM data and simulated degradations rather than real-world field-test data. Phase 7 ablations have not been started.
