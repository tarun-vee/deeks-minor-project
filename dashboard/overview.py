"""Page 1 — Overview of TerrainMatch research implementation (Phases 1–6)."""

import streamlit as st

from dashboard.utils.data_loader import (
    get_baseline_results,
    get_blocks_metadata,
    get_dataset_summary,
    get_dem_overview_and_downsampled,
    get_phase6_results,
    get_project_config,
)
from dashboard.utils.formatters import ALGO_LABELS, render_kpi_card, render_page_header


def render() -> None:
    render_page_header(
        "Research Overview — TerrainMatch",
        "Deep-Learning Based Terrain Profile Matching for Robust GPS-Denied Navigation (Phases 1–6 Integrated Platform)",
    )

    cfg = get_project_config()
    blocks = get_blocks_metadata()
    ds_info = get_dataset_summary()
    dem_info = get_dem_overview_and_downsampled("masked", stride=8)
    shapes = ds_info["shapes"]

    try:
        df_base_test = get_baseline_results("test")
        n_base_algos = int(df_base_test["algorithm"].nunique())
    except Exception:
        n_base_algos = 4

    try:
        df_summary = get_phase6_results("summary_metrics")
        df_test_sum = df_summary[df_summary["split"] == "test"].set_index("algorithm")
        best_clean_algo = df_test_sum["clean_top1"].idxmax()
        best_clean_val = float(df_test_sum.loc[best_clean_algo, "clean_top1"]) * 100.0
        con_clean_val = float(df_test_sum.loc["cnn_con", "clean_top1"]) * 100.0
        con_mean_val = float(df_test_sum.loc["cnn_con", "mean_top1_all18"]) * 100.0
        cls_mean_val = float(df_test_sum.loc["cnn_cls", "mean_top1_all18"]) * 100.0
        con_drift_val = float(df_test_sum.loc["cnn_con", "drift20_top1"]) * 100.0
        raw_mean_val = float(df_test_sum.loc["mse_raw", "mean_top1_all18"]) * 100.0
        n_cnn_algos = 2
        clean_kpi = f"{best_clean_val:.2f}%"
        clean_sub = f"{ALGO_LABELS[best_clean_algo]} | Contrastive CNN: {con_clean_val:.2f}%"
        has_p6 = True
    except Exception:
        n_cnn_algos = 0
        clean_kpi = "Pending"
        clean_sub = "Phase 6 results not found"
        has_p6 = False

    st.subheader("Verified Dataset & Experiment Scope")
    r1 = st.columns(5)
    with r1[0]:
        render_kpi_card("DEM Resolution", f"{cfg['dem']['resolution_m']} m", cfg["dem"]["processed_crs"])
    with r1[1]:
        render_kpi_card("Terrain Blocks", f"{len(blocks)}", "6 Train / 3 Val / 3 Test (Cand D)")
    with r1[2]:
        render_kpi_card("Training Profiles", f"{shapes['train_X'][0]:,}", f"{shapes['train_X'][1]} samples / profile")
    with r1[3]:
        render_kpi_card("Val / Test Queries", f"{shapes['val_q_X'][0]:,} / {shapes['test_q_X'][0]:,}", "Off-grid continuous starts")
    with r1[4]:
        render_kpi_card("Val / Test DB", f"{shapes['val_db_X'][0]:,}", "Per split (120 m stride, 8 headings)")

    r2 = st.columns(4)
    with r2[0]:
        render_kpi_card("Noise Conditions", f"{len(ds_info['test_conditions'])}", "Per split (clean + 17 degraded)")
    with r2[1]:
        render_kpi_card("Matched Algorithms", f"{n_base_algos + n_cnn_algos}", f"{n_base_algos} Conventional + {n_cnn_algos} 1D CNNs")
    with r2[2]:
        prof_len_m = int((cfg["profile"]["length_samples"] - 1) * cfg["profile"]["sample_spacing_m"])
        render_kpi_card("Best Clean Top-1 (Test)", clean_kpi, clean_sub)
    with r2[3]:
        render_kpi_card("Profile Span / Tolerance", f"{prof_len_m:,} m / {int(cfg['evaluation']['localization_tolerance_m'])} m", "64 pts @ 60 m | Euclidean tol")

    st.subheader("Research Pipeline Status (Phases 1–6 Complete)")
    steps = [
        ("Phase 1 — Environment & Raw DEM Preparation", "COMPLETED", "Reproducible .venv, Python 3.13, PyTorch CPU, Copernicus GLO-30 metadata verification."),
        ("Phase 2 — DEM Preprocessing & Candidate D Splits", "COMPLETED", "EPSG:32643 (30 m), sea masking, 12 balanced 700×700 px blocks with 128 px (3,840 m) gaps."),
        ("Phase 3 — Trajectory Profiles & Noise Simulation", "COMPLETED", "Opt1 symmetric [128, 572) trajectories, unbiased 8 headings, 18 independent Val/Test noise conditions."),
        ("Phase 4 — Conventional DEM Matching Baselines", "COMPLETED", "Full 3,000-query benchmarks for Raw MSE, Demeaned MSE, NCC, and Demeaned MAD."),
        ("Phase 5 — 1D CNN Model Development & Training", "COMPLETED", "15-epoch Classification CNN (4,565 cells, 414,357 params) & Contrastive CNN (InfoNCE T=0.1, 117,632 params)."),
        ("Phase 6 — CNN Evaluation & Baseline Comparison", "COMPLETED", "Full 18-condition, 3,000-query Val & Test cosine retrieval benchmark against all 4 baselines."),
        ("Phase 7+ — Ablations & Field Validation", "PENDING", "Hyperparameter ablations, sensor field trials, and final thesis compilation not yet started."),
    ]
    for title, status, desc in steps:
        pill = '<span class="tm-pill-done">Completed</span>' if status == "COMPLETED" else '<span class="tm-pill-pending">Pending (Phase 7+)</span>'
        st.markdown(
            f'<div class="tm-card"><strong>{title}</strong> &nbsp; {pill}<br>'
            f'<span style="color:#4A6485;font-size:0.87rem;">{desc}</span></div>',
            unsafe_allow_html=True,
        )

    if has_p6:
        st.subheader("Principal Phase 6 Research Findings (Candidate D Holdout Test)")
        st.markdown(
            f"""
            <div class="tm-card">
                <ul style="margin:0.2rem 0 0 1.1rem;color:#243B5A;font-size:0.9rem;">
                    <li><strong>Contrastive CNN decisively beats Classification CNN:</strong> Mean Top-1 across 18 test conditions is <strong>{con_mean_val:.2f}%</strong> vs. <strong>{cls_mean_val:.2f}%</strong>, outperforming classification on every single degradation regime.</li>
                    <li><strong>Highest clean & unbiased accuracy remains Raw MSE ({best_clean_val:.2f}% clean / {raw_mean_val:.2f}% mean):</strong> Absolute elevation strongly disambiguates locations when unbiased, though Raw MSE degrades sharply under constant barometric bias.</li>
                    <li><strong>Contrastive CNN leads under linear drift (<code>drift20</code>: {con_drift_val:.2f}%):</strong> Learned embeddings outperform all 4 baselines on heavy linear drift while running ~6.5× faster per query than MSE baselines.</li>
                    <li><strong>Empirical conclusion:</strong> No single algorithm dominates all error regimes; combining conventional metrics and contrastive representation benchmarks establishes clear operational trade-offs.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Study Dataset Information & Limitations")
    c1, c2 = st.columns(2)
    left, bottom, right, top = dem_info["bounds"]
    with c1:
        st.markdown(
            f"""
            <div class="tm-card">
                <div class="tm-kpi-label">Primary Research Region (region2)</div>
                <ul style="margin:0.4rem 0 0 1.1rem;color:#243B5A;font-size:0.9rem;">
                    <li><strong>Study Area:</strong> Western Ghats & Coastal Karnataka, India (~97.6 km × 99.6 km)</li>
                    <li><strong>Processed CRS:</strong> {dem_info['crs']}</li>
                    <li><strong>Raster Dimensions:</strong> {dem_info['width']:,} × {dem_info['height']:,} pixels ({dem_info['res'][0]:.0f} m × {dem_info['res'][1]:.0f} m)</li>
                    <li><strong>UTM Extent:</strong> E [{left:,.1f}, {right:,.1f}] m, N [{bottom:,.1f}, {top:,.1f}] m</li>
                    <li><strong>Masked Land Elevation:</strong> {dem_info['elev_min_m']:.2f} m to {dem_info['elev_max_m']:.2f} m (mean {dem_info['elev_mean_m']:.2f} m)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="tm-card">
                <div class="tm-kpi-label">Scientific Notes & Key Limitations</div>
                <ul style="margin:0.4rem 0 0 1.1rem;color:#243B5A;font-size:0.9rem;">
                    <li><strong>Simulated Evaluation Scope:</strong> The experiments use Copernicus GLO-30 elevation data and simulated terrain-profile degradation. Real-world vehicle and sensor field validation has not been performed.</li>
                    <li><strong>Surface Model (DSM) Limitation:</strong> Copernicus DEM GLO-30 is a Digital Surface Model capturing canopy and man-made structures, not a bare-earth Digital Terrain Model (DTM).</li>
                    <li><strong>Single-Region Scope:</strong> Primary evaluation covers one ~100 × 100 km region (<code>region1</code> is retained solely for pipeline debugging).</li>
                    <li><strong>Position-Only Tolerance:</strong> The 150 m localization check evaluates spatial proximity and does not penalize heading mismatch. Attribution: Copernicus DEM GLO-30 (c) DLR e.V.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
