"""Page 7 — Phase 6 Evaluation: CNNs vs. Conventional Baselines."""

import pandas as pd
import streamlit as st

from dashboard.utils.data_loader import get_phase6_results
from dashboard.utils.formatters import ALGO_LABELS, ALL_ALGOS, format_condition_label, render_kpi_card, render_page_header
from dashboard.utils.visualizations import (
    ALL_COND_ORDER,
    plot_all_methods_clean_comparison,
    plot_all_methods_robustness_sweeps,
    plot_inference_times,
    plot_metric_across_conditions,
    plot_val_vs_test_generalization,
)


def _format_summary_table(summary_df: pd.DataFrame, split: str) -> pd.DataFrame:
    sub = summary_df[summary_df["split"] == split].copy()
    sub["Algorithm"] = sub["algorithm"].map(lambda a: ALGO_LABELS.get(a, a))
    out = pd.DataFrame(
        {
            "Algorithm": sub["Algorithm"],
            "Mean Top-1 (%)": (sub["mean_top1_all18"] * 100.0).round(2),
            "Mean Top-5 (%)": (sub["mean_top5_all18"] * 100.0).round(2),
            "Clean Top-1 (%)": (sub["clean_top1"] * 100.0).round(2),
            "Clean Top-5 (%)": (sub["clean_top5"] * 100.0).round(2),
            "Clean Med Err (m)": sub["clean_median_err_m"].round(1),
            "Combined Top-1 (%)": (sub["combined_top1"] * 100.0).round(2),
            "Combined Med Err (m)": sub["combined_median_err_m"].round(1),
            "Combined P90 Err (m)": sub["combined_p90_err_m"].round(1),
            "Online Query (ms/q)": sub["mean_query_runtime_ms"].round(3),
            "Offline DB Prep (s)": sub["db_prep_time_s"].round(2),
        }
    )
    return out.reset_index(drop=True)


def render() -> None:
    render_page_header(
        "Model Evaluation & Baseline Comparison (Phase 6)",
        "Head-to-head Candidate D comparison across all 6 methods (4 conventional baselines + 2 1D CNNs) and 18 degradation conditions.",
    )

    df_val = get_phase6_results("comparison_val")
    df_test = get_phase6_results("comparison_test")
    df_summary = get_phase6_results("summary_metrics")

    # Section A — Overall Comparison
    st.subheader("A. Overall 6-Method Comparison")
    overall_split_lbl = st.radio("Select Summary Split", ["Test (Final Holdout)", "Validation"], horizontal=True)
    overall_split = "test" if overall_split_lbl.startswith("Test") else "val"
    sum_split = df_summary[df_summary["split"] == overall_split].set_index("algorithm")

    best_mean = sum_split["mean_top1_all18"].idxmax()
    best_clean = sum_split["clean_top1"].idxmax()
    best_drift = sum_split["drift20_top1"].idxmax()
    fastest_q = sum_split["mean_query_runtime_ms"].idxmin()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            f"Contrastive CNN ({overall_split.upper()})",
            f"{sum_split.loc['cnn_con', 'mean_top1_all18']*100:.2f}%",
            f"Mean Top-1 | Clean: {sum_split.loc['cnn_con', 'clean_top1']*100:.2f}% | Med: {sum_split.loc['cnn_con', 'clean_median_err_m']:.1f} m",
        )
    with k2:
        render_kpi_card(
            f"Top Mean Top-1 ({ALGO_LABELS[best_mean]})",
            f"{sum_split.loc[best_mean, 'mean_top1_all18']*100:.2f}%",
            f"Clean Top-1 Leader: {ALGO_LABELS[best_clean]} ({sum_split.loc[best_clean, 'clean_top1']*100:.2f}%)",
        )
    with k3:
        render_kpi_card(
            f"Linear Drift Leader ({ALGO_LABELS[best_drift]})",
            f"{sum_split.loc[best_drift, 'drift20_top1']*100:.2f}%",
            f"drift20 condition | vs CLS: {sum_split.loc['cnn_cls', 'drift20_top1']*100:.2f}%",
        )
    with k4:
        render_kpi_card(
            f"Fastest Online Inference ({ALGO_LABELS[fastest_q]})",
            f"{sum_split.loc[fastest_q, 'mean_query_runtime_ms']:.3f} ms/q",
            f"Offline DB prep: {sum_split.loc[fastest_q, 'db_prep_time_s']:.2f} s",
        )

    st.dataframe(_format_summary_table(df_summary, overall_split), width="stretch", hide_index=True)

    # Tabs for B–F
    tab_cond, tab_rob, tab_gen, tab_inf, tab_find = st.tabs([
        "B. Condition-Wise",
        "C. Robustness Sweeps",
        "D. Validation vs Test",
        "E. Inference Performance",
        "F. Research Findings",
    ])

    with tab_cond:
        c1, c2 = st.columns(2)
        with c1:
            cond_split_lbl = st.selectbox("Split", ["Test", "Validation"], key="p6_cond_split")
            cond_split = "test" if cond_split_lbl == "Test" else "val"
        with c2:
            metric_map = {
                "Top-1 Accuracy (%)": ("top1_accuracy", True, False),
                "Top-5 Accuracy (%)": ("top5_accuracy", True, False),
                "Median Localization Error (m)": ("median_localization_error_m", False, True),
                "P90 Localization Error (m)": ("p90_localization_error_m", False, True),
            }
            metric_lbl = st.selectbox("Evaluation Metric", list(metric_map.keys()), key="p6_metric")
            metric_col, scale_pct, default_log = metric_map[metric_lbl]

        df_active = df_test if cond_split == "test" else df_val
        c3, c4 = st.columns(2)
        with c3:
            sel_algos = st.multiselect(
                "Algorithms",
                options=ALL_ALGOS,
                default=ALL_ALGOS,
                format_func=lambda a: ALGO_LABELS.get(a, a),
            )
        with c4:
            sel_conds = st.multiselect(
                "Noise Conditions (18 available)",
                options=ALL_COND_ORDER,
                default=ALL_COND_ORDER,
                format_func=format_condition_label,
            )

        log_y = st.checkbox("Use logarithmic Y-axis (error metrics)", value=default_log, key="p6_logy") if not scale_pct else False
        if sel_algos and sel_conds:
            st.plotly_chart(
                plot_metric_across_conditions(
                    df_active,
                    metric=metric_col,
                    ylabel=metric_lbl,
                    title=f"{cond_split_lbl} {metric_lbl} Across Selected Conditions (N = 3,000 queries)",
                    algos=sel_algos,
                    conditions=sel_conds,
                    scale_pct=scale_pct,
                    log_y=log_y,
                ),
                width="stretch",
            )
            sub_tbl = df_active[df_active["algorithm"].isin(sel_algos) & df_active["condition"].isin(sel_conds)][
                [
                    "condition", "algorithm", "top1_accuracy", "top5_accuracy",
                    "median_localization_error_m", "p90_localization_error_m",
                    "top1_flat", "top1_moderate", "top1_rugged", "avg_query_runtime_ms",
                ]
            ].copy()
            sub_tbl["algorithm"] = sub_tbl["algorithm"].map(lambda a: ALGO_LABELS.get(a, a))
            for col in ("top1_accuracy", "top5_accuracy", "top1_flat", "top1_moderate", "top1_rugged"):
                sub_tbl[col] = (sub_tbl[col] * 100.0).round(2)
            for col in ("median_localization_error_m", "p90_localization_error_m", "avg_query_runtime_ms"):
                sub_tbl[col] = sub_tbl[col].round(2)
            st.dataframe(sub_tbl, width="stretch", hide_index=True)
        else:
            st.info("Select at least one algorithm and one condition to display charts.")

    with tab_rob:
        rob_split_lbl = st.radio("Robustness Split", ["Test", "Validation"], horizontal=True, key="p6_rob_split")
        df_rob = df_test if rob_split_lbl == "Test" else df_val
        st.plotly_chart(plot_all_methods_robustness_sweeps(df_rob), width="stretch")
        st.plotly_chart(plot_all_methods_clean_comparison(df_rob), width="stretch")

        comb = df_rob[df_rob["condition"] == "combined"].set_index("algorithm").reindex(ALL_ALGOS)
        st.markdown(
            f"""
            <div class="tm-note">
                <strong>Combined Degradation ({rob_split_lbl}):</strong>
                Demeaned MSE = <strong>{comb.loc['mse_demean','top1_accuracy']*100:.2f}%</strong>,
                Raw MSE = <strong>{comb.loc['mse_raw','top1_accuracy']*100:.2f}%</strong>,
                Demeaned MAD = <strong>{comb.loc['mad_demean','top1_accuracy']*100:.2f}%</strong>,
                Contrastive CNN = <strong>{comb.loc['cnn_con','top1_accuracy']*100:.2f}%</strong>
                (Top-5: <strong>{comb.loc['cnn_con','top5_accuracy']*100:.2f}%</strong>),
                NCC = <strong>{comb.loc['ncc','top1_accuracy']*100:.2f}%</strong>,
                Classification CNN = <strong>{comb.loc['cnn_cls','top1_accuracy']*100:.2f}%</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_gen:
        st.plotly_chart(plot_val_vs_test_generalization(df_val, df_test), width="stretch")
        merged = df_val[["condition", "algorithm", "top1_accuracy"]].merge(
            df_test[["condition", "algorithm", "top1_accuracy"]],
            on=["condition", "algorithm"],
            suffixes=("_val", "_test"),
        )
        merged["shift_pp"] = (merged["top1_accuracy_test"] - merged["top1_accuracy_val"]) * 100.0
        gen_tbl = merged.groupby("algorithm")["shift_pp"].agg(["mean", "min", "max"]).reindex(ALL_ALGOS).reset_index()
        gen_tbl["algorithm"] = gen_tbl["algorithm"].map(lambda a: ALGO_LABELS.get(a, a))
        gen_tbl.columns = ["Algorithm", "Mean Test−Val Shift (pp)", "Worst Condition Shift (pp)", "Best Condition Shift (pp)"]
        for c_col in gen_tbl.columns[1:]:
            gen_tbl[c_col] = gen_tbl[c_col].round(2)
        st.dataframe(gen_tbl, width="stretch", hide_index=True)
        st.markdown(
            """
            <div class="tm-note">
                <strong>Holdout Discipline:</strong> The Candidate D test blocks (<code>b02, b05, b09</code>) and <code>test_*</code>
                conditions are a strict final holdout that were never used during CNN training, loss design, or checkpoint selection.
                All methods (including conventional baselines) show lower accuracy on Test (~2.0–2.4 pp baseline shift), reflecting
                higher intrinsic matching difficulty in the Test geographic blocks alongside a ~1.3 pp extra generalization gap for Contrastive CNN.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_inf:
        st.plotly_chart(plot_inference_times(df_val, df_test), width="stretch")
        inf_tbl = df_summary[df_summary["split"] == "test"][
            ["algorithm", "mean_query_runtime_ms", "db_prep_time_s"]
        ].set_index("algorithm").reindex(ALL_ALGOS).reset_index()
        inf_tbl["algorithm"] = inf_tbl["algorithm"].map(lambda a: ALGO_LABELS.get(a, a))
        inf_tbl["Speedup vs Demeaned MSE"] = (
            float(df_summary[(df_summary["split"] == "test") & (df_summary["algorithm"] == "mse_demean")]["mean_query_runtime_ms"].iloc[0])
            / inf_tbl["mean_query_runtime_ms"]
        ).round(2)
        inf_tbl.columns = ["Algorithm", "Online Query Time (ms/query)", "Offline DB Prep (s)", "Online Speedup vs Demeaned MSE (×)"]
        inf_tbl["Online Query Time (ms/query)"] = inf_tbl["Online Query Time (ms/query)"].round(3)
        inf_tbl["Offline DB Prep (s)"] = inf_tbl["Offline DB Prep (s)"].round(2)
        st.dataframe(inf_tbl, width="stretch", hide_index=True)

    with tab_find:
        st.markdown("### Verified Test Mean Top-1 Accuracy (18 Conditions, N = 3,000 Queries)")
        test_sum = df_summary[df_summary["split"] == "test"].set_index("algorithm").reindex(ALL_ALGOS)
        ref_df = pd.DataFrame(
            {
                "Algorithm": [ALGO_LABELS[a] for a in ALL_ALGOS],
                "Test Mean Top-1 (%)": (test_sum["mean_top1_all18"] * 100.0).round(2).values,
                "Test Clean Top-1 (%)": (test_sum["clean_top1"] * 100.0).round(2).values,
                "Test Bias20 Top-1 (%)": (test_sum["bias20_top1"] * 100.0).round(2).values,
                "Test Drift20 Top-1 (%)": (test_sum["drift20_top1"] * 100.0).round(2).values,
            }
        )
        st.dataframe(ref_df, width="stretch", hide_index=True)
        st.markdown(
            f"""
            <div class="tm-card">
                <div class="tm-kpi-label">Key Verified Empirical Findings</div>
                <ul style="margin:0.4rem 0 0 1.1rem;color:#243B5A;font-size:0.92rem;">
                    <li><strong>Raw MSE leads on clean & unbiased terrain:</strong> <code>mse_raw</code> achieves {test_sum.loc['mse_raw','clean_top1']*100:.2f}% Test clean Top-1 and {test_sum.loc['mse_raw','mean_top1_all18']*100:.2f}% overall mean Top-1 because absolute elevation strongly narrows geographic ambiguity, but fails under elevation bias (<code>bias20</code>: {test_sum.loc['mse_raw','bias20_top1']*100:.2f}%).</li>
                    <li><strong>Demeaned MSE is strongly bias-resistant:</strong> <code>mse_demean</code> maintains {test_sum.loc['mse_demean','bias20_top1']*100:.2f}% Test Top-1 under 20 m elevation bias and {test_sum.loc['mse_demean','combined_top1']*100:.2f}% under combined degradation.</li>
                    <li><strong>Contrastive CNN excels under linear drift:</strong> <code>cnn_con</code> leads all 6 algorithms on <code>drift20</code> ({test_sum.loc['cnn_con','drift20_top1']*100:.2f}% Test, {df_summary[(df_summary['split']=='val') & (df_summary['algorithm']=='cnn_con')]['drift20_top1'].iloc[0]*100:.2f}% Val) while delivering the fastest online CPU query latency ({test_sum.loc['cnn_con','mean_query_runtime_ms']:.3f} ms/query).</li>
                    <li><strong>Contrastive CNN outperforms Classification CNN everywhere:</strong> Contrastive InfoNCE beats 4,565-cell softmax classification on all 18 evaluated conditions ({test_sum.loc['cnn_con','mean_top1_all18']*100:.2f}% vs. {test_sum.loc['cnn_cls','mean_top1_all18']*100:.2f}% Test mean Top-1).</li>
                    <li><strong>No single method dominates every degradation condition:</strong> Different sensor error regimes favor different representations—evaluating both conventional metrics and learned embeddings establishes realistic trade-offs without overclaiming CNN superiority.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
