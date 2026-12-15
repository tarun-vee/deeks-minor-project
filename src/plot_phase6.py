"""Phase 6: Generate comparison and robustness visualizations for CNNs vs. conventional baselines."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dem_utils import PROJECT_ROOT, load_project_config

ALGO_ORDER = ["mse_raw", "mse_demean", "ncc", "mad_demean", "cnn_cls", "cnn_con"]
ALGO_LABELS = {
    "mse_raw": "Raw MSE",
    "mse_demean": "Demeaned MSE",
    "ncc": "NCC",
    "mad_demean": "Demeaned MAD",
    "cnn_cls": "Classification CNN",
    "cnn_con": "Contrastive CNN",
}
ALGO_COLORS = {
    "mse_raw": "#1f77b4",
    "mse_demean": "#2ca02c",
    "ncc": "#ff7f0e",
    "mad_demean": "#d62728",
    "cnn_cls": "#9467bd",
    "cnn_con": "#0b3d91",
}
ALGO_MARKERS = {
    "mse_raw": "o",
    "mse_demean": "s",
    "ncc": "^",
    "mad_demean": "D",
    "cnn_cls": "v",
    "cnn_con": "*",
}
COND_ORDER = [
    "clean",
    "sigma0", "sigma1", "sigma2", "sigma5", "sigma10", "sigma20",
    "keep100", "keep75", "keep50", "keep25",
    "bias0", "bias5", "bias20",
    "drift0", "drift5", "drift20",
    "combined",
]


def _bar_across_conditions(
    df_test: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    out_path: Path,
    scale: float = 1.0,
    ylim=None,
    log_y: bool = False,
) -> None:
    sub = df_test[df_test["condition"].isin(COND_ORDER)].copy()
    x = np.arange(len(COND_ORDER))
    n_algos = len(ALGO_ORDER)
    w = 0.84 / n_algos
    fig, ax = plt.subplots(figsize=(18.0, 5.8))
    for i, algo in enumerate(ALGO_ORDER):
        adf = sub[sub["algorithm"] == algo].set_index("condition").reindex(COND_ORDER)
        vals = adf[metric].values * scale
        ax.bar(x + (i - (n_algos - 1) / 2.0) * w, vals, width=w, label=ALGO_LABELS[algo], color=ALGO_COLORS[algo], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(COND_ORDER, rotation=32, ha="right", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(title, fontsize=12, fontweight="bold")
    if ylim is not None:
        ax.set_ylim(*ylim)
    if log_y:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_clean_comparison(df_test: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))
    x = np.arange(len(ALGO_ORDER))
    labels = [ALGO_LABELS[a] for a in ALGO_ORDER]
    t_clean = df_test[df_test["condition"] == "clean"].set_index("algorithm").reindex(ALGO_ORDER)

    w = 0.36
    axes[0].bar(x - w / 2, t_clean["top1_accuracy"] * 100, width=w, label="Top-1", color="#0b3d91")
    axes[0].bar(x + w / 2, t_clean["top5_accuracy"] * 100, width=w, label="Top-5", color="#7aa6d6")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Localization Accuracy (%)")
    axes[0].set_title("Clean Retrieval Accuracy (Test, tol=150 m)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower right")

    w3 = 0.25
    for idx_t, (col, lbl, clr) in enumerate(
        [("top1_flat", "Flat", "#98df8a"), ("top1_moderate", "Moderate", "#2ca02c"), ("top1_rugged", "Rugged", "#005a32")]
    ):
        axes[1].bar(x + (idx_t - 1) * w3, t_clean[col] * 100, width=w3, label=lbl, color=clr)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Top-1 Accuracy (%)")
    axes[1].set_title("Clean Top-1 by Terrain Roughness (Test)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(loc="lower right", ncol=3, fontsize=8.5)

    meds = t_clean["median_localization_error_m"].values
    bars = axes[2].bar(x, meds, width=0.55, color=[ALGO_COLORS[a] for a in ALGO_ORDER], alpha=0.9)
    for bar, val in zip(bars, meds):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + max(meds) * 0.02, f"{val:.1f}m", ha="center", va="bottom", fontsize=8.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    axes[2].set_ylim(0, max(meds) * 1.18)
    axes[2].set_ylabel("Median Localization Error (m)")
    axes[2].set_title("Clean Median Localization Error (Test)")
    axes[2].grid(axis="y", alpha=0.3)

    plt.suptitle("Clean-Condition Algorithm Comparison (Candidate D Test Set, N=3,000 queries)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_robustness_sweeps(df_test: pd.DataFrame, out_path: Path) -> None:
    sweeps = [
        ("Gaussian Noise", [("sigma0", 0), ("sigma1", 1), ("sigma2", 2), ("sigma5", 5), ("sigma10", 10), ("sigma20", 20)], "Gaussian Noise σ (m)"),
        ("Sparsification", [("keep100", 100), ("keep75", 75), ("keep50", 50), ("keep25", 25)], "Kept Samples (%)"),
        ("Constant Elevation Bias (σ=2 m)", [("bias0", 0), ("bias5", 5), ("bias20", 20)], "Bias Std (m)"),
        ("Linear Elevation Drift (σ=2 m)", [("drift0", 0), ("drift5", 5), ("drift20", 20)], "Drift Std (m)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), sharey=True)
    for ax, (title, cond_pairs, xlabel) in zip(axes.ravel(), sweeps):
        cond_names = [c for c, _ in cond_pairs]
        xs = [v for _, v in cond_pairs]
        for algo in ALGO_ORDER:
            sub = df_test[(df_test["algorithm"] == algo) & (df_test["condition"].isin(cond_names))].set_index("condition").reindex(cond_names)
            lw = 2.6 if algo.startswith("cnn_") else 1.8
            ms = 8 if algo == "cnn_con" else 6
            ax.plot(xs, sub["top1_accuracy"].values * 100, marker=ALGO_MARKERS[algo], color=ALGO_COLORS[algo], lw=lw, markersize=ms, label=ALGO_LABELS[algo])
        if title == "Sparsification":
            ax.invert_xaxis()
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="best")
    plt.suptitle("Robustness Curves Across Noise Severity Sweeps (Candidate D Test Set, N=3,000)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_val_vs_test_generalization(df_val: pd.DataFrame, df_test: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Left: Mean Top-1 across all 18 conditions (Val vs Test) and Key Severe Condition (combined)
    x = np.arange(len(ALGO_ORDER))
    w = 0.20
    v_grp = df_val.groupby("algorithm")["top1_accuracy"].mean().reindex(ALGO_ORDER) * 100
    t_grp = df_test.groupby("algorithm")["top1_accuracy"].mean().reindex(ALGO_ORDER) * 100
    v_comb = df_val[df_val["condition"] == "combined"].set_index("algorithm").reindex(ALGO_ORDER)["top1_accuracy"] * 100
    t_comb = df_test[df_test["condition"] == "combined"].set_index("algorithm").reindex(ALGO_ORDER)["top1_accuracy"] * 100

    axes[0].bar(x - 1.5 * w, v_grp.values, width=w, label="Mean (18 conds) Val", color="#7aa6d6")
    axes[0].bar(x - 0.5 * w, t_grp.values, width=w, label="Mean (18 conds) Test", color="#0b3d91")
    axes[0].bar(x + 0.5 * w, v_comb.values, width=w, label="Combined Val", color="#ffb870")
    axes[0].bar(x + 1.5 * w, t_comb.values, width=w, label="Combined Test", color="#e66101")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([ALGO_LABELS[a] for a in ALGO_ORDER], rotation=20, ha="right", fontsize=9)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Top-1 Accuracy (%)")
    axes[0].set_title("Validation vs. Test Summary Accuracy")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5, loc="upper left")

    # Right: Scatter of Validation vs Test Top-1 across all 18 conditions
    merged = df_val[["condition", "algorithm", "top1_accuracy"]].merge(
        df_test[["condition", "algorithm", "top1_accuracy"]],
        on=["condition", "algorithm"],
        suffixes=("_val", "_test"),
    )
    for algo in ALGO_ORDER:
        sub = merged[merged["algorithm"] == algo]
        axes[1].scatter(
            sub["top1_accuracy_val"] * 100,
            sub["top1_accuracy_test"] * 100,
            label=ALGO_LABELS[algo],
            color=ALGO_COLORS[algo],
            marker=ALGO_MARKERS[algo],
            s=55,
            alpha=0.9,
        )
    axes[1].plot([0, 100], [0, 100], "k--", lw=1.2, label="y = x (Perfect Parity)")
    axes[1].set_xlim(0, 105)
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("Validation Top-1 Accuracy (%)")
    axes[1].set_ylabel("Test Top-1 Accuracy (%)")
    axes[1].set_title("Condition-Wise Generalization Parity (18 conditions × 6 methods)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="lower right")

    plt.suptitle("Validation vs. Test Generalization Analysis (Candidate D)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_inference_time(df_val: pd.DataFrame, df_test: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
    x = np.arange(len(ALGO_ORDER))
    w = 0.35

    v_q = df_val.groupby("algorithm")["avg_query_runtime_ms"].mean().reindex(ALGO_ORDER)
    t_q = df_test.groupby("algorithm")["avg_query_runtime_ms"].mean().reindex(ALGO_ORDER)
    b1 = axes[0].bar(x - w / 2, v_q.values, width=w, label="Validation", color="#7aa6d6")
    b2 = axes[0].bar(x + w / 2, t_q.values, width=w, label="Test", color="#0b3d91")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([ALGO_LABELS[a] for a in ALGO_ORDER], rotation=20, ha="right", fontsize=9)
    axes[0].set_ylabel("Mean Query Inference Time (ms / query)")
    axes[0].set_title("Online Query Encoding + 295,704-DB Search Time")
    axes[0].set_ylim(0, max(v_q.max(), t_q.max()) * 1.18)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    v_db = df_val.groupby("algorithm")["db_prep_time_s"].first().reindex(ALGO_ORDER)
    t_db = df_test.groupby("algorithm")["db_prep_time_s"].first().reindex(ALGO_ORDER)
    b3 = axes[1].bar(x - w / 2, v_db.values, width=w, label="Validation DB (295,704)", color="#98df8a")
    b4 = axes[1].bar(x + w / 2, t_db.values, width=w, label="Test DB (295,704)", color="#005a32")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}s", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([ALGO_LABELS[a] for a in ALGO_ORDER], rotation=20, ha="right", fontsize=9)
    axes[1].set_ylabel("Offline DB Encoding / Prep Time (s)")
    axes[1].set_title("One-Time Database Preparation / Encoding Time")
    axes[1].set_ylim(0, max(v_db.max(), t_db.max()) * 1.18)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    plt.suptitle("CPU Runtime Comparison (12 Threads, 295,704 Reference Profiles)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_phase6_figures(phase6_dir: Path | None = None) -> list[Path]:
    if phase6_dir is None:
        cfg = load_project_config()
        phase6_dir = PROJECT_ROOT / cfg["paths"]["results_dir"] / "phase6"
    fig_dir = phase6_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_val = pd.read_csv(phase6_dir / "comparison_val.csv")
    df_test = pd.read_csv(phase6_dir / "comparison_test.csv")

    outputs = [
        fig_dir / "01_top1_accuracy_conditions.png",
        fig_dir / "02_top5_accuracy_conditions.png",
        fig_dir / "03_median_localization_error.png",
        fig_dir / "04_p90_localization_error.png",
        fig_dir / "05_clean_condition_comparison.png",
        fig_dir / "06_robustness_curves.png",
        fig_dir / "07_val_vs_test_generalization.png",
        fig_dir / "08_inference_time_comparison.png",
    ]

    _bar_across_conditions(
        df_test,
        metric="top1_accuracy",
        ylabel="Top-1 Accuracy (%, tol = 150 m)",
        title="Test Top-1 Accuracy Across All 18 Conditions (CNNs vs. Conventional Baselines, N = 3,000)",
        out_path=outputs[0],
        scale=100.0,
        ylim=(0, 105),
    )
    _bar_across_conditions(
        df_test,
        metric="top5_accuracy",
        ylabel="Top-5 Accuracy (%, tol = 150 m)",
        title="Test Top-5 Accuracy Across All 18 Conditions (CNNs vs. Conventional Baselines, N = 3,000)",
        out_path=outputs[1],
        scale=100.0,
        ylim=(0, 105),
    )
    _bar_across_conditions(
        df_test,
        metric="median_localization_error_m",
        ylabel="Median Localization Error (m, log scale)",
        title="Test Median Localization Error Across All 18 Conditions (N = 3,000)",
        out_path=outputs[2],
        log_y=True,
    )
    _bar_across_conditions(
        df_test,
        metric="p90_localization_error_m",
        ylabel="P90 Localization Error (m, log scale)",
        title="Test 90th-Percentile Localization Error Across All 18 Conditions (N = 3,000)",
        out_path=outputs[3],
        log_y=True,
    )
    plot_clean_comparison(df_test, outputs[4])
    plot_robustness_sweeps(df_test, outputs[5])
    plot_val_vs_test_generalization(df_val, df_test, outputs[6])
    plot_inference_time(df_val, df_test, outputs[7])

    print(f"Saved {len(outputs)} Phase 6 figures to {fig_dir}")
    return outputs


def main() -> None:
    generate_phase6_figures()


if __name__ == "__main__":
    main()
