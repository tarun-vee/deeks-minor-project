"""Page 6 — Phase 5 1D CNN Architectures, Augmentations, and Training History."""

import pandas as pd
import streamlit as st

from dashboard.utils.data_loader import get_checkpoint_info, get_training_history
from dashboard.utils.formatters import render_kpi_card, render_page_header
from dashboard.utils.visualizations import plot_cnn_training_curves


def _safe_load_ckpt(model_key: str) -> tuple[dict | None, str | None]:
    try:
        return get_checkpoint_info(model_key), None
    except FileNotFoundError as exc:
        return None, str(exc)


def render() -> None:
    render_page_header(
        "CNN Models & Training (Phase 5)",
        "Shared 1D CNN encoder trained under supervised 500 m cell classification vs. symmetric InfoNCE contrastive learning.",
    )

    cls_ckpt, cls_err = _safe_load_ckpt("cnn_cls")
    con_ckpt, con_err = _safe_load_ckpt("cnn_con")
    df_cls = get_training_history("cls")
    df_con = get_training_history("con")

    st.subheader("Trained Model Specifications & Checkpoint Status")
    col_a, col_b = st.columns(2)

    with col_a:
        if cls_ckpt is not None:
            m = cls_ckpt["metadata"]
            st.markdown(
                f"""
                <div class="tm-card">
                    <div class="tm-kpi-label">Model A — Classification CNN <span class="tm-pill-done">Available</span></div>
                    <div class="tm-kpi-val" style="font-size:1.2rem;margin-bottom:0.4rem;">TerrainClassifier ({cls_ckpt['total_params']:,} params)</div>
                    <ul style="margin:0.3rem 0 0 1.1rem;color:#243B5A;font-size:0.89rem;">
                        <li><strong>Encoder / Embedding:</strong> Shared 1D CNN encoder ({cls_ckpt['encoder_params']:,} params) → {m.get('embedding_dim', 64)}-D L2-normalized vector</li>
                        <li><strong>Classification Head:</strong> Linear(64 → {int(m.get('num_classes', 4565)):,}) over {int(m.get('cell_size_m', 500))} m training location cells</li>
                        <li><strong>Objective:</strong> Cross-Entropy Loss (<code>nn.CrossEntropyLoss</code>)</li>
                        <li><strong>Optimizer / Schedule:</strong> Adam (lr={m.get('lr', 0.001)}), CosineAnnealingLR (T_max={m.get('epochs', 15)}), batch={m.get('batch_size', 256)}, seed={m.get('seed', 0)}</li>
                        <li><strong>Selected Checkpoint:</strong> Epoch <strong>{m.get('best_epoch')}</strong> (Val Top-1 @ σ=5 m: <strong>{float(m.get('best_val_top1_sigma5', 0.0))*100:.2f}%</strong>)</li>
                        <li><strong>Artifact:</strong> <code>models/{cls_ckpt['filename']}</code> ({cls_ckpt['size_bytes']:,} bytes)</li>
                        <li><strong>SHA-256:</strong> <code>{cls_ckpt['sha256'][:16]}…{cls_ckpt['sha256'][-12:]}</code></li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning(f"Classification checkpoint unavailable: {cls_err}")

    with col_b:
        if con_ckpt is not None:
            m = con_ckpt["metadata"]
            st.markdown(
                f"""
                <div class="tm-card">
                    <div class="tm-kpi-label">Model B — Contrastive CNN <span class="tm-pill-done">Available</span></div>
                    <div class="tm-kpi-val" style="font-size:1.2rem;margin-bottom:0.4rem;">TerrainContrastiveModel ({con_ckpt['total_params']:,} params)</div>
                    <ul style="margin:0.3rem 0 0 1.1rem;color:#243B5A;font-size:0.89rem;">
                        <li><strong>Encoder / Embedding:</strong> Shared 1D CNN encoder → {m.get('embedding_dim', 64)}-D L2-normalized embedding</li>
                        <li><strong>Contrastive Objective:</strong> Symmetric InfoNCE loss (temperature = {m.get('temperature', 0.1)})</li>
                        <li><strong>Negative Sampling:</strong> In-batch negatives from two independently augmented profile views</li>
                        <li><strong>Optimizer / Schedule:</strong> Adam (lr={m.get('lr', 0.001)}), CosineAnnealingLR (T_max={m.get('epochs', 15)}), batch={m.get('batch_size', 256)}, seed={m.get('seed', 0)}</li>
                        <li><strong>Selected Checkpoint:</strong> Epoch <strong>{m.get('best_epoch')}</strong> (Val Top-1 @ σ=5 m: <strong>{float(m.get('best_val_top1_sigma5', 0.0))*100:.2f}%</strong>)</li>
                        <li><strong>Artifact:</strong> <code>models/{con_ckpt['filename']}</code> ({con_ckpt['size_bytes']:,} bytes)</li>
                        <li><strong>SHA-256:</strong> <code>{con_ckpt['sha256'][:16]}…{con_ckpt['sha256'][-12:]}</code></li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning(f"Contrastive checkpoint unavailable: {con_err}")

    st.subheader("Shared 1D CNN Encoder Architecture")
    st.markdown(
        """
        <div class="tm-card" style="background:#F8FAFD;">
            <div style="font-family:monospace;font-size:0.88rem;line-height:1.75;color:#0F294A;">
                <strong>Shared Backbone (<code>TerrainEncoder1D</code>):</strong><br>
                Input Profile (64 samples)<br>
                → Normalization: <code>(x − mean(x)) / 50.0 m</code> → <code>(B, 1, 64)</code><br>
                → Conv1D (32 channels, k=5, pad=2) + BatchNorm + ReLU + MaxPool(2) → <code>(B, 32, 32)</code><br>
                → Conv1D (64 channels, k=5, pad=2) + BatchNorm + ReLU + MaxPool(2) → <code>(B, 64, 16)</code><br>
                → Conv1D (128 channels, k=5, pad=2) + BatchNorm + ReLU + MaxPool(2) → <code>(B, 128, 8)</code><br>
                → Flatten (<code>128 × 8 = 1,024</code> features)<br>
                → Linear (<code>1,024 → 64</code>)<br>
                → L2 Normalization → <strong>64-D Unit Embedding (<code>||z||₂ = 1.0</code>)</strong>
            </div>
            <hr style="margin:0.7rem 0;border:none;border-top:1px solid #DCE6F5;">
            <div style="display:flex;gap:1.5rem;flex-wrap:wrap;font-size:0.87rem;color:#243B5A;">
                <div><strong>Model A Branch:</strong> 64-D Embedding → <code>Linear(64 → 4,565)</code> classification head → Cross-Entropy Loss (inference uses 64-D embedding)</div>
                <div><strong>Model B Branch:</strong> Two augmented views <code>(x₁, x₂)</code> → shared 64-D embeddings <code>(z₁, z₂)</code> → Symmetric InfoNCE (<code>T = 0.1</code>, in-batch negatives)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Identical Online Training Augmentations")
    aug_cols = st.columns(4)
    aug_specs = [
        ("Gaussian Noise", "σ ~ U(0, 20 m)", "Additive sample-wise sensor noise N(0, σ²)."),
        ("Elevation Bias", "bias_std ~ U(0, 20 m)", "Constant profile-wide vertical offset N(0, bias_std²)."),
        ("Linear Drift", "drift_std ~ U(0, 20 m)", "Smooth linear ramp error across 64 samples."),
        ("Profile Sparsification", "keep ~ U(25%, 100%)", "Random subsampling with endpoints kept & linear interpolation."),
    ]
    for col, (t, val, desc) in zip(aug_cols, aug_specs):
        with col:
            render_kpi_card(t, val, desc)

    st.subheader("15-Epoch Training & Validation Curves")
    cls_best = df_cls.loc[df_cls["val_top1_sigma5"].idxmax()]
    con_best = df_con.loc[df_con["val_top1_sigma5"].idxmax()]
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("CLS Final Train Loss", f"{df_cls['train_loss'].iloc[-1]:.4f}", f"Train cell acc: {df_cls['train_cell_acc'].iloc[-1]*100:.2f}%")
    with m2:
        render_kpi_card("CLS Best Val Top-1 (σ=5m)", f"{cls_best['val_top1_sigma5']*100:.2f}%", f"Epoch {int(cls_best['epoch'])} | Top-5: {cls_best['val_top5_sigma5']*100:.2f}%")
    with m3:
        render_kpi_card("CON Final Train Loss", f"{df_con['train_loss'].iloc[-1]:.4f}", f"Pair acc: {df_con['train_pair_acc'].iloc[-1]*100:.2f}%")
    with m4:
        render_kpi_card("CON Best Val Top-1 (σ=5m)", f"{con_best['val_top1_sigma5']*100:.2f}%", f"Epoch {int(con_best['epoch'])} | Top-5: {con_best['val_top5_sigma5']*100:.2f}%")

    st.plotly_chart(plot_cnn_training_curves(df_cls, df_con), width="stretch")

    st.markdown(
        """
        <div class="tm-note">
            <strong>Validation Criterion Note:</strong> Because validation terrain blocks (<code>b01, b06, b10</code>) are geographically disjoint
            from the 4,565 training 500 m cells, cross-entropy validation loss is undefined on the validation split. Both models are therefore
            selected strictly using validation retrieval Top-1 accuracy under <code>val_sigma5</code> against <code>val_db_X</code> (<code>tol = 150 m</code>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Inspect Raw Epoch History Tables (cls_history.csv & con_history.csv)", expanded=False):
        tc1, tc2 = st.columns(2)
        with tc1:
            st.caption("Classification CNN (`results/training/cls_history.csv`)")
            st.dataframe(df_cls, width="stretch", hide_index=True)
        with tc2:
            st.caption("Contrastive CNN (`results/training/con_history.csv`)")
            st.dataframe(df_con, width="stretch", hide_index=True)
