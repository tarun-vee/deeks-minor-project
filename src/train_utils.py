"""Shared utilities for reproducible Phase 5 CNN training, augmentation, and validation retrieval."""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.dem_utils import PROJECT_ROOT, load_project_config


def set_seed(seed: int = 0) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_cell_labels(train_xy: np.ndarray, cell_size_m: float = 500.0) -> tuple[np.ndarray, np.ndarray]:
    """Derive deterministic integer class labels from training coordinates using 500 m cells."""
    if train_xy.ndim != 2 or train_xy.shape[1] != 2:
        raise ValueError(f"Expected train_xy shape (N, 2), got {train_xy.shape}")
    grid_coords = np.floor(train_xy / cell_size_m).astype(np.int64)
    # Sort unique (cell_row, cell_col) lexicographically so label IDs are deterministic
    unique_cells, inverse = np.unique(grid_coords, axis=0, return_inverse=True)
    return inverse.astype(np.int64), unique_cells.astype(np.int64)


def augment_profiles_batch(
    x: torch.Tensor,
    generator: torch.Generator | None = None,
    max_sigma_m: float = 20.0,
    max_bias_m: float = 20.0,
    max_drift_m: float = 20.0,
    min_keep_frac: float = 0.25,
) -> torch.Tensor:
    """Apply vectorized Gaussian noise, constant bias, linear drift, and random sparsification.

    Does not mutate input tensor x. Matches the degradation families of src/noise.py.
    """
    bsz, n_pts = x.shape
    device = x.device
    dtype = x.dtype

    # Sample per-profile degradation severities uniformly across project noise regimes
    sigma = torch.rand((bsz, 1), device=device, dtype=dtype, generator=generator) * max_sigma_m
    bias_std = torch.rand((bsz, 1), device=device, dtype=dtype, generator=generator) * max_bias_m
    drift_std = torch.rand((bsz, 1), device=device, dtype=dtype, generator=generator) * max_drift_m

    gauss = torch.randn((bsz, n_pts), device=device, dtype=dtype, generator=generator) * sigma
    bias = torch.randn((bsz, 1), device=device, dtype=dtype, generator=generator) * bias_std
    t_ramp = torch.linspace(0.0, 1.0, n_pts, device=device, dtype=dtype)[None, :]
    drift = torch.randn((bsz, 1), device=device, dtype=dtype, generator=generator) * drift_std * t_ramp

    y = x + gauss + bias + drift

    # Vectorized random sparsification + piecewise linear interpolation (endpoints always kept)
    keep_prob = min_keep_frac + torch.rand((bsz, 1), device=device, dtype=dtype, generator=generator) * (1.0 - min_keep_frac)
    rand_mask = torch.rand((bsz, n_pts), device=device, dtype=dtype, generator=generator) < keep_prob
    rand_mask[:, 0] = True
    rand_mask[:, -1] = True

    idx = torch.arange(n_pts, device=device).unsqueeze(0).expand(bsz, n_pts)
    left_idx = torch.cummax(torch.where(rand_mask, idx, -1), dim=1).values
    rev_idx = torch.where(rand_mask.flip(1), idx.flip(1), n_pts)
    right_idx = torch.cummin(rev_idx, dim=1).values.flip(1)

    y_left = torch.gather(y, 1, left_idx)
    y_right = torch.gather(y, 1, right_idx)
    span = (right_idx - left_idx).clamp(min=1).to(dtype)
    alpha = (idx - left_idx).to(dtype) / span
    return y_left + alpha * (y_right - y_left)


def load_training_and_val_data() -> dict:
    """Load training profiles/coordinates and validation retrieval arrays (never touches test split)."""
    cfg = load_project_config()
    name = cfg["main_dataset"]
    proc_dir = PROJECT_ROOT / cfg["paths"]["processed_data_dir"]
    tol_m = float(cfg.get("evaluation", {}).get("localization_tolerance_m", 150.0))

    d = np.load(proc_dir / f"{name}_dataset.npz")
    c = np.load(proc_dir / f"{name}_conditions.npz")

    return {
        "train_X": np.array(d["train_X"], dtype=np.float32, copy=True),
        "train_xy": np.array(d["train_xy"], dtype=np.float32, copy=True),
        "val_q_sigma5": np.array(c["val_sigma5"], dtype=np.float32, copy=True),
        "val_q_xy": np.array(d["val_q_xy"], dtype=np.float32, copy=True),
        "val_db_X": np.array(d["val_db_X"], dtype=np.float32, copy=True),
        "val_db_xy": np.array(d["val_db_xy"], dtype=np.float32, copy=True),
        "tol_m": tol_m,
    }


@torch.no_grad()
def encode_array(
    encoder: nn.Module,
    arr: np.ndarray,
    batch_size: int = 2048,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Encode a 2D numpy profile array into (N, 64) L2-normalized embeddings."""
    if device is None:
        device = next(encoder.parameters()).device
    was_training = encoder.training
    encoder.eval()
    embs = []
    for i in range(0, len(arr), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(arr[i : i + batch_size], dtype=np.float32)).to(device)
        embs.append(encoder(xb).cpu())
    if was_training:
        encoder.train()
    return torch.cat(embs, dim=0)


@torch.no_grad()
def evaluate_val_retrieval(
    encoder: nn.Module,
    val_q_sigma5: np.ndarray,
    val_q_xy: np.ndarray,
    val_db_X: np.ndarray,
    val_db_xy: np.ndarray,
    tol_m: float = 150.0,
    encode_batch_size: int = 2048,
    q_chunk: int = 500,
    db_chunk: int = 65536,
) -> dict:
    """Evaluate cosine nearest-neighbor retrieval on validation sigma=5 m queries against val_db."""
    q_emb = encode_array(encoder, val_q_sigma5, batch_size=encode_batch_size)
    db_emb = encode_array(encoder, val_db_X, batch_size=encode_batch_size)

    top_idx_list = []
    n_db = db_emb.shape[0]
    for i in range(0, q_emb.shape[0], q_chunk):
        qb = q_emb[i : i + q_chunk]
        best_vals, best_idx = None, None
        for j in range(0, n_db, db_chunk):
            sim = qb @ db_emb[j : j + db_chunk].T
            vals, idx = sim.topk(5, dim=1, largest=True)
            idx = idx + j
            if best_vals is None:
                best_vals, best_idx = vals, idx
            else:
                cat_v = torch.cat([best_vals, vals], dim=1)
                cat_i = torch.cat([best_idx, idx], dim=1)
                top_v, pos = cat_v.topk(5, dim=1, largest=True)
                best_vals = top_v
                best_idx = cat_i.gather(1, pos)
        top_idx_list.append(best_idx)

    pred_idx = torch.cat(top_idx_list, dim=0).numpy()
    d_all = np.linalg.norm(val_db_xy[pred_idx] - val_q_xy[:, None, :], axis=2)
    err1 = d_all[:, 0]
    return {
        "val_top1_sigma5": float((err1 <= tol_m).mean()),
        "val_top5_sigma5": float((d_all.min(axis=1) <= tol_m).mean()),
        "val_median_err_m": float(np.median(err1)),
        "val_mean_err_m": float(err1.mean()),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    encoder: nn.Module,
    metadata: dict,
) -> None:
    """Save weights-only-compatible checkpoint containing full model, encoder, and metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "encoder_state_dict": encoder.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, path)
