"""Phase 6: Offline database/query encoding and cosine retrieval evaluation for trained 1D CNNs."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.baselines import (
    DEFAULT_DB_CHUNK,
    DEFAULT_Q_CHUNK,
    KMAX,
    _merge_topk,
    compute_metrics,
    detrended_std,
)
from src.dem_utils import PROJECT_ROOT, load_project_config
from src.models.classifier import TerrainClassifier
from src.models.contrastive import TerrainContrastiveModel

CNN_MODELS = ("cnn_cls", "cnn_con")
ALL_ALGORITHMS = ("mse_raw", "mse_demean", "ncc", "mad_demean", "cnn_cls", "cnn_con")
NORM_TOL = 1e-4


def load_cnn_encoder(model_key: str, ckpt_path: Path | None = None) -> tuple[nn.Module, dict]:
    """Load trained 1D CNN checkpoint weights cleanly in eval mode without modifying weights."""
    if model_key not in CNN_MODELS:
        raise ValueError(f"Unknown CNN model key '{model_key}'. Expected one of {CNN_MODELS}.")

    if ckpt_path is None:
        fname = "cls.pt" if model_key == "cnn_cls" else "con.pt"
        ckpt_path = PROJECT_ROOT / "models" / fname

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta = dict(ckpt["metadata"])
    emb_dim = int(meta.get("embedding_dim", 64))
    if emb_dim != 64:
        raise ValueError(f"Unexpected embedding_dim={emb_dim} in {ckpt_path}")

    if model_key == "cnn_cls":
        num_classes = int(meta["num_classes"])
        model: nn.Module = TerrainClassifier(num_classes=num_classes, embedding_dim=emb_dim)
    else:
        model = TerrainContrastiveModel(embedding_dim=emb_dim)

    model.load_state_dict(ckpt["model_state_dict"])
    encoder = model.encoder
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    # Confirm saved encoder_state_dict matches model.encoder identically
    enc_state = ckpt.get("encoder_state_dict", {})
    for k, v in encoder.state_dict().items():
        if k not in enc_state or not torch.equal(v, enc_state[k]):
            raise ValueError(f"encoder_state_dict mismatch on key '{k}' in {ckpt_path}")

    return encoder, meta


@torch.no_grad()
def encode_profiles(
    encoder: nn.Module,
    arr: np.ndarray,
    batch_size: int = 2048,
    norm_tol: float = NORM_TOL,
) -> torch.Tensor:
    """Encode a 2D elevation profile array to validated finite unit-norm (N, 64) embeddings."""
    if not np.isfinite(arr).all():
        raise ValueError("Input profile array contains NaN or Inf values.")
    encoder.eval()
    device = next(encoder.parameters()).device
    embs = []
    for i in range(0, len(arr), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(arr[i : i + batch_size], dtype=np.float32)).to(device)
        zb = encoder(xb).cpu()
        embs.append(zb)

    out = torch.cat(embs, dim=0)
    if out.shape != (len(arr), 64):
        raise ValueError(f"Expected embedding shape ({len(arr)}, 64), got {tuple(out.shape)}")
    if not torch.isfinite(out).all():
        raise ValueError("Encoder produced NaN or Inf embeddings.")

    norms = out.norm(dim=-1)
    max_dev = float((norms - 1.0).abs().max().item())
    if max_dev > norm_tol:
        raise ValueError(f"Embedding L2 norm deviated from 1.0 by {max_dev:.2e} (> {norm_tol})")
    return out


@torch.no_grad()
def retrieve_cosine_topk(
    q_emb: torch.Tensor,
    db_emb: torch.Tensor,
    k: int = KMAX,
    q_chunk: int = DEFAULT_Q_CHUNK,
    db_chunk: int = DEFAULT_DB_CHUNK,
) -> tuple[np.ndarray, np.ndarray]:
    """Retrieve Top-k database indices and cosine similarity scores via chunked matrix products."""
    n_db = int(db_emb.shape[0])
    if k <= 0 or k > n_db:
        raise ValueError(f"k={k} must be in [1, {n_db}].")

    all_idx = []
    all_scores = []
    for i in range(0, int(q_emb.shape[0]), q_chunk):
        qb = q_emb[i : i + q_chunk]
        best_vals, best_idx = None, None
        for j in range(0, n_db, db_chunk):
            j_end = min(j + db_chunk, n_db)
            scores = qb @ db_emb[j:j_end].T
            vals, idx = scores.topk(min(k, j_end - j), dim=1, largest=True)
            idx = idx + j
            best_vals, best_idx = _merge_topk(best_vals, best_idx, vals, idx, k=k, largest=True)
        all_scores.append(best_vals.cpu())
        all_idx.append(best_idx.cpu())

    return torch.cat(all_idx, dim=0).numpy(), torch.cat(all_scores, dim=0).numpy()


def evaluate_cnn_split(
    split: str,
    cfg: dict,
    encoders: dict[str, tuple[nn.Module, dict]] | None = None,
    q_chunk: int = DEFAULT_Q_CHUNK,
    db_chunk: int = DEFAULT_DB_CHUNK,
    encode_batch_size: int = 2048,
    max_queries: int | None = None,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    """Evaluate cnn_cls and cnn_con across all 18 conditions for a split ('val' or 'test')."""
    if split not in ("val", "test"):
        raise ValueError(f"Split must be 'val' or 'test', got '{split}'.")

    if encoders is None:
        encoders = {m: load_cnn_encoder(m) for m in CNN_MODELS}

    name = cfg["main_dataset"]
    proc_dir = PROJECT_ROOT / cfg["paths"]["processed_data_dir"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    phase6_dir = results_dir / "phase6"
    tol_m = float(cfg.get("evaluation", {}).get("localization_tolerance_m", 150.0))

    d = np.load(proc_dir / f"{name}_dataset.npz")
    c = np.load(proc_dir / f"{name}_conditions.npz")

    DB = np.array(d[f"{split}_db_X"], dtype=np.float32, copy=False)
    DBxy = np.array(d[f"{split}_db_xy"], dtype=np.float32, copy=False)
    Q_clean = np.array(d[f"{split}_q_X"], dtype=np.float32, copy=False)
    Qxy = np.array(d[f"{split}_q_xy"], dtype=np.float32, copy=False)

    if len(DB) != len(DBxy):
        raise ValueError(f"{split}_db_X ({len(DB)}) and {split}_db_xy ({len(DBxy)}) mismatch.")
    if len(Q_clean) != len(Qxy):
        raise ValueError(f"{split}_q_X ({len(Q_clean)}) and {split}_q_xy ({len(Qxy)}) mismatch.")

    n_q = len(Q_clean) if max_queries is None else min(max_queries, len(Q_clean))
    Qxy_eval = Qxy[:n_q]

    # Compute clean-terrain tertiles identically to src/baselines.py
    rough = detrended_std(Q_clean[:n_q])
    t1, t2 = np.percentile(rough, [33.3, 66.7])
    bins = {
        "flat": rough <= t1,
        "moderate": (rough > t1) & (rough <= t2),
        "rugged": rough > t2,
    }

    cond_keys = [k for k in c.files if k.startswith(f"{split}_")]
    rows = []

    for model_key in CNN_MODELS:
        encoder, _ = encoders[model_key]
        t_prep0 = time.perf_counter()
        db_emb = encode_profiles(encoder, DB, batch_size=encode_batch_size)
        prep_time_s = time.perf_counter() - t_prep0
        print(f"[{split}] {model_key} DB encoded: shape={tuple(db_emb.shape)} prep_time={prep_time_s:.2f}s")

        for cond_key in cond_keys:
            cond_name = cond_key[len(split) + 1 :]
            Q = np.array(c[cond_key][:n_q], dtype=np.float32, copy=False)

            t0 = time.perf_counter()
            q_emb = encode_profiles(encoder, Q, batch_size=encode_batch_size)
            idx, _ = retrieve_cosine_topk(q_emb, db_emb, k=KMAX, q_chunk=q_chunk, db_chunk=db_chunk)
            dt = time.perf_counter() - t0

            metrics = compute_metrics(idx, Qxy_eval, DBxy, tol_m=tol_m, bins=bins)
            row = {
                "split": split,
                "condition": cond_name,
                "algorithm": model_key,
                "n_queries": n_q,
                "db_size": len(DB),
                "tol_m": tol_m,
                **metrics,
                "total_runtime_s": dt,
                "avg_query_runtime_ms": (dt / n_q) * 1000.0,
                "db_prep_time_s": prep_time_s,
            }
            rows.append(row)
            print(
                f"  {split:4s} {cond_name:9s} {model_key:8s} "
                f"top1={row['top1_accuracy']:.4f} top5={row['top5_accuracy']:.4f} "
                f"med={row['median_localization_error_m']:6.1f}m ({dt:.2f}s)"
            )

        del db_emb

    df = pd.DataFrame(rows)
    if out_csv is None:
        phase6_dir.mkdir(parents=True, exist_ok=True)
        out_csv = phase6_dir / f"cnn_{split}.csv"
    else:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows)")
    return df


def build_comparison_outputs(results_dir: Path, phase6_dir: Path) -> dict[str, pd.DataFrame]:
    """Combine immutable baseline CSVs with CNN evaluation CSVs and create summary_metrics.csv."""
    summary_rows = []
    outputs = {}

    for split in ("val", "test"):
        base_df = pd.read_csv(results_dir / f"baseline_{split}.csv")
        cnn_df = pd.read_csv(phase6_dir / f"cnn_{split}.csv")

        if list(base_df.columns) != list(cnn_df.columns):
            raise ValueError(f"Column mismatch between baseline_{split}.csv and cnn_{split}.csv")

        comp = pd.concat([base_df, cnn_df], ignore_index=True)
        comp["algo_rank"] = comp["algorithm"].map({a: i for i, a in enumerate(ALL_ALGORITHMS)})
        cond_order = list(base_df["condition"].unique())
        comp["cond_rank"] = comp["condition"].map({c: i for i, c in enumerate(cond_order)})
        comp = comp.sort_values(["cond_rank", "algo_rank"]).drop(columns=["cond_rank", "algo_rank"]).reset_index(drop=True)

        comp_path = phase6_dir / f"comparison_{split}.csv"
        comp.to_csv(comp_path, index=False)
        outputs[f"comparison_{split}"] = comp
        print(f"Saved {comp_path} ({len(comp)} rows)")

        for algo in ALL_ALGORITHMS:
            sub = comp[comp["algorithm"] == algo].set_index("condition")
            summary_rows.append(
                {
                    "split": split,
                    "algorithm": algo,
                    "clean_top1": float(sub.loc["clean", "top1_accuracy"]),
                    "clean_top5": float(sub.loc["clean", "top5_accuracy"]),
                    "clean_median_err_m": float(sub.loc["clean", "median_localization_error_m"]),
                    "sigma5_top1": float(sub.loc["sigma5", "top1_accuracy"]),
                    "sigma10_top1": float(sub.loc["sigma10", "top1_accuracy"]),
                    "sigma20_top1": float(sub.loc["sigma20", "top1_accuracy"]),
                    "keep50_top1": float(sub.loc["keep50", "top1_accuracy"]),
                    "keep25_top1": float(sub.loc["keep25", "top1_accuracy"]),
                    "bias20_top1": float(sub.loc["bias20", "top1_accuracy"]),
                    "drift20_top1": float(sub.loc["drift20", "top1_accuracy"]),
                    "combined_top1": float(sub.loc["combined", "top1_accuracy"]),
                    "combined_top5": float(sub.loc["combined", "top5_accuracy"]),
                    "combined_median_err_m": float(sub.loc["combined", "median_localization_error_m"]),
                    "combined_p90_err_m": float(sub.loc["combined", "p90_localization_error_m"]),
                    "mean_top1_all18": float(sub["top1_accuracy"].mean()),
                    "mean_top5_all18": float(sub["top5_accuracy"].mean()),
                    "mean_query_runtime_ms": float(sub["avg_query_runtime_ms"].mean()),
                    "db_prep_time_s": float(sub["db_prep_time_s"].iloc[0]),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = phase6_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)
    outputs["summary"] = summary_df
    print(f"Saved {summary_path} ({len(summary_df)} rows)")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 5 CNN models on Phase 6 benchmarks.")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--q-chunk", type=int, default=DEFAULT_Q_CHUNK)
    parser.add_argument("--db-chunk", type=int, default=DEFAULT_DB_CHUNK)
    parser.add_argument("--encode-batch-size", type=int, default=2048)
    parser.add_argument("--max-queries", type=int, default=None)
    args = parser.parse_args()

    cpu_cnt = os.cpu_count()
    if cpu_cnt and cpu_cnt > 0:
        torch.set_num_threads(cpu_cnt)

    cfg = load_project_config()
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    phase6_dir = results_dir / "phase6"

    encoders = {m: load_cnn_encoder(m) for m in CNN_MODELS}
    for split in args.splits:
        evaluate_cnn_split(
            split=split,
            cfg=cfg,
            encoders=encoders,
            q_chunk=args.q_chunk,
            db_chunk=args.db_chunk,
            encode_batch_size=args.encode_batch_size,
            max_queries=args.max_queries,
        )

    if set(args.splits) == {"val", "test"} and args.max_queries is None:
        build_comparison_outputs(results_dir=results_dir, phase6_dir=phase6_dir)


if __name__ == "__main__":
    main()
