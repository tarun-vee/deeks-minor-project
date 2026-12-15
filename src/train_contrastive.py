"""Train Model B: Contrastive 1D CNN with symmetric InfoNCE loss (T = 0.1)."""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.dem_utils import PROJECT_ROOT
from src.models.contrastive import TerrainContrastiveModel, symmetric_infonce_loss
from src.train_utils import (
    augment_profiles_batch,
    evaluate_val_retrieval,
    load_training_and_val_data,
    save_checkpoint,
    set_seed,
)


def train_contrastive(
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 0.001,
    temperature: float = 0.1,
    seed: int = 0,
    max_batches: int | None = None,
    ckpt_path: Path | None = None,
    log_path: Path | None = None,
) -> dict:
    set_seed(seed)
    cpu_cnt = os.cpu_count()
    if cpu_cnt and cpu_cnt > 0:
        torch.set_num_threads(cpu_cnt)

    data = load_training_and_val_data()
    train_X = data["train_X"]

    ds = TensorDataset(torch.from_numpy(train_X))
    dl_gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=dl_gen, drop_last=False)
    aug_gen1 = torch.Generator().manual_seed(seed + 100)
    aug_gen2 = torch.Generator().manual_seed(seed + 200)

    model = TerrainContrastiveModel(embedding_dim=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if ckpt_path is None:
        ckpt_path = PROJECT_ROOT / "models" / "con.pt"
    if log_path is None:
        log_path = PROJECT_ROOT / "results" / "training" / "con_history.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_top1 = -1.0
    best_epoch = 0
    history = []
    t_start = time.perf_counter()

    print(
        f"[CON] Starting training: samples={len(train_X)}, temp={temperature}, "
        f"epochs={epochs}, batch_size={batch_size}, lr={lr}, seed={seed}"
    )

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_pair_acc = 0.0
        total_seen = 0

        for step_idx, (xb,) in enumerate(loader):
            if max_batches is not None and step_idx >= max_batches:
                break
            x1 = augment_profiles_batch(xb, generator=aug_gen1)
            x2 = augment_profiles_batch(xb, generator=aug_gen2)

            optimizer.zero_grad()
            z1, z2 = model(x1, x2)
            loss, pair_acc = symmetric_infonce_loss(z1, z2, temperature=temperature)
            loss.backward()
            optimizer.step()

            bsz = xb.size(0)
            total_loss += float(loss.item()) * bsz
            total_pair_acc += pair_acc * bsz
            total_seen += bsz

        scheduler.step()
        train_loss = total_loss / max(1, total_seen)
        train_pair_acc = total_pair_acc / max(1, total_seen)

        val_metrics = evaluate_val_retrieval(
            model.encoder,
            val_q_sigma5=data["val_q_sigma5"],
            val_q_xy=data["val_q_xy"],
            val_db_X=data["val_db_X"],
            val_db_xy=data["val_db_xy"],
            tol_m=data["tol_m"],
        )
        ep_dt = time.perf_counter() - ep_t0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        is_best = val_metrics["val_top1_sigma5"] > best_val_top1
        if is_best:
            best_val_top1 = val_metrics["val_top1_sigma5"]
            best_epoch = epoch
            save_checkpoint(
                ckpt_path,
                model=model,
                encoder=model.encoder,
                metadata={
                    "model_type": "contrastive_1d_cnn",
                    "embedding_dim": 64,
                    "temperature": float(temperature),
                    "epochs": int(epochs),
                    "batch_size": int(batch_size),
                    "lr": float(lr),
                    "seed": int(seed),
                    "best_epoch": int(best_epoch),
                    "best_val_top1_sigma5": float(best_val_top1),
                    "best_val_top5_sigma5": float(val_metrics["val_top5_sigma5"]),
                    "best_val_median_err_m": float(val_metrics["val_median_err_m"]),
                },
            )

        row = {
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": train_loss,
            "train_pair_acc": train_pair_acc,
            **val_metrics,
            "is_best": bool(is_best),
            "epoch_time_s": ep_dt,
        }
        history.append(row)
        print(
            f"[CON] Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} pair_acc={train_pair_acc:.4f} | "
            f"val_top1(s5)={val_metrics['val_top1_sigma5']:.4f} val_top5(s5)={val_metrics['val_top5_sigma5']:.4f} "
            f"val_med={val_metrics['val_median_err_m']:.1f}m {'*BEST*' if is_best else ''} ({ep_dt:.1f}s)",
            flush=True,
        )

    total_time_s = time.perf_counter() - t_start
    df = pd.DataFrame(history)
    df.to_csv(log_path, index=False)
    print(f"[CON] Finished in {total_time_s:.1f}s | best_epoch={best_epoch} best_val_top1={best_val_top1:.4f} | ckpt={ckpt_path}")
    return {
        "best_epoch": best_epoch,
        "best_val_top1_sigma5": best_val_top1,
        "total_time_s": total_time_s,
        "ckpt_path": str(ckpt_path),
        "log_path": str(log_path),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Contrastive 1D CNN with symmetric InfoNCE.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()
    train_contrastive(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        temperature=args.temperature,
        seed=args.seed,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
