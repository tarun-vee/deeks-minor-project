"""Train Model A: Standalone Classification 1D CNN over 500 m location cells."""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.dem_utils import PROJECT_ROOT
from src.models.classifier import TerrainClassifier
from src.train_utils import (
    augment_profiles_batch,
    build_cell_labels,
    evaluate_val_retrieval,
    load_training_and_val_data,
    save_checkpoint,
    set_seed,
)


def train_classifier(
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 0.001,
    seed: int = 0,
    cell_size_m: float = 500.0,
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
    train_xy = data["train_xy"]
    labels, unique_cells = build_cell_labels(train_xy, cell_size_m=cell_size_m)
    num_classes = len(unique_cells)

    ds = TensorDataset(torch.from_numpy(train_X), torch.from_numpy(labels))
    dl_gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=dl_gen, drop_last=False)
    aug_gen = torch.Generator().manual_seed(seed + 100)

    model = TerrainClassifier(num_classes=num_classes, embedding_dim=64)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if ckpt_path is None:
        ckpt_path = PROJECT_ROOT / "models" / "cls.pt"
    if log_path is None:
        log_path = PROJECT_ROOT / "results" / "training" / "cls_history.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_top1 = -1.0
    best_epoch = 0
    history = []
    t_start = time.perf_counter()

    print(
        f"[CLS] Starting training: samples={len(train_X)}, classes={num_classes} ({cell_size_m} m cells), "
        f"epochs={epochs}, batch_size={batch_size}, lr={lr}, seed={seed}"
    )

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_seen = 0

        for step_idx, (xb, yb) in enumerate(loader):
            if max_batches is not None and step_idx >= max_batches:
                break
            x_aug = augment_profiles_batch(xb, generator=aug_gen)
            optimizer.zero_grad()
            logits = model(x_aug)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            bsz = xb.size(0)
            total_loss += float(loss.item()) * bsz
            total_correct += int((logits.argmax(dim=1) == yb).sum().item())
            total_seen += bsz

        scheduler.step()
        train_loss = total_loss / max(1, total_seen)
        train_cell_acc = total_correct / max(1, total_seen)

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
                    "model_type": "classification_1d_cnn",
                    "embedding_dim": 64,
                    "num_classes": int(num_classes),
                    "cell_size_m": float(cell_size_m),
                    "cell_coords_shape": [int(unique_cells.shape[0]), int(unique_cells.shape[1])],
                    "epochs": int(epochs),
                    "batch_size": int(batch_size),
                    "lr": float(lr),
                    "seed": int(seed),
                    "best_epoch": int(best_epoch),
                    "best_val_top1_sigma5": float(best_val_top1),
                    "best_val_top5_sigma5": float(val_metrics["val_top5_sigma5"]),
                    "best_val_median_err_m": float(val_metrics["val_median_err_m"]),
                    "cell_coords": torch.from_numpy(unique_cells),
                },
            )

        row = {
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": train_loss,
            "train_cell_acc": train_cell_acc,
            **val_metrics,
            "is_best": bool(is_best),
            "epoch_time_s": ep_dt,
        }
        history.append(row)
        print(
            f"[CLS] Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} cell_acc={train_cell_acc:.4f} | "
            f"val_top1(s5)={val_metrics['val_top1_sigma5']:.4f} val_top5(s5)={val_metrics['val_top5_sigma5']:.4f} "
            f"val_med={val_metrics['val_median_err_m']:.1f}m {'*BEST*' if is_best else ''} ({ep_dt:.1f}s)",
            flush=True,
        )

    total_time_s = time.perf_counter() - t_start
    df = pd.DataFrame(history)
    df.to_csv(log_path, index=False)
    print(f"[CLS] Finished in {total_time_s:.1f}s | best_epoch={best_epoch} best_val_top1={best_val_top1:.4f} | ckpt={ckpt_path}")
    return {
        "best_epoch": best_epoch,
        "best_val_top1_sigma5": best_val_top1,
        "total_time_s": total_time_s,
        "ckpt_path": str(ckpt_path),
        "log_path": str(log_path),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Standalone Classification 1D CNN.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()
    train_classifier(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
