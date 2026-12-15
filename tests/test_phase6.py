"""Unit and integration verification tests for Phase 6 CNN evaluation."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dem_utils import PROJECT_ROOT, load_project_config
from src.evaluate_cnn import (
    CNN_MODELS,
    encode_profiles,
    evaluate_cnn_split,
    load_cnn_encoder,
    retrieve_cosine_topk,
)
from src.train_utils import evaluate_val_retrieval


def test_checkpoint_loading_and_embeddings() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(500.0, 40.0, size=(32, 64)).astype(np.float32)
    x_orig = x.copy()

    for key in CNN_MODELS:
        enc, meta = load_cnn_encoder(key)
        assert not enc.training
        assert all(not p.requires_grad for p in enc.parameters())
        assert meta["embedding_dim"] == 64

        z1 = encode_profiles(enc, x, batch_size=10)
        z2 = encode_profiles(enc, x, batch_size=32)
        assert z1.shape == (32, 64)
        assert torch.isfinite(z1).all()
        assert float((z1.norm(dim=-1) - 1.0).abs().max()) < 1e-5
        assert torch.allclose(z1, z2, atol=1e-6), f"Batch size invariance failed for {key}"
        assert np.array_equal(x, x_orig), "Input array was mutated"

    print("PASS 1: Checkpoints, eval mode, non-mutation, unit L2 norms, and batch invariance")


def test_chunked_cosine_matches_bruteforce() -> None:
    torch.manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(23, 64), p=2, dim=-1)
    db = torch.nn.functional.normalize(torch.randn(517, 64), p=2, dim=-1)

    sim = q @ db.T
    bf_vals, bf_idx = sim.topk(5, dim=1, largest=True)

    ch_idx, ch_vals = retrieve_cosine_topk(q, db, k=5, q_chunk=7, db_chunk=111)
    assert np.array_equal(ch_idx, bf_idx.numpy()), "Chunked retrieval indices differ from brute force"
    assert np.allclose(ch_vals, bf_vals.numpy(), atol=1e-6), "Chunked scores differ from brute force"
    print("PASS 2: Chunked cosine retrieval matches brute force exactly")


def test_consistency_with_phase5_and_baseline_schema() -> None:
    cfg = load_project_config()
    d = np.load(PROJECT_ROOT / "data" / "processed" / "region2_dataset.npz")
    c = np.load(PROJECT_ROOT / "data" / "processed" / "region2_conditions.npz")

    enc_con, meta_con = load_cnn_encoder("cnn_con")
    assert int(meta_con["best_epoch"]) == 3
    # Quick subset check comparing Phase 6 retrieval against Phase 5 helper on 100 queries, 2000 DB rows
    q_sub = np.array(c["val_sigma5"][:100], dtype=np.float32, copy=True)
    q_xy_sub = np.array(d["val_q_xy"][:100], dtype=np.float32, copy=True)
    db_sub = np.array(d["val_db_X"][:2000], dtype=np.float32, copy=True)
    db_xy_sub = np.array(d["val_db_xy"][:2000], dtype=np.float32, copy=True)

    p5_res = evaluate_val_retrieval(enc_con, q_sub, q_xy_sub, db_sub, db_xy_sub, tol_m=150.0, q_chunk=40, db_chunk=700)
    q_emb = encode_profiles(enc_con, q_sub, batch_size=64)
    db_emb = encode_profiles(enc_con, db_sub, batch_size=256)
    idx, _ = retrieve_cosine_topk(q_emb, db_emb, k=5, q_chunk=40, db_chunk=700)
    d_all = np.linalg.norm(db_xy_sub[idx] - q_xy_sub[:, None, :], axis=2)
    assert abs(float((d_all[:, 0] <= 150.0).mean()) - p5_res["val_top1_sigma5"]) < 1e-12
    assert abs(float((d_all.min(axis=1) <= 150.0).mean()) - p5_res["val_top5_sigma5"]) < 1e-12

    # Smoke schema test into a temporary CSV
    base_cols = list(pd.read_csv(PROJECT_ROOT / "results" / "baseline_val.csv", nrows=1).columns)
    with tempfile.TemporaryDirectory() as td:
        tmp_csv = Path(td) / "smoke_val.csv"
        df = evaluate_cnn_split(
            "val",
            cfg,
            encoders={"cnn_cls": load_cnn_encoder("cnn_cls"), "cnn_con": (enc_con, meta_con)},
            max_queries=25,
            out_csv=tmp_csv,
        )
        assert tmp_csv.exists()
        assert list(df.columns) == base_cols, f"Schema mismatch: {list(df.columns)} != {base_cols}"
        assert len(df) == 36  # 18 conditions * 2 models
        assert set(df["split"].unique()) == {"val"}
        assert set(df["algorithm"].unique()) == {"cnn_cls", "cnn_con"}
        assert df.isna().sum().sum() == 0

    print("PASS 3: Phase 5 retrieval parity and baseline CSV schema match (36 smoke rows)")


def main() -> None:
    test_checkpoint_loading_and_embeddings()
    test_chunked_cosine_matches_bruteforce()
    test_consistency_with_phase5_and_baseline_schema()
    print("ALL PHASE 6 UNIT & SCHEMA TESTS PASSED")


if __name__ == "__main__":
    main()
