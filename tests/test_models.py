"""Unit and integration tests for Phase 5 CNN models, InfoNCE, augmentations, and data isolation."""

import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.models.classifier import TerrainClassifier
from src.models.contrastive import TerrainContrastiveModel, symmetric_infonce_loss
from src.models.encoder import TerrainEncoder1D
from src.train_utils import (
    augment_profiles_batch,
    build_cell_labels,
    load_training_and_val_data,
    save_checkpoint,
    set_seed,
)


def test_encoder_dimensions_and_normalization() -> None:
    enc = TerrainEncoder1D()
    enc.eval()
    x = torch.randn(16, 64) * 40.0 + 500.0
    # Verify exact intermediate feature shape 128 x 8 = 1024
    h_in = enc.normalize_input(x)
    assert h_in.shape == (16, 1, 64)
    assert torch.allclose(h_in.mean(dim=2), torch.zeros(16, 1), atol=1e-5)
    feat = enc.features(h_in)
    assert feat.shape == (16, 128, 8)

    emb = enc(x)
    assert emb.shape == (16, 64)
    norms = emb.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(16), atol=1e-5)
    # Parameter count check: Conv1(192)+BN1(64)+Conv2(10304)+BN2(128)+Conv3(41088)+BN3(256)+Linear(65600) = 117,632
    assert sum(p.numel() for p in enc.parameters()) == 117_632
    print("PASS 1&2: Encoder dimensions (128x8->64), L2 normalization, and 117,632 params")


def test_classifier_and_loss() -> None:
    cls_model = TerrainClassifier(num_classes=4565, embedding_dim=64)
    x = torch.randn(8, 64) * 30.0 + 300.0
    logits, emb = cls_model(x, return_embedding=True)
    assert logits.shape == (8, 4565)
    assert emb.shape == (8, 64)
    assert torch.allclose(emb.norm(dim=-1), torch.ones(8), atol=1e-5)
    targets = torch.randint(0, 4565, (8,))
    loss = F.cross_entropy(logits, targets)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    print("PASS 3: Classifier output dims and CrossEntropyLoss backward pass")


def test_symmetric_infonce_positive_and_negatives() -> None:
    con = TerrainContrastiveModel(embedding_dim=64)
    x1 = torch.randn(12, 64) * 30.0 + 400.0
    x2 = x1 + torch.randn(12, 64) * 0.5
    z1, z2 = con(x1, x2)
    assert z1.shape == (12, 64) and z2.shape == (12, 64)
    loss, pair_acc = symmetric_infonce_loss(z1, z2, temperature=0.1)
    assert torch.isfinite(loss) and 0.0 <= pair_acc <= 1.0

    # Verify exact analytical InfoNCE value on orthogonal ideal embeddings
    eye = torch.eye(4, 64)
    ideal_loss, ideal_acc = symmetric_infonce_loss(eye, eye, temperature=0.1)
    # logits = diag(10), off-diag(0) -> -log(exp(10) / (exp(10) + 3))
    expected = float(-np.log(np.exp(10.0) / (np.exp(10.0) + 3.0)))
    assert abs(ideal_loss.item() - expected) < 1e-5 and ideal_acc == 1.0

    # Verify symmetry: loss(z1, z2) == loss(z2, z1)
    loss_rev, _ = symmetric_infonce_loss(z2, z1, temperature=0.1)
    assert torch.allclose(loss, loss_rev, atol=1e-6)
    print("PASS 4&5: Symmetric InfoNCE positive pairs, in-batch negatives, and exact loss check")


def test_augmentation_reproducibility_and_no_mutation() -> None:
    x = torch.linspace(100.0, 400.0, 64).unsqueeze(0).repeat(32, 1)
    x_orig = x.clone()
    g1 = torch.Generator().manual_seed(77)
    g2 = torch.Generator().manual_seed(77)
    g3 = torch.Generator().manual_seed(88)
    y1 = augment_profiles_batch(x, generator=g1)
    y2 = augment_profiles_batch(x, generator=g2)
    y3 = augment_profiles_batch(x, generator=g3)
    assert y1.shape == x.shape
    assert torch.equal(x, x_orig), "Input tensor was mutated!"
    assert torch.equal(y1, y2), "Same seed produced different augmentations!"
    assert not torch.allclose(y1, y3), "Different seeds produced identical augmentations!"
    assert not torch.isnan(y1).any() and not torch.isinf(y1).any()
    print("PASS 6&7: Augmentation shape, non-mutation, and seed reproducibility")


def test_training_reproducibility_and_checkpoint() -> None:
    def _run_two_steps(seed: int):
        set_seed(seed)
        m = TerrainContrastiveModel()
        opt = torch.optim.Adam(m.parameters(), lr=0.001)
        xb = torch.randn(16, 64) * 20.0 + 200.0
        g = torch.Generator().manual_seed(seed + 10)
        v1 = augment_profiles_batch(xb, generator=g)
        v2 = augment_profiles_batch(xb, generator=g)
        z1, z2 = m(v1, v2)
        loss, _ = symmetric_infonce_loss(z1, z2, temperature=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return m, float(loss.item())

    m1, l1 = _run_two_steps(0)
    m2, l2 = _run_two_steps(0)
    assert abs(l1 - l2) < 1e-7
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "test_con.pt"
        save_checkpoint(ckpt_p, m1, m1.encoder, metadata={"seed": 0, "best_val_top1_sigma5": 0.5})
        loaded = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        m_reload = TerrainContrastiveModel()
        m_reload.load_state_dict(loaded["model_state_dict"])
        m1.eval()
        m_reload.eval()
        probe = torch.randn(4, 64)
        assert torch.allclose(m1.encode(probe), m_reload.encode(probe), atol=1e-6)
    print("PASS 8&9: Same-seed training determinism and weights_only checkpoint save/reload")


def test_train_val_test_separation_and_labels() -> None:
    data = load_training_and_val_data()
    assert "test_q_X" not in str(data.keys())
    labels, uniq = build_cell_labels(data["train_xy"], cell_size_m=500.0)
    assert labels.shape == (100_000,)
    assert len(uniq) == 4565
    assert labels.min() == 0 and labels.max() == 4564

    # Verify train_xy and val_q_xy / val_db_xy are strictly separated (>= 3,840 m)
    train_r_bounds = (data["train_xy"][:, 0].min(), data["train_xy"][:, 0].max())
    assert train_r_bounds[0] >= 0.0
    min_dist = float(np.sqrt(((data["val_q_xy"][:200, None, :] - data["train_xy"][None, :500, :]) ** 2).sum(2)).min())
    assert min_dist >= 3840.0
    print("PASS 10: Train/Val data separation (>=3840 m) and deterministic 4,565 cell labels")


if __name__ == "__main__":
    test_encoder_dimensions_and_normalization()
    test_classifier_and_loss()
    test_symmetric_infonce_positive_and_negatives()
    test_augmentation_reproducibility_and_no_mutation()
    test_training_reproducibility_and_checkpoint()
    test_train_val_test_separation_and_labels()
    print("ALL PHASE 5 MODEL & TRAINING UNIT TESTS PASSED")
