"""Model B: Contrastive 1D CNN with symmetric InfoNCE loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.encoder import TerrainEncoder1D


def symmetric_infonce_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.1,
) -> tuple[torch.Tensor, float]:
    """Symmetric InfoNCE loss over two L2-normalized views (B, D) with in-batch negatives."""
    if z1.shape != z2.shape or z1.ndim != 2:
        raise ValueError(f"Expected matching 2D tensors, got {tuple(z1.shape)} and {tuple(z2.shape)}")
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")

    logits = (z1 @ z2.T) / temperature
    targets = torch.arange(z1.size(0), device=z1.device)
    loss_12 = F.cross_entropy(logits, targets)
    loss_21 = F.cross_entropy(logits.T, targets)
    loss = 0.5 * (loss_12 + loss_21)

    with torch.no_grad():
        acc_12 = (logits.argmax(dim=1) == targets).float().mean()
        acc_21 = (logits.argmax(dim=0) == targets).float().mean()
        pair_acc = float(0.5 * (acc_12 + acc_21))
    return loss, pair_acc


class TerrainContrastiveModel(nn.Module):
    """Shared 1D CNN encoder wrapper for two-view contrastive representation learning."""

    def __init__(self, embedding_dim: int = 64) -> None:
        super().__init__()
        self.encoder = TerrainEncoder1D(in_length=64, embedding_dim=embedding_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return 64-D L2-normalized embedding for retrieval."""
        return self.encoder(x)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x1), self.encoder(x2)
