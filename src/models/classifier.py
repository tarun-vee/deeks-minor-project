"""Model A: Standalone Classification 1D CNN using 500 m location cells."""

import torch
import torch.nn as nn

from src.models.encoder import TerrainEncoder1D


class TerrainClassifier(nn.Module):
    """Shared 1D CNN encoder with a linear classification head over 500 m cells."""

    def __init__(self, num_classes: int, embedding_dim: int = 64) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.encoder = TerrainEncoder1D(in_length=64, embedding_dim=embedding_dim)
        self.head = nn.Linear(embedding_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return 64-D L2-normalized embedding for retrieval."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        emb = self.encoder(x)
        logits = self.head(emb)
        if return_embedding:
            return logits, emb
        return logits
