"""Shared lightweight 1D CNN encoder for 64-sample terrain elevation profiles."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TerrainEncoder1D(nn.Module):
    """3-block 1D Conv encoder producing L2-normalized 64-dimensional embeddings."""

    def __init__(self, in_length: int = 64, embedding_dim: int = 64, norm_scale_m: float = 50.0) -> None:
        super().__init__()
        if in_length != 64:
            raise ValueError(f"Expected 64-sample input profile, got {in_length}")
        self.in_length = in_length
        self.embedding_dim = embedding_dim
        self.norm_scale_m = norm_scale_m

        self.features = nn.Sequential(
            # Block 1: (B, 1, 64) -> (B, 32, 32)
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            # Block 2: (B, 32, 32) -> (B, 64, 16)
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            # Block 3: (B, 64, 16) -> (B, 128, 8)
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
        self.proj = nn.Linear(128 * 8, embedding_dim)

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """Subtract per-profile mean and divide by 50 m."""
        if x.ndim == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        if x.ndim != 2 or x.shape[1] != self.in_length:
            raise ValueError(f"Expected input shape (B, {self.in_length}), got {tuple(x.shape)}")
        x_norm = (x - x.mean(dim=1, keepdim=True)) / self.norm_scale_m
        return x_norm.unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.normalize_input(x)
        h = self.features(h)
        h = torch.flatten(h, start_dim=1)
        emb = self.proj(h)
        return F.normalize(emb, p=2, dim=-1)
