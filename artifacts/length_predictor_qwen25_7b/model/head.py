"""
EGTP prediction head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EGTPHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_bins: int = 20,
        target_range: tuple[float, float] = (0.0, 2048.0),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_bins = num_bins
        self.min_val, self.max_val = target_range

        hidden_dim = max(input_dim // 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_bins),
        )

        width = (self.max_val - self.min_val) / self.num_bins
        centers = self.min_val + (torch.arange(num_bins).float() + 0.5) * width
        self.register_buffer("bin_centers", centers.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.fc(x)
        probs = F.softmax(logits, dim=-1)
        pred = torch.sum(probs * self.bin_centers, dim=-1)
        return logits, pred

    def soft_labels(self, y: torch.Tensor) -> torch.Tensor:
        y = torch.clamp(y, self.min_val, self.max_val)
        width = (self.max_val - self.min_val) / self.num_bins
        target_bins = torch.floor((y - self.min_val) / width)
        target_bins = torch.clamp(target_bins, 0, self.num_bins - 1).long()

        j = torch.arange(self.num_bins, device=y.device).unsqueeze(0)
        i = target_bins.unsqueeze(1)
        dist = torch.abs(j - i).float()
        return F.softmax(-dist, dim=-1)


