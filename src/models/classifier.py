"""Linear classification head over a ResNet-18 backbone for OCT classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class OCTClassifier(nn.Module):
    """Classifier combining a ResNet-18 backbone and dropout + linear head."""

    def __init__(
        self,
        backbone: nn.Module,
        feat_dim: int = 512,
        num_classes: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits for input batch ``x``."""
        features = self.backbone(x)
        return self.head(features)
