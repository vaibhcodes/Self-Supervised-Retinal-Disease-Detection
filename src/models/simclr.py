"""SimCLR model with ResNet-18 encoder and 2-layer MLP projection head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class SimCLRModel(nn.Module):
    """SimCLR model returning encoder representations ``h`` and L2-normalized ``z``."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        proj_hidden_dim: int = 512,
        proj_out_dim: int = 128,
    ) -> None:
        super().__init__()
        if backbone_name != "resnet18":
            raise ValueError(
                f"Only 'resnet18' backbone is supported, got {backbone_name!r}."
            )

        self.backbone_name = backbone_name
        self.feat_dim = 512

        encoder = resnet18(weights=None)
        encoder.fc = nn.Identity()
        self.encoder = encoder

        self.projector = nn.Sequential(
            nn.Linear(self.feat_dim, proj_hidden_dim, bias=False),
            nn.BatchNorm1d(proj_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_hidden_dim, proj_out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input images into representation ``h`` and L2-normalized projection ``z``."""
        h = self.encoder(x)
        z = self.projector(h)
        z = F.normalize(z, dim=-1)
        return h, z
