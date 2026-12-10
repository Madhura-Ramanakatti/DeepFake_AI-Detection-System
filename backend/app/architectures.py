"""Model architecture definitions shared between training and FastAPI inference."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


def build_convnext_handwriting(
    num_classes: int = 2,
    use_imagenet_init: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Build ConvNeXt-Tiny binary classifier for human vs. synthetic handwriting.

    Note: ImageNet weights serve strictly as feature initialization, not as an
    AI-handwriting detector. The model must be fine-tuned on handwriting splits.
    """
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if use_imagenet_init else None
    model = convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_convnext_single_signature(
    num_classes: int = 2,
    use_imagenet_init: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Build ConvNeXt-Tiny binary classifier for single-image genuine vs. forged signatures."""
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if use_imagenet_init else None
    model = convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


class SiameseSignatureCNN(nn.Module):
    """Weight-sharing Siamese CNN encoder for contrastive signature verification.

    Grounded in Bromley et al. (1993): maps normalized grayscale signature
    crops (1, 128, 128) to L2-normalized metric embeddings so same-signer pairs
    have small Euclidean distance and forged/mismatched pairs are separated.
    """

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # 128 -> 64
            nn.Conv2d(1, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 64 -> 32
            nn.Conv2d(24, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 32 -> 16
            nn.Conv2d(48, 96, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 16 -> 8
            nn.Conv2d(96, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(256, embedding_dim),
        )

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        emb = self.projector(feat)
        return F.normalize(emb, p=2, dim=1)

    def forward(
        self, x_ref: torch.Tensor, x_query: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb_ref = self.forward_one(x_ref)
        emb_query = self.forward_one(x_query)
        distances = F.pairwise_distance(emb_ref, emb_query, p=2)
        return emb_ref, emb_query, distances


class ContrastiveLoss(nn.Module):
    """Standard margin contrastive loss: label=0 for genuine match, label=1 for forgery."""

    def __init__(self, margin: float = 1.1) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, distances: torch.Tensor, is_forgery: torch.Tensor) -> torch.Tensor:
        y = is_forgery.float()
        pos_loss = (1.0 - y) * torch.pow(distances, 2)
        neg_loss = y * torch.pow(torch.clamp(self.margin - distances, min=0.0), 2)
        return 0.5 * torch.mean(pos_loss + neg_loss)
