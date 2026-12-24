"""Model definitions: the baseline CNN (PyTorch port) and pretrained timm backbones."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn


class BaselineCNN(nn.Module):
    """PyTorch port of the original Keras baseline.

    4 x [Conv3x3 (16/32/64/128, ReLU) -> MaxPool2 -> BatchNorm] -> GAP -> Dense(64, ReLU) -> Dropout(0.35)
    -> Dense(6). Parameter count matches the Keras model (106,758; BN running stats are buffers here).
    """

    def __init__(self, num_classes: int = 6, in_ch: int = 1, dropout: float = 0.35):
        super().__init__()
        layers, c = [], in_ch
        for f in (16, 32, 64, 128):
            layers += [nn.Conv2d(c, f, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.BatchNorm2d(f)]
            c = f
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 64), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


class FrozenBackboneHead(nn.Module):
    """Transfer-learning model: frozen pretrained backbone + small trainable head."""

    def __init__(self, name: str, num_classes: int = 6, hidden: int = 64, dropout: float = 0.35):
        super().__init__()
        self.backbone = timm.create_model(name, pretrained=True, num_classes=0)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.head = nn.Sequential(nn.Linear(self.backbone.num_features, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()          # keep BatchNorm statistics frozen as in Keras with trainable=False
        return self

    def forward(self, x):
        with torch.no_grad():
            f = self.backbone(x)
        return self.head(f)


def build_model(name: str, num_classes: int = 6, drop_rate: float = 0.0, drop_path: float = 0.0,
                frozen: bool = False, img_size: int | None = None, pretrained: bool = True) -> tuple[nn.Module, str]:
    """Returns (model, normalisation mode). 'baseline_cnn' uses dataset statistics on 1 channel; every
    pretrained backbone receives the grayscale crop replicated to 3 channels with ImageNet statistics.
    pretrained=False skips the ImageNet download (used when a saved checkpoint overwrites all weights anyway)."""
    if name == "baseline_cnn":
        return BaselineCNN(num_classes), "dataset"
    if frozen:
        return FrozenBackboneHead(name, num_classes), "imagenet"
    kw = dict(pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)
    if drop_path > 0:
        kw["drop_path_rate"] = drop_path
    if img_size and any(k in name for k in ("vit", "deit", "eva", "dinov2")):
        kw["img_size"] = img_size          # transformers interpolate their position embeddings
    return timm.create_model(name, **kw), "imagenet"


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
