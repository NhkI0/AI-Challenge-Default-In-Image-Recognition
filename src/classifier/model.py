from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_model(num_classes: int, backbone: str = "convnext_tiny", pretrained: bool = True) -> nn.Module:
    """Build a pretrained image classifier with a fresh head.

    Backbones: convnext_tiny, convnext_small, convnext_base, efficientnet_v2_s.
    """
    if backbone == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        m = models.convnext_tiny(weights=w)
        m.classifier[2] = nn.Linear(768, num_classes)
    elif backbone == "convnext_small":
        w = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        m = models.convnext_small(weights=w)
        m.classifier[2] = nn.Linear(768, num_classes)
    elif backbone == "convnext_base":
        w = models.ConvNeXt_Base_Weights.DEFAULT if pretrained else None
        m = models.convnext_base(weights=w)
        m.classifier[2] = nn.Linear(1024, num_classes)
    elif backbone == "efficientnet_v2_s":
        w = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_v2_s(weights=w)
        m.classifier[1] = nn.Linear(1280, num_classes)
    else:
        raise ValueError(
            f"Unknown backbone '{backbone}'. "
            "Options: convnext_tiny, convnext_small, convnext_base, efficientnet_v2_s"
        )
    return m


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
