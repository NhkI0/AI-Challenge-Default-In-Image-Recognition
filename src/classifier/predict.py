from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .dataset import IMAGENET_MEAN, IMAGENET_STD
from .model import build_model


class CategoryPredictor:
    """Loads a trained checkpoint and predicts the MVTec category for an image.

    Uses test-time augmentation (original + horizontal flip) for extra robustness.
    """

    def __init__(self, ckpt_path: str | Path, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        blob = torch.load(ckpt_path, map_location=self.device)
        self.categories: list[str] = blob["categories"]
        self.image_size: int = blob.get("image_size", 224)
        backbone = blob.get("backbone", "convnext_tiny")

        self.model = build_model(len(self.categories), backbone=backbone, pretrained=False)
        self.model.load_state_dict(blob["model"])
        self.model.eval().to(self.device)

        self.tfm = transforms.Compose([
            transforms.Resize(int(self.image_size * 1.15), interpolation=Image.BICUBIC),
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    @torch.no_grad()
    def predict(self, image: str | Path | Image.Image, tta: bool = True, topk: int = 3) -> dict:
        img = image if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
        x = self.tfm(img).unsqueeze(0).to(self.device)
        logits = self.model(x)
        if tta:
            logits = logits + self.model(torch.flip(x, dims=[-1]))
            logits = logits / 2.0
        probs = F.softmax(logits, dim=1)[0]
        k = min(topk, len(self.categories))
        vals, idx = probs.topk(k)
        top = [(self.categories[i.item()], float(v.item())) for v, i in zip(vals, idx)]
        best_name, best_p = top[0]
        return {
            "category": best_name,
            "confidence": best_p,
            "topk": top,
            "probs": {c: float(probs[i].item()) for i, c in enumerate(self.categories)},
        }
