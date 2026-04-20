import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from autoencoder import Autoencoder

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu")

_NORM = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
_BASE = [transforms.Resize((256, 256)), transforms.ToTensor(), transforms.Normalize(**_NORM)]
EVAL_TRANSFORM = transforms.Compose(_BASE)
TRAIN_TRANSFORM = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()] + _BASE)

# Global pretrained feature extractor — loaded once, shared across categories
_fe_net, _fe_hooks = None, {}


def _extract_features(img_tensor):
    """ResNet18 multi-scale features (layer2+layer3) at 32x32, L2-normalised per location."""
    global _fe_net
    if _fe_net is None:
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(DEVICE).eval()
        net.layer2.register_forward_hook(lambda m, i, o: _fe_hooks.update(l2=o))
        net.layer3.register_forward_hook(lambda m, i, o: _fe_hooks.update(l3=o))
        _fe_net = net
    with torch.no_grad():
        _fe_net(img_tensor.to(DEVICE))
    l2 = _fe_hooks['l2']
    l3 = F.interpolate(_fe_hooks['l3'], l2.shape[-2:], mode='bilinear', align_corners=False)
    return F.normalize(torch.cat([l2, l3], dim=1), dim=1)  # (B, 384, 32, 32)


_SSIM_KERNEL = (lambda s=11, sig=1.5: (
    lambda g: g.outer(g).view(1, 1, s, s).repeat(3, 1, 1, 1)
)(torch.exp(-(torch.arange(s, dtype=torch.float32) - s // 2) ** 2 / (2 * sig ** 2)).softmax(0)))()


def _ssim_loss(x, y, C1=1e-4, C2=9e-4):
    k = _SSIM_KERNEL.to(x.device)
    conv = lambda t: F.conv2d(t, k, padding=k.shape[-1] // 2, groups=3)
    mu_x, mu_y = conv(x), conv(y)
    mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    sig_x2, sig_y2, sig_xy = conv(x * x) - mu_x2, conv(y * y) - mu_y2, conv(x * y) - mu_xy
    return 1 - ((2 * mu_xy + C1) * (2 * sig_xy + C2) / ((mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2))).mean()


def _topk_mean(arr, k=0.05):
    flat = arr.flatten()
    n = max(1, int(len(flat) * k))
    return float(np.partition(flat, -n)[-n:].mean())


def _score(model, img_tensor):
    """Feature-diff between original and reconstruction → anomaly score."""
    img_tensor = img_tensor.to(DEVICE)
    with torch.no_grad():
        recon = model(img_tensor)
    orig_feat = _extract_features(img_tensor)
    recon_feat = _extract_features(recon)
    # Per-location L2 distance in feature space, upsample to image resolution
    diff = (orig_feat - recon_feat).pow(2).sum(dim=1, keepdim=True).sqrt()
    diff_map = F.interpolate(diff, size=(256, 256), mode='bilinear', align_corners=False)
    return _topk_mean(gaussian_filter(diff_map.squeeze().cpu().numpy(), sigma=4), k=0.05)


class ImageDataset(Dataset):
    def __init__(self, root, transform=None):
        self.paths = sorted(os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith('.png'))
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img) if self.transform else img


@dataclass
class AnomalyDetector:
    model: object
    threshold: float

    def is_anomaly(self, image_path):
        img = EVAL_TRANSFORM(Image.open(image_path).convert('RGB')).unsqueeze(0)
        return _score(self.model, img) > self.threshold


def train_model(train_dir, epochs=30, batch_size=8, lr=1e-3):
    loader = DataLoader(ImageDataset(train_dir, TRAIN_TRANSFORM), batch_size=batch_size, shuffle=True)
    model = Autoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    mse = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        for imgs in loader:
            imgs = imgs.to(DEVICE)
            out = model(imgs)
            loss = 0.7 * mse(out, imgs) + 0.3 * _ssim_loss(out, imgs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        print(f"  Epoch {epoch+1}/{epochs}")

    model.eval()
    scores = [_score(model, img.unsqueeze(0)) for img in ImageDataset(train_dir, EVAL_TRANSFORM)]
    threshold = float(np.percentile(scores, 95))
    print(f"  Threshold: {threshold:.4f}")
    return AnomalyDetector(model, threshold)


def save_detector(detector, path):
    torch.save({'state_dict': detector.model.state_dict(), 'threshold': detector.threshold}, path)
    print(f"Saved to {path}")


def load_detector(path):
    ckpt = torch.load(path, map_location=DEVICE)
    model = Autoencoder().to(DEVICE)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return AnomalyDetector(model, ckpt['threshold'])


def evaluate(detector, test_dir):
    total_c, total_n = 0, 0
    for defect in sorted(os.listdir(test_dir)):
        defect_path = os.path.join(test_dir, defect)
        if not os.path.isdir(defect_path):
            continue
        images = [f for f in os.listdir(defect_path) if f.lower().endswith('.png')]
        is_defected = defect != 'good'
        correct = sum(detector.is_anomaly(os.path.join(defect_path, f)) == is_defected for f in images)
        total_n += len(images)
        total_c += correct
        print(f"  {defect:20} | {correct}/{len(images)} ({100*correct/len(images):.1f}%)")
    return total_c, total_n


if __name__ == '__main__':
    DATASET = 'dataset'
    MODELS_DIR = '../../models'
    os.makedirs(MODELS_DIR, exist_ok=True)

    grand_c, grand_n = 0, 0
    for cat in sorted(d for d in os.listdir(DATASET) if os.path.isdir(os.path.join(DATASET, d))):
        train_dir = os.path.join(DATASET, cat, 'train', 'good')
        test_dir = os.path.join(DATASET, cat, 'test')
        if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
            continue
        print(f"\n=== {cat.upper()} ===")
        detector = train_model(train_dir, epochs=30)
        save_detector(detector, os.path.join(MODELS_DIR, f'{cat}_detector.pt'))
        c, n = evaluate(detector, test_dir)
        grand_c += c
        grand_n += n

    print(f"\n{'='*40}\nOVERALL: {grand_c}/{grand_n} ({100*grand_c/grand_n:.1f}%)")
