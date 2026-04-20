from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def discover_categories(root: str | Path) -> list[str]:
    """Every subdirectory of root that contains a train/good folder."""
    root = Path(root)
    cats: list[str] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "train" / "good").is_dir():
            cats.append(child.name)
    if not cats:
        raise FileNotFoundError(f"No MVTec categories found under {root}")
    return cats


def _collect_images(cat_dir: Path) -> list[tuple[Path, bool]]:
    """All PNGs for a category with an is_good flag.

    is_good = True for train/good/* and test/good/*. False for every other test subdir
    (broken_*, contamination, crack, ...). ground_truth masks live outside train/ and test/
    so they are never picked up.
    """
    files: list[tuple[Path, bool]] = []
    for p in sorted((cat_dir / "train").rglob("*.png")) if (cat_dir / "train").is_dir() else []:
        files.append((p, p.parent.name == "good"))
    for p in sorted((cat_dir / "test").rglob("*.png")) if (cat_dir / "test").is_dir() else []:
        files.append((p, p.parent.name == "good"))
    return files


class CategoryDataset(Dataset):
    """15-way classifier over MVTec categories. Defect type is ignored."""

    def __init__(
        self,
        items: list[tuple[str, int, bool]],
        image_size: int = 224,
        train: bool = True,
    ):
        self.items = items
        self.train = train
        if train:
            self.tfm = transforms.Compose([
                transforms.Resize(int(image_size * 1.15), interpolation=Image.BICUBIC),
                transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([transforms.RandomRotation(30)], p=0.5),
                transforms.RandAugment(num_ops=2, magnitude=7),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
            ])
        else:
            self.tfm = transforms.Compose([
                transforms.Resize(int(image_size * 1.15), interpolation=Image.BICUBIC),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label, is_good = self.items[idx]
        img = Image.open(path).convert("RGB")
        return {
            "image": self.tfm(img),
            "label": label,
            "is_good": int(is_good),
            "path": path,
        }


def build_classifier_loaders(
    root: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.15,
    seed: int = 42,
    categories: Optional[list[str]] = None,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """Stratified split across all categories. Uses train/good + test/* as the labeled pool."""
    root = Path(root)
    categories = categories or discover_categories(root)
    rng = random.Random(seed)

    train_items: list[tuple[str, int, bool]] = []
    val_items: list[tuple[str, int, bool]] = []
    for label, cat in enumerate(categories):
        files = _collect_images(root / cat)
        if not files:
            raise FileNotFoundError(f"No PNGs under dataset/{cat}")
        # stratify val split by (label, is_good) so each cell is represented
        good = [i for i, (_, g) in enumerate(files) if g]
        bad = [i for i, (_, g) in enumerate(files) if not g]
        val_ids: set[int] = set()
        for group in (good, bad):
            if not group:
                continue
            rng.shuffle(group)
            n_val = max(1, int(len(group) * val_split))
            val_ids.update(group[:n_val])
        for i, (p, is_good) in enumerate(files):
            (val_items if i in val_ids else train_items).append((str(p), label, is_good))

    train_ds = CategoryDataset(train_items, image_size=image_size, train=True)
    val_ds = CategoryDataset(val_items, image_size=image_size, train=False)

    common = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader, categories
