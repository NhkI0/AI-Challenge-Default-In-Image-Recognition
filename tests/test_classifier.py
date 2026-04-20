from __future__ import annotations

from pathlib import Path

import pytest
import torch

from itermask2d.classification import (
    build_classifier_loaders,
    build_model,
    discover_categories,
)


ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "dataset"


def _data_available() -> bool:
    return DATA_ROOT.is_dir() and any((DATA_ROOT / c / "train" / "good").is_dir() for c in DATA_ROOT.iterdir() if c.is_dir())


@pytest.mark.skipif(not _data_available(), reason="MVTec dataset not found under dataset/")
def test_discover_categories_matches_folders():
    cats = discover_categories(DATA_ROOT)
    # every discovered category must have a train/good dir with at least one image
    for c in cats:
        good = DATA_ROOT / c / "train" / "good"
        assert good.is_dir()
        assert any(good.glob("*.png"))


@pytest.mark.skipif(not _data_available(), reason="MVTec dataset not found under dataset/")
def test_loaders_produce_batches_with_expected_shape():
    train_loader, val_loader, cats = build_classifier_loaders(
        root=DATA_ROOT, image_size=96, batch_size=4, num_workers=0, val_split=0.2,
    )
    assert len(cats) >= 1
    batch = next(iter(train_loader))
    assert batch["image"].shape[1:] == (3, 96, 96)
    assert batch["label"].dtype == torch.long
    assert (batch["label"] < len(cats)).all()
    assert "is_good" in batch
    assert set(batch["is_good"].unique().tolist()).issubset({0, 1})

    # val loader should have both good and defective images in it
    seen_good, seen_bad = False, False
    for b in val_loader:
        seen_good |= bool((b["is_good"] == 1).any().item())
        seen_bad |= bool((b["is_good"] == 0).any().item())
        if seen_good and seen_bad:
            break
    assert seen_good and seen_bad, "val split should contain both good and defective images"


def test_build_model_shapes():
    m = build_model(num_classes=15, backbone="convnext_tiny", pretrained=False)
    m.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 15)
