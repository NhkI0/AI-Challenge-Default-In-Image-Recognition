"""Train the MVTec category classifier.

Usage:
    python scripts/train_classifier.py
    python scripts/train_classifier.py --smoke
    python scripts/train_classifier.py --backbone convnext_base
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

from itermask2d.classification import ClassifierTrainer, build_classifier_loaders
from itermask2d.utils.io import load_config
from itermask2d.utils.logging import get_logger
from itermask2d.utils.seed import set_seed

log = get_logger("itermask2d.classify")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/classify.yaml")
    ap.add_argument("--backbone", default=None, help="Override model.backbone in config")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="2 epochs, batch 8, 0 workers")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    if args.backbone:
        cfg["model"]["backbone"] = args.backbone
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["data"]["batch_size"] = args.batch_size
    if args.smoke:
        cfg["training"]["epochs"] = 2
        cfg["data"]["batch_size"] = 8
        cfg["data"]["num_workers"] = 0
        cfg["training"]["early_stop_patience"] = 99

    log.info(f"device={args.device} backbone={cfg['model']['backbone']}")
    train_loader, val_loader, categories = build_classifier_loaders(
        root=cfg["data"]["root"],
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        val_split=cfg["data"]["val_split"],
        seed=cfg.get("seed", 42),
    )
    log.info(f"categories ({len(categories)}): {categories}")
    log.info(f"train batches={len(train_loader)} val batches={len(val_loader)}")

    trainer = ClassifierTrainer(cfg, categories, device=args.device)
    trainer.fit(train_loader, val_loader)
    log.info(f"Best val acc: {trainer.best_val_acc:.4f}. Checkpoints in {trainer.ckpt_dir}")


if __name__ == "__main__":
    main()
