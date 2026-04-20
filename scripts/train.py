"""Train an IterMask2D model on one MVTec AD category.

Usage:
    python scripts/train.py --category bottle
    python scripts/train.py --category bottle --smoke
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

from itermask2d.data.mvtec import build_loaders
from itermask2d.training.trainer import Trainer
from itermask2d.utils.io import load_config
from itermask2d.utils.logging import get_logger
from itermask2d.utils.seed import set_seed

log = get_logger()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--category-config", default=None,
                    help="override YAML; defaults to configs/<category>.yaml if present")
    ap.add_argument("--smoke", action="store_true", help="tiny run for sanity: 2 epochs, batch 4")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    overrides = []
    cat_cfg = args.category_config or f"configs/{args.category}.yaml"
    if Path(cat_cfg).exists():
        overrides.append(cat_cfg)
    cfg = load_config(args.config, overrides)
    set_seed(cfg.get("seed", 42))

    if args.smoke:
        cfg["training"]["epochs"] = 2
        cfg["data"]["batch_size"] = 4
        cfg["training"]["early_stop_patience"] = 9999
        cfg["data"]["num_workers"] = 0

    log.info(f"category={args.category} device={args.device}")
    train_loader, val_loader, _ = build_loaders(cfg, args.category)
    log.info(f"train batches={len(train_loader)} val batches={len(val_loader)}")

    trainer = Trainer(cfg, args.category, device=args.device)
    trainer.fit(train_loader, val_loader)
    log.info(f"Best val loss: {trainer.best_val:.4f}. Checkpoints in {trainer.ckpt_dir}")


if __name__ == "__main__":
    main()
