"""Classify an image into one of the MVTec categories.

Usage:
    python scripts/classify.py --image path/to/image.png
    python scripts/classify.py --image path/to/image.png --ckpt checkpoints/classifier/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from itermask2d.classification import CategoryPredictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to an image file")
    ap.add_argument("--ckpt", default="checkpoints/classifier/best.pt")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--no-tta", action="store_true", help="Disable horizontal-flip TTA")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if not Path(args.ckpt).exists():
        raise SystemExit(f"Checkpoint not found: {args.ckpt}. Train first: python scripts/train_classifier.py")

    predictor = CategoryPredictor(args.ckpt, device=args.device)
    out = predictor.predict(args.image, tta=not args.no_tta, topk=args.topk)

    if args.json:
        print(json.dumps({"category": out["category"], "confidence": out["confidence"], "topk": out["topk"]}, indent=2))
    else:
        print(f"Category : {out['category']}")
        print(f"Confidence: {out['confidence']:.4f}")
        print("Top-k:")
        for name, p in out["topk"]:
            print(f"  {name:<15} {p:.4f}")


if __name__ == "__main__":
    main()
