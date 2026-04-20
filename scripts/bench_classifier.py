"""Benchmark classifier latency & throughput.

Measures:
  1. End-to-end single-image call (PIL open -> transform -> forward -> softmax)
  2. Model-only forward (preloaded tensor, no I/O)
  3. Batch throughput at a given batch size

Usage:
    python scripts/bench_classifier.py                       # default: 100 warmup+runs
    python scripts/bench_classifier.py --runs 500 --batch 32
    python scripts/bench_classifier.py --device cpu --image path/to/img.png
    python scripts/bench_classifier.py --no-tta              # skip TTA variant
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

from itermask2d.classification.dataset import _collect_images, discover_categories
from itermask2d.classification.predict import CategoryPredictor


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _time_ms(fn, runs: int, device: str) -> list[float]:
    times: list[float] = []
    for _ in range(runs):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def _stats(times: list[float]) -> dict:
    s = sorted(times)
    n = len(s)
    return {
        "n": n,
        "mean_ms": statistics.fmean(s),
        "median_ms": s[n // 2],
        "p95_ms": s[min(n - 1, int(0.95 * n))],
        "p99_ms": s[min(n - 1, int(0.99 * n))],
        "min_ms": s[0],
        "max_ms": s[-1],
    }


def _fmt(row: dict) -> str:
    return (
        f"n={row['n']:<4d} "
        f"mean={row['mean_ms']:7.2f}ms  "
        f"median={row['median_ms']:7.2f}ms  "
        f"p95={row['p95_ms']:7.2f}ms  "
        f"p99={row['p99_ms']:7.2f}ms  "
        f"min={row['min_ms']:.2f}  max={row['max_ms']:.2f}"
    )


def _pick_sample_image(root: Path) -> Path:
    cats = discover_categories(root)
    for p, _ in _collect_images(root / cats[0]):
        return p
    raise FileNotFoundError("no image found under dataset/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/classifier/best.pt")
    ap.add_argument("--image", default=None, help="Sample image; defaults to first in dataset/")
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--device", default=None)
    ap.add_argument("--runs", type=int, default=100, help="Timed iterations per benchmark")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16, help="Batch size for throughput test")
    ap.add_argument("--no-tta", action="store_true", help="Also skip the TTA benchmark variant")
    args = ap.parse_args()

    if not Path(args.ckpt).exists():
        raise SystemExit(f"Checkpoint not found: {args.ckpt}")

    predictor = CategoryPredictor(args.ckpt, device=args.device)
    device = predictor.device
    img_path = Path(args.image) if args.image else _pick_sample_image(Path(args.root))
    print(f"Ckpt    : {args.ckpt}")
    print(f"Device  : {device}")
    print(f"Image   : {img_path}")
    print(f"Runs    : {args.runs} (warmup {args.warmup})")
    print()

    # --- warmup
    for _ in range(args.warmup):
        predictor.predict(img_path, tta=False)

    # --- 1. end-to-end single image (no TTA): PIL open -> transform -> forward
    t = _time_ms(lambda: predictor.predict(img_path, tta=False), args.runs, device)
    print(f"[1] end-to-end, 1 fwd, no TTA : {_fmt(_stats(t))}")

    if not args.no_tta:
        t = _time_ms(lambda: predictor.predict(img_path, tta=True), args.runs, device)
        print(f"[2] end-to-end, 1 fwd + TTA   : {_fmt(_stats(t))}")

    # --- 2. model-only forward on preloaded tensor (no disk / no PIL / no softmax overhead beyond fwd)
    from PIL import Image
    x = predictor.tfm(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(args.warmup):
            predictor.model(x)

    @torch.no_grad()
    def _fwd1():
        predictor.model(x)

    t = _time_ms(_fwd1, args.runs, device)
    print(f"[3] model-only fwd, batch=1   : {_fmt(_stats(t))}")

    # --- 3. batch throughput
    xb = x.repeat(args.batch, 1, 1, 1)
    with torch.no_grad():
        for _ in range(args.warmup):
            predictor.model(xb)

    @torch.no_grad()
    def _fwdB():
        predictor.model(xb)

    t = _time_ms(_fwdB, args.runs, device)
    s = _stats(t)
    thr = args.batch * 1000.0 / s["mean_ms"]
    print(f"[4] model-only fwd, batch={args.batch:<3}: {_fmt(s)}  -> {thr:.1f} img/s")

    print()
    print("Notes")
    print("  [1]/[2] include PIL decode + resize + normalize + softmax + (optional) TTA.")
    print("  [3]/[4] isolate GPU/CPU compute only; useful for comparing backbones.")
    print("  TTA doubles the forward pass; expect [2] ~= [1] + one extra forward.")


if __name__ == "__main__":
    main()
