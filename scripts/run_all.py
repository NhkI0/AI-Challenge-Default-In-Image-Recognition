"""Train + evaluate across every MVTec AD category present under dataset/.

Categories without train/good or test/ are skipped.

Usage:
    python scripts/run_all.py
    python scripts/run_all.py --skip-train   # just re-evaluate existing checkpoints
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from itermask2d.evaluation.reporter import write_summary
from itermask2d.utils.io import load_config
from itermask2d.utils.logging import get_logger

log = get_logger()


def discover_categories(dataset_root: Path) -> list[str]:
    cats = []
    for d in sorted(dataset_root.iterdir()):
        if not d.is_dir():
            continue
        if (d / "train" / "good").exists() and (d / "test").exists():
            cats.append(d.name)
    return cats


def read_metrics_csv(path: Path) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            k, v = line.strip().split(",", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dataset_root = Path(cfg["data"]["root"])
    categories = discover_categories(dataset_root)
    log.info(f"Discovered categories: {categories}")

    rows: list[dict] = []
    for cat in categories:
        ckpt = Path(cfg["paths"]["checkpoints"]) / cat / "best.pt"
        if not args.skip_train:
            cmd = [sys.executable, "scripts/train.py", "--category", cat, "--config", args.config]
            if args.smoke:
                cmd.append("--smoke")
            log.info(f"TRAIN: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
        if not ckpt.exists():
            log.warning(f"Skipping eval for {cat}: no checkpoint at {ckpt}")
            continue
        cmd = [sys.executable, "scripts/evaluate.py", "--category", cat, "--ckpt", str(ckpt), "--config", args.config]
        log.info(f"EVAL: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        metrics_path = Path(cfg["paths"]["results"]) / cat / "metrics.csv"
        if metrics_path.exists():
            m = read_metrics_csv(metrics_path)
            m["category"] = cat
            rows.append(m)

    if rows:
        summary_path = write_summary(cfg["paths"]["results"], rows)
        log.info(f"Wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
