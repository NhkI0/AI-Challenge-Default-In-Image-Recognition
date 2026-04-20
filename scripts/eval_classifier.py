"""Evaluate the trained MVTec category classifier.

Usage:
    python scripts/eval_classifier.py                                # MVTec test split, best.pt, TTA on
    python scripts/eval_classifier.py --split all                    # every image under dataset/
    python scripts/eval_classifier.py --split val --seed 42          # replay the training val split
    python scripts/eval_classifier.py --save-report results/cls.csv  # per-image predictions CSV
    python scripts/eval_classifier.py --save-summary results/cls.json

Reports: overall accuracy, good vs defective breakdown, per-category accuracy,
confusion matrix, and misclassified paths.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tqdm import tqdm

from itermask2d.classification.dataset import _collect_images
from itermask2d.classification.predict import CategoryPredictor


def collect_test_items(root: Path, categories: list[str]) -> list[tuple[str, int, bool]]:
    items: list[tuple[str, int, bool]] = []
    for label, cat in enumerate(categories):
        test_dir = root / cat / "test"
        if not test_dir.is_dir():
            continue
        for p in sorted(test_dir.rglob("*.png")):
            items.append((str(p), label, p.parent.name == "good"))
    return items


def collect_all_items(root: Path, categories: list[str]) -> list[tuple[str, int, bool]]:
    items: list[tuple[str, int, bool]] = []
    for label, cat in enumerate(categories):
        for p, is_good in _collect_images(root / cat):
            items.append((str(p), label, is_good))
    return items


def collect_val_items(
    root: Path, categories: list[str], seed: int, val_split: float
) -> list[tuple[str, int, bool]]:
    """Reproduces the per-(category, is_good) stratified split used at training time."""
    rng = random.Random(seed)
    out: list[tuple[str, int, bool]] = []
    for label, cat in enumerate(categories):
        files = _collect_images(root / cat)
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
            if i in val_ids:
                out.append((str(p), label, is_good))
    return out


def pct(num: int, den: int) -> str:
    return f"{100 * num / den:.2f}%" if den else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/classifier/best.pt")
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-tta", action="store_true", help="Disable horizontal-flip TTA")
    ap.add_argument("--seed", type=int, default=42, help="Seed for val split; must match training")
    ap.add_argument("--val-split", type=float, default=0.15, help="Fraction used for val at training time")
    ap.add_argument("--save-report", default=None, help="Write per-image predictions CSV here")
    ap.add_argument("--save-summary", default=None, help="Write summary JSON here")
    ap.add_argument("--show-wrong", type=int, default=30, help="How many misclassified rows to print (0 = all)")
    args = ap.parse_args()

    if not Path(args.ckpt).exists():
        raise SystemExit(
            f"Checkpoint not found: {args.ckpt}. Train first with scripts/train_classifier.py"
        )

    predictor = CategoryPredictor(args.ckpt, device=args.device)
    cats = predictor.categories
    print(f"Loaded : {args.ckpt}")
    print(f"Backbone: {predictor.model.__class__.__name__}  image_size={predictor.image_size}")
    print(f"Device : {predictor.device}")
    print(f"Classes ({len(cats)}): {cats}")

    root = Path(args.root)
    if args.split == "test":
        items = collect_test_items(root, cats)
    elif args.split == "val":
        items = collect_val_items(root, cats, args.seed, args.val_split)
    else:
        items = collect_all_items(root, cats)

    if not items:
        raise SystemExit(f"No images to evaluate for split={args.split}")

    per_cat: dict[str, dict] = defaultdict(
        lambda: {
            "n": 0, "correct": 0,
            "good": {"n": 0, "correct": 0},
            "defective": {"n": 0, "correct": 0},
        }
    )
    conf = [[0] * len(cats) for _ in cats]
    rows: list[dict] = []

    total_correct = good_correct = bad_correct = 0
    good_n = bad_n = 0

    for path, label, is_good in tqdm(items, desc=f"eval:{args.split}"):
        out = predictor.predict(path, tta=not args.no_tta, topk=1)
        pred_idx = cats.index(out["category"])
        ok = pred_idx == label
        total_correct += int(ok)
        conf[label][pred_idx] += 1
        cat_name = cats[label]
        per_cat[cat_name]["n"] += 1
        per_cat[cat_name]["correct"] += int(ok)
        bucket = "good" if is_good else "defective"
        per_cat[cat_name][bucket]["n"] += 1
        per_cat[cat_name][bucket]["correct"] += int(ok)
        if is_good:
            good_n += 1; good_correct += int(ok)
        else:
            bad_n += 1; bad_correct += int(ok)
        rows.append({
            "path": path, "true": cat_name, "pred": out["category"],
            "confidence": round(out["confidence"], 6),
            "is_good": int(is_good), "correct": int(ok),
        })

    total = len(items)
    print()
    print(f"Split: {args.split}   TTA: {'off' if args.no_tta else 'on'}")
    print(f"Total images       : {total}")
    print(f"Overall accuracy   : {pct(total_correct, total)}  ({total_correct}/{total})")
    print(f"  good images      : {pct(good_correct, good_n)}  ({good_correct}/{good_n})")
    print(f"  defective images : {pct(bad_correct, bad_n)}  ({bad_correct}/{bad_n})")
    print()
    print(f"{'Category':<15} {'Overall':>10} {'Good':>14} {'Defective':>16}")
    print("-" * 57)
    for cat in cats:
        s = per_cat[cat]
        overall = pct(s["correct"], s["n"])
        g = f"{pct(s['good']['correct'], s['good']['n'])} (n={s['good']['n']})"
        d = f"{pct(s['defective']['correct'], s['defective']['n'])} (n={s['defective']['n']})"
        print(f"{cat:<15} {overall:>10} {g:>14} {d:>16}")

    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        print(f"\nMisclassified ({len(wrong)} of {total}):")
        shown = wrong if args.show_wrong == 0 else wrong[: args.show_wrong]
        for w in shown:
            tag = "good" if w["is_good"] else "defective"
            print(f"  {w['true']:<12} -> {w['pred']:<12} {w['confidence']:.3f}  ({tag})  {w['path']}")
        if args.show_wrong and len(wrong) > args.show_wrong:
            print(f"  ... {len(wrong) - args.show_wrong} more (use --show-wrong 0 or --save-report)")

    # Confusion matrix printed with 4-char category abbreviations
    abbr = [c[:4] for c in cats]
    print("\nConfusion matrix (rows=true, cols=pred):")
    print("       " + " ".join(f"{a:>4}" for a in abbr))
    for i, cat in enumerate(cats):
        print(f"{cat[:5]:<5}  " + " ".join(f"{conf[i][j]:>4}" for j in range(len(cats))))

    summary = {
        "ckpt": args.ckpt,
        "split": args.split,
        "tta": not args.no_tta,
        "total": total,
        "overall_acc": total_correct / total,
        "good_acc": (good_correct / good_n) if good_n else None,
        "defective_acc": (bad_correct / bad_n) if bad_n else None,
        "n_good": good_n,
        "n_defective": bad_n,
        "per_category": {
            cat: {
                "n": per_cat[cat]["n"],
                "acc": per_cat[cat]["correct"] / per_cat[cat]["n"] if per_cat[cat]["n"] else None,
                "good_n": per_cat[cat]["good"]["n"],
                "good_acc": (per_cat[cat]["good"]["correct"] / per_cat[cat]["good"]["n"])
                             if per_cat[cat]["good"]["n"] else None,
                "defective_n": per_cat[cat]["defective"]["n"],
                "defective_acc": (per_cat[cat]["defective"]["correct"] / per_cat[cat]["defective"]["n"])
                                  if per_cat[cat]["defective"]["n"] else None,
            }
            for cat in cats
        },
        "confusion": {cats[i]: {cats[j]: conf[i][j] for j in range(len(cats))} for i in range(len(cats))},
    }

    if args.save_report:
        p = Path(args.save_report); p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"\nWrote per-image report: {p}")

    if args.save_summary:
        p = Path(args.save_summary); p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Wrote summary JSON    : {p}")


if __name__ == "__main__":
    main()
