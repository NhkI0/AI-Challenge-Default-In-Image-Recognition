"""Evaluate a trained IterMask2D model on one MVTec AD category.

Usage:
    python scripts/evaluate.py --category bottle --ckpt checkpoints/bottle/best.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm

from itermask2d.data.mvtec import build_loaders
from itermask2d.data.transforms import denormalize
from itermask2d.evaluation.metrics import image_auroc, pixel_auroc, pro_score
from itermask2d.evaluation.reporter import write_category_metrics
from itermask2d.inference.iter_mask import IterativeMasker
from itermask2d.models.unet import UNet2D
from itermask2d.utils.io import ensure_dir, load_config
from itermask2d.utils.logging import get_logger

log = get_logger()


def save_qual(out_dir: Path, idx: int, image, recon, heatmap, gt_mask, defect: str,
              threshold_quantile: float = 0.99):
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    titles = ["input", "reconstruction", "heatmap", f"pred>p{int(threshold_quantile*100)}", "gt mask"]
    rgb = denormalize(image).detach().cpu()[0].permute(1, 2, 0).numpy()
    rec = denormalize(recon).detach().cpu()[0].permute(1, 2, 0).numpy()
    hm = heatmap.detach().cpu()[0, 0].numpy()
    thr = float(np.quantile(hm, threshold_quantile))
    pred = (hm >= thr).astype(float)

    axes[0].imshow(rgb)
    axes[1].imshow(rec)
    axes[2].imshow(hm, cmap="magma")
    axes[3].imshow(pred, cmap="gray")
    axes[4].imshow(gt_mask.detach().cpu()[0, 0].numpy(), cmap="gray")
    for ax, t in zip(axes, titles):
        ax.set_title(t)
        ax.axis("off")
    fig.suptitle(f"{idx:03d} | {defect}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{idx:03d}_{defect}.png", dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--category-config", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-qual", type=int, default=10)
    args = ap.parse_args()

    overrides = []
    cat_cfg = args.category_config or f"configs/{args.category}.yaml"
    if Path(cat_cfg).exists():
        overrides.append(cat_cfg)
    cfg = load_config(args.config, overrides)

    state = torch.load(args.ckpt, map_location=args.device)
    ckpt_cfg = state.get("cfg", cfg)
    in_ch = 4 + (3 if ckpt_cfg["model"].get("use_high_freq", False) else 0)
    model = UNet2D(
        in_ch=in_ch,
        out_ch=3,
        base=ckpt_cfg["model"]["base_channels"],
        depth=ckpt_cfg["model"]["depth"],
    ).to(args.device)
    model.load_state_dict(state["model"])
    model.eval()

    _, _, test_loader = build_loaders(cfg, args.category)
    log.info(f"test batches={len(test_loader)}")

    inf = cfg["inference"]
    masker = IterativeMasker(
        model,
        n_iters=inf["n_iters"],
        gamma_schedule=inf["gamma_schedule"],
        init_ratio=inf["init_ratio"],
        patch=inf["patch_size"],
        use_high_freq=ckpt_cfg["model"].get("use_high_freq", False),
        image_score=inf["image_score"],
        mask_fill=inf.get("mask_fill", ckpt_cfg["training"].get("mask_fill", "noise")),
        warmup_ratio=inf.get("warmup_ratio", 0.4),
        warmup_samples=inf.get("warmup_samples", 4),
    )

    out_dir = Path(cfg["paths"]["results"]) / args.category
    qual_dir = ensure_dir(out_dir / "qual")

    heatmaps, gt_masks, labels, scores = [], [], [], []
    per_defect_saved: dict[str, int] = {}
    # target at least a handful per defect type, with "good" guaranteed to appear
    defect_types = sorted({d.name for d in (Path(cfg["data"]["root"]) / args.category / "test").iterdir() if d.is_dir()})
    per_defect_quota = max(1, args.n_qual // max(len(defect_types), 1))

    for i, batch in enumerate(tqdm(test_loader, desc=f"eval/{args.category}")):
        image = batch["image"].to(args.device)
        gt = batch["gt_mask"].to(args.device)
        defect = batch["defect"][0] if isinstance(batch["defect"], list) else batch["defect"]

        res = masker.run(image)
        hm = res["heatmap"]
        score = masker.score_from_heatmap(hm, mode=cfg["inference"]["image_score"])

        heatmaps.append(hm.cpu().numpy()[0, 0])
        gt_masks.append(gt.cpu().numpy()[0, 0])
        labels.append(int(batch["label"].item()))
        scores.append(float(score.item()))

        if per_defect_saved.get(defect, 0) < per_defect_quota:
            save_qual(qual_dir, i, image, res["recon"], hm, gt, defect)
            per_defect_saved[defect] = per_defect_saved.get(defect, 0) + 1

    scores_a = np.array(scores)
    labels_a = np.array(labels)
    heatmaps_a = np.stack(heatmaps, axis=0)
    gt_a = np.stack(gt_masks, axis=0)

    metrics = {
        "image_auroc": image_auroc(scores_a, labels_a),
        "pixel_auroc": pixel_auroc(heatmaps_a, gt_a),
        "pro": pro_score(heatmaps_a, gt_a),
        "n_images": int(len(labels)),
        "n_anomalous": int(labels_a.sum()),
    }
    log.info(f"metrics: {metrics}")
    csv_path = write_category_metrics(cfg["paths"]["results"], args.category, metrics)
    log.info(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
