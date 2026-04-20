from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

from src.classifier.utils.io import ensure_dir
from src.classifier.utils.logging import get_logger
from .model import build_model, count_params

log = get_logger("itermask2d.classify")


class ClassifierTrainer:
    """Fine-tunes a pretrained backbone on MVTec category labels.

    Single-GPU, mixed precision, cosine LR, label smoothing.
    """

    def __init__(self, cfg: dict, categories: list[str], device: str = "cuda"):
        self.cfg = cfg
        self.categories = categories
        self.device = device

        self.model = build_model(
            num_classes=len(categories),
            backbone=cfg["model"]["backbone"],
            pretrained=cfg["model"].get("pretrained", True),
        ).to(device)
        log.info(f"{cfg['model']['backbone']} params={count_params(self.model):,}")

        self.criterion = nn.CrossEntropyLoss(label_smoothing=cfg["training"].get("label_smoothing", 0.1))
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg["training"]["lr"],
            weight_decay=cfg["training"].get("weight_decay", 0.05),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=cfg["training"]["epochs"]
        )
        self.use_amp = device == "cuda" and cfg["training"].get("amp", True)
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        self.ckpt_dir = ensure_dir(Path(cfg["paths"]["checkpoints"]) / "classifier")
        self.best_val_acc = 0.0
        self.patience = cfg["training"].get("early_stop_patience", 10)
        self._no_improve = 0

    def _forward(self, image: torch.Tensor, label: torch.Tensor):
        with autocast("cuda", enabled=self.use_amp):
            logits = self.model(image)
            loss = self.criterion(logits, label)
        return logits, loss

    def train_epoch(self, loader) -> tuple[float, float]:
        self.model.train()
        total, correct, n = 0.0, 0, 0
        for batch in loader:
            image = batch["image"].to(self.device, non_blocking=True)
            label = batch["label"].to(self.device, non_blocking=True)
            self.opt.zero_grad(set_to_none=True)
            logits, loss = self._forward(image, label)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.opt)
            self.scaler.update()
            total += loss.item() * image.size(0)
            correct += (logits.argmax(1) == label).sum().item()
            n += image.size(0)
        return total / n, correct / n

    @torch.no_grad()
    def val_epoch(self, loader) -> dict:
        """Reports overall, good-only, and defective-only accuracy."""
        self.model.eval()
        total, n = 0.0, 0
        correct_good, n_good = 0, 0
        correct_bad, n_bad = 0, 0
        for batch in loader:
            image = batch["image"].to(self.device, non_blocking=True)
            label = batch["label"].to(self.device, non_blocking=True)
            is_good = batch["is_good"].to(self.device, non_blocking=True).bool()
            logits, loss = self._forward(image, label)
            preds = logits.argmax(1)
            total += loss.item() * image.size(0)
            n += image.size(0)
            if is_good.any():
                correct_good += (preds[is_good] == label[is_good]).sum().item()
                n_good += int(is_good.sum().item())
            if (~is_good).any():
                correct_bad += (preds[~is_good] == label[~is_good]).sum().item()
                n_bad += int((~is_good).sum().item())
        overall = (correct_good + correct_bad) / max(n, 1)
        return {
            "loss": total / max(n, 1),
            "acc": overall,
            "acc_good": (correct_good / n_good) if n_good else float("nan"),
            "acc_defective": (correct_bad / n_bad) if n_bad else float("nan"),
            "n": n, "n_good": n_good, "n_defective": n_bad,
        }

    def save(self, tag: str, val_acc: float) -> Path:
        path = self.ckpt_dir / f"{tag}.pt"
        torch.save(
            {
                "model": self.model.state_dict(),
                "categories": self.categories,
                "backbone": self.cfg["model"]["backbone"],
                "image_size": self.cfg["data"]["image_size"],
                "val_acc": val_acc,
                "cfg": self.cfg,
            },
            path,
        )
        return path

    def fit(self, train_loader, val_loader, epochs: Optional[int] = None) -> None:
        n_epochs = epochs if epochs is not None else self.cfg["training"]["epochs"]
        history = []
        for epoch in range(1, n_epochs + 1):
            tl, ta = self.train_epoch(train_loader)
            v = self.val_epoch(val_loader)
            self.scheduler.step()
            lr = self.opt.param_groups[0]["lr"]
            log.info(
                f"epoch {epoch}/{n_epochs} "
                f"train loss={tl:.4f} acc={ta:.4f} | "
                f"val loss={v['loss']:.4f} acc={v['acc']:.4f} "
                f"good={v['acc_good']:.4f}(n={v['n_good']}) "
                f"defective={v['acc_defective']:.4f}(n={v['n_defective']}) | "
                f"lr={lr:.2e}"
            )
            history.append({
                "epoch": epoch, "train_loss": tl, "train_acc": ta,
                "val_loss": v["loss"], "val_acc": v["acc"],
                "val_acc_good": v["acc_good"], "val_acc_defective": v["acc_defective"],
                "n_good": v["n_good"], "n_defective": v["n_defective"],
                "lr": lr,
            })

            va = v["acc"]
            if va > self.best_val_acc:
                self.best_val_acc = va
                self._no_improve = 0
                self.save("best", va)
                log.info(
                    f"new best val_acc={va:.4f} "
                    f"(good={v['acc_good']:.4f}, defective={v['acc_defective']:.4f})"
                )
            else:
                self._no_improve += 1
            self.save("last", va)
            if self._no_improve >= self.patience:
                log.info(f"Early stop at epoch {epoch}. Best val_acc={self.best_val_acc:.4f}")
                break

        with open(self.ckpt_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
