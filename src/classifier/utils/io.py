from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def deep_update(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def load_config(base_path: str, overrides: list[str] | None = None) -> dict[str, Any]:
    with open(base_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for path in overrides or []:
        if path and Path(path).exists():
            with open(path, "r", encoding="utf-8") as f:
                override = yaml.safe_load(f) or {}
            deep_update(cfg, override)
    return cfg


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
