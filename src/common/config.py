"""Configuration loading, path helpers and seeding shared by all members."""
from __future__ import annotations

import copy
import logging
import os
import random
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in (new or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    parent = cfg.pop("extends", None)
    if parent:
        base = _read_yaml(path.parent / parent)
        cfg = _deep_update(base, cfg)
    return cfg


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> dict:
    """Load a YAML config (``extends`` supported) and resolve all paths.

    Resolution order for ``path``: argument, ``NIDS_CONFIG`` env var,
    ``configs/config.yaml``.
    """
    root = project_root()
    if path is None:
        path = os.environ.get("NIDS_CONFIG") or root / "configs" / "config.yaml"
    p = Path(path)
    if not p.is_absolute():
        p = root / p if (root / p).exists() else p.resolve()
    cfg = _read_yaml(p)
    if overrides:
        cfg = _deep_update(cfg, overrides)
    for key, val in cfg["paths"].items():
        cfg["paths"][key] = str(Path(val) if os.path.isabs(val) else root / val)
    cfg["_config_file"] = str(p)
    cfg["_root"] = str(root)
    return cfg


def set_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def rng_for(cfg: dict, *salt: Any) -> np.random.Generator:
    """Deterministic generator derived from the global seed and a salt."""
    entropy = [int(cfg["project"]["seed"])] + [
        int(s) if isinstance(s, (int, np.integer)) else zlib.crc32(str(s).encode()) for s in salt
    ]
    return np.random.default_rng(entropy)


def results_path(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["paths"]["results_dir"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def processed_path(cfg: dict, name: str) -> Path:
    p = Path(cfg["paths"]["processed_dir"]) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def docs_path(cfg: dict, name: str) -> Path:
    p = Path(cfg["paths"]["docs_dir"]) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(name)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
