"""Run manifests: software versions, seed, parameters (reproducibility rule)."""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import results_path


def software_versions() -> dict:
    import importlib

    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ["numpy", "pandas", "scipy", "sklearn", "pyarrow", "mlxtend", "matplotlib", "yaml"]:
        try:
            out[pkg] = importlib.import_module(pkg).__version__
        except Exception:  # pragma: no cover
            out[pkg] = "n/a"
    return out


def write_manifest(cfg: dict, stage: str, params: dict | None = None, extra: dict | None = None) -> Path:
    """Write ``results/manifests/<stage>.json`` and return its path."""
    payload = {
        "stage": stage,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": cfg["project"]["seed"],
        "config_file": cfg.get("_config_file"),
        "software": software_versions(),
        "params": params or {},
    }
    if extra:
        payload.update(extra)
    path = results_path(cfg, "manifests", f"{stage}.json")
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
