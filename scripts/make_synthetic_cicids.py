#!/usr/bin/env python
"""Create a synthetic CIC-IDS2017-like dataset for smoke tests (NOT real data)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import load_config
from src.preprocessing.synthetic import generate_synthetic

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/synthetic.yaml")
ap.add_argument("--rows-per-day", type=int, default=None)
a = ap.parse_args()
cfg = load_config(a.config)
rows = a.rows_per_day or cfg.get("synthetic", {}).get("rows_per_day", 12000)
paths = generate_synthetic(cfg["paths"]["raw_dir"], rows, cfg["project"]["seed"])
print(f"wrote {len(paths)} files to {cfg['paths']['raw_dir']} ({rows} rows/day)")
