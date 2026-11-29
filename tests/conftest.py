import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    """Tiny synthetic project in a temp dir (fast: ~3k rows/day)."""
    base = tmp_path_factory.mktemp("nids")
    c = load_config("configs/synthetic.yaml", overrides={
        "paths": {"raw_dir": str(base / "raw"), "processed_dir": str(base / "proc"),
                  "results_dir": str(base / "res"), "docs_dir": str(base / "docs")},
        "synthetic": {"rows_per_day": 3000},
        "experiment": {"sample_per_window": 800},
        "anomaly": {"grid_calib_size": 300, "fit_size": 600, "knn_k_grid": [5, 10], "lof_n_grid": [10, 20], "n_jobs": 1},
        "clustering": {"sample_per_window": 200, "sensitivity_sample_size": 600,
                       "dbscan": {"eps_grid_factors": [1.0], "min_samples_grid": [10]},
                       "agnes": {"sample_size": 300, "linkages": ["ward", "average"], "k_range": [2, 4]}},
        "adaptive": {"update": {"min_buffer": 150, "max_fit_size": 1200}},
    })
    return c


@pytest.fixture(scope="session")
def processed(cfg):
    from src.preprocessing.synthetic import generate_synthetic
    from src.preprocessing.run import run
    generate_synthetic(cfg["paths"]["raw_dir"], cfg["synthetic"]["rows_per_day"], cfg["project"]["seed"])
    return run(cfg)
