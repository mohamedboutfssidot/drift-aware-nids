#!/usr/bin/env python
"""Compare algorithms and parameters for Member 3's part (clustering + association rules).

    python scripts/compare_algorithms.py                 # both, real data (configs/config.yaml)
    python scripts/compare_algorithms.py --only rules    # association rules only (fast)
    python scripts/compare_algorithms.py --only clustering

Needs the pipeline to have run (preprocess, anomaly). Writes to results/metrics/ and results/figures/.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import get_logger, load_config  # noqa: E402

log = get_logger("compare")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--only", choices=["clustering", "rules", "all"], default="all")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.only in ("clustering", "all"):
        t0 = time.perf_counter()
        log.info("=== clustering: algorithms x parameters x feature subsets ===")
        from src.clustering.compare import run
        run(cfg)
        log.info("clustering comparison done in %.0fs", time.perf_counter() - t0)
    if a.only in ("rules", "all"):
        t0 = time.perf_counter()
        log.info("=== association rules: parameter sensitivity + Apriori/FP-Growth equivalence ===")
        from src.association_rules.sensitivity import run
        run(cfg)
        log.info("rules sensitivity done in %.0fs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()