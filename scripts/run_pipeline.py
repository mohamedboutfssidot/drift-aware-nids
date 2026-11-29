#!/usr/bin/env python
"""Single entry point for the whole project.

    python scripts/run_pipeline.py --stage all                      # real data (data/raw)
    python scripts/run_pipeline.py --config configs/synthetic.yaml --stage all --make-synthetic
    python scripts/run_pipeline.py --stage drift                    # one stage only

Stages (in dependency order): preprocess -> anomaly -> clustering -> rules -> drift -> summary
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_config, get_logger  # noqa: E402

STAGES = ["preprocess", "anomaly", "clustering", "rules", "drift", "summary"]
log = get_logger("pipeline")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--stage", default="all", choices=["all"] + STAGES)
    ap.add_argument("--make-synthetic", action="store_true", help="generate synthetic CIC-IDS2017-like CSVs first (smoke test only)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    todo = STAGES if a.stage == "all" else [a.stage]

    if a.make_synthetic:
        from src.preprocessing.synthetic import generate_synthetic
        rows = cfg.get("synthetic", {}).get("rows_per_day", 12000)
        generate_synthetic(cfg["paths"]["raw_dir"], rows, cfg["project"]["seed"])
        log.info("synthetic raw data written to %s", cfg["paths"]["raw_dir"])

    for st in todo:
        t0 = time.perf_counter()
        log.info("=== stage: %s ===", st)
        if st == "preprocess":
            from src.preprocessing.run import run
        elif st == "anomaly":
            from src.anomaly_detection.run import run
        elif st == "clustering":
            from src.clustering.run import run
        elif st == "rules":
            from src.association_rules.run import run
        elif st == "drift":
            from src.drift_detection.run import run
        else:
            from src.evaluation.summary import build_summary as run
        run(cfg)
        log.info("stage %s done in %.1fs", st, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
