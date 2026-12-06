#!/usr/bin/env python
"""Cross-platform launcher (Windows / macOS / Linux). Replaces `make`.

    python nids.py smoke                 # synthetic smoke test (separate folders, NOT results)
    python nids.py pipeline              # all stages on real data in data/raw
    python nids.py stage drift           # one stage: preprocess anomaly clustering rules drift summary
    python nids.py test                  # pytest
    python nids.py notebooks [--execute] # (re)generate notebooks
    python nids.py dashboard             # Streamlit dashboard
    python nids.py check                 # verify data/raw and the environment before a real run

Add  --config configs/synthetic.yaml  to smoke/pipeline/stage/notebooks to choose another config.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
STAGES = ["preprocess", "anomaly", "clustering", "rules", "drift", "summary"]


def run(cmd, env=None):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.call([str(c) for c in cmd], cwd=ROOT, env=e)


def check() -> int:
    ok = True
    for mod in ["numpy", "pandas", "scipy", "sklearn", "pyarrow", "mlxtend", "matplotlib", "yaml", "streamlit"]:
        try:
            __import__(mod)
            print(f"  ok       {mod}")
        except ImportError:
            print(f"  MISSING  {mod}   ->  python -m pip install -r requirements.txt")
            ok = ok and mod == "streamlit"
    raw = sorted((ROOT / "data" / "raw").glob("*.csv"))
    print(f"\ndata/raw: {len(raw)} CSV file(s)")
    for f in raw:
        print(f"  {f.name}  ({f.stat().st_size / 1e6:.0f} MB)")
    if len(raw) == 0:
        print("  -> no data: download CIC-IDS2017 'TrafficLabelling' (see data/README.md), or run `python nids.py smoke`")
        ok = False
    elif len(raw) != 8:
        print("  -> expected 8 files (Monday..Friday). Fewer files = fewer windows; continue only if intentional.")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["smoke", "pipeline", "stage", "test", "notebooks", "dashboard", "check", "compare"]) 
    ap.add_argument("name", nargs="?", help="stage name for `stage`")
    ap.add_argument("--config", default=None)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()

    if a.command == "check":
        return check()
    if a.command == "smoke":
        cfg = a.config or "configs/synthetic.yaml"
        return run([PY, "scripts/run_pipeline.py", "--config", cfg, "--stage", "all", "--make-synthetic"])
    if a.command == "pipeline":
        return run([PY, "scripts/run_pipeline.py", "--config", a.config or "configs/config.yaml", "--stage", "all"])
    if a.command == "stage":
        if a.name not in STAGES:
            ap.error(f"stage must be one of {STAGES}")
        return run([PY, "scripts/run_pipeline.py", "--config", a.config or "configs/config.yaml", "--stage", a.name])
    if a.command == "compare":
        extra = ["--only", a.name] if a.name in ("clustering", "rules") else []
        return run([PY, "scripts/compare_algorithms.py", "--config", a.config or "configs/config.yaml"] + extra)
    
    if a.command == "test":
        return run([PY, "-m", "pytest", "-q"])
    if a.command == "notebooks":
        cmd = [PY, "scripts/build_notebooks.py"] + (["--execute"] if a.execute else [])
        return run(cmd, env={"NIDS_CONFIG": a.config or "configs/config.yaml"})
    if a.command == "dashboard":
        return run([PY, "-m", "streamlit", "run", "dashboard/app.py"], env={"NIDS_CONFIG": a.config or ""})
    return 1


if __name__ == "__main__":
    sys.exit(main())
