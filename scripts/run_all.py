"""Reproduce every number in the report.

    python scripts/run_all.py                 # data -> analysis -> captioning -> retrieval -> errors (~25 min on 2 CPU cores)
    python scripts/run_all.py --only retrieval

Requires the UCA repository in data/raw/uca (scripts/get_data.sh fetches it).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTHONHASHSEED", "0")

STEPS = ("data", "analysis", "captioning", "retrieval", "errors")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=STEPS, nargs="*")
    a = p.parse_args()
    steps = a.only or STEPS
    from survnlp import paths
    if not paths.ANNOT_JSON.exists():
        sys.exit(f"UCA annotations not found at {paths.ANNOT_JSON}. Run scripts/get_data.sh first.")
    for s in steps:
        t0 = time.time()
        print(f"\n===== {s} =====", flush=True)
        if s == "data":
            from survnlp.data import export_processed
            export_processed()
        elif s == "analysis":
            from survnlp import analysis
            analysis.run()
        elif s == "captioning":
            from survnlp.captioning import eval_generated
            eval_generated.run()
        elif s == "retrieval":
            from survnlp.retrieval import benchmark
            benchmark.run()
        elif s == "errors":
            from survnlp.retrieval import error_analysis
            error_analysis.run()
        print(f"----- {s} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
