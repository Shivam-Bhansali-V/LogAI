"""Accuracy + quality comparison on OpenStack: linear 5-agent pipeline vs the cyclic orchestration.

    python scripts/compare_openstack.py                 # reuse existing runs where possible
    python scripts/compare_openstack.py --rerun-linear  # re-run the linear pipeline first
    python scripts/compare_openstack.py --cyclic-runs 2 # how many latest cyclic runs to score

Writes output/compare/openstack_comparison.{json,md}. Labels are read only by the evaluation code,
after the runs; neither pipeline sees them.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATASET = "openstack_abnormal"
LINEAR_DIR = ROOT / "output" / "compare" / f"linear_{DATASET}"
CYCLIC_DIR = ROOT / "output" / "cyclic"
LABELS = ROOT / "data" / "raw" / "openstack" / "anomaly_labels.txt"


def run_linear() -> None:
    from logpulse.orchestrator.graph import run_pipeline

    prev = os.environ.get("LLM_PROVIDER")
    os.environ["LLM_PROVIDER"] = "none"  # detection does not use the LLM; keep the linear run deterministic
    t0 = time.time()
    try:
        run_pipeline(dataset_id=DATASET, save_to_cache=False, processed_dir=LINEAR_DIR)
    finally:
        if prev is None:
            os.environ.pop("LLM_PROVIDER", None)
        else:
            os.environ["LLM_PROVIDER"] = prev
    print(f"linear pipeline finished in {time.time() - t0:.1f}s -> {LINEAR_DIR}")


def latest_cyclic(n: int) -> list[Path]:
    runs = [d for d in CYCLIC_DIR.glob(f"{DATASET}-*") if (d / "case_file.json").exists() and (d / "features.parquet").exists()]
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    llm = [d for d in runs if '"llm_calls": 0' not in (d / "summary.json").read_text(encoding="utf-8")]
    off = [d for d in runs if d not in llm]
    picked = (llm[:1] + off[:1] + runs)[: max(n, 1)]
    return list(dict.fromkeys(picked))[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun-linear", action="store_true")
    ap.add_argument("--cyclic-runs", type=int, default=2)
    a = ap.parse_args()
    if a.rerun_linear or not (LINEAR_DIR / "verified.json").exists():
        run_linear()
    runs = latest_cyclic(a.cyclic_runs)
    if not runs:
        print("no cyclic run found; run scripts/run_cyclic.py first")
        return 1
    from logpulse.evaluation.compare import compare

    res = compare(LINEAR_DIR, runs, LABELS, ROOT / "output" / "compare")
    print((ROOT / "output" / "compare" / "openstack_comparison.md").read_text(encoding="utf-8"))
    return 0 if res["rows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
