"""Offline evaluation of a finished run folder against labels. The only label reader besides
src/logpulse/evaluation/. Writes <run>/evaluation.json and prints a short table.

    python scripts/evaluate.py --run output/<run> [--dataset bgl|openstack|hdfs|thunderbird|auto]
        [--raw data/raw/...] [--horizon 60min] [--gap 30min] [--clean-before 60min]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logpulse.evaluation.run_eval import evaluate_run, table  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Score a LogAI run against labels (offline only).")
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", default="auto", choices=["auto", "bgl", "openstack", "hdfs", "thunderbird"])
    ap.add_argument("--raw", default=None, help="label file or the folder that holds it")
    ap.add_argument("--horizon", default="60min")
    ap.add_argument("--gap", default="30min")
    ap.add_argument("--clean-before", default="60min")
    a = ap.parse_args()
    res = evaluate_run(a.run, a.dataset, a.raw, a.horizon, a.gap, a.clean_before, root=ROOT)
    print(table(res))
    print(f"\nwrote {Path(a.run) / 'evaluation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
