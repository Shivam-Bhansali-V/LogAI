"""Run the cyclic, self-correcting multi-agent orchestration on one log.

    $env:PYTHONPATH="src"
    python scripts/run_cyclic.py                                   # OpenStack abnormal log, replay 60/80/100 %
    python scripts/run_cyclic.py --human interactive               # you approve/reject at the gate
    python scripts/run_cyclic.py --no-llm --replay 1.0             # fully offline, single pass
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from logpulse.cyclic.casefile import Budget  # noqa: E402
from logpulse.cyclic.graph import run_case  # noqa: E402
from logpulse.cyclic.llm import disable_llm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="openstack_abnormal")
    ap.add_argument("--raw-path", default="")
    ap.add_argument("--replay", default="0.6,0.8,1.0", help="visible fractions of the log, e.g. 0.6,0.8,1.0 (1.0 = no replay)")
    ap.add_argument("--human", default="reject-once", choices=["approve", "reject-once", "interactive", "commander"])
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--max-rounds", type=int, default=80)
    ap.add_argument("--time-budget", type=float, default=420.0)
    ap.add_argument("--revision-cap", type=int, default=3)
    ap.add_argument("--confidence-threshold", type=float, default=0.55)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.no_llm:
        disable_llm(True)
    budget = Budget(max_rounds=a.max_rounds, time_budget_s=a.time_budget, max_revisions_per_claim=a.revision_cap,
                    confidence_threshold=a.confidence_threshold)
    case = run_case(a.dataset, a.raw_path, [float(x) for x in a.replay.split(",")], a.human, budget, a.out or None)
    out = Path(case.processed_dir)
    print("\n" + (out / "summary.json").read_text(encoding="utf-8"))
    print(f"\nReport: {out / 'incident_report.md'}")


if __name__ == "__main__":
    main()
