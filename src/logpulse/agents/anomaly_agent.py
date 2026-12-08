"""Agent 2: Anomaly detection (Doctor rolling z-score + IsolationForest + Skeptic verification)."""

from __future__ import annotations

import argparse

from logpulse.config import load_config
from logpulse.detection.doctor import run_doctor
from logpulse.detection.findings import run_findings
from logpulse.detection.skeptic import run_skeptic


def run_anomaly_agent(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    d = run_doctor(cfg)
    s = run_skeptic(cfg)
    fn = run_findings(cfg)
    return {"doctor": d, "skeptic": s, "findings": fn}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()
    run_anomaly_agent(load_config(dataset_id=args.dataset))
