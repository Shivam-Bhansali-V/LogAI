"""Agent 3: Correlation, dependency enrichment, and NetworkX causal root-cause analysis."""

from __future__ import annotations

import argparse

from logpulse.config import load_config
from logpulse.correlation.detective import run_detective


def run_correlation_agent(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    return run_detective(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()
    run_correlation_agent(load_config(dataset_id=args.dataset))
