"""Agent 1: Ingestion, Drain3 template mining, semantic merge, EDA, and window features."""

from __future__ import annotations

import argparse

from logpulse.config import load_config
from logpulse.features.window_features import build_features
from logpulse.parsing.eda import run_eda
from logpulse.parsing.reader import run_reader
from logpulse.parsing.semantic_merge import run_semantic_merge
from logpulse.parsing.template_miner import run_template_miner


def run_ingestion_agent(cfg: dict | None = None, adapter_override: str | None = None) -> dict:
    cfg = cfg or load_config()
    r = run_reader(cfg, adapter_override=adapter_override)
    t = run_template_miner(cfg)
    m = run_semantic_merge(cfg)
    e = run_eda(cfg)
    f = build_features(cfg)
    return {
        "reader": r,
        "templates": t,
        "merge": m,
        "eda": e,
        "features": f,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()
    run_ingestion_agent(load_config(dataset_id=args.dataset))
