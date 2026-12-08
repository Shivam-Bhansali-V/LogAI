"""Precompute and cache multi-dataset LogPulse outputs for instant <5m demo switching."""

from __future__ import annotations

import os

from logpulse.logger import get_logger
from logpulse.orchestrator.graph import run_pipeline

log = get_logger("precompute")

DEFAULT_DEMO_DATASETS = [
    "hdfs_synthetic",
    "bgl_2k",
    "openstack_2k",
    "spark_2k",
    "apache_2k",
    "linux_2k",
]


def main():
    os.environ.setdefault("LLM_PROVIDER", "none")
    for ds in DEFAULT_DEMO_DATASETS:
        log.info(f"Precomputing cache for {ds}...")
        state = run_pipeline(dataset_id=ds, save_to_cache=True)
        log.info(
            f"Cached {ds}: rows={state.ingestion_summary.get('rows_parsed')}, "
            f"anomalies={state.confirmed_count}C/{state.downgraded_count}D, risk={state.risk_level}"
        )


if __name__ == "__main__":
    main()
