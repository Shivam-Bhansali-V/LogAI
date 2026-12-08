"""Connect the incident analysis models through one prepared LogAI run folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from logpulse.agents.anomaly_agent import run_anomaly_agent
from logpulse.agents.correlation_agent import run_correlation_agent
from logpulse.agents.prediction_agent import run_prediction_agent
from logpulse.config import load_config

MODEL_INPUTS = ("parsed", "templates", "features", "run_meta", "eda_summary")


def run_models(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run detection, incident correlation, and risk scoring for one prepared run.

    Args:
        cfg: LogAI config scoped to one run folder after successful ingestion.

    Returns:
        Stage summaries. Each stage also writes its usual run-folder artifacts.

    Raises:
        FileNotFoundError: Ingestion has not produced every required input.
        Exception: Model errors propagate to the caller.
    """
    paths = cfg["paths"]
    missing = [str(paths[key]) for key in MODEL_INPUTS if not Path(paths[key]).is_file()]
    if missing:
        raise FileNotFoundError("Run ingestion first. Missing model inputs: " + ", ".join(missing))

    detection = run_anomaly_agent(cfg)
    correlation = run_correlation_agent(cfg)
    # Risk can rise before the detector confirms an anomaly.
    prediction = run_prediction_agent(cfg)
    return {"detection": detection, "correlation": correlation, "prediction": prediction}


def main() -> int:
    """Run the models from the CLI and print their summaries as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Folder from a completed ingestion")
    parser.add_argument("--dataset", required=True, help="Dataset ID used during ingestion")
    args = parser.parse_args()

    if not args.run_dir.is_dir():
        parser.error(f"Run folder does not exist: {args.run_dir}")
    cfg = load_config(dataset_id=args.dataset, processed_dir=args.run_dir)
    try:
        result = run_models(cfg)
    except FileNotFoundError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
