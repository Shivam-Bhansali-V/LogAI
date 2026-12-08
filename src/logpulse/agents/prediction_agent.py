"""Agent 4: Failure prediction (strict chronological XGBoost/LogReg + SHAP + TTF + Backtest)."""

from __future__ import annotations

import argparse

from logpulse.config import load_config
from logpulse.prediction.forecaster import run_forecaster


def run_prediction_agent(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    return run_forecaster(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()
    run_prediction_agent(load_config(dataset_id=args.dataset))
