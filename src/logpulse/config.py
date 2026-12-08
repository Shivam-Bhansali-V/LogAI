"""Central configuration loader for LogPulse (YAML + datasets + dependencies + .env)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

# src/logpulse/config.py -> parents[2] is the repo root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
DATASETS_PATH = PROJECT_ROOT / "config" / "datasets.yaml"
DEPS_PATH = PROJECT_ROOT / "config" / "dependencies.yaml"

load_dotenv(PROJECT_ROOT / ".env", override=False)


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_datasets_registry() -> dict:
    return _load_yaml(DATASETS_PATH).get("datasets", {})


def load_dependencies_config() -> dict:
    return _load_yaml(DEPS_PATH)


def _rebase_processed(cfg: dict, new_dir: Path) -> None:
    new_dir.mkdir(parents=True, exist_ok=True)
    old_proc = cfg["paths"]["processed_dir"]
    for key, p in list(cfg["paths"].items()):
        if isinstance(p, Path) and p.parent == old_proc:
            cfg["paths"][key] = new_dir / p.name
    cfg["paths"]["processed_dir"] = new_dir


def load_config(
    dataset_id: Optional[str] = None,
    raw_path: Optional[str | Path] = None,
    use_dataset_cache: bool = False,
    processed_dir: Optional[str | Path] = None,
) -> dict:
    """Read config.yaml, apply dataset overrides, and resolve absolute paths.

    processed_dir sends every pipeline artifact to one run folder (used by the
    headless runner, which writes output/<run>/).
    """
    cfg = copy.deepcopy(_load_yaml(CONFIG_PATH))
    datasets = load_datasets_registry()

    active_id = dataset_id or os.getenv("LOGPULSE_DATASET") or cfg.get("active_dataset", "bgl_2k")
    cfg["active_dataset"] = active_id
    ds_meta = datasets.get(active_id, {})
    cfg["dataset_meta"] = ds_meta

    for key, value in cfg["paths"].items():
        cfg["paths"][key] = PROJECT_ROOT / value

    if raw_path is not None:
        cfg["paths"]["raw_log"] = Path(raw_path).resolve()
    elif ds_meta.get("path"):
        cfg["paths"]["raw_log"] = PROJECT_ROOT / ds_meta["path"]

    if ds_meta.get("max_lines") is not None:
        cfg["reader"]["max_lines"] = int(ds_meta["max_lines"])

    if processed_dir is not None:
        _rebase_processed(cfg, Path(processed_dir).resolve())
    elif use_dataset_cache:
        cache_dir = cfg["paths"]["cache_dir"] / active_id
        _rebase_processed(cfg, cache_dir)

    cfg["paths"]["processed_dir"].mkdir(parents=True, exist_ok=True)
    cfg["paths"]["cache_dir"].mkdir(parents=True, exist_ok=True)
    return cfg
