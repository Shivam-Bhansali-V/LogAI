"""Agent 1 (Part 2): Drain3 template miner with persisted miner state."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig
from tqdm import tqdm

from logpulse import state as S
from logpulse.config import load_config
from logpulse.logger import get_logger

log = get_logger("drain3")


def build_miner(cfg: dict) -> TemplateMiner:
    """Create a Drain3 miner with FilePersistence so miner state is saved to disk."""
    conf = TemplateMinerConfig()
    conf.drain_depth = cfg["template_mining"]["depth"]
    conf.drain_sim_th = cfg["template_mining"]["sim_th"]
    conf.drain_max_children = cfg["template_mining"]["max_children"]
    conf.profiling_enabled = False

    state_path = Path(cfg["paths"]["drain_state"])
    if state_path.exists():
        state_path.unlink()
    persistence = FilePersistence(str(state_path))
    return TemplateMiner(persistence_handler=persistence, config=conf)


def run_template_miner(cfg: dict | None = None) -> dict:
    """Mine log templates, persist Drain3 state, save catalog, and add template_id."""
    cfg = cfg or load_config()
    parsed_path = Path(cfg["paths"]["parsed"])
    start = time.time()

    table = pq.read_table(parsed_path)
    if S.COL_TEMPLATE_ID in table.column_names:
        table = table.drop([S.COL_TEMPLATE_ID])

    messages = table[S.COL_CLEAN].to_pandas().fillna("")
    codes, uniques = pd.factorize(messages)
    counts = np.bincount(codes, minlength=len(uniques))
    log.info(f"{len(messages):,} lines -> {len(uniques):,} unique cleaned messages")

    miner = build_miner(cfg)
    template_of_unique = np.zeros(len(uniques), dtype=np.int32)
    example: dict[int, str] = {}

    for u in tqdm(np.argsort(-counts), unit="msg"):
        text = uniques[u] or "<EMPTY>"
        res = miner.add_log_message(text)
        cluster_id = int(res["cluster_id"])
        template_of_unique[u] = cluster_id
        example.setdefault(cluster_id, text)

    # Persist final Drain3 state explicitly
    if miner.persistence_handler is not None:
        miner.save_state("logpulse_drain3")

    final_template = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    row_template_ids = template_of_unique[codes]

    max_tid = max(int(row_template_ids.max()) if len(row_template_ids) else 0, max(final_template.keys(), default=0))
    lines_per_template = np.bincount(row_template_ids, minlength=max_tid + 1)
    unique_per_template = np.bincount(template_of_unique, minlength=max_tid + 1)

    catalog = []
    for tid in sorted(final_template, key=lambda t: -lines_per_template[t]):
        catalog.append({
            "template_id": int(tid),
            "template": final_template[tid],
            "line_count": int(lines_per_template[tid]),
            "unique_messages": int(unique_per_template[tid]),
            "example": example.get(tid, final_template[tid]),
        })

    with open(cfg["paths"]["templates"], "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_lines": int(len(messages)),
                "total_templates": len(catalog),
                "drain_state_path": str(cfg["paths"]["drain_state"]),
                "templates": catalog,
            },
            f,
            indent=2,
        )

    table = table.append_column(S.COL_TEMPLATE_ID, pa.array(row_template_ids))
    tmp_path = parsed_path.with_suffix(".tmp")
    pq.write_table(table, tmp_path)
    os.replace(tmp_path, parsed_path)

    summary = {
        "agent": "template_miner",
        "lines": int(len(messages)),
        "unique_messages": int(len(uniques)),
        "templates_found": len(catalog),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_template_miner()
