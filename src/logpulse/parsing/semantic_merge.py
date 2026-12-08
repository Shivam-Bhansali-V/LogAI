"""Agent 1 (Part 3): Semantic template merging (MiniLM + DBSCAN with fast offline TF-IDF fallback)."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from logpulse import state as S
from logpulse.config import load_config
from logpulse.logger import get_logger

log = get_logger("merge")


def template_to_text(template: str) -> str:
    """Remove placeholders like <*> and <NUM> so only semantic words are vectorized."""
    text = re.sub(r"<[^>]*>", " ", template)
    text = re.sub(r"\s+", " ", text).strip()
    return text or template


def _encode_templates(texts: list[str], cfg: dict) -> tuple[np.ndarray, str]:
    use_emb = bool(cfg.get("semantic_merge", {}).get("use_embeddings", False))
    if use_emb:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(cfg["semantic_merge"]["model_name"])
            vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs), "minilm"
        except Exception as exc:
            log.warning(f"MiniLM unavailable ({exc}); using deterministic TF-IDF fallback.")

    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)
    mat = vec.fit_transform(texts)
    return normalize(mat).toarray(), "tfidf"


def run_semantic_merge(cfg: dict | None = None) -> dict:
    """Group templates with equivalent meaning into unified event IDs."""
    cfg = cfg or load_config()
    start = time.time()

    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    templates = catalog["templates"]
    if not templates:
        raise ValueError("Template catalog is empty; run template_miner first.")

    texts = [template_to_text(t["template"]) for t in templates]
    vectors, method = _encode_templates(texts, cfg)

    labels = DBSCAN(
        eps=cfg["semantic_merge"]["eps"],
        min_samples=cfg["semantic_merge"]["min_samples"],
        metric="cosine",
    ).fit_predict(vectors)

    next_id = int(labels.max()) + 1 if len(labels) else 0
    for i in np.where(labels == -1)[0]:
        labels[i] = next_id
        next_id += 1

    table = pq.read_table(cfg["paths"]["parsed"])
    if S.COL_EVENT_ID in table.column_names:
        table = table.drop([S.COL_EVENT_ID])

    row_templates = table[S.COL_TEMPLATE_ID].to_pandas().to_numpy()
    max_tid = max(int(row_templates.max()), max(t["template_id"] for t in templates))
    mapping = np.zeros(max_tid + 1, dtype=np.int32)
    for t, label in zip(templates, labels):
        mapping[t["template_id"]] = int(label)
        t["event_id"] = int(label)
    row_events = mapping[row_templates]

    is_severe = table[S.COL_LEVEL].to_pandas().isin(S.SEVERE_LEVELS).to_numpy()
    stats = pd.DataFrame({"e": row_events, "s": is_severe}).groupby("e")["s"].agg(["size", "sum"])

    events = []
    for event_id in stats.index:
        members = [t for t in templates if t["event_id"] == int(event_id)]
        biggest = max(members, key=lambda t: t["line_count"])
        events.append({
            "event_id": int(event_id),
            "representative": biggest["template"],
            "line_count": int(stats.loc[event_id, "size"]),
            "n_templates": len(members),
            "severe_share": round(float(stats.loc[event_id, "sum"] / stats.loc[event_id, "size"]), 4),
            "member_template_ids": [t["template_id"] for t in members],
        })
    events.sort(key=lambda e: -e["line_count"])

    catalog["total_events"] = len(events)
    catalog["merge_method"] = method
    catalog["events"] = events
    with open(cfg["paths"]["templates"], "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)

    table = table.append_column(S.COL_EVENT_ID, pa.array(row_events))
    parsed_path = Path(cfg["paths"]["parsed"])
    tmp_path = parsed_path.with_suffix(".tmp")
    pq.write_table(table, tmp_path)
    os.replace(tmp_path, parsed_path)

    summary = {
        "agent": "semantic_merge",
        "method": method,
        "templates_before": len(templates),
        "events_after": len(events),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_semantic_merge()
