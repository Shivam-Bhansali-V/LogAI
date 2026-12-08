"""Headless runner: analyse every log file (or sub-folder) in --input into output/<run_name>/.

    python scripts/run_pipeline.py --input input --output output [--max-lines 150000] [--no-llm]

Writes <output>/index.json: [{run, source, status, seconds, confirmed, risk_level, error}].
One bad file never stops the others. Exit code 0 if at least one run succeeded.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SKIP = re.compile(r"label|readme|\.(md|json|parquet|zip|gz|tar|py|yaml|yml)$", re.IGNORECASE)


def find_inputs(folder: Path) -> list[Path]:
    items = []
    for p in sorted(folder.iterdir()):
        if p.name.startswith("."):
            continue
        if p.is_dir() or (p.is_file() and not SKIP.search(p.name)):
            items.append(p)
    return items


def run_name(p: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", p.stem if p.is_file() else p.name)


def run_one(src: Path, out_dir: Path, max_lines: int | None) -> dict:
    from logpulse.orchestrator import graph

    if max_lines:
        load = graph.load_config

        def capped(*a, **k):
            cfg = load(*a, **k)
            cfg["reader"]["max_lines"] = int(max_lines)
            return cfg

        graph.load_config = capped
    try:
        state = graph.run_pipeline(dataset_id=f"custom_{run_name(src)}", raw_path=str(src), save_to_cache=False,
                                   processed_dir=out_dir)
    finally:
        if max_lines:
            graph.load_config = load
    return {"confirmed": state.confirmed_count, "risk_level": state.risk_level}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run LogAI on every log in a folder.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="output")
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true", help="disable the LLM (LLM_PROVIDER=none)")
    a = ap.parse_args()
    if a.no_llm:
        os.environ["LLM_PROVIDER"] = "none"

    inp, out = Path(a.input), Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    sources = find_inputs(inp) if inp.is_dir() else [inp]
    index = []
    for src in sources:
        name = run_name(src)
        t0 = time.time()
        row = {"run": name, "source": str(src), "status": "ok", "seconds": 0.0, "confirmed": None, "risk_level": None, "error": None}
        try:
            row.update(run_one(src, out / name, a.max_lines))
        except Exception as exc:  # one bad file must not stop the others
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            (out / name).mkdir(parents=True, exist_ok=True)
            (out / name / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        row["seconds"] = round(time.time() - t0, 1)
        index.append(row)
        print(f"{row['status']:6s} {name:30s} {row['seconds']:6.1f}s confirmed={row['confirmed']} risk={row['risk_level']} {row['error'] or ''}")
        gc.collect()
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return 0 if any(r["status"] == "ok" for r in index) else 1


if __name__ == "__main__":
    raise SystemExit(main())
