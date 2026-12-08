"""Headless runner on two LogHub samples plus one broken file."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ["run_meta.json", "parsed.parquet", "templates.json", "features.parquet", "signals.parquet",
            "candidates.json", "verified.json", "correlation.json", "evidence_graph.json", "precursors.json",
            "prediction.json", "recommendations.json", "verification.json", "orchestrator_state.json"]


def test_runner_writes_index_and_contract_files(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    for name in ("Apache_2k.log", "Zookeeper_2k.log"):
        shutil.copy(ROOT / "data/raw/loghub_2k" / name, inp / name)
    (inp / "broken.log").write_text("", encoding="utf-8")
    (inp / "anomaly_labels.txt").write_text("not a log", encoding="utf-8")  # skipped

    res = subprocess.run([sys.executable, str(ROOT / "scripts/run_pipeline.py"), "--input", str(inp), "--output", str(out),
                          "--no-llm", "--max-lines", "3000"], capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    index = {r["run"]: r for r in json.loads((out / "index.json").read_text())}
    assert set(index) == {"Apache_2k", "Zookeeper_2k", "broken"}
    assert index["broken"]["status"] == "failed" and index["broken"]["error"]
    for run in ("Apache_2k", "Zookeeper_2k"):
        assert index[run]["status"] == "ok" and index[run]["risk_level"] in ("High", "Medium", "Low")
        missing = [f for f in CONTRACT if not (out / run / f).exists()]
        assert not missing, (run, missing)
