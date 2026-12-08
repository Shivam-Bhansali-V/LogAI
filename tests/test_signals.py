"""A1: label-free signals, Doctor episodes and Skeptic verdicts."""

import json

import pandas as pd

from logpulse.config import load_config
from logpulse.detection.signals import EXTREME, SIGNAL_COLUMNS
from logpulse.orchestrator.graph import run_pipeline


def test_signals_and_verdicts_on_hdfs_2k(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    run = tmp_path / "hdfs"
    run_pipeline(dataset_id="custom_x", raw_path="data/raw/loghub_2k/HDFS_2k.log", processed_dir=run)
    cfg = load_config(processed_dir=run)

    sig = pd.read_parquet(cfg["paths"]["signals"])
    assert list(sig.columns) == SIGNAL_COLUMNS
    assert sig["strength"].between(0, 1).all()
    assert all("line_ids" in json.loads(d) and "why" in json.loads(d) for d in sig["detail"])

    verified = json.loads(cfg["paths"]["verified"].read_text())
    assert verified["summary"]["candidates"] >= 1
    for f in verified["findings"]:
        assert f["verdict"] in ("confirmed", "downgraded", "rejected")
        assert f["signals"] and f["type"]
        assert any(n.startswith(("PASS", "FAIL")) for n in f["skeptic_notes"])
        if max(s["strength"] for s in f["signals"]) >= EXTREME:
            assert f["verdict"] == "confirmed"
        assert all(e.startswith("L") for e in f["evidence"])


def test_lift_graph_incidents_and_root_causes(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    run = tmp_path / "os"
    run_pipeline(dataset_id="custom_x", raw_path="data/raw/loghub_2k/OpenStack_2k.log", processed_dir=run)
    cfg = load_config(processed_dir=run)
    corr = json.loads(cfg["paths"]["correlation"].read_text())
    graph = json.loads(cfg["paths"]["evidence_graph"].read_text())
    assert corr["method"] in ("lift_graph", "template_graph")
    assert corr["incidents"] and corr["incidents"][0]["incident_id"] == "INC-001"
    assert corr["root_causes"][0]["rank"] == 1 and corr["root_causes"][0]["evidence_line_ids"]
    assert all({"timestamp", "line_id", "service"} <= set(t) for t in corr["timeline"])
    ids = {n["id"] for n in graph["nodes"]}
    kinds = {n["id"]: n["kind"] for n in graph["nodes"]}
    for e in graph["edges"]:
        assert e["source"] in ids and e["target"] in ids
        assert e["relation"] in ("precedes", "emits", "logged_by")
        if e["relation"] == "precedes":  # learned link between units
            assert e["lift"] >= 1.5 and e["support"] >= 2
        elif e["relation"] == "emits":  # a service and a template it emitted during incidents
            assert kinds[e["source"]] == "service" and kinds[e["target"]] == "template" and e["count"] >= 1
        else:  # an abnormal entity and the service that logged its lines
            assert kinds[e["source"]] == "entity" and kinds[e["target"]] == "service"
    assert all("degree" in n for n in graph["nodes"])
