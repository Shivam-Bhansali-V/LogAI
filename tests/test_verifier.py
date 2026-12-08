"""Verifier: real vs invented line ids, numbers and services."""

import json

from logpulse.config import load_config
from logpulse.orchestrator.graph import run_pipeline
from logpulse.verify.verifier import verify_answer


def test_verifier_keeps_real_and_drops_invented(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    run_pipeline(dataset_id="custom_x", raw_path="data/raw/loghub_2k/OpenStack_2k.log", processed_dir=tmp_path)
    cfg = load_config(processed_dir=tmp_path)
    calls = [{"tool": "get_error_summary", "args": {}, "output": {"severe_lines": 137, "error_rate": 0.0685}}]
    answer = (
        "The trouble starts in nova.compute.manager at L10. "
        "There were 137 severe lines, an error rate of 6.85%. "
        "Line L999999 shows the crash. "
        "We counted 987654 retries. "
        "The service nova.invented.service is down."
    )
    r = verify_answer(answer, calls, cfg)
    bad = {(c["kind"], str(c["value"])) for c in r["claims"] if c["status"] == "unsupported"}
    good = {(c["kind"], str(c["value"])) for c in r["claims"] if c["status"] == "supported"}
    assert {("line_id", "10"), ("service", "nova.compute.manager"), ("number", "137"), ("number", "6.85%")} <= good
    assert bad == {("line_id", "999999"), ("number", "987654"), ("service", "nova.invented.service")}
    assert r["dropped"] == 3 and r["confidence_after"] == 0.5
    assert "L10" in r["verified_answer"] and "137" in r["verified_answer"]
    assert "999999" not in r["verified_answer"] and "invented" not in r["verified_answer"]
    assert json.loads(cfg["paths"]["verification"].read_text())["dropped"] == 3
