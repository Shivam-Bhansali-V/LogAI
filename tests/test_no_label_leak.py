"""Labels may only be read by the evaluation code (docs/CONTRACT.md)."""

import re
from pathlib import Path

import pyarrow.parquet as pq

from logpulse.orchestrator.graph import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(
    r"labels\.parquet|paths\[['\"]labels['\"]\]|COL_LABEL|COL_IS_ALERT|['\"]is_alert['\"]|anomaly_labels|anomaly_label\.csv|gt_has_alert"
)
ALLOWED = (
    "src/logpulse/evaluation/",
    "scripts/evaluate.py",
    "scripts/compare_openstack.py",  # offline accuracy comparison, runs after both pipelines finished
    "src/logpulse/adapters/",       # write labels
    "src/logpulse/parsing/reader.py",
    "src/logpulse/state.py",        # constants
    "scripts/install_datasets.py",  # downloads label files, never reads them into the pipeline
)


def test_no_module_outside_evaluation_reads_labels():
    offenders = []
    for path in list((ROOT / "src/logpulse").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(ALLOWED):
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if FORBIDDEN.search(line):
                offenders.append(f"{rel}:{n}: {line.strip()}")
    assert not offenders, "label access outside evaluation:\n" + "\n".join(offenders)


def test_parsed_parquet_has_no_label_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    run_pipeline(dataset_id="custom_x", raw_path=str(ROOT / "data/raw/bgl/BGL_2k.log"), processed_dir=tmp_path)
    cols = set(pq.read_schema(tmp_path / "parsed.parquet").names)
    assert not cols & {"label", "is_alert"}
