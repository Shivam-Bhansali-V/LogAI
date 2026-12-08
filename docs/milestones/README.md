# LogAI milestones

![LogAI high-level design](../architecture.png)

The brief asks for five capabilities (understand, detect, correlate, predict, recommend) plus mandatory
deliverables, over two days. We report them as four milestones:

| Milestone | Day | Brief capability | Document |
|---|---|---|---|
| M1 Understand any log | 1 | 1. Understand logs | [M1.md](M1.md) |
| M2 Detect and verify anomalies | 1 | 2. Detect anomalies | [M2.md](M2.md) |
| M3 Correlate, Root Cause Analysis (RCA), predict | 2 | 3. Correlate events, 4. Predict failures | [M3.md](M3.md) |
| M4 Advise, verify, deliver | 2 | 5. Recommend actions + mandatory deliverables | [M4.md](M4.md) |

The organisers did not publish separate milestone definitions in this repository, so this mapping follows
the order of the brief's five capabilities and the Day 1 / Day 2 split.

**Critical demo condition**, which applies to every milestone: the reviewer hands over an unseen dataset at
demo time, so the live pipeline works on any log format, offline, with no labels. Labels are read only by
`scripts/evaluate.py` and `src/logpulse/evaluation/`, and `tests/test_no_label_leak.py` enforces this.

## Reproduce everything

```bash
pip install -r requirements.txt
export PYTHONPATH=src                     # PowerShell: $env:PYTHONPATH="src"
python -m pytest -q tests                 # 43 tests (27 fast + 16 LogHub smoke runs)
python scripts/run_pipeline.py --input data/raw/loghub_2k --output output --no-llm
python scripts/evaluate.py --run output/<labelled run>
streamlit run dashboard/app.py
```
