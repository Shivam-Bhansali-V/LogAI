# Running LogAI

## Locally (Python 3.10/3.11)

```bash
pip install -r requirements.txt
export PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"
python scripts/run_pipeline.py --input input --output output --no-llm [--max-lines 150000]
python scripts/evaluate.py --run output/<run>          # offline scoring, labelled datasets only
streamlit run dashboard/app.py                          # dashboard on :8501
uvicorn logpulse.api.server:app --app-dir src --port 8000   # API on :8000/docs
python -m pytest -q tests -m "not slow"                 # fast tests; drop -m for the 16 LogHub smoke runs
```

Put any log files (or one folder per multi-file log) in `input/`. Each becomes `output/<name>/`
plus a line in `output/index.json`. Keep runs to about 150k lines on an 8 GB machine.

Set `GROQ_API_KEY` and `LLM_PROVIDER=groq` to turn on the LLM Advisor; everything else works without it.
