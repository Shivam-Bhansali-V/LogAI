# LogAI — Predictive Incident Intelligence (multi-agent)

LogAI reads application and infrastructure logs it has never seen before, with no labels, and
turns them into an incident report: what went wrong, when, where it started, what is likely to
fail next, and what to do about it.

## Pipeline

1. **Understand** — per-file timestamp sniffing (never invents dates; files without timestamps
   run in *sequence mode*), multi-line records, JSON lines, Drain3 templates with entity-aware
   masking, entities (VM ids, block ids, hardware locations, IPs, hosts) and numeric parameters.
2. **Detect** — the Doctor raises candidates from independent label-free signals (error rate,
   new/rare templates, template mix, abnormal numbers per template, volume). The Skeptic audits
   each one (persistence, agreement, rhythm, routine noise); one extreme signal can confirm.
3. **Correlate** — confirmed anomalies become incidents with a timeline; a "precedes" graph
   between services is learned from the log itself and root causes are ranked on it.
4. **Predict** — precursor templates with lift, significance and lead time, plus a trend band,
   give a High / Medium / Low risk score.
5. **Advise** — playbook actions with cited log ids, an LLM Advisor with read-only tools, and a
   plain-code Verifier that drops any claim it cannot back up. Works fully offline without an LLM.

Labels are read only by `scripts/evaluate.py` (see `docs/CONTRACT.md`).

## Layout

```text
config/            config.yaml, datasets.yaml, dependencies.yaml (playbooks)
docs/CONTRACT.md   the data contract every stage reads and writes
src/logpulse/
  adapters/        bgl, hdfs, openstack, generic (any text / JSONL) + timestamp sniffer
  parsing/         reader, masking, Drain3 miner, semantic merge, EDA
  features/        adaptive time windows
  detection/       Doctor (signals), Skeptic, evidence assembler
  correlation/     Detective (incidents, lift graph RCA), evidence store
  prediction/      Forecaster (risk score, precursors, trend)
  tools/ agents/   Advisor tools and the five agents
  orchestrator/    LangGraph StateGraph
  api/             FastAPI backend
scripts/           headless runner, evaluation
tests/
web/               Next.js console
```

## Quickstart

```bash
pip install -r requirements.txt
set PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"
python -m logpulse.orchestrator.graph --dataset custom --raw-path data/raw/loghub_2k/OpenStack_2k.log
python -m pytest -q tests
uvicorn logpulse.api.server:app --app-dir src --port 8000      # API docs at /docs
```

Set `GROQ_API_KEY` in `.env` to enable the LLM Advisor; without it everything runs rule-based.

## Cyclic, self-correcting orchestration

A second LangGraph orchestrator (`src/logpulse/cyclic/`) runs Sentinel, Investigator, Forecaster
and Skeptic in a loop around a plain-code Router, with a Commander report and a human approval
gate (`interrupt()`). Claims are challenged, revised, reopened, disputed and appealed until nothing
is open; replay reveals new log windows and past forecasts are scored against what happened.
Design, back edges and guardrails: [docs/CYCLIC_ORCHESTRATION.md](docs/CYCLIC_ORCHESTRATION.md).

```bash
python scripts/run_cyclic.py                       # OpenStack abnormal log, Groq LLM
python scripts/run_cyclic.py --no-llm              # offline
python scripts/run_cyclic.py --human interactive   # approve/reject yourself
```
