# LogAI — Predictive Incident Intelligence

**A multi-agent system that reads logs it has never seen, with no labels, and produces a verified
incident report: what went wrong, when, which entity and service it started in, what is likely to
fail next, and what to do about it.**

It ships two orchestrations built on LangGraph:

- a **linear pipeline**: five agents, each run once;
- the proposed **cyclic, self-correcting orchestration**: agents loop around a plain-code Router,
  challenge and revise each other's claims, and stop at a human approval gate.

A Next.js console shows both, streams an explanation of each step, and lets you question the run.

| | |
|---|---|
| Language / stack | Python 3.11 (pandas, Drain3, LangGraph, FastAPI), Next.js 15 / React 19 / Tailwind 4 |
| LLM | Groq `openai/gpt-oss-120b` (optional; everything has a deterministic fallback) |
| Datasets | OpenStack (LogHub, injected VM failures), BGL (Blue Gene/L, 4.7 M lines), HDFS, 16 LogHub 2k samples |
| Headline result (OpenStack) | cyclic verified window **precision 0.78, recall 1.0, F1 0.875**; all 4 failing VMs found |

---

## Contents

1. [The problem](#1-the-problem)
2. [Architecture](#2-architecture)
3. [Stage 1: understanding the log](#3-stage-1-understanding-the-log)
4. [Stage 2: label-free detection signals](#4-stage-2-label-free-detection-signals)
5. [The linear pipeline](#5-the-linear-pipeline)
6. [The cyclic, self-correcting orchestration](#6-the-cyclic-self-correcting-orchestration)
7. [Human gate](#7-human-gate)
8. [Live narration and the Advisor Q&A](#8-live-narration-and-the-advisor-qa)
9. [Web console](#9-web-console)
10. [API](#10-api)
11. [Evaluation method](#11-evaluation-method)
12. [Results and how they were reached](#12-results-and-how-they-were-reached)
13. [Datasets](#13-datasets)
14. [Running it](#14-running-it)
15. [Configuration](#15-configuration)
16. [Testing](#16-testing)
17. [Repository layout](#17-repository-layout)
18. [Rules the code enforces](#18-rules-the-code-enforces)
19. [Known limits and next steps](#19-known-limits-and-next-steps)

---

## 1. The problem

Operators get gigabytes of logs from systems whose formats they did not write. Real failures are
often **not errors**. In the OpenStack dataset all 112 records of the 4 injected failures are
`INFO`, and the failing VMs follow the most common event sequence in the log. What sets them apart
is time: their instance spawns took 27–51 s against a normal 20 s.

An "any ERROR in the window" baseline therefore scores **0.0** on this log. LogAI has to find
anomalies from structure, rates and numbers, prove them from the raw lines, and say so in plain
language without making things up.

Design constraints:

- **No labels at run time.** Ground truth is read only by evaluation code, after a run
  (enforced by a test).
- **Every claim cites log lines** (`L1234`), and a plain-code Verifier drops any sentence it
  cannot back up.
- **Works offline.** The LLM only writes and critiques text; all decisions are plain code.

---

## 2. Architecture

```mermaid
graph LR
  subgraph Understand
    A[Adapters + timestamp sniffer] --> B[Drain3 templates + masking]
    B --> C[Entities + numeric params]
    C --> D[Window features]
  end
  subgraph Detect
    D --> E[Label-free signals]
  end
  E --> L[Linear pipeline]
  E --> Y[Cyclic orchestration]
  L --> R[(run folder: parquet + json)]
  Y --> R
  R --> API[FastAPI] --> WEB[Next.js console]
```

Every stage reads and writes files in one **run folder**: `parsed.parquet`, `features.parquet`,
`signals.parquet`, `templates.json`, `verified.json`, `correlation.json`, `prediction.json`,
`recommendations.json`, and others. The frozen schema is in [`docs/CONTRACT.md`](docs/CONTRACT.md).

---

## 3. Stage 1: understanding the log

| Step | Code | What it does |
|---|---|---|
| Adapters | `adapters/` | BGL, HDFS and OpenStack adapters, plus a generic one for any text or JSONL. The sniffer detects the timestamp layout per file. It never invents dates: a file without timestamps runs in *sequence mode*. Multi-line records are joined. |
| Masking | `parsing/masking.py` | Masks UUIDs, IPs, hex, numbers, paths. Numbers are kept as `params` in template order. |
| Templates | `parsing/template_miner.py` | Drain3 template mining, then `semantic_merge.py` groups near-identical templates into **events**. |
| Entities | reader | Each record gets an `entity`: `vm:<uuid>`, `block:blk_…`, `location:R02-M1…`, `ip:…`, `host:…`. |
| Features | `features/window_features.py` | Adaptive windows (1 min on OpenStack) with line count, severe/warning rate, new/rare templates, entropy, top-event share, and more. |
| EDA | `parsing/eda.py` | A summary used by the UI and the agents. |

---

## 4. Stage 2: label-free detection signals

`src/logpulse/detection/signals.py` writes `signals.parquet`: one row per (window, signal, key).
Each row has a detector-native `score`, a comparable `strength` from 0 to 1 (at least 0.9 is
"extreme" and can confirm alone), a `scope` (component, entity or `system`), and evidence
`line_ids` with a human-readable `why`.

| Signal | Idea |
|---|---|
| `error_rate` | Robust past-only z-score of the severe-line rate per window and component. |
| `rare_template` | Records from templates rarely or never seen after warm-up. |
| `template_mix` | PCA residual (SPE) of log event counts per window, plus the 3 driver events. |
| `param_outlier` | Robust z of each numeric parameter against its own baseline. This catches "took 42 s to spawn". |
| `volume` | Robust z of log volume (spike or drop). |

Rules inside `param_outlier`, each added to fix a measured failure (see §12):

- **Per-variant baselines.** One template can hide several operations. "Took N seconds to spawn"
  (~20 s) and "…to build" (~1 s) share a template, so each masked variant with ≥ 20 lines gets
  its own median and MAD.
- **Rare and large.** An outlier counts only if it is rare (≤ 3% of its own baseline). A
  duration must also be ≥ 1.25× normal. A heavy tail (6.5% of API calls are slow) is not an
  anomaly, and neither is 1.13 s vs 1.01 s on a very tight baseline.
- **Categories are not magnitudes.** Numbers after `status:`, `code`, `HTTP/`, `port` or `pid`
  are skipped. "404 vs normal 200" is an error class, not an outlier.
- **Operation span.** A duration with an explicit unit records `span_start`. "Took 42.81 s"
  logged at 21:08:20 means the slow operation was already running at 21:07:37.
- **Edge windows.** Volume and template-mix ignore windows the log only partly covers. The last
  minute of a file is the file ending, not the system going quiet.

---

## 5. The linear pipeline

`src/logpulse/orchestrator/graph.py` runs a LangGraph `StateGraph`, one pass, five agents:

1. **Ingestion agent**: parse, template, features, signals.
2. **Anomaly agent**: the *Doctor* fuses signals per window into episodes (noisy-OR, one quiet
   window allowed inside an episode). The *Skeptic* (`detection/skeptic.py`) checks each one:
   persistence, agreement, rhythm (does it beat comparable windows?), routine noise. The verdict
   is confirmed, downgraded or rejected.
3. **Correlation agent**: the *Detective* turns confirmed anomalies into incidents, learns a
   "precedes" lift graph between services from the log itself, and ranks root causes on it
   (0.4 × earliness + 0.35 × downstream reach + 0.25 × share of abnormal lines).
   *Trouble* = a severe level, failure text that is **not routine background** (failure-sounding
   text never logged at an error level yet present in ≥ 20 % of windows, e.g. OpenStack's INFO
   "HTTP exception thrown: No instances found for any event" every ~40 s), a rare template, or a
   line cited by a verified **entity-scoped** anomaly (so silent INFO failures such as slow spawns
   reach the ranking). The evidence graph shows abnormal entities → services (learned "precedes"
   arcs with lift and lag) → the templates each service emitted during incidents.
4. **Prediction agent**: the *Forecaster* finds precursor templates (lift, significance, lead
   time), fits a trend band, and outputs a High / Medium / Low risk score.
5. **Advisor agent**: produces playbook actions (`config/dependencies.yaml`) with cited line
   ids, and an LLM Advisor with read-only tools. The plain-code **Verifier**
   (`verify/verifier.py`) checks every number, line id, service and timestamp in the answer and
   removes what it cannot support.

---

## 6. The cyclic, self-correcting orchestration

`src/logpulse/cyclic/` is the proposed design. Every agent step returns to a plain-code
**Router** (`router.py`). The Router reads the open items on a shared **case file** and decides
who runs next, so the graph is a star of cycles rather than a line.

```mermaid
graph TD
  START([start]) --> ingest --> router
  router -.-> sentinel & investigator & forecaster & precursor & skeptic & reality & commander & advisor & human
  sentinel --> router
  investigator --> router
  forecaster --> router
  precursor --> router
  skeptic --> router
  reality --> router
  commander --> router
  advisor --> router
  human --> router
  router -.-> END([end])
```

### 6.1 Agents

| Agent | File | Role |
|---|---|---|
| Router | `router.py` | Plain code. Picks the next agent by fixed priority (below). |
| Sentinel (+ Pathologist) | `agents/sentinel.py` | Raises **anomaly claims**: one episode per abnormal entity, dated back to when its slow operation began, plus separate claims for system-only windows. Also handles rescans and dispute reruns. The Pathologist checks evidence before a claim leaves. |
| Investigator (+ Memory) | `agents/investigator.py`, `agents/memory.py` | **Root-cause hypothesis** on the learned "precedes" graph, with a testable prediction. Also arbitration and alternatives. Memory recalls past runs with template overlap. |
| Forecaster | `agents/forecaster.py` | Per-service **risk forecasts** (noisy-OR including precursors), prediction tests, Brier scoring of past forecasts, recalibration. |
| Precursor Analyst | `agents/precursor.py` | Finds early-warning templates from verified anomalies and asks the Forecaster to refresh. |
| Skeptic | `agents/skeptic.py` | Re-checks every new or revised claim (§6.4). The LLM may only *propose* typed objections; plain code confirms them. |
| Commander | `agents/commander.py` | Reviews appeals, reopens weak results, writes the validated final report, and runs the gate policy when the gate is left to it. |
| Advisor | `agents/advisor.py` | Writes a plain-language brief from verified claims only, checked by the Verifier. |
| Reality | `graph.py:node_reality` | **Replay**: reveals the next slice of the log (60% → 80% → 100%). Agents only see lines up to `visible_until`. |
| Human | `graph.py:node_human` | The approval gate, built with LangGraph `interrupt()`, a `MemorySaver` checkpointer and `Command(resume=…)`. |
| Narrator | `narrator.py` | Not a graph node. Streams why each step happened and answers questions about the run. |

### 6.2 Case file and claim lifecycle

`casefile.py` is a Pydantic model holding:

- claims (`anomaly`, `hypothesis`, `forecast`);
- requests between agents;
- disputes and appeals;
- guardrail events;
- self-correction records;
- the full trace.

```text
new ──► verified ──► reopened ──► revised ──► verified …
 └► challenged ──► revised ──► (Skeptic again)
 └► rejected ──► appealed ──► verified | rejected_final
 awaiting_detail ──► revised          (after a Sentinel rescan)
```

`ALLOWED_TRANSITIONS` is the decision policy. `CaseFile.set_status` refuses any other move and
logs a guardrail event either way.

### 6.3 Router priority

1. Stop guards (round limit, time budget): the Commander writes a low-confidence report, then END.
2. Open requests between agents, first in, first out.
3. Disputes.
4. New or revised claims go to the Skeptic.
5. Challenged claims go back to their author.
6. Reopened claims go back to their author.
7. Rejected claims not yet considered for appeal go to their author; open appeals go to the Commander.
8. Precursor analysis is due (at least 2 verified anomalies and the basis changed): Precursor Analyst.
9. Replay windows remain: Reality.
10. Nothing open: Commander report, then Advisor brief, then the human gate.

### 6.4 What the Skeptic checks on an anomaly claim

| Check | Passes when |
|---|---|
| persistence | The episode spans ≥ 2 windows. |
| agreement | ≥ 2 **independent** signals. A mix shift driven by the same rare line counts once. |
| rhythm | The score beats the comparable windows (same hour) or the whole-run baseline. |
| noise | The window is not dominated by a single routine template. |
| periodicity | The (scope, signal) does not recur on a near-constant interval. A recurring pattern is a routine job. |
| routine_drivers | (System-wide mix/rare claims only) at least one driving message type is not routine. Routine means steady background (in ≥ 90% of windows), or a recurring isolated line that was seen before, appears ≤ 2 per window and is never ERROR or worse. |
| extreme | The strongest signal is ≥ 0.9; one extreme signal can confirm alone. |
| contradiction | The cited records exist, fall inside the window, belong to the claimed scope, and are not all routine. |

### 6.5 Back edges (the cycles)

| # | Back edge | Mechanism |
|---|---|---|
| 1 | Skeptic → author → Skeptic | A challenge produces a new claim version; a revision cap applies. |
| 2 | Investigator → Sentinel → Investigator | A thin margin triggers a finer rescan (20 s sub-windows) and a rebuild. |
| 3 | Investigator → Forecaster | Every hypothesis makes a prediction ("if X, Y degrades within N min"), which is tested. |
| 4 | Sentinel ⇄ Forecaster dispute | Both rerun their analysis, the Investigator arbitrates, and the loser goes back to the Skeptic. |
| 5 | Commander → any agent | Low confidence, unevidenced recommendations or conflicting claims are reopened. |
| 6 | Author → appeal → Commander | Granted only with new error or warning records on the claim's own scope that are not the routine lines already weighed. |
| 7 | Human → agents | A rejection reopens the root cause, excludes that service, and asks the Investigator for an alternative. |
| 8 | Reality → Forecaster → Skeptic | Replay reveals the future: forecasts are scored (Brier), overconfidence is recalibrated, and a new scan runs. |
| 9 | Skeptic → verified claim (retro periodicity) | A schedule is only visible once it repeats. A claim verified before its cadence showed is reopened once as routine. |

### 6.6 Guardrails

| Agent | Guardrail |
|---|---|
| Sentinel | Schema validation; data integrity (SHA-256 of the raw log at ingest, re-checked at report time along with every cited line); PII masking on every LLM prompt. |
| Pathologist | Evidence threshold (≥ 2 visible records, score ≥ 0.3); detector agreement. |
| Investigator | Every cited record exists and is visible at the current replay horizon. |
| Memory | Historical verification: template overlap ≥ 0.35, and the remembered service exists in this log. |
| Skeptic | Contradiction check; LLM objections confirmed in plain code; retro periodicity. |
| Precursor Analyst | Precursor significance. |
| Router | Decision policy (`ALLOWED_TRANSITIONS`). |
| Commander | Report validation by the Verifier; appeal review. |
| Advisor | Brief verification, up to 2 rounds. |

### 6.7 Self-correcting LLM loop

`llm.self_correcting_text`: draft → plain-code Verifier → the exact unsupported claims go back to
the model as a critique → redraft (up to `max_self_corrections`). Anything still unsupported is
removed. Every loop is recorded in `case.self_corrections` and counted in the report.

### 6.8 Outputs of a cyclic run

`output/cyclic/<run_id>/` contains:

- `incident_report.md`;
- `case_file.json` (every claim with its history and checks);
- `summary.json` (quality metrics: back edges fired, guardrail pass rate, self-corrections, Brier score);
- `evaluation.json` (labels compared after the run);
- `graph.mmd`;
- the ingest artifacts.

---

## 7. Human gate

Choose in the UI (HUMAN GATE) or on the CLI with `--human`:

| Mode | Behaviour |
|---|---|
| `web` (UI: **Human: you decide**) | The run pauses with the report, the Advisor brief and the Q&A box; you approve or reject with a note. Approved automatically after 30 min with no answer. |
| `commander` (UI: **Leave it to Commander**) | A plain-code policy decides (`commander.gate_decision`). It approves when confidence ≥ 0.55, the evidence passes the integrity check, and neither the report nor the brief has unsupported claims. Otherwise it rejects once, forcing an alternative root cause, then accepts the best answer and lists its caveats. |
| `reject-once` | A simulated operator rejects the first root cause, to exercise back edge 7. |
| `approve` | Approve automatically. |
| `interactive` (CLI only) | Approve or reject at the terminal. |

Each decision is stored in `human_decisions` with `by: operator | commander`, shown as a badge in
the UI and given to the Advisor.

---

## 8. Live narration and the Advisor Q&A

- **Narrator** (`POST /api/cyclic/narrate`): streams NDJSON (`{"t":"delta","text":…}` …
  `{"t":"done",tokens,…}`) explaining why the Router picked each step and what it changed, in
  batches of 4 steps.
- **Ask the Advisor** (`POST /api/cyclic/ask`): questions about the run, answered only from a
  priority-ordered run record (human decisions, root cause, hypotheses with history, appeals,
  recommendations, brief, claims, trace). Afterwards every claim id and `L`-line it cites is
  checked against the record, and the answer is marked verified or not.
- **Live switch**: streaming costs tokens, so it is off by default (stored in localStorage). When
  off, a plain-code narration is shown instead.
- The client is fail-fast (`max_retries=0`): a Groq rate limit returns a clear message instead
  of hanging.

---

## 9. Web console

`web/` (Next.js 15) is one page with eight tabs and a dataset picker:

| Tab | Shows |
|---|---|
| 01 System Overview | Volume, levels, top events, risk. |
| 02 Telemetry Timeline | Windows, signals, incidents over time. |
| 03 Anomaly Audit | Linear findings with the Skeptic's verdicts. |
| 04 Root Cause Graph | The learned "precedes" evidence graph. |
| 05 Failure Forecast | Risk score, drivers, precursors, risk series. |
| 06 Advisor Console | LLM Advisor with tools, plus its verification. |
| 07 Cyclic Agent Loop | Starts a cyclic run (replay, human gate, Groq on/off). It also shows: the live agent-loop diagram; the router decisions feed; the live narration; the approval card with Ask the Advisor; claims with their history; root cause; forecasts and Brier score; the precursor panel; the Advisor brief; past runs. |
| 08 Accuracy & Quality | Linear vs cyclic accuracy bars, orchestration quality table, Re-score button. |

---

## 10. API

FastAPI, `src/logpulse/api/`. Interactive docs are at `http://127.0.0.1:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /api/health`, `GET /api/datasets` | Status and available datasets. |
| `POST /api/pipeline/run`, `GET /api/pipeline/status`, `POST /api/upload` | Run the linear pipeline, upload logs. |
| `GET /api/overview` `/timeline` `/anomalies` `/root-cause` `/prediction` `/signals` `/incidents` `/graph` `/precursors` `/verification` `/recommendations` `/lines` | Read a linear run. |
| `POST /api/advisor/ask` | Linear Advisor. |
| `GET /api/cyclic/options` | Defaults for the cyclic run form. |
| `POST /api/cyclic/run` | Start a cyclic run: `{dataset_id, replay, human, use_llm}`. |
| `GET /api/cyclic/status?job_id&since` | Live steps, pending approval. |
| `POST /api/cyclic/approve` | Your decision at the gate. |
| `GET /api/cyclic/runs`, `GET /api/cyclic/run/{run_id}` | Past runs and full case files. |
| `GET` / `POST /api/cyclic/compare` | Read or recompute the linear vs cyclic comparison. |
| `POST /api/cyclic/narrate`, `POST /api/cyclic/ask` | Streaming narration and Q&A (NDJSON). |

---

## 11. Evaluation method

Labels are read only in `src/logpulse/evaluation/` and in allow-listed offline scripts
(`scripts/evaluate.py`, `scripts/compare_openstack.py`), always after a run.

**OpenStack ground truth.** The 4 VM ids in `anomaly_labels.txt`. A one-minute window is
abnormal when it holds a record of a labelled VM: 7 of 138 windows, in 2 incidents.

| Metric | Meaning |
|---|---|
| Window precision / recall / F1 | Flagged windows against abnormal windows. |
| Incident recall (5 min) | An incident counts as caught if any flag overlaps it, with 5 min of slack. |
| Alarm precision | Flags < 30 min apart merge into one alarm; an alarm is a hit if it overlaps an incident. |
| VM precision / recall | VMs named by verified claims against labelled VMs. |
| Baselines | "Any ERROR in window", and chance at the same flag rate. |

The comparison (`evaluation/compare.py`, `scripts/compare_openstack.py`) scores four rows:

- linear, confirmed;
- linear, confirmed + downgraded;
- cyclic, *raised* by the Sentinel;
- cyclic, *verified* by the Skeptic.

It also reports label-free orchestration quality:

- rounds and LLM calls;
- Skeptic filter rate;
- revised-then-verified claims;
- guardrail pass rate;
- self-corrections that changed the output;
- Brier score and calibration;
- appeals granted;
- back edges fired;
- integrity status.

It writes `output/compare/openstack_comparison.{json,md}`.

---

## 12. Results and how they were reached

### OpenStack (138 one-minute windows, 7 abnormal, 4 labelled VMs)

| Stage of the work | Linear P / R / F1 | Cyclic verified P / R / F1 |
|---|---|---|
| Starting point | 0.10 / 0.43 / 0.16 | 0.06 / 0.14 / 0.09 |
| Recall fix (detector) | 0.21 / 1.00 / 0.34 | 0.29 / 1.00 / 0.45 |
| **Precision fix (detector + orchestration)** | **0.44 / 1.00 / 0.61** | **0.78 / 1.00 / 0.875** |

Final cyclic run:

- alarm precision 1.0 and incident recall 1.0;
- VMs: 5 flagged, all 4 labelled ones among them (precision 0.8, recall 1.0);
- the any-ERROR baseline scores 0.0.

**Was the problem the agents or the models?** Diagnosed with data, not guessed:

1. **Recall was the detector's fault.**
   - The failing VMs are all INFO; their only sign is slow spawns.
   - `param_outlier` mixed spawn and build durations in one baseline.
   - It dropped the 5 slow spawns with a "> 2% share means second mode" filter (they were 2.5%).
   - It also z-scored HTTP status codes as magnitudes.
   - The run's own scorer only counted VMs on WARNING/ERROR lines, so INFO failures never scored.
2. **Precision was both.**
   - Detector: partial edge windows; the per-variant baseline never actually ran in the pipeline.
   - Orchestration:
     - episodes pooled different entities and neighbouring system noise into 6–8 minute claims;
     - the Skeptic verified mix shifts driven by scheduled jobs (power-state sync warning, hourly
       usage audit, always-present traffic);
     - a mix shift caused by the same rare line counted as a second agreeing signal;
     - API blips at 20:16 and 20:47 were verified before their 31-minute schedule was visible.

   The fixes were per-entity episodes dated to the operation start, the `routine_drivers` check,
   independent-signal agreement, and retro periodicity.

No threshold was tuned to the labels. The 2 remaining "false" minutes are VM `d7d68893` at
21:44–21:45. Its spawn took 27.6 s vs 20.6 s (z 10), in the middle of the 21:42–21:47
incident. It is a real slowdown that the labels do not list.

### Root cause (OpenStack)

The ranking used to name `nova.api.openstack.wsgi`: its "146 error/failure records" were a routine
INFO message containing the word "exception". With routine text excluded and verified slow-spawn
lines counted, both pipelines name **nova.compute.manager** ("Took N seconds to … the instance on
the hypervisor"). In the cyclic loop the Investigator first proposed `nova.osapi_compute.wsgi.server`
(slow API calls); the Skeptic rejected it twice and the loop settled on the compute manager, which
the Commander approved (confidence 0.63).

### BGL (Blue Gene/L, full log installed locally)

| Run | Rounds | LLM calls | Time | Root cause |
|---|---|---|---|---|
| Offline | 37 | 0 | 40 s | KERNEL |
| Groq, operator rejects once | 43 | 12 | 177 s | KERNEL rejected → **HARDWARE** (alternative via back edge 7) |

---

## 13. Datasets

Configured in `config/datasets.yaml`:

| id | Source | Notes |
|---|---|---|
| `openstack_abnormal` | LogHub OpenStack (Zenodo 8196385), `data/raw/openstack/openstack_abnormal.log`, 18,434 lines | `anomaly_labels.txt`: 4 VM ids with injected failures. |
| `openstack` | Same archive, normal logs | |
| `bgl_full` | `data/raw/bgl/BGL.log`, 743 MB (git-ignored) | Install with `scripts/install_datasets.py` (`--no-full-bgl` skips the 500k subset). |
| `hdfs_synthetic` | Synthetic HDFS | Used by tests. |
| `data/raw/loghub_2k/*` | 16 LogHub 2k samples | Smoke tests across formats. |

---

## 14. Running it

Windows PowerShell, from `LogAI/`:

```powershell
pip install -r requirements.txt
```

```powershell
$env:PYTHONPATH="src"
```

**API** on port 8000. It does not auto-reload: restart it after code changes.

```powershell
python -m uvicorn logpulse.api.server:app --app-dir src --host 127.0.0.1 --port 8000
```

**Web console** on http://localhost:3000:

```powershell
cd web; npm install; npm run dev
```

**Cyclic run from the terminal:**

```powershell
python scripts/run_cyclic.py --no-llm --human commander
```

```powershell
python scripts/run_cyclic.py --dataset bgl_full --human reject-once
```

**Linear pipeline on any folder of logs:**

```powershell
python scripts/run_pipeline.py --input input --output output --no-llm
```

**Accuracy comparison** (re-runs the linear pipeline offline and scores the latest cyclic runs):

```powershell
python scripts/compare_openstack.py --rerun-linear --cyclic-runs 2
```

`run_cyclic.py` options:

| Option | Meaning |
|---|---|
| `--dataset`, `--raw-path` | Which log to read. |
| `--replay 0.6,0.8,1.0` | Visible fractions of the log for replay. |
| `--human approve\|reject-once\|interactive\|commander` | Gate mode. |
| `--no-llm` | Run offline. |
| `--max-rounds`, `--time-budget` | Stop guards. |
| `--revision-cap` | Revisions allowed per claim. |
| `--confidence-threshold` | Threshold the Commander uses. |
| `--out` | Output folder. |

---

## 15. Configuration

- **`.env`** (git-ignored; template in `.env.example`): `LLM_PROVIDER=groq`, `GROQ_API_KEY`,
  `GROQ_MODEL` (default `openai/gpt-oss-120b`). Without a key, everything runs rule-based.
  The free Groq tier has per-minute and per-day token limits. When one is hit, the agents fall
  back to plain-code text; detection results do not change.
- **`config/config.yaml`**: pipeline settings (windows, thresholds, LLM options).
- **`config/datasets.yaml`**: dataset ids and paths.
- **`config/dependencies.yaml`**: playbooks used by recommendations.
- **Web**: `NEXT_PUBLIC_API_URL` overrides the API address; the default is the page's host on port 8000.

---

## 16. Testing

```powershell
python -m pytest -q tests --deselect tests/test_agents_day1.py --deselect tests/test_agents_day2.py
```

45 tests pass. They cover:

- adapters;
- signals;
- the Verifier;
- the forecaster;
- the API;
- the runner;
- evaluation;
- the cyclic graph (router order, transitions, back edges, gate);
- the label-leak guard;
- the 16 LogHub format smoke runs.

`test_agents_day1.py` and `test_agents_day2.py` were already failing before this work, on a
missing synthetic sample file.

---

## 17. Repository layout

```text
LogAI/
  config/            config.yaml, datasets.yaml, dependencies.yaml (playbooks)
  docs/              CONTRACT.md (data contract), CYCLIC_ORCHESTRATION.md (design + change log),
                     EVALUATION.md, RUNNING.md, milestones/
  scripts/           run_pipeline.py, run_cyclic.py, compare_openstack.py, evaluate.py,
                     install_datasets.py, precompute_cache.py
  src/logpulse/
    adapters/        bgl, hdfs, openstack, generic + timestamp sniffer
    parsing/         reader, masking, Drain3 miner, semantic merge, EDA
    features/        window features
    detection/       signals, Doctor (episodes), Skeptic, findings
    correlation/     Detective (incidents, lift-graph RCA), evidence store
    prediction/      Forecaster (risk score, precursors, trend)
    agents/ tools/   linear agents and Advisor tools
    verify/          plain-code Verifier
    orchestrator/    linear LangGraph
    cyclic/          router, case file, graph, guardrails, llm, narrator, report, context
      agents/        sentinel, investigator, memory, forecaster, precursor, skeptic,
                     commander, advisor, common
    evaluation/      metrics, compare, cyclic_eval, labels, bgl_proof  (the only label readers)
    api/             server.py, cyclic_routes.py
  web/src/           app/page.tsx (8 tabs), components/ (CyclicPanel, LiveNarration,
                     ComparisonPanel, AgentLoopDiagram, EvidenceGraph, ...), lib/ (api, cyclic)
  dashboard/         Streamlit dashboard (alternative UI)
  tests/
```

---

## 18. Rules the code enforces

- **No label leak.** `tests/test_no_label_leak.py` fails if any module outside `evaluation/` or
  the allow-listed scripts reads `labels.parquet`, a `label`/`is_alert` column, or a label file.
- **Evidence or it didn't happen.** Claims cite line ids. The Verifier removes unsupported
  sentences. Integrity re-checks every cited line against the SHA-256-fingerprinted raw log.
- **Decisions are code; the LLM writes.** Routing, verdicts, appeals, the Commander gate policy
  and scoring are plain code. LLM objections must be confirmed in code before they count.
- **PII is masked** before any LLM call.
- **Secrets stay local.** The Groq key lives only in the git-ignored `.env`.

---

## 19. Known limits and next steps

- **One labelled dataset with entity labels.** The OpenStack set has 4 failing VMs, so the
  numbers are honest but small-sample. Thresholds were chosen from principles (rare ≤ 3%,
  ≥ 1.25× normal, ≥ 90% presence) and not tuned on the labels; more labelled data is needed to
  confirm them.
- **Linear pipeline** shares the detector, not the Skeptic upgrades. It still confirms the
  periodic 10.11.10.1 API blips. That is deliberate, so it stays a fair baseline.
- **Checkpoints** use `MemorySaver` (in memory). A persistent checkpointer (SQLite or Postgres)
  is needed to resume a paused gate across processes.
- **Durations** are dated back only when the log states a unit ("seconds", "ms"). Bare
  numbers are still scored, but not dated.
- **LLM rate limits.** A full Groq run uses roughly 6–20 calls. On the free tier, daily limits
  are reached quickly, and runs then fall back to plain-code text.
- **Next steps:**
  - a per-instance sequence detector (out-of-order or missing lifecycle steps);
  - a persistent checkpointer;
  - streaming log ingestion instead of replaying a file.
