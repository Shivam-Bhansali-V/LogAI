# Cyclic, self-correcting orchestration (LangGraph)

`src/logpulse/cyclic/` adds a second orchestrator next to the linear one in
`src/logpulse/orchestrator/graph.py`. The linear graph runs each stage once. This one
runs agents in a loop around a plain-code **Router**: every agent step ends back at
the Router, which reads the open items on a shared **case file** and picks who runs
next. Claims are challenged, revised, re-checked, reopened and appealed until nothing
is open. Then the Commander reports and a human approves or rejects.

```text
python scripts/run_cyclic.py                       # OpenStack abnormal log, replay 60/80/100 %, Groq LLM
python scripts/run_cyclic.py --human interactive   # you are the operator at the approval gate
python scripts/run_cyclic.py --no-llm              # fully offline (deterministic fallbacks), ~5 s
```

Outputs go to `output/cyclic/<run_id>/`: `incident_report.md`, `case_file.json` (the whole
case, every claim's history), `summary.json`, `evaluation.json`, `graph.mmd`, plus the usual
ingest artifacts.

## Graph

```mermaid
graph TD
  START([start]) --> ingest
  ingest --> router
  router -.-> sentinel & investigator & forecaster & skeptic & reality & commander & human
  sentinel --> router
  investigator --> router
  forecaster --> router
  skeptic --> router
  reality --> router
  commander --> router
  human --> router
  router -.-> END([end])
```

The human node uses LangGraph `interrupt()` with a `MemorySaver` checkpointer: the run
pauses with the report, and resumes with `Command(resume={"decision": ..., "note": ...})`.

## Agents

| Agent | File | Does | Reuses |
|---|---|---|---|
| Ingest tools | `graph.py:node_ingest` | Drain3 parsing, features, label-free signals; runs once | `agents/ingestion_agent.py`, `detection/signals.py` |
| Router | `router.py` | Plain code. Picks the next agent from open items | — |
| Sentinel (+ Pathologist) | `agents/sentinel.py` | Anomaly claims, rescans, dispute reruns; Pathologist guardrails before a claim leaves | `detection/doctor.py` |
| Investigator (+ Memory Agent) | `agents/investigator.py`, `agents/memory.py` | Root-cause hypothesis on a learned "precedes" graph, testable prediction, arbitration, alternatives | `correlation/detective.py` |
| Forecaster | `agents/forecaster.py` | Per-service risk forecasts, falsification tests, scoring past forecasts, recalibration | — |
| Skeptic | `agents/skeptic.py` | Re-runs every check on every new/revised claim | `detection/skeptic.py` checks |
| Commander | `agents/commander.py` | Appeals, REOPEN review, validated final report | `verify/verifier.py`, playbooks |
| Reality | `graph.py:node_reality` | Replay: reveals the next log window | — |
| Human | `graph.py:node_human` | Approve / reject via `interrupt()` | — |

## Case file and claim lifecycle

`casefile.py` holds claims (`anomaly`, `hypothesis`, `forecast`), requests between agents,
disputes, appeals, guardrail events, self-correction records and the trace. Claim statuses:

```text
new ──► verified ──► reopened ──► revised ──► verified …
 └► challenged ──► revised ──► (Skeptic again)
 └► rejected ──► appealed ──► verified | rejected_final
 awaiting_detail ──► revised      (after a Sentinel rescan)
```

`ALLOWED_TRANSITIONS` is the Router's **decision policy**: `CaseFile.set_status` refuses
anything else and logs a guardrail event either way.

## Router priority

1. stop guards (round limit, time budget) → Commander writes a low-confidence report, then END
2. open requests between agents (FIFO)
3. disputes
4. claims needing the Skeptic (new or revised)
5. challenged claims → their author
6. reopened claims → their author
7. rejected claims not yet considered for appeal → author; open appeals → Commander
8. replay windows left → Reality
9. nothing open → Commander; report ready → human

## Back edges

| # | Back edge | Where |
|---|---|---|
| 1 | Skeptic → author → Skeptic | `skeptic.run` sets `challenged`; `sentinel._revise`, `investigator.revise`, `forecaster._revise` produce a new version; revision cap → `rejected` |
| 2 | Investigator → Sentinel → Investigator | `investigator._after_build` posts `rescan` when the margin is thin; `sentinel._rescan` (20 s sub-windows); `investigator.rebuild` |
| 3 | Investigator → Forecaster | every hypothesis carries a prediction ("if X, Y degrades within N min"); `forecaster.test_prediction` raises or lowers confidence |
| 4 | Sentinel ⇄ Forecaster dispute | `forecaster.detect_disputes`; `sentinel.dispute_rerun` (whole-run baseline), `forecaster.dispute_rerun` (2× lookback), `investigator.arbitrate`; loser goes back to the Skeptic |
| 5 | Commander → any agent | `commander.review`: confidence below threshold, recommendation without evidence, conflicting verified claims → `reopened` (low confidence triggers a 10 s deep rescan) |
| 6 | Author → appeal | rejected claims go back to the author once; appeal only with new records; `commander.decide_appeals` |
| 7 | Human → Commander → agents | `node_human`: rejection reopens the root cause, the service is excluded, `investigator.alternative` proposes another |
| 8 | Reality → Forecaster → Skeptic | `node_reality` advances `visible_until`; `forecaster.score` (Brier), overconfidence → `recalibrate`; new scan; verified hypotheses re-evaluated |

Agents only see records up to `visible_until` (`context.RunContext`), so replay really hides the future.

## Guardrails

| Agent | Guardrail | Code |
|---|---|---|
| Sentinel | Schema validation | `guardrails.schema_validation` (null timestamps, empty content, unknown levels, duplicate ids, adapter rejects) |
| Sentinel | Data integrity | `integrity_snapshot` (SHA-256 of the raw log at ingest) + `verify_integrity` at report time (file unchanged, every cited record matches the original text) |
| Sentinel | PII masking | `mask_pii`, applied to every LLM prompt (emails, IPs, secrets, API keys, OpenStack account ids, card-like numbers) |
| Pathologist | Evidence threshold | `evidence_threshold` (≥ 2 visible evidence records, score ≥ 0.3) |
| Pathologist | Detector agreement | `detector_agreement` (≥ 2 independent detectors or one extreme) |
| Investigator | Evidence requirement | `evidence_requirement` (every cited record exists and is visible) |
| Memory Agent | Historical verification | `historical_verification` (template overlap ≥ 0.35 and the remembered root cause exists in this log) |
| Skeptic | Contradiction check | `skeptic._check_anomaly` (cited records vs window/scope), `_check_hypothesis` (onset order, trouble inside the incident), `_verify_objection` |
| Router | Decision policy | `CaseFile.set_status` + `ALLOWED_TRANSITIONS` |
| Findings | Report validation | `commander.write_report`: the plain-code Verifier checks every number, line id, service and timestamp of the summary |

## Self-correction (closed loop)

Every agent checks its own output before handing it on:

* **LLM text** (`llm.self_correcting_text`, used by the Investigator narrative and Commander summary):
  draft → plain-code Verifier → the exact unsupported claims go back to the model as critique → redraft,
  up to `max_self_corrections`; whatever is still unsupported is removed.
* **Pathologist** (`sentinel._pathologist`): evidence threshold fails → revisit the window for more records → re-check; a score that stays unsupported is capped.
* **Investigator** (`investigator._evidence_loop`): unknown line ids are dropped and replaced from the log, then re-checked.
* **LLM Skeptic**: the LLM may only *propose* typed objections (`onset_order`, `routine_evidence`, …) citing records;
  `skeptic._verify_objection` confirms them in plain code before they can block a claim. Unconfirmed ones are kept as advisory notes.

Every loop is recorded in `case.self_corrections` and summarised in the report.

## LLM

Groq, `GROQ_MODEL` (default `openai/gpt-oss-120b`, `reasoning_effort=low`), key in `.env`
(git-ignored). LLM calls: Investigator narrative and alternative selection, Skeptic critique,
Commander summary. Everything has a deterministic fallback; `--no-llm` runs fully offline.

## Dataset

`openstack_abnormal` (`data/raw/openstack/openstack_abnormal.log`, 18,434 lines) from the
LogHub OpenStack archive (Zenodo record 8196385). `anomaly_labels.txt` lists four VM ids with
injected failures. Only `evaluation/cyclic_eval.py` reads it, after the run (see `docs/CONTRACT.md`).

## Known limits

* The injected OpenStack failures are INFO-level per-VM workflow anomalies. The window-level signals
  this repo uses do not pick them up well; on the abnormal log, no labelled VM is in a verified anomaly
  window yet (`evaluation.json`). The orchestration does surface one labelled VM when it strips the
  routine 10-minute `ip:10.11.10.1` pattern, but that claim is too weak to pass the Skeptic.
  A per-instance sequence detector would be the next step.
* With the LLM on, a run takes about 2–3 minutes (about 20 Groq calls); offline it takes about 5 seconds.
* `MemorySaver` keeps checkpoints in memory only; a persistent checkpointer is needed to resume across processes.

## Additions: agents from the linear pipeline, appeals, accuracy comparison

**Precursor Analyst** (from linear Agent 4). Runs whenever the set of verified anomaly claims changes
(router step 6b). It reuses `prediction.forecaster.find_precursors` on the visible log only:
templates that appear before the case's own verified incidents are tested with a one-sided binomial
test, Bonferroni-corrected (guardrail `precursor_significance`). Significant precursors add a noisy-OR
term to the Forecaster's risk, and a changed set asks the Forecaster to refresh its forecasts.

**Advisor** (from linear Agent 5). Runs after the Commander's report and before the human gate
(router step 8). It writes a plain-language brief (what happened, why it matters, what to do next,
how urgent) from VERIFIED claims only. The plain-code Verifier checks the brief, and unsupported
sentences are removed and re-checked (guardrail `brief_verification`). The human approval card shows
this brief.

**Appeals (back edge 6).** Authors used to pre-screen their own appeals, so the Commander never got
one. Now an author files an appeal whenever it has an argument: unweighed error/warning records in
the claim's window, or a strong signal (score >= 0.8) that passed at least one check. The Commander
judges each appeal (guardrail `appeal_review`):
- Denied if a cited line does not exist.
- Denied if the rejection was for a schedule-driven (periodic) pattern.
- Granted only with new error/warning records on the claim's own scope.

**Accuracy comparison** (`python scripts/compare_openstack.py`, web tab 08). This scores the linear
pipeline and the cyclic runs on the same OpenStack window grid with `evaluation/metrics.score`. It
reports window, incident and VM-level metrics, the any-error baseline and chance, plus label-free
quality measures of the orchestration. Labels are read only there, after the runs.

## Accuracy fix: it was the detector, not the orchestration

OpenStack's 4 labelled VMs fail silently: every one of their 112 records is INFO, and their event
sequence is the most common one in the log. What sets them apart is time: their spawns took 27-51 s
against a normal 20 s. Three defects in `detection/signals.py::param_outlier_signals` hid that:

1. One template mixed two operations. "Took <NUM> seconds to <*> the instance" covers spawn (~20 s)
   and build (~1 s), so the baseline median/MAD was meaningless. Baselines are now per masked
   variant (`clean_content`) when a variant has >= 20 lines.
2. The "> 2 % share means second mode" filter dropped 5 slow spawns out of 197 (2.5 %). It is now
   "rare (<= 3 % of its own variant) AND practically large (a duration >= 1.25x normal)". The second
   condition drops z-inflated trivia (destroy 1.13 s vs 1.01 s).
3. HTTP status codes and versions were z-scored as magnitudes (404 "vs normal 200"). Numbers that
   follow `status:`, `code`, `HTTP/`, `port`, `pid` are categories and are skipped.

The orchestration was doing its job: the Skeptic rejected the periodic `ip:10.11.10.1` latency claims
and weak VM claims in both runs; it just had nothing true to verify. `evaluation/cyclic_eval.py`
also had a blind spot: it counted a VM as flagged only if it appeared on a WARNING/ERROR/rare line,
so a verified `vm:` claim about INFO lines never counted. It now counts the claim's VM scope and
the VMs in its cited evidence.

| detector (138 windows, 7 abnormal) | window P | window R | window F1 |
|---|---|---|---|
| Linear, before | 0.10 | 0.43 | 0.16 |
| Linear, after | 0.21 | 1.00 | 0.34 |
| Cyclic verified, before | 0.06 | 0.14 | 0.09 |
| Cyclic verified (offline), after | 0.29 | 1.00 | 0.45 |

## Precision fix: claim the right thing, and only once it is not routine

After the recall fix, 17 of 24 verified windows were false. Two causes, both fixed with general
rules (no threshold was tuned to the labels):

**Detector (shared by both pipelines)**
- Partial edge windows: the log ends at 21:56:25, so the last minute "dropped" in volume and
  "changed" in message mix. Volume and template-mix skip windows the log does not fully cover.
- Per-variant baselines now actually run in the pipeline (`build_signals` loads `clean_content`), and
  duration/categorical positions are read from the variant's own masked text.
- A duration with an explicit unit ("Took 42.81 seconds") records `span_start`: the slow operation
  began 42.8 s before it was logged.

**Sentinel (author)**
- One episode per abnormal entity (vm:, ip:, ...), dated back to when its slow operation began.
  Pooling entities had fused a VM's 2-minute slow spawn with other VMs, neighbouring message-mix
  wobble and a periodic API blip into 6-8 minute claims. System-only windows form their own claims.
- Two VMs failing in the same minute are two claims (overlap skip is per scope); an entity's
  "persistence" widening grows only with its own signal.

**Skeptic (verifier)**
- `routine_drivers`: a system-wide claim made only of message-mix / rare-template signals is rejected
  when every message type behind it is routine: steady background (in >= 90 % of windows) or a
  recurring isolated line (seen before, <= 2 per window, never ERROR). The power-state sync warning
  every ~10-40 min and the hourly usage audit were being verified as incidents.
- `agreement` counts independent signals: a mix shift driven by the very rare line the rare-template
  detector already counted is one piece of evidence, not two.
- Retroactive periodicity (new back edge): a schedule is only visible after it repeats. When a verified
  claim's (scope, signal) turns out to be periodic, the Skeptic reopens it once with a periodicity
  challenge (`retro_periodicity` guardrail). This removed the 20:16 / 20:47 API blips that were
  verified before their 31-minute cadence was visible.
- Commander denies an appeal whose only "new" warnings are the routine lines the Skeptic weighed.

| detector | window P | window R | window F1 | incident alarm P |
|---|---|---|---|---|
| Linear confirmed (shares the detector fixes) | 0.44 | 1.00 | 0.61 | 0.40 |
| Cyclic raised by Sentinel | 0.33 | 1.00 | 0.50 | 0.29 |
| Cyclic verified by Skeptic | 0.78 | 1.00 | 0.875 | 1.00 |

The 2 remaining "false" windows are VM d7d68893 at 21:44-21:45: its spawn took 27.6 s vs 20.6 s
(z 10), in the middle of the 21:42-21:47 incident. It is a real slowdown that the labels do not
list; raising the 1.25x rule to remove it would be fitting the labels. VM-level: 5 flagged, 4 of
them labelled (precision 0.8, recall 1.0).

## Human gate: "Leave it to Commander"

`human="commander"` (UI: HUMAN GATE -> Leave it to Commander; CLI `--human commander`) lets the
Commander decide at the gate with a fixed plain-code policy (`commander.gate_decision`, no LLM):
approve when confidence >= threshold, the cited evidence passes the integrity check, and neither
the report nor the Advisor brief has unsupported claims. Otherwise it rejects once (the same back
edge a human rejection fires, so the Investigator must propose an alternative) and then accepts
the best available answer, listing its caveats. Each entry in `human_decisions` records `by`
(operator or commander), shown in the UI and given to the Advisor.
