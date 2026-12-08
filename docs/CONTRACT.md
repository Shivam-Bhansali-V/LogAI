# LogAI data contract (frozen 2026-12-08)

Every pipeline stage reads and writes files in one **run folder**. Both laptops build against
this file. Changing a field name or meaning needs a commit to this file first, announced to the
other side.

- Default run folder: `data/processed/` (or `data/cache/<dataset_id>/` for cached datasets).
- Headless/Docker runs: `output/<run_name>/`, chosen with
  `run_pipeline(dataset_id, raw_path, processed_dir="output/<run_name>")` in
  `src/logpulse/orchestrator/graph.py`, or `load_config(..., processed_dir=...)`.
- Window size for a run is in `run_meta.json["window_minutes"]`. Read it with
  `logpulse.runmeta.window_minutes(cfg)`, never from config.

## The one hard rule: labels

Ground truth lives only in `labels.parquet` (and the raw label files next to datasets:
`data/raw/openstack/anomaly_labels.txt`, HDFS `anomaly_label.csv`).
**Only `scripts/evaluate.py` (and `src/logpulse/evaluation/`) may read them.** No other module may
read `labels.parquet`, a `label`/`is_alert` column, or a label file. `tests/test_no_label_leak.py`
enforces this.

## Files in a run folder

| File | Written by | Shape |
|---|---|---|
| `run_meta.json` | reader, features | `{source, adapter, files: {name: {layout, hit_rate, year_assumed}}, time_mode: "timestamps"\|"sequence", year_assumed: bool, window_minutes: int, n_windows: int}` |
| `parsed.parquet` | reader, template miner, merge | one row per record (multi-line records joined with `\n`). Columns: `line_id` int (1..N, stable, cited as evidence `L<id>`), `timestamp` datetime64, `node`, `rack`, `midplane`, `component` str, `level` str (`DEBUG/INFO/WARNING/ERROR/SEVERE/FATAL`), `trace_id`, `error_code`, `content` str, `source_file`, `clean_content` (masked text), `params` str (`"v1\|v2"` numbers in template order), `entity` str (`vm:<uuid>`, `block:blk_..`, `location:R02-M1..`, `ip:..`, `host:..` or `""`), `template_id` int, `event_id` int |
| `labels.parquet` | reader | `line_id, timestamp, label, is_alert, entity, trace_id`. **Evaluation only.** |
| `templates.json` | template miner, merge | `{total_lines, total_templates, templates: [{template_id, template, line_count, unique_messages, example}], events: [{event_id, representative, line_count, n_templates, severe_share, member_template_ids}]}` |
| `eda_summary.json` | EDA | `{dataset_id, total_lines, first_timestamp, last_timestamp, span_hours, n_nodes, n_components, n_templates, n_events, level_counts, component_counts, top_events, top_severe_events}` |
| `features.parquet` | features | one row per window: `window` datetime + `n_lines, n_severe, severe_rate, n_warning, warning_rate, n_events, n_new_events, new_template_rate, n_rare_events, n_retries_timeouts, volume_change, event_entropy, top_event, top_event_share, n_midplanes, top_midplane, top_midplane_share` |
| `signals.parquet` | Doctor | one row per (window, signal, key): `window_start` datetime, `signal` str (`error_rate`, `rare_template`, `template_mix`, `param_outlier`, `volume`), `score` float (detector-native, e.g. robust z), `strength` float 0..1 (comparable across signals; >= 0.9 is "extreme"), `scope` str (component or entity or `system`), `key` str (template/event id or `ALL`), `detail` str (JSON, always has `line_ids: [int]` of evidence records and a human `why`) |
| `candidates.json` | Doctor | list of Finding (below), no verdict yet |
| `verified.json` | Skeptic | `{summary: {candidates, confirmed, downgraded, rejected}, findings: [Finding]}` |
| `findings.json` | evidence assembler | `{dataset, pipeline, top_findings: [Finding + peak_metrics], affected_scopes, early_signals, triggering_events}` |
| `correlation.json` | Detective | `{method: "lift_graph"\|"template_graph", incidents: [Incident], root_causes: [{rank, service, root_cause_score, margin, earliest_onset, severe_events, downstream_services, top_template, evidence_line_ids, rationale}], timeline: [{timestamp, line_id, service, level, event_id, template, message}], graph_stats}` |
| `evidence_graph.json` | Detective | `{nodes: [{id, kind: "service"\|"template", label, ...}], edges: [{source, target, relation: "precedes", lift, support, lag_seconds}]}` |
| `precursors.json` | Forecaster | `{incidents_used: int, enough_history: bool, precursors: [{event_id, template, lift, support, p_value, significant, median_lead_minutes, lead_range_minutes: [lo, hi]}], note}` |
| `prediction.json` | Forecaster | `{model_kind: "risk_score", overall_risk_score 0..1, overall_risk_level "High"\|"Medium"\|"Low", horizon_minutes, time_to_failure: {estimated_minutes, band_low_minutes, band_high_minutes, trend}, drivers: [{feature, value, impact, why}], shap_top_features (same list, kept for the Next.js UI), risk_series: [{window, risk_score, band_low, band_high}], service_risks: [{service, risk_score, risk_level, line_count, severe_count, error_rate}]}` |
| `recommendations.json` | Advisor | `{urgent, risk_level, risk_score, executive_summary, recommendations: [{playbook_id, title, action, expected_impact, confidence, priority, cited_evidence: [str], cited_line_ids: [int]}]}` |
| `verification.json` | Verifier | `{checked_at, answer_source, claims: [{text, kind: "line_id"\|"number"\|"service"\|"template", value, status: "supported"\|"unsupported", reason}], dropped: int, confidence_before, confidence_after, verified_answer}` |
| `orchestrator_state.json` | LangGraph | `LogPulseState` dump incl. `agent_trace: [{agent, status, seconds, summary}]` |
| `evaluation.json` | `scripts/evaluate.py` | see that script; the only file that compares with labels |

### Finding

```json
{"window_start": "...", "window_end": "...", "peak_window": "...", "scope": "system|<component>|<entity>",
 "score": 0.0, "type": "error_spike|rare_template_burst|param_outlier|template_mix|volume_shift",
 "detectors": ["error_rate", "param_outlier"], "signals": [{"signal": "...", "strength": 0.0, "why": "..."}],
 "reasons": ["..."], "evidence": ["L123 | 2017-05-16 ... | nova.compute.manager | INFO | ..."],
 "evidence_line_ids": [123], "verdict": "confirmed|downgraded|rejected", "skeptic_notes": ["PASS ...", "FAIL ..."]}
```

### Incident

```json
{"incident_id": "INC-001", "start": "...", "end": "...", "peak_window": "...", "max_score": 0.0,
 "anomaly_count": 1, "affected_scopes": ["..."], "type": "...", "reasons": ["..."],
 "evidence": ["..."], "evidence_line_ids": [1], "root_cause_candidates": [{"service": "...", "score": 0.0}]}
```
