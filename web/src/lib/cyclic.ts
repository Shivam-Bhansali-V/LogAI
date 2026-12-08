import { getApiBase } from "@/lib/api";

export interface CyclicStep {
  step: number;
  agent: string;
  action: string;
  reason: string;
  seconds: number;
  detail?: Record<string, unknown>;
  open_claims?: number;
  visible_until?: string;
  elapsed?: number;
  llm_calls?: number;
}

export interface ApprovalPayload {
  run_id: string;
  root_cause: string | null;
  confidence: number;
  summary: string;
  recommendations: string[];
  rejections_so_far: number;
  plain?: Array<{ heading: string; text: string }>;
  risk_level?: string;
}

export interface CyclicJob {
  job_id: string;
  run_id: string;
  dataset_id: string;
  status: "running" | "awaiting_approval" | "completed" | "failed";
  steps: CyclicStep[];
  n_steps: number;
  pending_approval: ApprovalPayload | null;
  error: string;
  elapsed: number;
}

export interface Check {
  name: string;
  ok: boolean;
  detail: string;
}

export interface Claim {
  id: string;
  kind: "anomaly" | "hypothesis" | "forecast";
  author: string;
  status: string;
  version: number;
  statement: string;
  scope: string;
  window_start: string;
  window_end: string;
  confidence: number;
  evidence_line_ids: number[];
  data: Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  checks: Check[];
  challenges: string[];
  history: Array<{ round: number; event: string; by: string; note?: string; status?: string }>;
  revisions: number;
  reopens: number;
}

export interface CaseFile {
  run_id: string;
  dataset_id: string;
  window_minutes: number;
  replay_cutoffs: string[];
  visible_until: string;
  ingest: Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  claims: Record<string, Claim>;
  requests: Array<{ id: string; kind: string; sender: string; to: string; claim_id: string; status: string; result: string }>;
  disputes: Array<{ id: string; scope: string; stage: string; notes: string[]; outcome: string }>;
  appeals: Array<{ id: string; claim_id: string; argument: string; status: string; decision_note: string }>;
  guardrails: Array<{ agent: string; guardrail: string; passed: boolean; detail: string; claim_id: string }>;
  trace: CyclicStep[];
  self_corrections: Array<Record<string, any>>; // eslint-disable-line @typescript-eslint/no-explicit-any
  forecast_scores: Array<{ forecast: string; service: string; p: number; level: string; outcome: number; brier: number; overconfident: boolean }>;
  forecaster_calibration: number;
  memory_matches: Array<Record<string, unknown>>;
  human_decisions: Array<{ round: number; decision: string; note: string; root_cause: string | null; by?: "operator" | "commander" }>;
  rejected_services: string[];
  precursors: Array<{ event_id: number; lift: number; hit_rate: number; support: number; p_value: number; median_lead_minutes: number; template: string; services: string[] }>;
  advice: { sections?: Array<{ heading: string; text: string }>; risk_level?: string; verified?: boolean; removed?: number };
  report: {
    executive_summary: string;
    summary_source: string;
    overall_confidence: number;
    low_confidence: boolean;
    stop_reason: string;
    root_cause: null | {
      service: string;
      confidence: number;
      earliest_onset: string;
      downstream: string[];
      prediction_test: Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
      evidence: number[];
      versions: number;
    };
    anomalies: Array<{ id: string; scope: string; service: string; window_start: string; window_end: string; score: number; type: string; evidence: number[] }>;
    forecasts: Array<{ service: string; level: string; risk_score: number; horizon_minutes: number; probability: number }>;
    recommendations: Array<{ playbook_id: string; title: string; target: string; action: string; priority: string; confidence: number; cited_line_ids: number[] }>;
    report_validation: { claims: number; unsupported: number };
    integrity_ok: boolean;
    evidence: string[];
  };
  llm_calls: number;
  llm_errors: string[];
  round: number;
  stop_reason: string;
}

export interface CyclicSummary {
  run_id: string;
  dataset_id: string;
  rounds: number;
  steps_by_agent: Record<string, number>;
  back_edges: Record<string, number>;
  overall_confidence: number;
  root_cause: string | null;
  low_confidence: boolean;
  stop_reason: string;
  llm_calls: number;
  llm_errors: number;
  evaluation: Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  elapsed_s: number;
}

export interface CompareRow {
  name: string;
  kind: "linear" | "cyclic" | "cyclic_raw" | "baseline";
  flagged_windows: number;
  window_precision: number;
  window_recall: number;
  window_f1: number;
  incident_recall: number | null;
  incident_recall_5min: number | null;
  alarm_precision_5min: number | null;
  false_alarms_per_day: number;
  vm_precision: number;
  vm_recall: number;
  vm_f1: number;
  flagged_vms: number;
  labelled_flagged: number;
}

export interface CompareResult {
  dataset: string;
  evaluated_at: string;
  window_minutes: number;
  windows: number;
  abnormal_windows: number;
  incidents: number;
  labelled_vms: number;
  abnormal_records: number;
  rows: CompareRow[];
  chance_at_linear_rate: Record<string, number | null>;
  quality: Array<Record<string, any> & { run_id: string; llm_calls: number }>; // eslint-disable-line @typescript-eslint/no-explicit-any
  notes: string[];
}

export interface RunDetail {
  case: CaseFile;
  summary: CyclicSummary;
  evaluation: Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  report_md: string;
  mermaid: string;
}

async function j<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiBase()}${path}`, { ...init, cache: "no-store" });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      msg = (await res.json()).detail || msg;
    } catch {
      /* keep status */
    }
    throw new Error(msg);
  }
  return res.json();
}

const post = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const cyclicApi = {
  options: () =>
    j<{ datasets: Array<{ id: string; name: string; available: boolean }>; llm_available: boolean; model: string }>(
      "/api/cyclic/options"
    ),
  start: (req: { dataset_id: string; replay: number[]; human: string; use_llm: boolean }) =>
    j<{ ok: boolean; job_id: string; run_id: string }>("/api/cyclic/run", post(req)),
  status: (jobId: string, since: number) => j<CyclicJob>(`/api/cyclic/status?job_id=${jobId}&since=${since}`),
  approve: (job_id: string, decision: "approve" | "reject", note: string) =>
    j<{ ok: boolean }>("/api/cyclic/approve", post({ job_id, decision, note })),
  runs: () => j<{ runs: CyclicSummary[] }>("/api/cyclic/runs"),
  run: (runId: string) => j<RunDetail>(`/api/cyclic/run/${encodeURIComponent(runId)}`),
  compare: () => j<{ status: string; error: string; result: CompareResult | null }>("/api/cyclic/compare"),
  runCompare: () => j<{ ok: boolean; status: string }>("/api/cyclic/compare", post({})),
};

export interface StreamDone {
  t: "done";
  tokens: number;
  source: "llm" | "deterministic" | "none";
  verified?: boolean;
  unsupported?: string[];
  cited?: string[];
  error?: string;
}

/** POST and read an NDJSON stream: calls onDelta for each text chunk, resolves with the final "done" event. */
export async function streamNdjson(path: string, body: unknown, onDelta: (text: string) => void, signal?: AbortSignal): Promise<StreamDone> {
  const res = await fetch(`${getApiBase()}${path}`, { ...post(body), signal });
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let done: StreamDone = { t: "done", tokens: 0, source: "none" };
  for (;;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    buf += dec.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      const ev = JSON.parse(line);
      if (ev.t === "delta") onDelta(ev.text);
      else if (ev.t === "done") done = ev;
    }
  }
  return done;
}
