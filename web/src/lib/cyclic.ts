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
  human_decisions: Array<{ round: number; decision: string; note: string; root_cause: string | null }>;
  rejected_services: string[];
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
};
