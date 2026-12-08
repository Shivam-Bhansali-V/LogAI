export interface DatasetItem {
  id: string;
  name: string;
  adapter: string;
  description: string;
  labeled: boolean;
  synthetic: boolean;
  available: boolean;
  cached: boolean;
}

export interface AgentTraceItem {
  agent: string;
  status: string;
  seconds: number;
  summary: Record<string, unknown>;
}

export interface ServiceRisk {
  service: string;
  risk_score: number;
  risk_level: "High" | "Medium" | "Low";
  line_count: number;
  severe_count: number;
  error_rate: number;
}

export interface Recommendation {
  playbook_id: string;
  title: string;
  action: string;
  expected_impact: string;
  confidence: number;
  priority: string;
  cited_evidence: string[];
}

export interface OverviewResponse {
  dataset_id: string;
  eda: {
    total_lines: number;
    first_timestamp: string;
    last_timestamp: string;
    days: number;
    span_hours: number;
    n_nodes: number;
    n_services?: number;
    n_components: number;
    n_templates: number;
    n_events: number;
    alert_lines: number;
    alert_share: number;
    has_labels?: boolean;
    level_counts: Record<string, number>;
    component_counts: Record<string, number>;
  };
  pipeline: {
    candidates?: number;
    confirmed?: number;
    downgraded?: number;
    rejected?: number;
  };
  validation: {
    labeled?: boolean;
    false_alarm_reduction?: number;
    lines_per_confirmed_anomaly?: number;
    real_incidents?: number;
    rows?: Array<{
      name: string;
      episodes: number;
      false_episodes: number;
      episode_precision: number;
      window_precision: number;
      window_recall: number;
      window_f1?: number;
      incident_recall: number;
    }>;
  };
  overall_risk_level: "High" | "Medium" | "Low";
  overall_risk_score: number;
  service_risks: ServiceRisk[];
  recommendations: Recommendation[];
  executive_summary: string;
  agent_trace: AgentTraceItem[];
  top_templates: Array<{
    event_id: number;
    representative: string;
    line_count: number;
    severe_share: number;
  }>;
}

export interface TimelinePoint {
  window: string;
  n_lines: number;
  n_severe: number;
  n_warning: number;
  severe_rate: number;
  n_new_events: number;
  n_retries_timeouts: number;
  risk_score: number;
}

export interface AnomalyItem {
  window_start: string;
  window_end: string;
  scope: string;
  score: number;
  detectors: string[];
  reasons: string[];
  evidence: string[];
  verdict: string;
  skeptic_notes: string[];
  peak_window: string;
  peak_metrics?: Record<string, unknown>;
}

export interface RootCauseResponse {
  incidents: Array<{
    incident_id: string;
    start: string;
    end: string;
    peak_window: string;
    max_score: number;
    anomaly_count: number;
    affected_scopes: string[];
    reasons: string[];
  }>;
  root_causes: Array<{
    rank: number;
    service: string;
    root_cause_score: number;
    earliest_onset: string;
    severe_events: number;
    warning_events: number;
    downstream_services: string[];
    environment: string;
    version: string;
    top_template: string;
    rationale: string;
  }>;
  timeline: Array<{
    timestamp: string;
    service: string;
    node: string;
    level: string;
    trace_id: string;
    template: string;
    message: string;
  }>;
  graph: {
    method?: string;
    nodes: GraphNode[];
    edges: GraphEdge[];
  };
}

export interface GraphNode {
  id: string;
  kind: "service" | "template" | "entity" | string;
  label: string;
  trouble_lines?: number;
  severe_lines?: number;
  rank?: number;
  root_cause_score?: number;
  earliest_onset?: string;
  first_seen?: string;
  count?: number;
  degree?: number;
  window?: string;
  score?: number;
  why?: string;
  evidence_line_ids?: number[];
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: "precedes" | "emits" | "logged_by" | string;
  lift?: number;
  support?: number;
  confidence?: number;
  lag_seconds?: number;
  count?: number;
}

export interface PredictionResponse {
  model_kind: string;
  horizon_minutes: number;
  window_minutes: number;
  // older ML forecaster only; the A3 risk-score forecaster has no split/evaluation
  split?: {
    method: string;
    train_windows: number;
    test_windows: number;
    train_end: string;
  };
  overall_risk_score: number;
  overall_risk_level: "High" | "Medium" | "Low";
  time_to_failure: {
    estimated_minutes: number | null;
    band_low_minutes: number | null;
    band_high_minutes: number | null;
    trend: string;
    slope_per_window?: number;
  };
  shap_top_features: Array<{
    feature: string;
    value: number;
    shap_impact: number;
    direction: string;
  }>;
  note?: string;
  evaluation?: {
    evaluated: boolean;
    reason?: string;
    target_source?: string;
    precision?: number;
    recall?: number;
    f1?: number;
    roc_auc?: number;
  };
  backtest: {
    has_test_failure: boolean;
    failure_window?: string;
    first_warning_window?: string;
    warned_before_failure?: boolean;
    lead_time_minutes?: number;
    warning_score?: number;
    note?: string;
  };
  service_risks: ServiceRisk[];
  recommendations: Recommendation[];
  urgent: boolean;
}

export interface AdvisorResponse {
  answer: string;
  provider: string;
  model: string;
  tool_calls: Array<{
    tool: string;
    args: Record<string, unknown>;
    output_preview: string;
  }>;
  fallback_used: boolean;
}

export interface PipelineJobStatus {
  job_id: string;
  dataset_id: string;
  status: "running" | "completed" | "failed";
  current_stage: string;
  completed_stages: string[];
  error?: string;
}

export function getApiBase(): string {
  if (typeof window !== "undefined") {
    return process.env.NEXT_PUBLIC_API_URL || `http://${window.location.hostname}:8000`;
  }
  return process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${getApiBase()}${path}`;
  const res = await fetch(url, { ...init, cache: "no-store" });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || JSON.stringify(data);
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  datasets: () => fetchJson<{ datasets: DatasetItem[]; mermaid: string }>("/api/datasets"),
  overview: (dataset: string) => fetchJson<OverviewResponse>(`/api/overview?dataset=${encodeURIComponent(dataset)}`),
  timeline: (dataset: string, service = "all") =>
    fetchJson<{
      series: TimelinePoint[];
      services: string[];
      anomalies: Array<{ peak_window: string; scope: string; score: number; verdict: string }>;
    }>(`/api/timeline?dataset=${encodeURIComponent(dataset)}&service=${encodeURIComponent(service)}`),
  anomalies: (dataset: string) =>
    fetchJson<{ summary: Record<string, number>; anomalies: AnomalyItem[] }>(
      `/api/anomalies?dataset=${encodeURIComponent(dataset)}`
    ),
  rootCause: (dataset: string) =>
    fetchJson<RootCauseResponse>(`/api/root-cause?dataset=${encodeURIComponent(dataset)}`),
  prediction: (dataset: string) =>
    fetchJson<PredictionResponse>(`/api/prediction?dataset=${encodeURIComponent(dataset)}`),
  startPipeline: (dataset_id: string, adapter = "auto") =>
    fetchJson<{ ok: boolean; job_id: string; dataset_id: string; status: string }>("/api/pipeline/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id, adapter }),
    }),
  pipelineStatus: (jobId: string) =>
    fetchJson<PipelineJobStatus>(`/api/pipeline/status?job_id=${encodeURIComponent(jobId)}`),
  uploadLog: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${getApiBase()}/api/upload`, { method: "POST", body: form });
    if (!res.ok) throw new Error(await res.text());
    return res.json() as Promise<{ ok: boolean; job_id: string; dataset_id: string; status: string }>;
  },
  askAdvisor: (dataset_id: string, question: string) =>
    fetchJson<AdvisorResponse>("/api/advisor/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id, question }),
    }),
};
