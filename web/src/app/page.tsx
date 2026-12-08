"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, Play, Server, Upload } from "lucide-react";
import { AdvisorPanel } from "@/components/AdvisorPanel";
import { ComparisonPanel } from "@/components/ComparisonPanel";
import { CyclicPanel } from "@/components/CyclicPanel";
import { EvidenceGraph } from "@/components/EvidenceGraph";
import { RiskBadge } from "@/components/RiskBadge";
import { TelemetryChart } from "@/components/TelemetryChart";
import {
  api,
  type AnomalyItem,
  type DatasetItem,
  type OverviewResponse,
  type PipelineJobStatus,
  type PredictionResponse,
  type RootCauseResponse,
  type TimelinePoint,
} from "@/lib/api";

type TabId = "overview" | "timeline" | "anomalies" | "root_cause" | "prediction" | "advisor" | "cyclic" | "accuracy";

const TABS: Array<{ id: TabId; code: string; label: string }> = [
  { id: "overview", code: "01", label: "System Overview" },
  { id: "timeline", code: "02", label: "Telemetry Timeline" },
  { id: "anomalies", code: "03", label: "Anomaly Audit" },
  { id: "root_cause", code: "04", label: "Root Cause Graph" },
  { id: "prediction", code: "05", label: "Failure Forecast" },
  { id: "advisor", code: "06", label: "Advisor Console" },
  { id: "cyclic", code: "07", label: "Cyclic Agent Loop" },
  { id: "accuracy", code: "08", label: "Accuracy & Quality" },
];

const PIPELINE_STAGES = ["ingest", "anomaly", "correlate", "predict", "advise"];

export default function LogPulseConsole() {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [activeDataset, setActiveDataset] = useState<string>("hdfs_synthetic");
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [runningJob, setRunningJob] = useState<PipelineJobStatus | null>(null);
  const [loadingData, setLoadingData] = useState(true);
  const [errorMsg, setErrorMsg] = useState("");

  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [timelineData, setTimelineData] = useState<{
    series: TimelinePoint[];
    services: string[];
    anomalies: Array<{ peak_window: string; scope: string; score: number; verdict: string }>;
  } | null>(null);
  const [selectedService, setSelectedService] = useState("all");
  const [anomaliesData, setAnomaliesData] = useState<{
    summary: Record<string, number>;
    anomalies: AnomalyItem[];
  } | null>(null);
  const [selectedAnomalyIdx, setSelectedAnomalyIdx] = useState(0);
  const [verdictFilter, setVerdictFilter] = useState<string[]>(["confirmed", "downgraded"]);
  const [rootCause, setRootCause] = useState<RootCauseResponse | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadDatasetBundle = useCallback(async (dsId: string, svc = "all") => {
    setLoadingData(true);
    setErrorMsg("");
    try {
      const [ov, tl, an, rc, pr] = await Promise.all([
        api.overview(dsId),
        api.timeline(dsId, svc),
        api.anomalies(dsId),
        api.rootCause(dsId),
        api.prediction(dsId),
      ]);
      setOverview(ov);
      setTimelineData(tl);
      setAnomaliesData(an);
      setRootCause(rc);
      setPrediction(pr);
      setSelectedAnomalyIdx(0);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load dataset telemetry.");
      setOverview(null);
    } finally {
      setLoadingData(false);
    }
  }, []);

  useEffect(() => {
    api
      .datasets()
      .then((res) => {
        setDatasets(res.datasets);
        const preferred =
          res.datasets.find((d) => d.cached && d.id === "hdfs_synthetic") ||
          res.datasets.find((d) => d.cached) ||
          res.datasets[0];
        if (preferred) {
          setActiveDataset(preferred.id);
          if (preferred.cached) {
            loadDatasetBundle(preferred.id);
          } else {
            setLoadingData(false);
          }
        }
      })
      .catch((err) => {
        setErrorMsg(err instanceof Error ? err.message : "FastAPI backend unreachable on port 8000.");
        setLoadingData(false);
      });
  }, [loadDatasetBundle]);

  async function pollUntilComplete(jobId: string, dsId: string) {
    while (true) {
      const st = await api.pipelineStatus(jobId);
      setRunningJob(st);
      if (st.status === "completed") {
        const dsRes = await api.datasets();
        setDatasets(dsRes.datasets);
        setActiveDataset(dsId);
        await loadDatasetBundle(dsId, "all");
        setRunningJob(null);
        return;
      }
      if (st.status === "failed") {
        setRunningJob(null);
        throw new Error(st.error || "Pipeline execution failed");
      }
      await new Promise((r) => setTimeout(r, 700));
    }
  }

  async function handleDatasetSwitch(dsId: string) {
    setActiveDataset(dsId);
    setSelectedService("all");
    const item = datasets.find((d) => d.id === dsId);
    if (item?.cached) {
      await loadDatasetBundle(dsId, "all");
    } else {
      await handleRunGraph(dsId);
    }
  }

  async function handleRunGraph(targetId = activeDataset) {
    setErrorMsg("");
    try {
      const start = await api.startPipeline(targetId, "auto");
      setRunningJob({
        job_id: start.job_id,
        dataset_id: targetId,
        status: "running",
        current_stage: "queued",
        completed_stages: [],
      });
      await pollUntilComplete(start.job_id, targetId);
    } catch (err) {
      setRunningJob(null);
      setErrorMsg(err instanceof Error ? err.message : "LangGraph execution failed");
    }
  }

  async function handleFileUpload(file: File) {
    setErrorMsg("");
    try {
      const up = await api.uploadLog(file);
      setRunningJob({
        job_id: up.job_id,
        dataset_id: up.dataset_id,
        status: "running",
        current_stage: "queued",
        completed_stages: [],
      });
      await pollUntilComplete(up.job_id, up.dataset_id);
    } catch (err) {
      setRunningJob(null);
      setErrorMsg(err instanceof Error ? err.message : "File upload failed");
    }
  }

  const isRunning = Boolean(runningJob);
  const filteredAnomalies = (anomaliesData?.anomalies || []).filter((a) => verdictFilter.includes(a.verdict));
  const pickedAnomaly = filteredAnomalies[selectedAnomalyIdx] || filteredAnomalies[0] || null;
  const activeMeta = datasets.find((d) => d.id === activeDataset);

  return (
    <div className="min-h-screen bg-[#F4F5F7] text-[#0F172A]">
      {/* System Status Top Bar */}
      <header className="border-b border-[#0F172A] bg-[#0F172A] text-[#F8FAFC]">
        <div className="mx-auto max-w-[1440px] px-6 py-2.5 flex flex-wrap items-center justify-between gap-4 font-mono-tech text-[11px] uppercase tracking-wider">
          <div className="flex items-center gap-3">
            <Server className="w-3.5 h-3.5 text-[#60A5FA]" />
            <span>LOGPULSE // PREDICTIVE INCIDENT INTELLIGENCE SYSTEM</span>
          </div>
          <div className="flex flex-wrap items-center gap-6">
            <span>ORCHESTRATOR: LANGGRAPH LINEAR (5) + CYCLIC (ROUTER + 8)</span>
            <span>LLM: GROQ TOOL-CALLING</span>
            <span>ADAPTER: {(activeMeta?.adapter || "AUTO").toUpperCase()}</span>
            <span>
              RISK POSTURE:{" "}
              <strong
                className={
                  overview?.overall_risk_level === "High"
                    ? "text-[#F87171]"
                    : overview?.overall_risk_level === "Medium"
                      ? "text-[#FBBF24]"
                      : "text-[#34D399]"
                }
              >
                {(overview?.overall_risk_level || "STANDBY").toUpperCase()}
              </strong>
            </span>
          </div>
        </div>
      </header>

      {/* Formal Technical Control Header */}
      <section className="border-b border-[#CBD5E1] bg-[#FFFFFF]">
        <div className="mx-auto max-w-[1440px] px-6 py-6 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div>
            <div className="font-mono-tech text-[11px] uppercase tracking-[0.18em] text-[#475569]">
              MULTI-DATASET OBSERVABILITY &amp; FAILURE FORECASTING CONSOLE
            </div>
            <h1 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-[#0F172A] mt-1">
              LogPulse Incident Intelligence
            </h1>
          </div>

          <div className="flex flex-wrap items-end gap-3">
            <div className="flex flex-col gap-1">
              <label className="font-mono-tech text-[10px] uppercase tracking-wider text-[#475569]">
                TARGET DATASET
              </label>
              <select
                value={activeDataset}
                disabled={isRunning}
                onChange={(e) => handleDatasetSwitch(e.target.value)}
                className="border border-[#0F172A] bg-[#F8FAFC] px-3.5 py-2 font-mono-tech text-xs font-semibold text-[#0F172A] outline-none min-w-[270px]"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} {d.cached ? "[CACHED]" : "[RUN PIPELINE]"}
                  </option>
                ))}
              </select>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept=".log,.txt,.jsonl,.csv"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFileUpload(file);
              }}
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={isRunning}
              className="inline-flex items-center gap-2 border border-[#0F172A] bg-[#FFFFFF] px-4 py-2 font-mono-tech text-xs font-semibold uppercase tracking-wider text-[#0F172A] hover:bg-[#0F172A] hover:text-[#FFFFFF] transition-colors disabled:opacity-50"
            >
              <Upload className="w-3.5 h-3.5" />
              Upload Log
            </button>

            <button
              onClick={() => handleRunGraph(activeDataset)}
              disabled={isRunning}
              className="inline-flex items-center gap-2 border border-[#0F172A] bg-[#1D4ED8] px-5 py-2 font-mono-tech text-xs font-semibold uppercase tracking-wider text-[#FFFFFF] hover:bg-[#0F172A] transition-colors disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              {isRunning ? "Executing Graph..." : "Run Pipeline"}
            </button>
          </div>
        </div>

        {/* Navigation Bar */}
        <nav className="border-t border-[#CBD5E1] bg-[#F8FAFC]">
          <div className="mx-auto max-w-[1440px] px-6 flex overflow-x-auto">
            {TABS.map((t) => {
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => setActiveTab(t.id)}
                  className={`flex items-center gap-2 border-r border-[#CBD5E1] px-5 py-3 font-mono-tech text-xs font-semibold tracking-wider whitespace-nowrap transition-colors ${
                    active
                      ? "bg-[#0F172A] text-[#FFFFFF]"
                      : "bg-[#F8FAFC] text-[#334155] hover:bg-[#FFFFFF] hover:text-[#0F172A]"
                  }`}
                >
                  <span className={active ? "text-[#60A5FA]" : "text-[#64748B]"}>{t.code}</span>
                  <span>{t.label.toUpperCase()}</span>
                </button>
              );
            })}
          </div>
        </nav>
      </section>

      {/* Main Telemetry Workspace */}
      <main className="mx-auto max-w-[1440px] px-6 py-7">
        {errorMsg && (
          <div className="mb-6 border border-[#DC2626] bg-[#FEF2F2] p-4 flex items-center justify-between gap-4">
            <div className="flex items-center gap-3 font-mono-tech text-xs text-[#DC2626]">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{errorMsg}</span>
            </div>
            <button
              onClick={() => handleRunGraph(activeDataset)}
              className="border border-[#0F172A] bg-[#0F172A] px-4 py-1.5 font-mono-tech text-[11px] font-semibold text-[#FFFFFF]"
            >
              RETRY PIPELINE
            </button>
          </div>
        )}

        {/* Cyclic tab runs its own ingest, so it does not need the linear pipeline's cache */}
        {activeTab === "cyclic" ? (
          <CyclicPanel datasetId={activeDataset} />
        ) : activeTab === "accuracy" ? (
          <ComparisonPanel />
        ) : /* Live 5-Agent Progress Tracker */
        runningJob ? (
          <div className="border border-[#0F172A] bg-[#FFFFFF] p-8 space-y-6">
            <div className="flex items-center justify-between border-b border-[#CBD5E1] pb-4">
              <div>
                <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#1D4ED8]">
                  JOB {runningJob.job_id} // DATASET {runningJob.dataset_id.toUpperCase()}
                </div>
                <h2 className="text-2xl font-bold mt-1">Executing 5-Agent LangGraph Workflow</h2>
              </div>
              <span className="border border-[#1D4ED8] bg-[#EFF6FF] px-3 py-1 font-mono-tech text-xs font-bold text-[#1D4ED8] uppercase">
                STAGE: {runningJob.current_stage}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-5 gap-3">
              {PIPELINE_STAGES.map((st, idx) => {
                const done = runningJob.completed_stages.includes(st);
                const cur = runningJob.current_stage === st;
                return (
                  <div
                    key={st}
                    className={`border p-4 font-mono-tech text-xs ${
                      done
                        ? "border-[#059669] bg-[#ECFDF5] text-[#059669]"
                        : cur
                          ? "border-[#1D4ED8] bg-[#EFF6FF] text-[#1D4ED8]"
                          : "border-[#CBD5E1] bg-[#F8FAFC] text-[#64748B]"
                    }`}
                  >
                    <div className="flex items-center justify-between font-bold uppercase">
                      <span>0{idx + 1} // {st}</span>
                      {done && <CheckCircle2 className="w-4 h-4" />}
                    </div>
                    <div className="mt-1 text-[10px]">{done ? "COMPLETED" : cur ? "IN PROGRESS" : "PENDING"}</div>
                  </div>
                );
              })}
            </div>
          </div>
        ) : loadingData ? (
          <div className="border border-[#CBD5E1] bg-[#FFFFFF] p-14 text-center font-mono-tech text-xs uppercase tracking-widest text-[#475569]">
            LOADING TELEMETRY CACHE FOR {activeDataset.toUpperCase()}...
          </div>
        ) : !overview ? (
          <div className="border border-[#0F172A] bg-[#FFFFFF] p-14 text-center space-y-3">
            <div className="text-2xl font-bold">Dataset Not Yet Processed</div>
            <p className="font-mono-tech text-xs text-[#475569]">
              Click &quot;Run Pipeline&quot; above to execute the 5-agent LangGraph pipeline on this dataset.
            </p>
          </div>
        ) : (
          <>
            {/* ================= 01 OVERVIEW ================= */}
            {activeTab === "overview" && (
              <div className="space-y-6">
                {/* 4 KPI Summary Cells */}
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 border border-[#0F172A] bg-[#FFFFFF]">
                  <div className="p-6 border-b sm:border-r border-[#CBD5E1]">
                    <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
                      PROCESSED LOG VOLUME
                    </div>
                    <div className="font-display text-5xl font-bold mt-2 tracking-tight">
                      {overview.eda.total_lines.toLocaleString()}
                    </div>
                    <div className="mt-2 font-mono-tech text-xs text-[#475569]">
                      {overview.eda.n_templates} DRAIN3 TEMPLATES → {overview.eda.n_events} EVENTS
                    </div>
                  </div>

                  <div className="p-6 border-b lg:border-r border-[#CBD5E1]">
                    <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
                      VERIFIED ANOMALIES
                    </div>
                    <div className="font-display text-5xl font-bold mt-2 text-[#DC2626]">
                      {(overview.pipeline.confirmed || 0) + (overview.pipeline.downgraded || 0)}
                    </div>
                    <div className="mt-2 font-mono-tech text-xs text-[#475569]">
                      {overview.pipeline.confirmed || 0} CONFIRMED | {overview.pipeline.rejected || 0} NOISE REJECTED
                    </div>
                  </div>

                  <div className="p-6 border-b sm:border-b-0 sm:border-r border-[#CBD5E1]">
                    <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
                      SYSTEM FAILURE RISK
                    </div>
                    <div className="mt-2 flex items-baseline gap-3">
                      <span className="font-display text-5xl font-bold">
                        {Math.round(overview.overall_risk_score * 100)}%
                      </span>
                      <RiskBadge level={overview.overall_risk_level} />
                    </div>
                    <div className="mt-2 font-mono-tech text-xs text-[#475569]">
                      WINDOW SPAN: {overview.eda.span_hours}H | {overview.eda.n_components} SERVICES
                    </div>
                  </div>

                  <div className="p-6 bg-[#0F172A] text-[#F8FAFC]">
                    <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#94A3B8]">
                      {overview.validation.labeled ? "FALSE ALARM REDUCTION" : "INFRASTRUCTURE NODES"}
                    </div>
                    <div className="font-display text-5xl font-bold mt-2">
                      {overview.validation.labeled
                        ? `${Math.round((overview.validation.false_alarm_reduction || 0) * 100)}%`
                        : `${overview.eda.n_nodes}`}
                    </div>
                    <div className="mt-2 font-mono-tech text-xs text-[#94A3B8]">
                      {overview.validation.labeled ? "FILTERED BY SKEPTIC VERIFIER" : "ACTIVE ENTITIES MONITORED"}
                    </div>
                  </div>
                </div>

                {/* Briefing & Service Matrix */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-5 border border-[#0F172A] bg-[#FFFFFF] p-6 flex flex-col justify-between">
                    <div>
                      <div className="border-b border-[#CBD5E1] pb-3 mb-4 font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569]">
                        SYSTEM DIAGNOSTIC BRIEFING
                      </div>
                      <p className="text-sm leading-relaxed whitespace-pre-wrap text-[#0F172A]">
                        {overview.executive_summary}
                      </p>
                    </div>
                    <div className="mt-6 pt-4 border-t border-[#E2E8F0] flex flex-wrap gap-2">
                      <button
                        onClick={() => setActiveTab("prediction")}
                        className="border border-[#0F172A] bg-[#0F172A] px-4 py-2 font-mono-tech text-[11px] font-semibold text-[#FFFFFF]"
                      >
                        INSPECT SHAP &amp; TTF →
                      </button>
                      <button
                        onClick={() => setActiveTab("advisor")}
                        className="border border-[#0F172A] bg-[#FFFFFF] px-4 py-2 font-mono-tech text-[11px] font-semibold text-[#0F172A] hover:bg-[#1D4ED8] hover:text-[#FFFFFF]"
                      >
                        OPEN GROQ CONSOLE →
                      </button>
                    </div>
                  </div>

                  <div className="lg:col-span-7 border border-[#0F172A] bg-[#FFFFFF]">
                    <div className="border-b border-[#CBD5E1] px-5 py-3.5 flex items-center justify-between bg-[#F8FAFC]">
                      <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569]">
                        SERVICE HEALTH &amp; RISK BREAKDOWN
                      </span>
                      <span className="font-mono-tech text-[11px] text-[#64748B]">
                        {overview.service_risks.length} MONITORED COMPONENTS
                      </span>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-px bg-[#E2E8F0]">
                      {overview.service_risks.slice(0, 9).map((svc) => (
                        <div key={svc.service} className="bg-[#FFFFFF] p-4 flex flex-col justify-between gap-2.5">
                          <div className="flex items-start justify-between gap-2">
                            <span className="font-mono-tech text-xs font-semibold break-all text-[#0F172A]">
                              {svc.service}
                            </span>
                            <RiskBadge level={svc.risk_level} />
                          </div>
                          <div className="flex items-baseline justify-between font-mono-tech text-[11px] text-[#475569]">
                            <span>SCORE {svc.risk_score.toFixed(2)}</span>
                            <span>{svc.severe_count} SEV / {svc.line_count}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Agent Execution Trace & Validation */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-6 border border-[#0F172A] bg-[#FFFFFF]">
                    <div className="border-b border-[#CBD5E1] bg-[#F8FAFC] px-5 py-3 font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569]">
                      LANGGRAPH AGENT EXECUTION TRACE
                    </div>
                    <div className="divide-y divide-[#E2E8F0]">
                      {overview.agent_trace.map((step, i) => (
                        <div key={i} className="px-5 py-3 flex items-center justify-between gap-4">
                          <div>
                            <div className="font-semibold text-sm">{step.agent}</div>
                            <div className="font-mono-tech text-[11px] text-[#475569] truncate max-w-[430px]">
                              {Object.entries(step.summary || {})
                                .slice(0, 4)
                                .map(([k, v]) => `${k}=${String(v)}`)
                                .join(" | ")}
                            </div>
                          </div>
                          <span className="font-mono-tech text-xs font-semibold border border-[#CBD5E1] px-2.5 py-1 bg-[#F8FAFC]">
                            {step.seconds}s
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="lg:col-span-6 border border-[#0F172A] bg-[#FFFFFF]">
                    <div className="border-b border-[#CBD5E1] bg-[#F8FAFC] px-5 py-3 font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569]">
                      DETECTOR VALIDATION BENCHMARK
                    </div>
                    {overview.validation.labeled && overview.validation.rows?.length ? (
                      <div className="overflow-x-auto">
                        <table className="w-full text-left font-mono-tech text-xs">
                          <thead className="border-b border-[#CBD5E1] bg-[#F8FAFC] text-[10px] uppercase text-[#475569]">
                            <tr>
                              <th className="px-4 py-2.5">Stage</th>
                              <th className="px-4 py-2.5">Episodes</th>
                              <th className="px-4 py-2.5">False</th>
                              <th className="px-4 py-2.5">Prec</th>
                              <th className="px-4 py-2.5">Recall</th>
                              <th className="px-4 py-2.5">F1</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#E2E8F0]">
                            {overview.validation.rows.map((r) => (
                              <tr key={r.name}>
                                <td className="px-4 py-2.5 font-sans font-semibold">{r.name}</td>
                                <td className="px-4 py-2.5">{r.episodes}</td>
                                <td className="px-4 py-2.5">{r.false_episodes}</td>
                                <td className="px-4 py-2.5">{r.window_precision}</td>
                                <td className="px-4 py-2.5">{r.window_recall}</td>
                                <td className="px-4 py-2.5 font-bold">{r.window_f1 ?? "-"}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <div className="p-6 font-mono-tech text-xs text-[#475569] space-y-2">
                        <p className="font-bold text-[#0F172A]">UNSUPERVISED TELEMETRY MODE</p>
                        <p>
                          No ground-truth labels in dataset. Doctor flagged {overview.pipeline.candidates || 0} candidate
                          episodes; Skeptic verified {overview.pipeline.confirmed || 0} confirmed,{" "}
                          {overview.pipeline.downgraded || 0} downgraded, and filtered{" "}
                          {overview.pipeline.rejected || 0} routine noise bursts.
                        </p>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* ================= 02 TIMELINE ================= */}
            {activeTab === "timeline" && timelineData && (
              <div className="space-y-4">
                <div>
                  <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
                    WINDOWED PROXY METRICS &amp; ANOMALY MARKERS
                  </div>
                  <h2 className="text-2xl font-bold mt-0.5">Time-Series Telemetry</h2>
                </div>
                <TelemetryChart
                  series={timelineData.series}
                  anomalies={timelineData.anomalies}
                  services={timelineData.services}
                  selectedService={selectedService}
                  onSelectService={async (svc) => {
                    setSelectedService(svc);
                    const tl = await api.timeline(activeDataset, svc);
                    setTimelineData(tl);
                  }}
                />
              </div>
            )}

            {/* ================= 03 ANOMALIES ================= */}
            {activeTab === "anomalies" && anomaliesData && (
              <div className="space-y-5">
                <div className="flex flex-wrap items-end justify-between gap-4">
                  <div>
                    <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
                      AGENT 2 // DOCTOR + SKEPTIC EVIDENCE AUDIT
                    </div>
                    <h2 className="text-2xl font-bold mt-0.5">Verified Anomaly Episodes</h2>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    {["confirmed", "downgraded", "rejected"].map((v) => {
                      const active = verdictFilter.includes(v);
                      return (
                        <button
                          key={v}
                          onClick={() => {
                            setVerdictFilter((prev) =>
                              prev.includes(v) ? prev.filter((x) => x !== v) : [...prev, v]
                            );
                            setSelectedAnomalyIdx(0);
                          }}
                          className={`border px-3 py-1.5 font-mono-tech text-[11px] font-semibold uppercase tracking-wider ${
                            active
                              ? "border-[#0F172A] bg-[#0F172A] text-[#FFFFFF]"
                              : "border-[#CBD5E1] bg-[#FFFFFF] text-[#475569]"
                          }`}
                        >
                          {v} ({anomaliesData.summary[v] ?? 0})
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 border border-[#0F172A] bg-[#FFFFFF]">
                  <div className="lg:col-span-5 border-b lg:border-b-0 lg:border-r border-[#CBD5E1] max-h-[600px] overflow-y-auto divide-y divide-[#E2E8F0]">
                    {filteredAnomalies.length === 0 ? (
                      <div className="p-8 font-mono-tech text-xs text-[#475569]">NO ANOMALIES MATCH FILTER.</div>
                    ) : (
                      filteredAnomalies.map((a, idx) => {
                        const sel = idx === selectedAnomalyIdx;
                        return (
                          <button
                            key={`${a.peak_window}-${idx}`}
                            onClick={() => setSelectedAnomalyIdx(idx)}
                            className={`w-full text-left p-4 transition-colors ${
                              sel ? "bg-[#0F172A] text-[#FFFFFF]" : "hover:bg-[#F8FAFC]"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono-tech text-xs font-bold">{a.peak_window}</span>
                              <RiskBadge level={a.verdict} />
                            </div>
                            <div className="mt-1.5 flex items-center justify-between font-mono-tech text-[11px] opacity-80">
                              <span>SCOPE: {a.scope}</span>
                              <span>SCORE: {a.score}</span>
                            </div>
                            <div className="mt-1 text-xs truncate opacity-75">{a.reasons.join(" • ")}</div>
                          </button>
                        );
                      })
                    )}
                  </div>

                  <div className="lg:col-span-7 p-6 space-y-6">
                    {pickedAnomaly ? (
                      <>
                        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#CBD5E1] pb-4">
                          <div>
                            <div className="font-mono-tech text-[11px] uppercase text-[#475569]">
                              PEAK WINDOW // {pickedAnomaly.scope}
                            </div>
                            <div className="text-2xl font-bold mt-1">{pickedAnomaly.peak_window}</div>
                          </div>
                          <div className="text-right">
                            <RiskBadge level={pickedAnomaly.verdict} />
                            <div className="font-mono-tech text-xs mt-1">SCORE {pickedAnomaly.score}</div>
                          </div>
                        </div>

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                          <div>
                            <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569] mb-2">
                              DETECTION SIGNALS
                            </div>
                            <ul className="space-y-1.5 text-sm">
                              {pickedAnomaly.reasons.map((r, i) => (
                                <li key={i} className="border-l-2 border-[#DC2626] pl-3">
                                  {r}
                                </li>
                              ))}
                            </ul>
                          </div>

                          <div>
                            <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569] mb-2">
                              SKEPTIC VERIFICATION AUDIT
                            </div>
                            <ul className="space-y-1.5 font-mono-tech text-xs">
                              {pickedAnomaly.skeptic_notes.map((n, i) => (
                                <li key={i} className="border-l-2 border-[#0F172A] pl-3">
                                  {n}
                                </li>
                              ))}
                            </ul>
                          </div>
                        </div>

                        <div>
                          <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569] mb-2">
                            REPRESENTATIVE RAW LOG EVIDENCE
                          </div>
                          {pickedAnomaly.evidence?.length ? (
                            <pre className="bg-[#0F172A] text-[#F8FAFC] p-4 font-mono-tech text-xs overflow-x-auto leading-relaxed">
                              {pickedAnomaly.evidence.join("\n")}
                            </pre>
                          ) : (
                            <div className="border border-[#CBD5E1] bg-[#F8FAFC] p-4 font-mono-tech text-xs text-[#475569]">
                              No raw snippet stored for this downgraded/rejected window.
                            </div>
                          )}
                        </div>
                      </>
                    ) : (
                      <div className="py-20 text-center font-mono-tech text-xs text-[#475569]">
                        SELECT AN ANOMALY TO INSPECT EVIDENCE
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* ================= 04 ROOT CAUSE ================= */}
            {activeTab === "root_cause" && rootCause && (
              <div className="space-y-6">
                <div>
                  <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
                    AGENT 3 // NETWORKX DEPENDENCY &amp; TEMPORAL CAUSAL ANALYSIS
                  </div>
                  <h2 className="text-2xl font-bold mt-0.5">Root Cause &amp; Evidence Graph</h2>
                </div>

                <EvidenceGraph graph={rootCause.graph} />

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-6 border border-[#0F172A] bg-[#FFFFFF]">
                    <div className="border-b border-[#CBD5E1] bg-[#F8FAFC] px-5 py-3 font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569]">
                      RANKED CANDIDATE ROOT CAUSES
                    </div>
                    <div className="divide-y divide-[#E2E8F0]">
                      {rootCause.root_causes.length === 0 ? (
                        <div className="p-6 font-mono-tech text-xs text-[#475569]">No root causes isolated.</div>
                      ) : (
                        rootCause.root_causes.map((rc) => (
                          <div key={rc.service} className="p-5 space-y-1.5">
                            <div className="flex items-center justify-between">
                              <span className="text-lg font-bold">
                                #{rc.rank} {rc.service}
                              </span>
                              <span className="border border-[#0F172A] bg-[#0F172A] px-2.5 py-0.5 font-mono-tech text-xs font-semibold text-[#FFFFFF]">
                                SCORE {rc.root_cause_score}
                              </span>
                            </div>
                            <p className="text-sm text-[#475569]">{rc.rationale}</p>
                            <div className="font-mono-tech text-[11px] text-[#0F172A] truncate">
                              TEMPLATE: {rc.top_template}
                            </div>
                          </div>
                        ))
                      )}
                    </div>
                  </div>

                  <div className="lg:col-span-6 border border-[#0F172A] bg-[#FFFFFF]">
                    <div className="border-b border-[#CBD5E1] bg-[#F8FAFC] px-5 py-3 font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569]">
                      CORRELATED EVENT TIMELINE ({rootCause.timeline.length})
                    </div>
                    <div className="max-h-[420px] overflow-y-auto divide-y divide-[#E2E8F0]">
                      {rootCause.timeline.slice(0, 40).map((ev, i) => (
                        <div key={i} className="px-5 py-3 font-mono-tech text-xs">
                          <div className="flex items-center justify-between text-[11px] text-[#475569]">
                            <span>{ev.timestamp}</span>
                            <span className="font-bold text-[#DC2626]">
                              {ev.service} // {ev.level}
                            </span>
                          </div>
                          <div className="mt-1 text-[#0F172A] truncate">{ev.message}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* ================= 05 PREDICTION ================= */}
            {activeTab === "prediction" && prediction && (
              <div className="space-y-6">
                <div>
                  <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
                    AGENT 4 // {(prediction.model_kind || "risk score").replace(/_/g, " ").toUpperCase()} + DRIVERS + TIME-TO-FAILURE + BACKTEST
                  </div>
                  <h2 className="text-2xl font-bold mt-0.5">Predictive Risk &amp; Preventive Actions</h2>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 border border-[#0F172A] bg-[#FFFFFF]">
                  <div className="p-6 border-b md:border-b-0 md:border-r border-[#CBD5E1]">
                    <div className="font-mono-tech text-[11px] uppercase text-[#475569]">FAILURE RISK SCORE</div>
                    <div className="mt-2 flex items-baseline gap-3">
                      <span className="font-display text-5xl font-bold">
                        {Math.round(prediction.overall_risk_score * 100)}%
                      </span>
                      <RiskBadge level={prediction.overall_risk_level} />
                    </div>
                    <div className="mt-2 font-mono-tech text-xs text-[#475569]">
                      HORIZON: +{prediction.horizon_minutes} MIN ({(prediction.split?.method || "label-free risk score").toUpperCase()})
                    </div>
                  </div>

                  <div className="p-6 border-b md:border-b-0 md:border-r border-[#CBD5E1]">
                    <div className="font-mono-tech text-[11px] uppercase text-[#475569]">
                      ESTIMATED TIME-TO-FAILURE
                    </div>
                    <div className="font-display text-4xl font-bold mt-2">
                      {prediction.time_to_failure.estimated_minutes !== null
                        ? `${prediction.time_to_failure.estimated_minutes} min`
                        : "NOMINAL"}
                    </div>
                    <div className="mt-2 font-mono-tech text-xs text-[#475569]">
                      {prediction.time_to_failure.band_low_minutes !== null
                        ? `CONFIDENCE BAND: ${prediction.time_to_failure.band_low_minutes}–${prediction.time_to_failure.band_high_minutes} MIN`
                        : `TREND: ${(prediction.time_to_failure.trend || "n/a").replace(/_/g, " ").toUpperCase()}`}
                    </div>
                  </div>

                  <div className="p-6 bg-[#0F172A] text-[#F8FAFC]">
                    <div className="font-mono-tech text-[11px] uppercase text-[#94A3B8]">
                      HOLDOUT BACKTEST VERIFICATION
                    </div>
                    <div className="font-display text-4xl font-bold mt-2 text-[#60A5FA]">
                      {prediction.backtest.warned_before_failure
                        ? `+${prediction.backtest.lead_time_minutes} min lead`
                        : prediction.evaluation?.evaluated
                          ? `F1 = ${prediction.evaluation.f1}`
                          : prediction.backtest.has_test_failure
                            ? "NO EARLY WARNING"
                            : "NO FAILURE TO TEST"}
                    </div>
                    <div className="mt-2 font-mono-tech text-xs text-[#94A3B8]">
                      {prediction.backtest.warned_before_failure
                        ? `WARNED BEFORE FAILURE AT ${prediction.backtest.failure_window}`
                        : prediction.evaluation?.evaluated
                          ? `ROC-AUC ${prediction.evaluation.roc_auc} | PREC ${prediction.evaluation.precision} | REC ${prediction.evaluation.recall}`
                          : prediction.backtest.has_test_failure
                            ? `FAILURE AT ${prediction.backtest.failure_window}; ${prediction.backtest.note || "no warning before it"}`
                            : prediction.evaluation?.reason || prediction.backtest.note || "Strict chronological holdout"}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-6 border border-[#0F172A] bg-[#FFFFFF] p-6">
                    <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider border-b border-[#CBD5E1] pb-3 mb-5 text-[#475569]">
                      SHAP FEATURE ATTRIBUTION
                    </div>
                    <div className="space-y-4">
                      {(prediction.shap_top_features || []).map((s) => {
                        const mag = Math.min(100, Math.max(8, Math.abs(s.shap_impact) * 140));
                        const pos = s.shap_impact >= 0;
                        return (
                          <div key={s.feature}>
                            <div className="flex justify-between font-mono-tech text-xs mb-1">
                              <span className="font-semibold">{s.feature}</span>
                              <span className="text-[#475569]">
                                val={s.value} | impact={s.shap_impact >= 0 ? "+" : ""}
                                {s.shap_impact}
                              </span>
                            </div>
                            <div className="h-2.5 w-full bg-[#F4F5F7] border border-[#E2E8F0]">
                              <div
                                className={`h-full ${pos ? "bg-[#DC2626]" : "bg-[#059669]"}`}
                                style={{ width: `${mag}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  <div className="lg:col-span-6 border border-[#0F172A] bg-[#FFFFFF] p-6">
                    <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider border-b border-[#CBD5E1] pb-3 mb-5 text-[#475569]">
                      RECOMMENDED REMEDIATION PLAYBOOKS
                    </div>
                    <div className="space-y-3">
                      {(prediction.recommendations || []).map((rec) => (
                        <div key={rec.playbook_id} className="border border-[#CBD5E1] bg-[#F8FAFC] p-4 space-y-1.5">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-bold text-sm">
                              {rec.playbook_id} — {rec.title}
                            </span>
                            <RiskBadge level={rec.priority} />
                          </div>
                          <p className="text-sm text-[#0F172A]">{rec.action}</p>
                          <div className="font-mono-tech text-[11px] text-[#475569]">
                            EXPECTED IMPACT: {rec.expected_impact} | CONFIDENCE: {Math.round(rec.confidence * 100)}%
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* ================= 06 ASK ADVISOR ================= */}
            {activeTab === "advisor" && (
              <div className="space-y-4">
                <div>
                  <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
                    NATURAL-LANGUAGE TELEMETRY ASSISTANT // GROQ + LANGGRAPH
                  </div>
                  <h2 className="text-2xl font-bold mt-0.5">Advisor Console</h2>
                </div>
                <AdvisorPanel datasetId={activeDataset} />
              </div>
            )}
          </>
        )}
      </main>

      <footer className="border-t border-[#CBD5E1] bg-[#FFFFFF] mt-12">
        <div className="mx-auto max-w-[1440px] px-6 py-4 flex flex-wrap items-center justify-between gap-4 font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
          <span className="flex items-center gap-2">
            <Activity className="w-3.5 h-3.5 text-[#1D4ED8]" />
            LOGPULSE // PREDICTIVE INCIDENT INTELLIGENCE PLATFORM
          </span>
          <span>5 LANGGRAPH AGENTS | DRAIN3 | NETWORKX | XGBOOST+SHAP | GROQ</span>
        </div>
      </footer>
    </div>
  );
}
