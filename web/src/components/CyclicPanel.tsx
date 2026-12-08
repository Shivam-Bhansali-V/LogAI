"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CheckCircle2, GitBranch, Play, ShieldCheck, ThumbsDown, ThumbsUp, XCircle } from "lucide-react";
import { AgentLoopDiagram } from "@/components/AgentLoopDiagram";
import { AskAdvisor, NarratorPanel } from "@/components/LiveNarration";
import { cyclicApi, type Claim, type CyclicJob, type CyclicStep, type CyclicSummary, type RunDetail } from "@/lib/cyclic";

const AGENT_COLOR: Record<string, string> = {
  ingest: "#475569",
  sentinel: "#0E7490",
  investigator: "#7C3AED",
  forecaster: "#B45309",
  skeptic: "#BE123C",
  commander: "#047857",
  reality: "#1D4ED8",
  human: "#0F172A",
  precursor: "#9333EA",
  advisor: "#0369A1",
};

const STATUS_STYLE: Record<string, string> = {
  verified: "bg-[#059669] text-white border-[#059669]",
  new: "bg-[#EFF6FF] text-[#1D4ED8] border-[#1D4ED8]",
  revised: "bg-[#EFF6FF] text-[#1D4ED8] border-[#1D4ED8]",
  challenged: "bg-[#FFFBEB] text-[#B45309] border-[#D97706]",
  reopened: "bg-[#FFFBEB] text-[#B45309] border-[#D97706]",
  awaiting_detail: "bg-[#F5F3FF] text-[#7C3AED] border-[#7C3AED]",
  appealed: "bg-[#F5F3FF] text-[#7C3AED] border-[#7C3AED]",
  rejected: "bg-[#FEF2F2] text-[#DC2626] border-[#DC2626]",
  rejected_final: "bg-[#E2E8F0] text-[#475569] border-[#CBD5E1]",
  superseded: "bg-[#E2E8F0] text-[#475569] border-[#CBD5E1]",
};

const EDGE_LABEL: Record<string, string> = {
  "1": "Skeptic → author → Skeptic",
  "2": "Investigator → Sentinel → Investigator",
  "3": "Investigator → Forecaster",
  "4": "Sentinel ⇄ Forecaster dispute",
  "5": "Commander → any agent (REOPEN)",
  "6": "Author → Commander appeal",
  "7": "Human → Commander → agents",
  "8": "Reality → Forecaster → Skeptic",
};

function Md({ text }: { text: string }) {
  return (
    <>
      {text.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
        part.startsWith("**") && part.endsWith("**") ? <strong key={i}>{part.slice(2, -2)}</strong> : <span key={i}>{part}</span>
      )}
    </>
  );
}

function Label({ children }: { children: React.ReactNode }) {
  return <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-[#475569]">{children}</div>;
}

function Panel({ title, code, children, right }: { title: string; code: string; children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <section className="border border-[#0F172A] bg-white">
      <header className="flex items-center justify-between border-b border-[#CBD5E1] bg-[#F8FAFC] px-4 py-2.5">
        <div className="flex items-center gap-2 font-mono-tech text-xs font-semibold uppercase tracking-wider">
          <span className="text-[#1D4ED8]">{code}</span>
          <span>{title}</span>
        </div>
        {right}
      </header>
      <div className="p-4">{children}</div>
    </section>
  );
}

function StatusBadge({ s }: { s: string }) {
  return (
    <span className={`inline-block border px-1.5 py-0.5 font-mono-tech text-[10px] font-semibold uppercase ${STATUS_STYLE[s] || "border-[#0F172A]"}`}>
      {s.replace("_", " ")}
    </span>
  );
}

function AgentTag({ a }: { a: string }) {
  return (
    <span className="inline-block px-1.5 py-0.5 font-mono-tech text-[10px] font-bold uppercase text-white" style={{ background: AGENT_COLOR[a] || "#0F172A" }}>
      {a}
    </span>
  );
}

function Kpi({ label, value, tone }: { label: string; value: React.ReactNode; tone?: string }) {
  return (
    <div className="border-r border-[#CBD5E1] last:border-r-0 px-4 py-3">
      <Label>{label}</Label>
      <div className="mt-1 text-xl font-bold truncate" style={{ color: tone }}>
        {value}
      </div>
    </div>
  );
}

function stepCounts(steps: CyclicStep[]): Record<string, number> {
  const c: Record<string, number> = {};
  for (const s of steps) c[s.agent] = (c[s.agent] || 0) + 1;
  return c;
}

function ClaimCard({ c }: { c: Claim }) {
  const [open, setOpen] = useState(false);
  const failed = c.checks.filter((k) => !k.ok);
  return (
    <div className="border border-[#CBD5E1] bg-white">
      <button onClick={() => setOpen(!open)} className="w-full text-left px-3 py-2 hover:bg-[#F8FAFC]">
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono-tech text-[11px] font-bold">{c.id}</span>
          <div className="flex items-center gap-1.5">
            <span className="font-mono-tech text-[10px] text-[#475569]">v{c.version}</span>
            <StatusBadge s={c.status} />
          </div>
        </div>
        <div className="mt-1 text-[12px] leading-snug text-[#0F172A] line-clamp-2">{c.statement}</div>
        <div className="mt-1.5 flex items-center gap-2">
          <div className="h-1.5 flex-1 bg-[#E2E8F0]">
            <div className="h-1.5 bg-[#0F172A]" style={{ width: `${Math.round(c.confidence * 100)}%` }} />
          </div>
          <span className="font-mono-tech text-[10px]">{c.confidence.toFixed(2)}</span>
        </div>
      </button>
      {open && (
        <div className="border-t border-[#CBD5E1] bg-[#F8FAFC] px-3 py-2 space-y-2 text-[11px]">
          {c.evidence_line_ids.length > 0 && (
            <div className="font-mono-tech text-[10px] text-[#475569]">evidence: {c.evidence_line_ids.slice(0, 8).map((i) => `L${i}`).join(", ")}</div>
          )}
          {c.checks.length > 0 && (
            <div>
              <Label>latest skeptic checks</Label>
              <ul className="mt-1 space-y-0.5">
                {c.checks.map((k, i) => (
                  <li key={i} className="flex gap-1.5">
                    {k.ok ? <CheckCircle2 className="w-3 h-3 mt-0.5 text-[#059669] shrink-0" /> : <XCircle className="w-3 h-3 mt-0.5 text-[#DC2626] shrink-0" />}
                    <span>
                      <b>{k.name}</b> — {k.detail}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div>
            <Label>history</Label>
            <ol className="mt-1 space-y-0.5 font-mono-tech text-[10px]">
              {c.history.map((h, i) => (
                <li key={i}>
                  r{h.round} · <b>{h.by}</b> · {h.event}
                  {h.note ? <span className="text-[#475569]"> — {h.note.slice(0, 140)}</span> : null}
                </li>
              ))}
            </ol>
          </div>
          {failed.length === 0 && c.checks.length > 0 && <div className="text-[#059669] font-mono-tech text-[10px]">all checks pass</div>}
        </div>
      )}
    </div>
  );
}

export function CyclicPanel({ datasetId }: { datasetId: string }) {
  const [opts, setOpts] = useState<{ datasets: Array<{ id: string; name: string; available: boolean }>; llm_available: boolean; model: string } | null>(null);
  const [replay, setReplay] = useState("0.6,0.8,1.0");
  const [human, setHuman] = useState("web");
  const [useLlm, setUseLlm] = useState(true);
  const [runs, setRuns] = useState<CyclicSummary[]>([]);
  const [job, setJob] = useState<CyclicJob | null>(null);
  const [liveSteps, setLiveSteps] = useState<CyclicStep[]>([]);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [err, setErr] = useState("");
  const [note, setNote] = useState("");
  const [traceFilter, setTraceFilter] = useState("all");
  const stepsRef = useRef<CyclicStep[]>([]);

  const loadRun = useCallback(async (runId: string) => {
    setErr("");
    try {
      setDetail(await cyclicApi.run(runId));
    } catch (e) {
      setErr(e instanceof Error ? e.message : "failed to load run");
    }
  }, []);

  useEffect(() => {
    cyclicApi.options().then(setOpts).catch((e) => setErr(`Backend unreachable on :8000 (${e.message})`));
  }, []);

  useEffect(() => {
    setDetail(null);
    cyclicApi
      .runs()
      .then((r) => {
        const mine = r.runs.filter((x) => x.dataset_id === datasetId);
        setRuns(mine);
        if (mine[0]) loadRun(mine[0].run_id);
      })
      .catch(() => undefined);
  }, [datasetId, loadRun]);

  async function start() {
    setErr("");
    setDetail(null);
    stepsRef.current = [];
    setLiveSteps([]);
    try {
      const res = await cyclicApi.start({ dataset_id: datasetId, replay: replay.split(",").map(Number), human, use_llm: useLlm });
      poll(res.job_id);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "could not start");
    }
  }

  async function poll(jobId: string) {
    while (true) {
      const st = await cyclicApi.status(jobId, stepsRef.current.length);
      stepsRef.current = [...stepsRef.current, ...st.steps];
      setLiveSteps(stepsRef.current);
      setJob(st);
      if (st.status === "completed") {
        const r = await cyclicApi.runs();
        setRuns(r.runs.filter((x) => x.dataset_id === st.dataset_id));
        await loadRun(st.run_id);
        setJob(null);
        return;
      }
      if (st.status === "failed") {
        setErr(st.error);
        setJob(null);
        return;
      }
      await new Promise((r) => setTimeout(r, 800));
    }
  }

  async function decide(decision: "approve" | "reject") {
    if (!job) return;
    await cyclicApi.approve(job.job_id, decision, note || (decision === "reject" ? "Operator rejected the recommended action" : "approved in console"));
    setNote("");
  }

  const running = Boolean(job);
  const c = detail?.case;
  const claims = useMemo(() => Object.values(c?.claims || {}), [c]);
  const counts = useMemo(() => stepCounts(running ? liveSteps : c?.trace || []), [running, liveSteps, c]);
  const guardRows = useMemo(() => {
    const m = new Map<string, { agent: string; name: string; pass: number; fail: number; last: string }>();
    for (const g of c?.guardrails || []) {
      const k = `${g.agent}|${g.guardrail}`;
      const row = m.get(k) || { agent: g.agent, name: g.guardrail, pass: 0, fail: 0, last: "" };
      if (g.passed) row.pass++;
      else {
        row.fail++;
        row.last = g.detail;
      }
      if (!row.last) row.last = g.detail;
      m.set(k, row);
    }
    return [...m.values()];
  }, [c]);
  const maxEdge = Math.max(1, ...Object.values(detail?.summary.back_edges || { x: 1 }));
  const rc = c?.report.root_cause;
  const rcClaim = claims.find((x) => x.kind === "hypothesis" && x.status === "verified" && x.scope === rc?.service);
  const trace = (c?.trace || []).filter((t) => traceFilter === "all" || t.agent === traceFilter);

  return (
    <div className="space-y-6">
      <section className="border border-[#0F172A] bg-white px-5 py-4 flex flex-col xl:flex-row xl:items-end justify-between gap-4">
        <div>
          <Label>CYCLIC ORCHESTRATION · ROUTER + 8 AGENTS · {opts?.llm_available ? `GROQ ${opts.model}` : "LLM OFFLINE"}</Label>
          <h2 className="text-2xl font-bold mt-0.5">Self-Correcting Agent Loop</h2>
          <p className="mt-1 text-sm text-[#475569] max-w-2xl">
            Runs on the dataset selected above. Agents raise claims, the Skeptic challenges them, authors revise or appeal, the
            Commander reopens weak ones, the Advisor briefs you and you approve or reject the action.
          </p>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          {[
            { label: "REPLAY", value: replay, set: setReplay, options: [["0.6,0.8,1.0", "60 → 80 → 100 %"], ["0.5,1.0", "50 → 100 %"], ["1.0", "single pass"]] },
            { label: "HUMAN GATE", value: human, set: setHuman, options: [["web", "Human: you decide"], ["commander", "Leave it to Commander"], ["reject-once", "Simulated: reject once"], ["approve", "Auto-approve"]] },
          ].map((f) => (
            <div key={f.label} className="flex flex-col gap-1">
              <Label>{f.label}</Label>
              <select
                value={f.value}
                disabled={running}
                onChange={(e) => f.set(e.target.value)}
                className="border border-[#0F172A] bg-[#F8FAFC] px-3 py-2 font-mono-tech text-xs font-semibold outline-none min-w-[180px]"
              >
                {f.options.map(([v, l]) => (
                  <option key={v} value={v}>
                    {l}
                  </option>
                ))}
              </select>
            </div>
          ))}
          <label className="flex items-center gap-2 border border-[#0F172A] bg-[#F8FAFC] px-3 py-2 font-mono-tech text-xs font-semibold">
            <input type="checkbox" checked={useLlm} disabled={running || !opts?.llm_available} onChange={(e) => setUseLlm(e.target.checked)} />
            GROQ LLM
          </label>
          <button
            onClick={start}
            disabled={running}
            className="inline-flex items-center gap-2 border border-[#0F172A] bg-[#1D4ED8] px-5 py-2 font-mono-tech text-xs font-semibold uppercase tracking-wider text-white hover:bg-[#0F172A] disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? `Agents working… ${job?.status === "awaiting_approval" ? "(your call)" : ""}` : "Run agents"}
          </button>
          <div className="flex flex-col gap-1">
            <Label>PAST RUNS ({runs.length})</Label>
            <select
              value={detail?.summary.run_id || ""}
              disabled={running || !runs.length}
              onChange={(e) => loadRun(e.target.value)}
              className="border border-[#0F172A] bg-white px-3 py-2 font-mono-tech text-xs outline-none min-w-[260px]"
            >
              {!runs.length && <option value="">no runs on this dataset yet</option>}
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id.slice(-15)} · {r.root_cause || "no root cause"} · {r.llm_calls} LLM
                </option>
              ))}
            </select>
          </div>
        </div>
      </section>

      <div className="space-y-6">
        {err && <div className="border border-[#DC2626] bg-[#FEF2F2] p-3 font-mono-tech text-xs text-[#DC2626]">{err}</div>}

        {/* ------------------------------------------------ live run */}
        {running && job && (
          <div className="grid grid-cols-1 xl:grid-cols-5 gap-6">
            <div className="xl:col-span-3 space-y-6">
              <Panel code="LIVE" title={`Router loop · ${job.run_id}`} right={<span className="font-mono-tech text-[11px]">{job.elapsed}s</span>}>
                <AgentLoopDiagram counts={counts} active={job.pending_approval ? "human" : liveSteps[liveSteps.length - 1]?.agent} />
                <div className="mt-3 grid grid-cols-4 border border-[#CBD5E1]">
                  <Kpi label="round" value={liveSteps.length} />
                  <Kpi label="open claims" value={liveSteps[liveSteps.length - 1]?.open_claims ?? "–"} />
                  <Kpi label="llm calls" value={liveSteps[liveSteps.length - 1]?.llm_calls ?? 0} />
                  <Kpi label="visible until" value={<span className="text-sm">{(liveSteps[liveSteps.length - 1]?.visible_until || "").slice(11, 19) || "–"}</span>} />
                </div>
              </Panel>
              {job.pending_approval && (
                <section className="border-2 border-[#1D4ED8] bg-white p-5 space-y-3">
                  <div className="flex items-center gap-2 font-mono-tech text-xs font-bold uppercase text-[#1D4ED8]">
                    <ShieldCheck className="w-4 h-4" /> Human approval required · graph paused at interrupt()
                  </div>
                  <div className="text-lg font-bold">
                    Root cause: {job.pending_approval.root_cause || "none"} · confidence {job.pending_approval.confidence}
                  </div>
                  {job.pending_approval.plain && job.pending_approval.plain.length > 0 && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                      {job.pending_approval.plain.map((p) => (
                        <div key={p.heading} className="border border-[#BFDBFE] bg-[#EFF6FF] p-3">
                          <div className="font-mono-tech text-[10px] font-bold uppercase text-[#1D4ED8]">Advisor · {p.heading}</div>
                          <div className="text-sm mt-1">{p.text}</div>
                        </div>
                      ))}
                    </div>
                  )}
                  <details>
                    <summary className="cursor-pointer font-mono-tech text-[11px] uppercase text-[#475569]">Commander&apos;s technical summary</summary>
                    <p className="text-sm text-[#334155] whitespace-pre-line mt-2"><Md text={job.pending_approval.summary} /></p>
                  </details>
                  <ul className="list-disc pl-5 text-sm">
                    {job.pending_approval.recommendations.map((r) => (
                      <li key={r}>{r}</li>
                    ))}
                  </ul>
                  <input
                    value={note}
                    onChange={(e) => setNote(e.target.value)}
                    placeholder="Operator note (a rejection reopens the root cause and the Investigator must propose an alternative)"
                    className="w-full border border-[#0F172A] px-3 py-2 text-sm outline-none"
                  />
                  <div className="flex gap-3">
                    <button onClick={() => decide("approve")} className="inline-flex items-center gap-2 border border-[#059669] bg-[#059669] px-4 py-2 font-mono-tech text-xs font-bold uppercase text-white">
                      <ThumbsUp className="w-3.5 h-3.5" /> Approve
                    </button>
                    <button onClick={() => decide("reject")} className="inline-flex items-center gap-2 border border-[#DC2626] bg-white px-4 py-2 font-mono-tech text-xs font-bold uppercase text-[#DC2626]">
                      <ThumbsDown className="w-3.5 h-3.5" /> Reject
                    </button>
                  </div>
                </section>
              )}
              <AskAdvisor jobId={job.job_id} llm={Boolean(opts?.llm_available)} />
            </div>
            <div className="xl:col-span-2 space-y-6">
              <NarratorPanel steps={liveSteps} jobId={job.job_id} running llm={Boolean(opts?.llm_available)} />
              <Panel code="FEED" title="Router decisions">
                <ol className="max-h-[560px] overflow-y-auto space-y-2">
                  {[...liveSteps].reverse().map((s, i) => (
                    <li key={i} className="border-l-2 pl-3" style={{ borderColor: AGENT_COLOR[s.agent] }}>
                      <div className="flex items-center gap-2">
                        <span className="font-mono-tech text-[10px] text-[#475569]">#{s.step}</span>
                        <AgentTag a={s.agent} />
                        <span className="font-mono-tech text-[10px] text-[#475569] truncate">← {s.reason}</span>
                      </div>
                      <div className="text-[12px] mt-0.5">{s.action}</div>
                    </li>
                  ))}
                </ol>
              </Panel>
            </div>
          </div>
        )}

        {/* ------------------------------------------------ finished run */}
        {!running && c && detail && (
          <>
            <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 border border-[#0F172A] bg-white">
              <Kpi label="root cause" value={<span className="text-base">{rc?.service || "none"}</span>} />
              <Kpi
                label="confidence"
                value={c.report.overall_confidence?.toFixed(3)}
                tone={c.report.low_confidence ? "#DC2626" : c.report.overall_confidence >= 0.55 ? "#059669" : "#D97706"}
              />
              <Kpi label="rounds" value={detail.summary.rounds} />
              <Kpi label="verified anomalies" value={c.report.anomalies.length} />
              <Kpi label="claims raised" value={claims.length} />
              <Kpi label="llm calls" value={`${c.llm_calls}${c.llm_errors.length ? ` (${c.llm_errors.length} err)` : ""}`} />
              <Kpi label="elapsed" value={`${detail.summary.elapsed_s}s`} />
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
              <NarratorPanel steps={c.trace} runId={detail.summary.run_id} running={false} llm={Boolean(opts?.llm_available)} />
              <AskAdvisor runId={detail.summary.run_id} llm={Boolean(opts?.llm_available)} />
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-5 gap-6">
              <div className="xl:col-span-3">
                <Panel code="01" title="Agent loop">
                  <AgentLoopDiagram counts={counts} />
                </Panel>
              </div>
              <div className="xl:col-span-2">
                <Panel code="02" title="Back edges exercised" right={<GitBranch className="w-4 h-4" />}>
                  <ul className="space-y-2.5">
                    {Object.entries(detail.summary.back_edges).map(([k, v]) => {
                      const n = k.split(" ")[0];
                      return (
                        <li key={k}>
                          <div className="flex justify-between text-[12px]">
                            <span>
                              <span className="font-mono-tech text-[#1D4ED8] mr-1.5">{n}</span>
                              {EDGE_LABEL[n] || k}
                            </span>
                            <span className="font-mono-tech font-bold">{v}</span>
                          </div>
                          <div className="h-1.5 bg-[#E2E8F0] mt-1">
                            <div className={`h-1.5 ${v ? "bg-[#0F172A]" : ""}`} style={{ width: `${(v / maxEdge) * 100}%` }} />
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </Panel>
              </div>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
              <Panel
                code="03"
                title="Executive summary (Commander)"
                right={
                  <span className="font-mono-tech text-[10px] text-[#475569]">
                    {c.report.summary_source} · {c.report.report_validation.claims} claims checked · {c.report.report_validation.unsupported} removed · integrity{" "}
                    {c.report.integrity_ok ? "ok" : "FAIL"}
                  </span>
                }
              >
                {c.advice?.sections && c.advice.sections.length > 0 && (
                  <div className="mb-4 grid grid-cols-1 md:grid-cols-2 gap-2">
                    {c.advice.sections.map((p) => (
                      <div key={p.heading} className="border border-[#BFDBFE] bg-[#EFF6FF] p-2.5">
                        <div className="font-mono-tech text-[10px] font-bold uppercase text-[#1D4ED8]">Advisor · {p.heading}</div>
                        <div className="text-[13px] mt-0.5">{p.text}</div>
                      </div>
                    ))}
                    <div className="md:col-span-2 font-mono-tech text-[10px] text-[#475569]">
                      plain-language brief · verifier {c.advice.verified ? "passed" : `removed ${c.advice.removed} sentence(s)`}
                    </div>
                  </div>
                )}
                <Label>commander&apos;s technical summary</Label>
                <p className="text-sm leading-relaxed whitespace-pre-line mt-1"><Md text={c.report.executive_summary} /></p>
                <div className="mt-4 space-y-2">
                  <Label>recommendations</Label>
                  {c.report.recommendations.map((r) => (
                    <div key={r.playbook_id} className="border border-[#CBD5E1] p-2.5">
                      <div className="flex justify-between text-sm font-semibold">
                        <span>
                          {r.title} → <code className="font-mono-tech text-xs">{r.target}</code>
                        </span>
                        <span className="font-mono-tech text-[10px]">
                          {r.priority} · {r.confidence}
                        </span>
                      </div>
                      <div className="text-[12px] text-[#475569] mt-0.5">{r.action}</div>
                      <div className="font-mono-tech text-[10px] text-[#475569] mt-1">evidence: {r.cited_line_ids.map((i) => `L${i}`).join(", ")}</div>
                    </div>
                  ))}
                </div>
                {c.human_decisions.length > 0 && (
                  <div className="mt-4">
                    <Label>human gate</Label>
                    <ul className="mt-1 space-y-1">
                      {c.human_decisions.map((h, i) => (
                        <li key={i} className="text-[12px] flex gap-2">
                          <span className={`font-mono-tech font-bold uppercase ${h.decision.startsWith("rej") ? "text-[#DC2626]" : "text-[#059669]"}`}>{h.decision}</span>
                          <span className="font-mono-tech text-[10px] uppercase text-[#475569] border border-[#CBD5E1] px-1 self-start">{h.by === "commander" ? "commander" : "operator"}</span>
                          <span>
                            {h.root_cause} — {h.note}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </Panel>

              <Panel code="04" title="Root cause (Investigator)">
                {rc ? (
                  <div className="space-y-3">
                    <div className="flex items-baseline justify-between">
                      <div className="text-xl font-bold">{rc.service}</div>
                      <div className="font-mono-tech text-xs">
                        conf {rc.confidence} · v{rc.versions}
                      </div>
                    </div>
                    <div className="font-mono-tech text-[11px] text-[#475569]">first trouble {rc.earliest_onset}</div>
                    {rcClaim?.data.narrative && <p className="text-sm leading-relaxed whitespace-pre-line"><Md text={rcClaim.data.narrative} /></p>}
                    {rc.prediction_test?.claim && (
                      <div className={`border p-2.5 text-[12px] ${rc.prediction_test.result === "confirmed" ? "border-[#059669] bg-[#ECFDF5]" : "border-[#D97706] bg-[#FFFBEB]"}`}>
                        <Label>falsification test (Forecaster)</Label>
                        <div className="mt-1">
                          {rc.prediction_test.claim} → <b className="uppercase">{rc.prediction_test.result}</b> ({rc.prediction_test.observed_bad} bad vs{" "}
                          {rc.prediction_test.expected_bad} expected)
                        </div>
                      </div>
                    )}
                    <div>
                      <Label>candidates</Label>
                      <div className="mt-1 flex flex-wrap gap-2">
                        {(rcClaim?.data.candidates || []).map((x: { service: string; score: number }) => (
                          <span
                            key={x.service}
                            className={`border px-2 py-0.5 font-mono-tech text-[11px] ${c.rejected_services.includes(x.service) ? "line-through text-[#94A3B8] border-[#CBD5E1]" : "border-[#0F172A]"}`}
                          >
                            {x.service} {x.score}
                          </span>
                        ))}
                      </div>
                    </div>
                    <div>
                      <Label>evidence</Label>
                      <ul className="mt-1 space-y-0.5 font-mono-tech text-[10px] text-[#334155] max-h-40 overflow-y-auto">
                        {c.report.evidence.slice(0, 8).map((e) => (
                          <li key={e} className="truncate">
                            {e}
                          </li>
                        ))}
                      </ul>
                    </div>
                  </div>
                ) : (
                  <div className="text-sm text-[#475569]">No root cause survived the Skeptic.</div>
                )}
              </Panel>
            </div>

            <Panel code="05" title="Claims board — click a claim for checks and history">
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                {(["anomaly", "hypothesis", "forecast"] as const).map((k) => {
                  const list = claims.filter((x) => x.kind === k);
                  return (
                    <div key={k}>
                      <div className="flex items-center justify-between mb-2">
                        <span className="font-mono-tech text-xs font-bold uppercase">
                          {k === "anomaly" ? "Anomalies · Sentinel" : k === "hypothesis" ? "Hypotheses · Investigator" : "Forecasts · Forecaster"}
                        </span>
                        <span className="font-mono-tech text-[10px] text-[#475569]">
                          {list.filter((x) => x.status === "verified").length} verified / {list.length}
                        </span>
                      </div>
                      <div className="space-y-2 max-h-[520px] overflow-y-auto pr-1">
                        {list.map((x) => (
                          <ClaimCard key={x.id} c={x} />
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            </Panel>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
              <Panel code="06" title="Guardrails">
                <table className="w-full text-[12px]">
                  <thead>
                    <tr className="text-left font-mono-tech text-[10px] uppercase text-[#475569] border-b border-[#CBD5E1]">
                      <th className="py-1.5">agent</th>
                      <th>guardrail</th>
                      <th className="text-right">pass</th>
                      <th className="text-right">fail</th>
                    </tr>
                  </thead>
                  <tbody>
                    {guardRows.map((g) => (
                      <tr key={g.agent + g.name} className="border-b border-[#F1F5F9]" title={g.last}>
                        <td className="py-1.5">
                          <AgentTag a={g.agent} />
                        </td>
                        <td className="font-mono-tech">{g.name}</td>
                        <td className="text-right font-mono-tech text-[#059669]">{g.pass}</td>
                        <td className="text-right font-mono-tech text-[#DC2626]">{g.fail || ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Panel>

              <Panel code="P" title="Precursor Analyst · templates that come before trouble">
                {(c.precursors || []).length === 0 ? (
                  <p className="text-sm text-[#475569]">
                    No template passed the significance test (one-sided binomial, Bonferroni-corrected, p &lt; 0.05) against the{" "}
                    {claims.filter((x) => x.kind === "anomaly" && x.status === "verified").length} verified incident(s). The Forecaster used no precursor term.
                  </p>
                ) : (
                  <table className="w-full text-[12px]">
                    <thead className="font-mono-tech text-[10px] uppercase text-[#475569]">
                      <tr><th className="text-left">template</th><th>lift</th><th>hit rate</th><th>lead</th><th>p</th></tr>
                    </thead>
                    <tbody>
                      {c.precursors.map((p) => (
                        <tr key={p.event_id} className="border-t border-[#E2E8F0]">
                          <td className="py-1 pr-2">E{p.event_id} · {p.template.slice(0, 70)}</td>
                          <td className="text-center">{p.lift}</td>
                          <td className="text-center">{p.hit_rate}</td>
                          <td className="text-center">{p.median_lead_minutes}m</td>
                          <td className="text-center">{p.p_value}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </Panel>
              <Panel code="07" title="Self-corrections, forecasts vs reality, disputes">
                <div className="space-y-4 text-[12px]">
                  <div>
                    <Label>
                      self-correction loops ({c.self_corrections.length}, {c.self_corrections.filter((s) => s.corrected).length} corrected)
                    </Label>
                    <ul className="mt-1 space-y-0.5 max-h-36 overflow-y-auto">
                      {c.self_corrections
                        .filter((s) => s.corrected)
                        .map((s, i) => (
                          <li key={i} className="font-mono-tech text-[11px]">
                            <AgentTag a={s.agent === "pathologist" ? "sentinel" : s.agent} /> r{s.round} · {s.iterations} iterations
                            {s.unsupported_per_iteration ? ` · unsupported per draft ${JSON.stringify(s.unsupported_per_iteration)}` : ""}
                            {s.claim ? ` · ${s.claim}` : ""}
                          </li>
                        ))}
                    </ul>
                  </div>
                  <div>
                    <Label>past forecasts scored against reality (calibration {c.forecaster_calibration})</Label>
                    <table className="w-full mt-1 font-mono-tech text-[11px]">
                      <tbody>
                        {c.forecast_scores.map((s) => (
                          <tr key={s.forecast} className="border-b border-[#F1F5F9]">
                            <td className="py-0.5">{s.service}</td>
                            <td>p {s.p}</td>
                            <td>{s.outcome ? "happened" : "did not happen"}</td>
                            <td className="text-right">Brier {s.brier}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {c.disputes.map((d) => (
                    <div key={d.id} className="border border-[#CBD5E1] p-2">
                      <Label>dispute {d.id} on {d.scope}</Label>
                      <ol className="mt-1 list-decimal pl-4 space-y-0.5">
                        {d.notes.map((n, i) => (
                          <li key={i}>{n}</li>
                        ))}
                      </ol>
                    </div>
                  ))}
                  {c.appeals.map((a) => (
                    <div key={a.id} className="text-[11px]">
                      appeal {a.id} on {a.claim_id}: {a.argument} → <b>{a.status}</b>
                    </div>
                  ))}
                  {detail.evaluation?.available && (
                    <div className="border-t border-[#CBD5E1] pt-2 text-[11px] text-[#475569]">
                      Offline label check (read after the run): {detail.evaluation.labelled_vms_flagged.length} of {detail.evaluation.labelled_vms.length} labelled
                      VMs inside verified anomaly windows.
                    </div>
                  )}
                </div>
              </Panel>
            </div>

            <Panel
              code="08"
              title="Router trace"
              right={
                <select value={traceFilter} onChange={(e) => setTraceFilter(e.target.value)} className="border border-[#0F172A] px-2 py-1 font-mono-tech text-[11px]">
                  {["all", ...Object.keys(counts)].map((a) => (
                    <option key={a}>{a}</option>
                  ))}
                </select>
              }
            >
              <div className="max-h-[480px] overflow-y-auto">
                <table className="w-full text-[12px]">
                  <thead className="sticky top-0 bg-white">
                    <tr className="text-left font-mono-tech text-[10px] uppercase text-[#475569] border-b border-[#CBD5E1]">
                      <th className="py-1.5 w-10">#</th>
                      <th className="w-28">agent</th>
                      <th className="w-72">why the router chose it</th>
                      <th>what it did</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trace.map((t, i) => (
                      <tr key={i} className="border-b border-[#F1F5F9] align-top">
                        <td className="py-1.5 font-mono-tech text-[#475569]">{t.step}</td>
                        <td>
                          <AgentTag a={t.agent} />
                        </td>
                        <td className="text-[#475569] pr-3">{t.reason}</td>
                        <td>{t.action}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </>
        )}

        {!running && !detail && !err && (
          <div className="border border-[#0F172A] bg-white p-14 text-center space-y-2">
            <div className="text-2xl font-bold">No run yet</div>
            <p className="font-mono-tech text-xs text-[#475569]">Pick a dataset and click &quot;Run agents&quot;.</p>
          </div>
        )}
      </div>
    </div>
  );
}
