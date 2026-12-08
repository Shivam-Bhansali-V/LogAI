"use client";

import { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { cyclicApi, type CompareResult, type CompareRow } from "@/lib/cyclic";

const METRICS: Array<{ key: keyof CompareRow; label: string; hint: string }> = [
  { key: "window_f1", label: "Window F1", hint: "harmonic mean of window precision and recall (1-minute windows)" },
  { key: "window_precision", label: "Window precision", hint: "flagged windows that hold a labelled VM's records" },
  { key: "window_recall", label: "Window recall", hint: "abnormal windows that were flagged" },
  { key: "incident_recall_5min", label: "Incident recall (±5 min)", hint: "labelled incidents touched by a flag within 5 minutes" },
  { key: "vm_recall", label: "VM recall", hint: "labelled VMs whose records fall inside flagged windows" },
  { key: "vm_precision", label: "VM precision", hint: "flagged VMs that are labelled abnormal" },
];

function Bar({ v, title }: { v: number | null | undefined; title: string }) {
  const x = typeof v === "number" ? v : 0;
  return (
    <div className="flex items-center gap-2 min-w-[120px]" title={title}>
      <div className="h-2.5 flex-1 bg-[#E2E8F0]">
        <div className="h-2.5 bg-[#1D4ED8]" style={{ width: `${Math.max(0, Math.min(1, x)) * 100}%`, borderRadius: "0 2px 2px 0" }} />
      </div>
      <span className="font-mono-tech text-[11px] w-11 text-right text-[#0F172A]">{v == null ? "–" : x.toFixed(3)}</span>
    </div>
  );
}

function Stat({ label, value, sub }: { label: string; value: React.ReactNode; sub?: string }) {
  return (
    <div className="border-r border-[#CBD5E1] last:border-r-0 px-4 py-3">
      <div className="font-mono-tech text-[10px] uppercase tracking-wider text-[#475569]">{label}</div>
      <div className="text-xl font-bold mt-0.5">{value}</div>
      {sub && <div className="text-[11px] text-[#475569]">{sub}</div>}
    </div>
  );
}

export function ComparisonPanel() {
  const [data, setData] = useState<CompareResult | null>(null);
  const [status, setStatus] = useState("idle");
  const [err, setErr] = useState("");

  const load = useCallback(async () => {
    try {
      const r = await cyclicApi.compare();
      setData(r.result);
      setStatus(r.status);
      setErr(r.error);
      return r.status;
    } catch (e) {
      setErr(e instanceof Error ? e.message : "backend unreachable");
      return "failed";
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  async function rescore() {
    await cyclicApi.runCompare();
    setStatus("running");
    for (let i = 0; i < 300; i++) {
      await new Promise((r) => setTimeout(r, 2000));
      if ((await load()) !== "running") return;
    }
  }

  const rows = data?.rows || [];
  const best = (k: keyof CompareRow) => Math.max(...rows.filter((r) => r.kind !== "baseline").map((r) => Number(r[k] ?? 0)));

  return (
    <div className="space-y-6">
      <section className="border border-[#0F172A] bg-white px-5 py-4 flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
            OPENSTACK (ABNORMAL RUN) · LABELS READ OFFLINE ONLY, AFTER BOTH RUNS
          </div>
          <h2 className="text-2xl font-bold mt-0.5">Accuracy: Linear vs Cyclic Orchestration</h2>
          <p className="text-sm text-[#475569] mt-1 max-w-3xl">
            Both pipelines are scored with the same code on the same one-minute window grid. &quot;Raised&quot; is every anomaly the Sentinel
            proposed; &quot;verified&quot; is what survived the Skeptic, revisions, appeals and the Commander.
          </p>
        </div>
        <button
          onClick={rescore}
          disabled={status === "running"}
          className="inline-flex items-center gap-2 border border-[#0F172A] bg-[#1D4ED8] px-5 py-2 font-mono-tech text-xs font-semibold uppercase tracking-wider text-white hover:bg-[#0F172A] disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${status === "running" ? "animate-spin" : ""}`} />
          {status === "running" ? "Scoring…" : "Re-score latest runs"}
        </button>
      </section>

      {err && <div className="border border-[#DC2626] bg-[#FEF2F2] p-3 font-mono-tech text-xs text-[#DC2626]">{err}</div>}

      {!data ? (
        <div className="border border-[#CBD5E1] bg-white p-10 text-center text-sm text-[#475569]">
          No comparison yet. Run a cyclic case on OpenStack, then click &quot;Re-score latest runs&quot;.
        </div>
      ) : (
        <>
          <div className="grid grid-cols-2 md:grid-cols-5 border border-[#0F172A] bg-white">
            <Stat label="windows" value={data.windows} sub={`${data.window_minutes}-minute`} />
            <Stat label="abnormal windows" value={data.abnormal_windows} sub={`${data.abnormal_records} abnormal records`} />
            <Stat label="incidents" value={data.incidents} sub="30-min gap" />
            <Stat label="labelled VMs" value={data.labelled_vms} />
            <Stat label="scored at" value={<span className="text-sm">{data.evaluated_at.replace("T", " ")}</span>} />
          </div>

          <section className="border border-[#0F172A] bg-white">
            <header className="border-b border-[#CBD5E1] bg-[#F8FAFC] px-4 py-2.5 font-mono-tech text-xs font-bold uppercase tracking-wider">
              <span className="text-[#1D4ED8]">A1</span> Detection accuracy (higher is better · hover a bar for the definition)
            </header>
            <div className="overflow-x-auto">
              <table className="w-full text-[12px]">
                <thead>
                  <tr className="border-b border-[#CBD5E1] font-mono-tech text-[10px] uppercase text-[#475569]">
                    <th className="text-left px-4 py-2">detector</th>
                    {METRICS.map((m) => (
                      <th key={m.key} className="text-left px-2 py-2" title={m.hint}>
                        {m.label}
                      </th>
                    ))}
                    <th className="text-right px-4 py-2">flagged windows</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.name} className={`border-b border-[#F1F5F9] ${r.kind === "cyclic" ? "bg-[#EFF6FF]" : ""}`}>
                      <td className="px-4 py-2 font-semibold whitespace-nowrap">{r.name}</td>
                      {METRICS.map((m) => (
                        <td key={m.key} className="px-2 py-2">
                          <Bar v={r[m.key] as number} title={`${r.name} · ${m.label}: ${r[m.key] ?? "n/a"}${Number(r[m.key] ?? -1) === best(m.key) ? " (best)" : ""}`} />
                        </td>
                      ))}
                      <td className="px-4 py-2 text-right font-mono-tech">{r.flagged_windows}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="px-4 py-2 font-mono-tech text-[10px] text-[#475569] border-t border-[#E2E8F0]">
              chance at the linear flag rate: precision {data.chance_at_linear_rate.window_precision ?? "–"} · incident recall{" "}
              {data.chance_at_linear_rate.incident_recall ?? "–"}
            </div>
          </section>

          <section className="border border-[#0F172A] bg-white">
            <header className="border-b border-[#CBD5E1] bg-[#F8FAFC] px-4 py-2.5 font-mono-tech text-xs font-bold uppercase tracking-wider">
              <span className="text-[#1D4ED8]">A2</span> Quality of the cyclic orchestration (label-free)
            </header>
            <div className="overflow-x-auto">
              <table className="w-full text-[12px]">
                <thead>
                  <tr className="border-b border-[#CBD5E1] font-mono-tech text-[10px] uppercase text-[#475569]">
                    <th className="text-left px-4 py-2">measure</th>
                    {data.quality.map((q) => (
                      <th key={q.run_id} className="text-left px-3 py-2">
                        {q.llm_calls ? "Groq LLM" : "offline"} · {q.run_id.slice(-6)}
                      </th>
                    ))}
                    <th className="text-left px-3 py-2">what it shows</th>
                  </tr>
                </thead>
                <tbody>
                  {QUALITY_ROWS.map(([k, label, why]) => (
                    <tr key={k} className="border-b border-[#F1F5F9]">
                      <td className="px-4 py-1.5 font-semibold">{label}</td>
                      {data.quality.map((q) => (
                        <td key={q.run_id} className="px-3 py-1.5 font-mono-tech">
                          {fmt(q[k])}
                        </td>
                      ))}
                      <td className="px-3 py-1.5 text-[#475569]">{why}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <ul className="list-disc pl-5 text-[12px] text-[#475569] space-y-1">
            {data.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

const QUALITY_ROWS: Array<[string, string, string]> = [
  ["claims_raised", "Claims raised", "anomaly / hypothesis / forecast claims proposed"],
  ["claims_verified", "Claims verified", "what survived every check"],
  ["skeptic_filter_rate", "Skeptic filter rate", "share of raised anomalies the loop threw out"],
  ["revised_then_verified", "Revised → verified", "claims fixed by their author after a challenge"],
  ["guardrail_pass_rate", "Guardrail pass rate", "share of guardrail checks that passed"],
  ["self_corrections_that_changed_output", "Self-corrections that changed output", "draft → verifier → redraft loops that fixed something"],
  ["report_unsupported_claims", "Unsupported claims in report", "factual claims the Verifier could not back (0 = fully grounded)"],
  ["integrity_ok", "Log integrity", "input unchanged during the run (hash check)"],
  ["forecast_brier", "Forecast Brier score", "lower is better; 0 = perfect"],
  ["appeals", "Appeals filed", "authors contesting a rejection"],
  ["appeals_granted", "Appeals granted", "Commander accepted new evidence"],
  ["disputes", "Sentinel ⇄ Forecaster disputes", "disagreements resolved by arbitration"],
  ["back_edges_fired", "Back edges exercised (of 8)", "how much of the cycle the run actually used"],
  ["root_cause", "Root cause", "final, after the human gate"],
  ["root_cause_confidence", "Root-cause confidence", "threshold 0.55"],
  ["rounds", "Router rounds", "agent steps"],
  ["llm_calls", "LLM calls", "cost"],
  ["seconds", "Seconds", "wall time"],
];

function fmt(v: unknown): string {
  if (v == null) return "–";
  if (typeof v === "object") return Object.entries(v as Record<string, unknown>).map(([k, x]) => `${k} ${x}`).join(", ");
  if (typeof v === "boolean") return v ? "ok" : "FAIL";
  return String(v);
}
