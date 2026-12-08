"use client";

import { useState } from "react";
import { ArrowUpRight, Terminal, Wrench } from "lucide-react";
import { api, type AdvisorResponse } from "@/lib/api";

const EXAMPLES = [
  "Why is error rate high and what is the root cause?",
  "Which service is most at risk of failing next?",
  "What preventive actions should I take right now?",
  "Summarize the top anomalies with timestamps and evidence.",
];

export function AdvisorPanel({ datasetId }: { datasetId: string }) {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState<Array<{ q: string; res: AdvisorResponse }>>([]);
  const [error, setError] = useState("");

  async function submit(q: string) {
    const trimmed = q.trim();
    if (!trimmed || loading) return;
    setLoading(true);
    setError("");
    try {
      const res = await api.askAdvisor(datasetId, trimmed);
      setHistory((prev) => [{ q: trimmed, res }, ...prev]);
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Advisor request failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="border border-[#0F172A] bg-[#FFFFFF] p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
            AGENT 5 // GROQ TOOL-CALLING DIAGNOSTIC ENGINE (BOUNDED EVIDENCE QUERIES)
          </div>
          <span className="border border-[#0F172A] bg-[#0F172A] px-2.5 py-0.5 font-mono-tech text-[10px] text-[#FFFFFF]">
            7 EVIDENCE TOOLS ACTIVE
          </span>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            submit(question);
          }}
          className="flex flex-col sm:flex-row gap-3"
        >
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Query anomalies, root cause, risk drivers, or recommended playbooks..."
            className="flex-1 border border-[#0F172A] bg-[#F8FAFC] px-4 py-2.5 text-sm text-[#0F172A] placeholder:text-[#64748B] outline-none focus:bg-[#FFFFFF]"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center justify-center gap-2 border border-[#0F172A] bg-[#1D4ED8] px-6 py-2.5 font-mono-tech text-xs font-semibold uppercase tracking-wider text-[#FFFFFF] hover:bg-[#0F172A] transition-colors disabled:opacity-50"
          >
            {loading ? "EXECUTING..." : "RUN QUERY"}
            <ArrowUpRight className="w-4 h-4" />
          </button>
        </form>

        <div className="mt-4 flex flex-wrap gap-2">
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              onClick={() => submit(ex)}
              disabled={loading}
              className="border border-[#CBD5E1] bg-[#F8FAFC] px-3 py-1.5 font-mono-tech text-[11px] text-[#0F172A] hover:border-[#0F172A] hover:bg-[#0F172A] hover:text-[#FFFFFF] transition-colors text-left"
            >
              {ex}
            </button>
          ))}
        </div>

        {error && (
          <div className="mt-4 border border-[#DC2626] bg-[#FEF2F2] p-3 font-mono-tech text-xs text-[#DC2626]">
            {error}
          </div>
        )}
      </div>

      {history.length === 0 ? (
        <div className="border border-dashed border-[#CBD5E1] bg-[#FFFFFF] p-12 text-center font-mono-tech text-xs uppercase tracking-wider text-[#475569]">
          SUBMIT A QUERY ABOVE TO INVOKE AGENT 5 WITH LIVE TOOL EXECUTION.
        </div>
      ) : (
        <div className="space-y-5">
          {history.map((item, idx) => (
            <div key={idx} className="border border-[#0F172A] bg-[#FFFFFF]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#0F172A] bg-[#0F172A] px-5 py-3 text-[#F8FAFC]">
                <div className="flex items-center gap-2 font-medium text-sm">
                  <Terminal className="w-4 h-4 text-[#60A5FA]" />
                  {item.q}
                </div>
                <div className="font-mono-tech text-[11px] uppercase tracking-wider text-[#94A3B8]">
                  {item.res.provider.toUpperCase()} | {item.res.model}
                  {item.res.fallback_used ? " (FALLBACK)" : ""}
                </div>
              </div>

              <div className="p-6 whitespace-pre-wrap text-sm leading-relaxed text-[#0F172A]">
                {item.res.answer}
              </div>

              {item.res.tool_calls && item.res.tool_calls.length > 0 && (
                <div className="border-t border-[#CBD5E1] bg-[#F8FAFC] px-5 py-3.5">
                  <div className="flex items-center gap-2 font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#475569] mb-2">
                    <Wrench className="w-3.5 h-3.5" />
                    EXECUTED TOOL TRACE ({item.res.tool_calls.length})
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                    {item.res.tool_calls.map((tc, j) => (
                      <div key={j} className="border border-[#CBD5E1] bg-[#FFFFFF] p-2.5 font-mono-tech text-[11px]">
                        <span className="font-bold text-[#1D4ED8]">{tc.tool}</span>
                        <span className="text-[#475569]">({JSON.stringify(tc.args)})</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
