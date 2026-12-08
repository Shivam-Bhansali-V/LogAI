"use client";

import { useEffect, useRef, useState } from "react";
import { MessageSquare, Radio, Send, ShieldCheck, ShieldAlert } from "lucide-react";
import { streamNdjson, type CyclicStep, type StreamDone } from "@/lib/cyclic";

const BATCH = 4; // narrate every 4 new router steps (fewer calls = fewer tokens)
const KEY = "logpulse.liveNarration";

type Chunk = { id: number; from: number; to: number; text: string; source: string; tokens: number };

function Shell({ code, title, right, children }: { code: string; title: string; right?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="border border-[#0F172A] bg-white">
      <header className="flex items-center justify-between gap-3 border-b border-[#CBD5E1] bg-[#F8FAFC] px-4 py-2.5">
        <div className="font-mono-tech text-xs font-bold uppercase tracking-wider">
          <span className="text-[#1D4ED8]">{code}</span> {title}
        </div>
        {right}
      </header>
      <div className="p-4">{children}</div>
    </section>
  );
}

/** Live switch shared by the Narrator; off by default because every narration batch costs LLM tokens. */
export function useLiveSwitch(): [boolean, (v: boolean) => void] {
  const [on, setOn] = useState(false);
  useEffect(() => {
    setOn(localStorage.getItem(KEY) === "1");
  }, []);
  return [on, (v: boolean) => { setOn(v); localStorage.setItem(KEY, v ? "1" : "0"); }];
}

function Switch({ on, set, disabled }: { on: boolean; set: (v: boolean) => void; disabled?: boolean }) {
  return (
    <button
      onClick={() => set(!on)}
      disabled={disabled}
      title={on ? "Live narration uses the LLM (tokens). Click to stop." : "Off: free plain-code narration. Click to stream LLM narration."}
      className={`inline-flex items-center gap-2 border px-3 py-1 font-mono-tech text-[11px] font-bold uppercase ${
        on ? "border-[#DC2626] bg-[#DC2626] text-white" : "border-[#0F172A] bg-white text-[#0F172A]"
      } disabled:opacity-40`}
    >
      <Radio className={`w-3.5 h-3.5 ${on ? "animate-pulse" : ""}`} />
      {on ? "Live stream on" : "Live stream off"}
    </button>
  );
}

/** Streams WHY the Router picked each agent and WHAT happened. Off = plain-code text, zero tokens. */
export function NarratorPanel({ steps, jobId, runId, running, llm }: { steps: CyclicStep[]; jobId?: string; runId?: string; running: boolean; llm: boolean }) {
  const [on, setOn] = useLiveSwitch();
  const [chunks, setChunks] = useState<Chunk[]>([]);
  const [busy, setBusy] = useState(false);
  const [tokens, setTokens] = useState(0);
  const upTo = useRef(0);
  const box = useRef<HTMLDivElement>(null);
  const key = jobId || runId || "";

  useEffect(() => {
    setChunks([]);
    upTo.current = 0;
  }, [key]);

  useEffect(() => {
    box.current?.scrollTo({ top: box.current.scrollHeight });
  }, [chunks]);

  // live: narrate each batch of new steps while the switch is on
  const last = steps.length ? Number(steps[steps.length - 1].step) : 0;
  useEffect(() => {
    if (!on || !llm || busy || !running || !jobId) return;
    const pending = steps.filter((s) => Number(s.step) >= upTo.current && s.step > 0);
    const human = steps[steps.length - 1]?.agent === "human";
    if (pending.length < BATCH && !human) return;
    run(upTo.current, last + 1, { job_id: jobId });
  }, [on, llm, busy, running, jobId, last]); // eslint-disable-line react-hooks/exhaustive-deps

  async function run(from: number, to: number, target: { job_id?: string; run_id?: string }) {
    setBusy(true);
    upTo.current = to;
    const id = Date.now() + Math.random();
    setChunks((c) => [...c, { id, from, to: to - 1, text: "", source: "llm", tokens: 0 }]);
    try {
      const done: StreamDone = await streamNdjson("/api/cyclic/narrate", { ...target, from_step: from, to_step: to }, (t) =>
        setChunks((c) => c.map((x) => (x.id === id ? { ...x, text: x.text + t } : x)))
      );
      setTokens((n) => n + done.tokens);
      setChunks((c) => c.map((x) => (x.id === id ? { ...x, source: done.source, tokens: done.tokens } : x)));
    } catch (e) {
      setChunks((c) => c.map((x) => (x.id === id ? { ...x, text: `narration failed: ${e instanceof Error ? e.message : e}`, source: "error" } : x)));
    } finally {
      setBusy(false);
    }
  }

  const plain = [...steps].slice(-14).filter((s) => s.step > 0 || s.agent === "human");

  return (
    <Shell
      code="NARRATOR"
      title={on ? "Live commentary (LLM)" : "Commentary (plain code, no tokens)"}
      right={
        <div className="flex items-center gap-3">
          {tokens > 0 && <span className="font-mono-tech text-[10px] text-[#475569]">{tokens.toLocaleString()} tok used</span>}
          <Switch on={on} set={setOn} disabled={!llm} />
        </div>
      }
    >
      <div ref={box} className="max-h-[300px] overflow-y-auto space-y-3 text-[13px] leading-relaxed">
        {on ? (
          <>
            {chunks.length === 0 && (
              <p className="text-[#475569]">
                {running ? `Waiting for ${BATCH} router steps…` : "Live narration streams while agents run."}
                {!running && runId && (
                  <button onClick={() => run(0, 10_000, { run_id: runId })} disabled={busy} className="ml-2 underline text-[#1D4ED8]">
                    Narrate the last steps of this run
                  </button>
                )}
              </p>
            )}
            {chunks.map((c, i) => (
              <div key={i} className="border-l-2 border-[#1D4ED8] pl-3">
                <div className="font-mono-tech text-[10px] text-[#475569]">
                  steps {c.from}–{c.to} · {c.source}
                  {c.tokens ? ` · ${c.tokens} tok` : ""}
                </div>
                <div>{clean(c.text) || <span className="text-[#94A3B8]">streaming…</span>}</div>
              </div>
            ))}
          </>
        ) : plain.length ? (
          plain.map((s, i) => (
            <div key={i} className="border-l-2 border-[#CBD5E1] pl-3">
              <span className="font-mono-tech text-[10px] text-[#475569]">#{s.step} {s.agent}</span>
              <div>
                <b>Why:</b> {s.reason}. <b>What happened:</b> {s.action.slice(0, 220)}
              </div>
            </div>
          ))
        ) : (
          <p className="text-[#475569]">No steps yet.</p>
        )}
      </div>
      {!llm && <p className="mt-2 font-mono-tech text-[10px] text-[#475569]">No GROQ key: live LLM narration unavailable.</p>}
    </Shell>
  );
}

type QA = { q: string; a: string; done?: StreamDone };

/** Ask the Advisor about this run (live or finished). Each question is one LLM call; the answer is checked afterwards. */
export function AskAdvisor({ jobId, runId, llm }: { jobId?: string; runId?: string; llm: boolean }) {
  const [q, setQ] = useState("");
  const [items, setItems] = useState<QA[]>([]);
  const [busy, setBusy] = useState(false);
  const key = jobId || runId || "";

  useEffect(() => setItems([]), [key]);

  async function ask(question: string) {
    if (!question.trim() || busy) return;
    setBusy(true);
    setQ("");
    const history = items.filter((x) => x.done).map((x) => ({ q: x.q, a: x.a }));
    setItems((it) => [...it, { q: question, a: "" }]);
    const upd = (f: (x: QA) => QA) => setItems((it) => it.map((x, i) => (i === it.length - 1 ? f(x) : x)));
    try {
      const done = await streamNdjson("/api/cyclic/ask", { question, job_id: jobId || "", run_id: runId || "", history }, (t) =>
        upd((x) => ({ ...x, a: x.a + t }))
      );
      upd((x) => ({ ...x, done }));
    } catch (e) {
      upd((x) => ({ ...x, a: `failed: ${e instanceof Error ? e.message : e}`, done: { t: "done", tokens: 0, source: "none" } }));
    } finally {
      setBusy(false);
    }
  }

  const suggestions = jobId
    ? ["What is the loop doing right now and why?", "Which claims were challenged so far?"]
    : ["Why was the root cause chosen?", "Which anomalies were rejected and why?", "What did the appeals change?"];

  return (
    <Shell code="ADVISOR" title={`Ask the Advisor about this ${jobId ? "live" : "finished"} run`} right={<MessageSquare className="w-4 h-4" />}>
      <div className="max-h-[320px] overflow-y-auto space-y-3">
        {items.length === 0 && (
          <div className="flex flex-wrap gap-2">
            {suggestions.map((s) => (
              <button key={s} onClick={() => ask(s)} className="border border-[#CBD5E1] px-2.5 py-1 text-[12px] hover:border-[#0F172A]">
                {s}
              </button>
            ))}
          </div>
        )}
        {items.map((x, i) => (
          <div key={i} className="space-y-1">
            <div className="text-[13px] font-semibold">Q: {x.q}</div>
            <div className="text-[13px] leading-relaxed whitespace-pre-line border-l-2 border-[#0369A1] pl-3">
              {clean(x.a) || <span className="text-[#94A3B8]">thinking…</span>}
            </div>
            {x.done && (
              <div className="flex flex-wrap items-center gap-2 font-mono-tech text-[10px] text-[#475569]">
                {x.done.source === "llm" &&
                  (x.done.verified ? (
                    <span className="inline-flex items-center gap-1 text-[#047857]">
                      <ShieldCheck className="w-3 h-3" /> every cited id found in the run record
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-[#B45309]">
                      <ShieldAlert className="w-3 h-3" /> not in the run record: {x.done.unsupported?.join(", ")}
                    </span>
                  ))}
                {x.done.error && <span className="text-[#B45309]">{x.done.error}</span>}
                <span>
                  {x.done.source}
                  {x.done.tokens ? ` · ${x.done.tokens.toLocaleString()} tok` : ""}
                </span>
              </div>
            )}
          </div>
        ))}
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(q);
        }}
        className="mt-3 flex gap-2"
      >
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder={llm ? "e.g. why did the Commander reopen H-…?" : "LLM off: keyword search over the trace"}
          className="flex-1 border border-[#0F172A] px-3 py-2 text-sm outline-none"
        />
        <button disabled={busy || !q.trim()} className="inline-flex items-center gap-2 border border-[#0F172A] bg-[#0F172A] px-4 py-2 font-mono-tech text-xs font-bold uppercase text-white disabled:opacity-40">
          <Send className="w-3.5 h-3.5" /> Ask
        </button>
      </form>
    </Shell>
  );
}

/** Strip model markup the console does not render (bold markers, 【L123】 citation brackets). */
function clean(t: string): string {
  return t.replace(/\*\*/g, "").replace(/【([^】]*)】/g, " $1").replace(/[ 	]+([.,])/g, "$1");
}
