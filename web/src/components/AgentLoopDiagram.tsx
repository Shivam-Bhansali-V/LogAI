"use client";

type Box = { id: string; label: string; sub: string; x: number; y: number; w: number; h: number };

const BOXES: Box[] = [
  { id: "ingest", label: "Ingest tools", sub: "Drain3 · features · signals", x: 250, y: 18, w: 190, h: 50 },
  { id: "human", label: "Human approval", sub: "interrupt() gate", x: 560, y: 18, w: 190, h: 50 },
  { id: "advisor", label: "Advisor", sub: "plain-language brief · verified", x: 800, y: 18, w: 190, h: 50 },
  { id: "router", label: "Router", sub: "plain code · picks next open item", x: 210, y: 118, w: 440, h: 58 },
  { id: "commander", label: "Commander", sub: "report · REOPEN · appeals", x: 800, y: 118, w: 190, h: 58 },
  { id: "reality", label: "Reality", sub: "next log window", x: 8, y: 118, w: 150, h: 58 },
  { id: "sentinel", label: "Sentinel", sub: "+ Pathologist", x: 40, y: 238, w: 160, h: 56 },
  { id: "investigator", label: "Investigator", sub: "+ Memory Agent", x: 220, y: 238, w: 160, h: 56 },
  { id: "forecaster", label: "Forecaster", sub: "forecast · falsify", x: 400, y: 238, w: 160, h: 56 },
  { id: "precursor", label: "Precursor Analyst", sub: "templates before trouble", x: 580, y: 238, w: 160, h: 56 },
  { id: "skeptic", label: "Skeptic", sub: "challenges claims", x: 760, y: 238, w: 160, h: 56 },
];

const WORKERS = ["sentinel", "investigator", "forecaster", "precursor", "skeptic"];

export function AgentLoopDiagram({ counts, active }: { counts: Record<string, number>; active?: string }) {
  const b = Object.fromEntries(BOXES.map((x) => [x.id, x]));
  const r = b.router;
  const busX = r.y + r.h + 26;
  const first = b[WORKERS[0]];
  const last = b[WORKERS[WORKERS.length - 1]];
  return (
    <svg viewBox="0 0 1000 330" className="w-full h-auto font-mono-tech" role="img" aria-label="Cyclic agent graph">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="#475569" />
        </marker>
      </defs>
      {/* ingest -> router */}
      <line x1={b.ingest.x + 95} y1={68} x2={b.ingest.x + 95} y2={r.y} stroke="#475569" strokeWidth={1.5} markerEnd="url(#arr)" />
      {/* router -> commander */}
      <line x1={r.x + r.w} y1={r.y + 29} x2={b.commander.x} y2={r.y + 29} stroke="#475569" strokeWidth={1.5} markerEnd="url(#arr)" />
      {/* commander -> advisor -> human */}
      <line x1={b.commander.x + 95} y1={r.y} x2={b.commander.x + 95} y2={68} stroke="#475569" strokeWidth={1.5} markerEnd="url(#arr)" />
      <line x1={b.advisor.x} y1={43} x2={b.human.x + b.human.w} y2={43} stroke="#475569" strokeWidth={1.5} markerEnd="url(#arr)" />
      {/* human -> router (dashed) */}
      <path d={`M ${b.human.x + 70} 68 L ${b.human.x + 70} ${r.y}`} fill="none" stroke="#64748B" strokeDasharray="5 4" strokeWidth={1.5} markerEnd="url(#arr)" />
      {/* router <-> reality */}
      <line x1={r.x} y1={r.y + 20} x2={b.reality.x + b.reality.w} y2={r.y + 20} stroke="#475569" strokeWidth={1.5} markerEnd="url(#arr)" />
      <line x1={b.reality.x + b.reality.w} y1={r.y + 40} x2={r.x} y2={r.y + 40} stroke="#64748B" strokeDasharray="5 4" strokeWidth={1.5} markerEnd="url(#arr)" />
      {/* router -> workers */}
      <line x1={r.x + r.w / 2} y1={r.y + r.h} x2={r.x + r.w / 2} y2={busX} stroke="#475569" strokeWidth={1.5} />
      <line x1={first.x + 80} y1={busX} x2={last.x + 80} y2={busX} stroke="#475569" strokeWidth={1.5} />
      {WORKERS.map((w) => (
        <line key={w} x1={b[w].x + 80} y1={busX} x2={b[w].x + 80} y2={b[w].y} stroke="#475569" strokeWidth={1.5} markerEnd="url(#arr)" />
      ))}
      {/* workers -> router (dashed loop) */}
      <path d={`M ${first.x + 110} 294 L ${first.x + 110} 316 L 24 316 L 24 ${r.y + 64} L ${r.x + 20} ${r.y + 64} L ${r.x + 20} ${r.y + r.h}`} fill="none" stroke="#64748B" strokeDasharray="5 4" strokeWidth={1.5} markerEnd="url(#arr)" />
      {WORKERS.slice(1).map((w) => (
        <line key={w} x1={b[w].x + 110} y1={294} x2={b[w].x + 110} y2={316} stroke="#64748B" strokeDasharray="5 4" strokeWidth={1.5} />
      ))}
      <line x1={first.x + 110} y1={316} x2={last.x + 110} y2={316} stroke="#64748B" strokeDasharray="5 4" strokeWidth={1.5} />
      {BOXES.map((x) => {
        const isRouter = x.id === "router";
        const on = active === x.id;
        const n = counts[x.id] || 0;
        const fill = on ? "#1D4ED8" : isRouter ? "#0F172A" : n > 0 ? "#FFFFFF" : "#F8FAFC";
        const ink = on || isRouter ? "#FFFFFF" : "#0F172A";
        return (
          <g key={x.id}>
            <rect x={x.x} y={x.y} width={x.w} height={x.h} fill={fill} stroke={on ? "#1D4ED8" : "#0F172A"} strokeWidth={on ? 2.5 : 1.2} />
            <text x={x.x + x.w / 2} y={x.y + x.h / 2 - 4} textAnchor="middle" fontSize={13} fontWeight={700} fill={ink}>
              {x.label}
            </text>
            <text x={x.x + x.w / 2} y={x.y + x.h / 2 + 12} textAnchor="middle" fontSize={9.5} fill={on || isRouter ? "#CBD5E1" : "#475569"}>
              {x.sub}
            </text>
            {!isRouter && n > 0 && (
              <g>
                <rect x={x.x + x.w - 26} y={x.y - 9} width={26} height={17} fill={on ? "#FFFFFF" : "#0F172A"} />
                <text x={x.x + x.w - 13} y={x.y + 3} textAnchor="middle" fontSize={10} fontWeight={700} fill={on ? "#1D4ED8" : "#FFFFFF"}>
                  {n}
                </text>
              </g>
            )}
          </g>
        );
      })}
      <text x={500} y={328} textAnchor="middle" fontSize={9.5} fill="#64748B">
        every agent step returns to the router (dashed) · badges = steps taken
      </text>
    </svg>
  );
}
