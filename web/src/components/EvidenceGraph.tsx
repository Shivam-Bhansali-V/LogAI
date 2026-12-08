"use client";

import { useMemo, useState } from "react";
import type { GraphEdge, GraphNode, RootCauseResponse } from "@/lib/api";

const W = 1000;
const COL = { entity: 120, service: 470, template: 830 } as const;
const BOX = { entity: { w: 190, h: 30 }, service: { w: 230, h: 38 }, template: { w: 300, h: 30 } } as const;
const ROW = 58;
const TOP_PRECEDES = 10; // strongest learned edges shown when nothing is selected

type Kind = keyof typeof COL;

function kindOf(n: GraphNode): Kind {
  return n.kind === "service" || n.kind === "entity" ? n.kind : "template";
}

function fmtLag(s?: number): string {
  if (s === undefined || s === null) return "";
  if (s < 90) return `~${Math.round(s)} s`;
  if (s < 5400) return `~${Math.round(s / 60)} min`;
  if (s < 172800) return `~${Math.round(s / 3600)} h`;
  return `~${Math.round(s / 86400)} d`;
}

function edgeText(e: GraphEdge, other: string, outgoing: boolean): string {
  if (e.relation === "precedes")
    return `${outgoing ? "precedes" : "preceded by"} ${other} · lift ${e.lift} · seen ${e.support}× · ${fmtLag(e.lag_seconds)} later`;
  if (e.relation === "emits") return outgoing ? `emits ${other} (${e.count}× in incidents)` : `emitted by ${other} (${e.count}×)`;
  if (e.relation === "logged_by") return outgoing ? `abnormal lines logged by ${other}` : `logs abnormal entity ${other}`;
  return `${e.relation} ${other}`;
}

export function EvidenceGraph({ graph }: { graph: RootCauseResponse["graph"] }) {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const layout = useMemo(() => {
    const nodes = graph?.nodes || [];
    const edges = graph?.edges || [];
    const cols: Record<Kind, GraphNode[]> = { entity: [], service: [], template: [] };
    nodes.forEach((n) => cols[kindOf(n)].push(n));
    cols.service.sort((a, b) => (a.rank ?? 99) - (b.rank ?? 99) || (b.trouble_lines ?? 0) - (a.trouble_lines ?? 0));
    // templates and entities sit next to the service they belong to
    const svcIndex = new Map(cols.service.map((n, i) => [n.id, i]));
    const owner = (id: string) => {
      const e = edges.find((x) => (x.relation === "emits" && x.target === id) || (x.relation === "logged_by" && x.source === id));
      return e ? svcIndex.get(e.relation === "emits" ? e.source : e.target) ?? 99 : 99;
    };
    cols.template.sort((a, b) => owner(a.id) - owner(b.id));
    cols.entity.sort((a, b) => owner(a.id) - owner(b.id));

    const rows = Math.max(cols.service.length, cols.template.length, cols.entity.length, 4);
    const height = rows * ROW + 70;
    const pos = new Map<string, { x: number; y: number; kind: Kind }>();
    (Object.keys(cols) as Kind[]).forEach((k) => {
      const list = cols[k];
      const step = (height - 70) / Math.max(1, list.length);
      list.forEach((n, i) => pos.set(n.id, { x: COL[k], y: 45 + step * (i + 0.5), kind: k }));
    });

    const precedes = edges.filter((e) => e.relation === "precedes");
    const strongest = new Set(
      [...precedes].sort((a, b) => (b.lift ?? 0) * (b.support ?? 0) - (a.lift ?? 0) * (a.support ?? 0)).slice(0, TOP_PRECEDES),
    );
    return { nodes, edges, pos, height, cols, strongest, nPrecedes: precedes.length };
  }, [graph]);

  const active = layout.nodes.find((n) => n.id === selectedId) || layout.cols.service[0] || layout.nodes[0] || null;
  const touches = (e: GraphEdge) => !!active && (e.source === active.id || e.target === active.id);
  const visible = layout.edges.filter((e) => e.relation !== "precedes" || layout.strongest.has(e) || touches(e));
  const activeEdges = active ? layout.edges.filter(touches) : [];
  // label only the 3 strongest learned links of the selected node; the side panel lists them all
  const labelled = new Set(
    activeEdges.filter((e) => e.relation === "precedes").sort((a, b) => (b.lift ?? 0) - (a.lift ?? 0)).slice(0, 3),
  );

  const anchor = (id: string, side: "left" | "right") => {
    const p = layout.pos.get(id)!;
    const half = BOX[p.kind].w / 2;
    return { x: side === "left" ? p.x - half : p.x + half, y: p.y };
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 border border-[#0F172A] bg-[#FFFFFF]">
      <div className="lg:col-span-8 border-b lg:border-b-0 lg:border-r border-[#CBD5E1] p-4 overflow-x-auto">
        <div className="flex items-center justify-between pb-3 mb-2 border-b border-[#E2E8F0] font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
          <span>ABNORMAL ENTITIES → SERVICES (LEARNED “PRECEDES”) → TEMPLATES THEY EMITTED</span>
          <span>
            {layout.nPrecedes > TOP_PRECEDES ? `TOP ${TOP_PRECEDES} OF ${layout.nPrecedes} LINKS · ` : ""}CLICK A NODE
          </span>
        </div>

        {layout.nodes.length === 0 ? (
          <div className="py-24 text-center font-mono-tech text-sm text-[#475569]">NO CORRELATION EDGES FOR NOMINAL / HEALTHY RUN</div>
        ) : (
          <svg viewBox={`0 0 ${W} ${layout.height}`} className="w-full h-auto">
            <defs>
              {["slate", "blue"].map((c) => (
                <marker key={c} id={`arrow-${c}`} markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                  <path d="M0,0 L8,4 L0,8 Z" fill={c === "blue" ? "#1D4ED8" : "#94A3B8"} />
                </marker>
              ))}
            </defs>
            {(["entity", "service", "template"] as Kind[]).map((k) => (
              <text key={k} x={COL[k]} y={18} textAnchor="middle" fontSize="10" fontFamily="monospace" fill="#64748B">
                {k === "entity" ? "ABNORMAL ENTITIES" : k === "service" ? "SERVICES (RANKED)" : "TEMPLATES EMITTED IN INCIDENTS"}
              </text>
            ))}

            {visible.map((e, idx) => {
              if (!layout.pos.has(e.source) || !layout.pos.has(e.target)) return null;
              const hi = touches(e);
              const stroke = hi ? "#1D4ED8" : "#CBD5E1";
              const marker = hi ? "url(#arrow-blue)" : "url(#arrow-slate)";
              if (e.relation === "precedes") {
                // both ends in the service column: arc out to the left, into the gap before the entities
                const a = anchor(e.source, "left");
                const b = anchor(e.target, "left");
                const bulge = Math.min(125, 30 + Math.abs(b.y - a.y) * 0.3);
                const my = (a.y + b.y) / 2;
                return (
                  <g key={idx}>
                    <path d={`M${a.x},${a.y - 6} Q${a.x - bulge},${my} ${b.x},${b.y + 6}`} fill="none" stroke={stroke}
                      strokeWidth={hi ? 2 : 1} markerEnd={marker} />
                    {labelled.has(e) && (
                      <text x={a.x - bulge / 2 - 4} y={my + 3} textAnchor="end" fontSize="10" fontFamily="monospace" fill="#1D4ED8">
                        ×{e.lift} · {fmtLag(e.lag_seconds)}
                      </text>
                    )}
                  </g>
                );
              }
              const a = anchor(e.source, "right");
              const b = anchor(e.target, "left");
              return (
                <line key={idx} x1={a.x} y1={a.y} x2={b.x - 2} y2={b.y} stroke={stroke} strokeWidth={hi ? 1.8 : 1}
                  strokeDasharray={e.relation === "logged_by" ? "4 3" : undefined} markerEnd={marker} />
              );
            })}

            {layout.nodes.map((n) => {
              const p = layout.pos.get(n.id);
              if (!p) return null;
              const k = p.kind;
              const { w, h } = BOX[k];
              const sel = active?.id === n.id;
              const top = n.rank === 1;
              const severe = (n.severe_lines ?? 0) > 0;
              const fill = sel ? "#1D4ED8" : k === "service" ? (top ? "#1E3A8A" : "#0F172A") : "#FFFFFF";
              const ink = sel || k === "service" ? "#FFFFFF" : "#0F172A";
              const max = k === "template" ? 44 : k === "service" ? 26 : 24;
              const label = (n.label || n.id).length > max ? (n.label || n.id).slice(0, max - 1) + "…" : n.label || n.id;
              return (
                <g key={n.id} className="cursor-pointer" onClick={() => setSelectedId(n.id)}>
                  <rect x={p.x - w / 2} y={p.y - h / 2} width={w} height={h} rx={k === "entity" ? 15 : 0} fill={fill}
                    stroke={severe ? "#DC2626" : "#0F172A"} strokeWidth={sel ? 2.4 : severe ? 1.8 : 1}
                    strokeDasharray={k === "entity" && !sel ? "4 3" : undefined} />
                  <text x={p.x} y={p.y + 4} textAnchor="middle" fontSize={k === "template" ? 10 : 11} fontFamily="monospace"
                    fontWeight={k === "service" ? 700 : 500} fill={ink}>
                    {n.rank ? `#${n.rank} ` : ""}{label}
                  </text>
                </g>
              );
            })}
          </svg>
        )}
      </div>

      <div className="lg:col-span-4 bg-[#0F172A] text-[#F8FAFC] p-6 flex flex-col justify-between">
        <div>
          <div className="font-mono-tech text-[11px] uppercase tracking-widest text-[#94A3B8] mb-3">GRAPH NODE TELEMETRY</div>
          {active ? (
            <div className="space-y-4">
              <div>
                <div className="font-mono-tech text-[11px] uppercase text-[#60A5FA]">
                  {active.kind}{active.rank ? ` · root-cause rank #${active.rank}` : ""}
                </div>
                <div className="text-lg font-bold break-words mt-1">{active.label}</div>
              </div>
              <div className="border-t border-[#1E293B] pt-4 space-y-2 font-mono-tech text-xs">
                {[
                  ["SCORE", active.root_cause_score],
                  ["TROUBLE LINES", active.trouble_lines],
                  ["ABNORMAL LINES", active.severe_lines],
                  ["IN INCIDENTS", active.count],
                  ["FIRST TROUBLE", active.earliest_onset || active.first_seen],
                  ["WINDOW", active.window],
                  ["ANOMALY SCORE", active.score],
                  ["LINKS", active.degree],
                ]
                  .filter(([, v]) => v !== undefined && v !== null && v !== "")
                  .map(([k, v]) => (
                    <div key={String(k)} className="flex justify-between gap-3">
                      <span className="text-[#94A3B8]">{k}</span>
                      <span className="text-right break-all">{String(v)}</span>
                    </div>
                  ))}
                {active.why && <div className="text-[#CBD5E1] pt-1">{active.why}</div>}
                {active.evidence_line_ids && active.evidence_line_ids.length > 0 && (
                  <div className="text-[#94A3B8]">evidence: {active.evidence_line_ids.map((i) => `L${i}`).join(", ")}</div>
                )}
              </div>
              {activeEdges.length > 0 && (
                <div className="border-t border-[#1E293B] pt-3 space-y-1.5 font-mono-tech text-[11px] text-[#CBD5E1] max-h-56 overflow-y-auto">
                  {activeEdges
                    .sort((a, b) => (b.lift ?? 0) - (a.lift ?? 0))
                    .slice(0, 12)
                    .map((e, i) => {
                      const out = e.source === active.id;
                      const other = out ? e.target : e.source;
                      const name = layout.nodes.find((n) => n.id === other)?.label || other;
                      return <div key={i}>{edgeText(e, name.length > 48 ? name.slice(0, 47) + "…" : name, out)}</div>;
                    })}
                </div>
              )}
            </div>
          ) : (
            <div className="font-mono-tech text-xs text-[#94A3B8]">Select a node in the graph.</div>
          )}
        </div>

        <div className="border-t border-[#1E293B] pt-4 mt-6 font-mono-tech text-[11px] text-[#94A3B8] space-y-1">
          <div>DARK BOX: SERVICE · #1 IN BLUE-BLACK = TOP ROOT CAUSE</div>
          <div>LIGHT BOX: TEMPLATE IT EMITTED DURING INCIDENTS</div>
          <div>ROUNDED DASHED: ABNORMAL ENTITY (VM / IP / BLOCK)</div>
          <div>ARC A → B: B&apos;S TROUBLE FOLLOWS A&apos;S MORE THAN CHANCE (LIFT, LAG)</div>
          <div>RED BORDER: ABNORMAL LINES PRESENT</div>
        </div>
      </div>
    </div>
  );
}
