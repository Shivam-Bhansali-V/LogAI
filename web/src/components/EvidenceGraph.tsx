"use client";

import { useMemo, useState } from "react";
import type { RootCauseResponse } from "@/lib/api";

export function EvidenceGraph({ graph }: { graph: RootCauseResponse["graph"] }) {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const layout = useMemo(() => {
    const nodes = graph?.nodes || [];
    const edges = graph?.edges || [];
    const svcNodes = nodes.filter((n) => n.kind === "service");
    const evtNodes = nodes.filter((n) => n.kind !== "service");

    const width = 940;
    const height = Math.max(380, Math.max(svcNodes.length, evtNodes.length) * 62 + 80);

    const pos = new Map<string, { x: number; y: number }>();
    svcNodes.forEach((n, i) => {
      const col = i % 2;
      const row = Math.floor(i / 2);
      const x = 130 + col * 240;
      const y = 65 + row * Math.max(76, (height - 110) / Math.max(1, Math.ceil(svcNodes.length / 2)));
      pos.set(n.id, { x, y });
    });
    evtNodes.forEach((n, i) => {
      const x = 730;
      const y = 60 + i * Math.max(54, (height - 100) / Math.max(1, evtNodes.length));
      pos.set(n.id, { x, y });
    });

    return { width, height, pos, nodes, edges };
  }, [graph]);

  const activeNode = layout.nodes.find((n) => n.id === selectedId) || layout.nodes[0] || null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 border border-[#0F172A] bg-[#FFFFFF]">
      <div className="lg:col-span-8 border-b lg:border-b-0 lg:border-r border-[#CBD5E1] p-4 overflow-x-auto">
        <div className="flex items-center justify-between pb-3 mb-2 border-b border-[#E2E8F0] font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
          <span>DIRECTED EVIDENCE GRAPH // SERVICES → EMITTED EVENT TEMPLATES</span>
          <span>SELECT NODE FOR ATTRIBUTES</span>
        </div>

        {layout.nodes.length === 0 ? (
          <div className="py-24 text-center font-mono-tech text-sm text-[#475569]">
            NO CORRELATION EDGES FOR NOMINAL / HEALTHY RUN
          </div>
        ) : (
          <svg viewBox={`0 0 ${layout.width} ${layout.height}`} className="w-full h-auto">
            <defs>
              <marker id="arrow-slate" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 Z" fill="#64748B" />
              </marker>
              <marker id="arrow-blue" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 Z" fill="#1D4ED8" />
              </marker>
            </defs>

            {layout.edges.map((e, idx) => {
              const p1 = layout.pos.get(e.source);
              const p2 = layout.pos.get(e.target);
              if (!p1 || !p2) return null;
              const isHighlighted = selectedId === e.source || selectedId === e.target;
              return (
                <line
                  key={idx}
                  x1={p1.x}
                  y1={p1.y}
                  x2={p2.x}
                  y2={p2.y}
                  stroke={isHighlighted ? "#1D4ED8" : "#CBD5E1"}
                  strokeWidth={isHighlighted ? 2.2 : 1.2}
                  markerEnd={isHighlighted ? "url(#arrow-blue)" : "url(#arrow-slate)"}
                />
              );
            })}

            {layout.nodes.map((n) => {
              const p = layout.pos.get(n.id);
              if (!p) return null;
              const isSvc = n.kind === "service";
              const isSel = (selectedId || layout.nodes[0]?.id) === n.id;
              const hasSevere = (n.severe_events || 0) > 0;
              const fill = isSel ? "#1D4ED8" : isSvc ? "#0F172A" : "#F8FAFC";
              const textCol = isSel || isSvc ? "#FFFFFF" : "#0F172A";
              const label = (n.label || n.id).slice(0, isSvc ? 24 : 34);
              const boxW = isSvc ? 185 : 275;
              const boxH = 34;
              return (
                <g key={n.id} className="cursor-pointer" onClick={() => setSelectedId(n.id)}>
                  <rect
                    x={p.x - boxW / 2}
                    y={p.y - boxH / 2}
                    width={boxW}
                    height={boxH}
                    fill={fill}
                    stroke={hasSevere ? "#DC2626" : "#0F172A"}
                    strokeWidth={isSel ? 2.2 : 1.2}
                  />
                  <text
                    x={p.x}
                    y={p.y + 4}
                    textAnchor="middle"
                    fontSize="11"
                    fontFamily="monospace"
                    fontWeight="600"
                    fill={textCol}
                  >
                    {label}
                  </text>
                </g>
              );
            })}
          </svg>
        )}
      </div>

      <div className="lg:col-span-4 bg-[#0F172A] text-[#F8FAFC] p-6 flex flex-col justify-between">
        <div>
          <div className="font-mono-tech text-[11px] uppercase tracking-widest text-[#94A3B8] mb-3">
            GRAPH NODE TELEMETRY
          </div>
          {activeNode ? (
            <div className="space-y-4">
              <div>
                <div className="font-mono-tech text-[11px] uppercase text-[#60A5FA]">
                  {activeNode.kind.toUpperCase()}
                </div>
                <div className="text-xl font-bold break-words mt-1">{activeNode.label}</div>
              </div>
              <div className="border-t border-[#1E293B] pt-4 space-y-2 font-mono-tech text-xs">
                <div className="flex justify-between">
                  <span className="text-[#94A3B8]">NODE DEGREE</span>
                  <span>{activeNode.degree ?? 0}</span>
                </div>
                {activeNode.severe_events !== undefined && (
                  <div className="flex justify-between">
                    <span className="text-[#94A3B8]">SEVERE EVENTS</span>
                    <span className="text-[#F87171] font-bold">{activeNode.severe_events}</span>
                  </div>
                )}
                {activeNode.earliest_onset && (
                  <div className="flex justify-between gap-2">
                    <span className="text-[#94A3B8]">EARLIEST ONSET</span>
                    <span className="text-right">{activeNode.earliest_onset}</span>
                  </div>
                )}
                {activeNode.count !== undefined && (
                  <div className="flex justify-between">
                    <span className="text-[#94A3B8]">OCCURRENCES</span>
                    <span>{activeNode.count}</span>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="font-mono-tech text-xs text-[#94A3B8]">Select a node in the graph.</div>
          )}
        </div>

        <div className="border-t border-[#1E293B] pt-4 mt-6 font-mono-tech text-[11px] text-[#94A3B8] space-y-1">
          <div>DARK NODE: SERVICE / COMPONENT</div>
          <div>LIGHT NODE: EMITTED TEMPLATE</div>
          <div>RED BORDER: SEVERE ERRORS PRESENT</div>
        </div>
      </div>
    </div>
  );
}
