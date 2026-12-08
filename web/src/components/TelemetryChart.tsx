"use client";

import { useMemo, useState } from "react";
import type { TimelinePoint } from "@/lib/api";

type MetricKey = "n_lines" | "n_severe" | "severe_rate" | "n_new_events" | "n_retries_timeouts" | "risk_score";

const METRIC_LABELS: Record<MetricKey, string> = {
  n_lines: "LOG VOLUME",
  n_severe: "SEVERE ERRORS",
  severe_rate: "ERROR RATE",
  n_new_events: "NEW TEMPLATES",
  n_retries_timeouts: "RETRIES / TIMEOUTS",
  risk_score: "FAILURE RISK",
};

export function TelemetryChart({
  series,
  anomalies,
  services,
  selectedService,
  onSelectService,
}: {
  series: TimelinePoint[];
  anomalies: Array<{ peak_window: string; scope: string; score: number; verdict: string }>;
  services: string[];
  selectedService: string;
  onSelectService: (svc: string) => void;
}) {
  const [metric, setMetric] = useState<MetricKey>("severe_rate");
  const [rangeStart, setRangeStart] = useState(0);
  const [rangeEnd, setRangeEnd] = useState(100);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const sliced = useMemo(() => {
    if (!series.length) return [];
    const s = Math.floor((rangeStart / 100) * (series.length - 1));
    const e = Math.max(s + 2, Math.ceil((rangeEnd / 100) * series.length));
    return series.slice(s, e);
  }, [series, rangeStart, rangeEnd]);

  const width = 980;
  const height = 340;
  const padL = 62;
  const padR = 24;
  const padT = 24;
  const padB = 42;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const { maxVal, pathD, areaPoints, anomPins } = useMemo(() => {
    if (!sliced.length) return { maxVal: 1, pathD: "", areaPoints: [], anomPins: [] };
    const vals = sliced.map((d) => Number(d[metric] ?? 0));
    const mv = Math.max(metric === "severe_rate" || metric === "risk_score" ? 0.1 : 1, ...vals);
    const coords = vals.map((v, i) => {
      const x = padL + (i / Math.max(1, sliced.length - 1)) * plotW;
      const y = padT + plotH - (v / mv) * plotH;
      return { x, y, v, point: sliced[i] };
    });
    const d = coords.map((c, i) => `${i === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(" ");
    const winSet = new Map(coords.map((c) => [c.point.window, c]));
    const pins = anomalies
      .filter((a) => winSet.has(a.peak_window))
      .map((a) => ({ ...a, coord: winSet.get(a.peak_window)! }));
    return { maxVal: mv, pathD: d, areaPoints: coords, anomPins: pins };
  }, [sliced, metric, anomalies, plotW, plotH]);

  const hovered = hoverIdx !== null && sliced[hoverIdx] ? sliced[hoverIdx] : null;

  return (
    <div className="border border-[#0F172A] bg-[#FFFFFF]">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#CBD5E1] px-5 py-3.5 bg-[#F8FAFC]">
        <div className="flex flex-wrap gap-1.5">
          {(Object.keys(METRIC_LABELS) as MetricKey[]).map((m) => (
            <button
              key={m}
              onClick={() => setMetric(m)}
              className={`border px-3 py-1.5 font-mono-tech text-[11px] font-semibold tracking-wider transition-colors ${
                metric === m
                  ? "border-[#0F172A] bg-[#0F172A] text-[#FFFFFF]"
                  : "border-[#CBD5E1] bg-[#FFFFFF] text-[#0F172A] hover:border-[#0F172A]"
              }`}
            >
              {METRIC_LABELS[m]}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          <span className="font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">SERVICE FILTER</span>
          <select
            value={selectedService}
            onChange={(e) => onSelectService(e.target.value)}
            className="border border-[#CBD5E1] bg-[#FFFFFF] px-3 py-1.5 font-mono-tech text-xs font-medium text-[#0F172A] outline-none focus:border-[#0F172A]"
          >
            {services.map((s) => (
              <option key={s} value={s}>
                {s === "all" ? "ALL SERVICES" : s}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between border-b border-[#CBD5E1] bg-[#F4F5F7] px-5 py-2 font-mono-tech text-xs">
        <div>
          {hovered ? (
            <span>
              <strong className="text-[#0F172A]">{hovered.window}</strong>
              {"  |  "}
              <span className="text-[#1D4ED8] font-bold">
                {METRIC_LABELS[metric]}: {hovered[metric]}
              </span>
              {"  |  "}
              LINES: {hovered.n_lines} | SEVERE: {hovered.n_severe} | RISK: {hovered.risk_score}
            </span>
          ) : (
            <span className="text-[#475569]">HOVER PLOT FOR WINDOW TELEMETRY | RED MARKERS = CONFIRMED ANOMALIES</span>
          )}
        </div>
        <div className="text-[#475569]">
          SAMPLES: {sliced.length} / {series.length}
        </div>
      </div>

      <div className="p-4">
        {sliced.length === 0 ? (
          <div className="py-20 text-center font-mono-tech text-sm text-[#475569]">NO TIMELINE DATA AVAILABLE</div>
        ) : (
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full h-auto select-none"
            onMouseLeave={() => setHoverIdx(null)}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const relX = ((e.clientX - rect.left) / rect.width) * width;
              const norm = Math.max(0, Math.min(1, (relX - padL) / plotW));
              setHoverIdx(Math.round(norm * (sliced.length - 1)));
            }}
          >
            {[0, 0.25, 0.5, 0.75, 1].map((t) => {
              const y = padT + plotH - t * plotH;
              const labelVal = (maxVal * t).toFixed(metric === "severe_rate" || metric === "risk_score" ? 2 : 0);
              return (
                <g key={t}>
                  <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth="1" />
                  <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#475569" fontFamily="monospace">
                    {labelVal}
                  </text>
                </g>
              );
            })}

            <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#0F172A" strokeWidth="1.2" />
            <line x1={padL} y1={padT + plotH} x2={width - padR} y2={padT + plotH} stroke="#0F172A" strokeWidth="1.2" />

            {anomPins.map((pin, idx) => {
              const col = pin.verdict === "confirmed" ? "#DC2626" : pin.verdict === "downgraded" ? "#D97706" : "#64748B";
              return (
                <g key={idx}>
                  <line
                    x1={pin.coord.x}
                    y1={padT}
                    x2={pin.coord.x}
                    y2={padT + plotH}
                    stroke={col}
                    strokeDasharray="3 3"
                    strokeWidth="1.2"
                  />
                  <rect x={pin.coord.x - 3.5} y={pin.coord.y - 3.5} width="7" height="7" fill={col} />
                </g>
              );
            })}

            <path d={pathD} fill="none" stroke="#1D4ED8" strokeWidth="2" strokeLinejoin="miter" />

            {hoverIdx !== null && Array.isArray(areaPoints) && areaPoints[hoverIdx] && (
              <g>
                <line
                  x1={areaPoints[hoverIdx].x}
                  y1={padT}
                  x2={areaPoints[hoverIdx].x}
                  y2={padT + plotH}
                  stroke="#0F172A"
                  strokeWidth="1"
                />
                <circle cx={areaPoints[hoverIdx].x} cy={areaPoints[hoverIdx].y} r="4.5" fill="#DC2626" />
              </g>
            )}

            {[0, Math.floor(sliced.length / 2), sliced.length - 1].map((idx) => {
              const pt = sliced[idx];
              if (!pt) return null;
              const x = padL + (idx / Math.max(1, sliced.length - 1)) * plotW;
              return (
                <text
                  key={idx}
                  x={x}
                  y={height - 14}
                  textAnchor={idx === 0 ? "start" : idx === sliced.length - 1 ? "end" : "middle"}
                  fontSize="10"
                  fill="#475569"
                  fontFamily="monospace"
                >
                  {pt.window.slice(0, 16)}
                </text>
              );
            })}
          </svg>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 border-t border-[#CBD5E1] bg-[#F8FAFC] px-5 py-3">
        <label className="flex items-center gap-3 font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
          WINDOW START ({rangeStart}%)
          <input
            type="range"
            min={0}
            max={Math.max(0, rangeEnd - 10)}
            value={rangeStart}
            onChange={(e) => setRangeStart(Number(e.target.value))}
            className="w-full accent-[#0F172A]"
          />
        </label>
        <label className="flex items-center gap-3 font-mono-tech text-[11px] uppercase tracking-wider text-[#475569]">
          WINDOW END ({rangeEnd}%)
          <input
            type="range"
            min={Math.min(100, rangeStart + 10)}
            max={100}
            value={rangeEnd}
            onChange={(e) => setRangeEnd(Number(e.target.value))}
            className="w-full accent-[#0F172A]"
          />
        </label>
      </div>
    </div>
  );
}
