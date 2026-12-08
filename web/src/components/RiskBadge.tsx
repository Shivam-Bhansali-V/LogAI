"use client";

export function RiskBadge({ level }: { level: string }) {
  const norm = (level || "low").toLowerCase();
  const styles: Record<string, string> = {
    high: "bg-[#DC2626] text-[#FFFFFF] border-[#DC2626]",
    confirmed: "bg-[#DC2626] text-[#FFFFFF] border-[#DC2626]",
    medium: "bg-[#D97706] text-[#FFFFFF] border-[#D97706]",
    downgraded: "bg-[#D97706] text-[#FFFFFF] border-[#D97706]",
    low: "bg-[#059669] text-[#FFFFFF] border-[#059669]",
    rejected: "bg-[#E2E8F0] text-[#475569] border-[#CBD5E1]",
  };
  const cls = styles[norm] || "bg-[#0F172A] text-[#FFFFFF] border-[#0F172A]";
  return (
    <span
      className={`inline-block border px-2 py-0.5 font-mono-tech text-[10px] font-semibold uppercase tracking-wider ${cls}`}
    >
      {level}
    </span>
  );
}
