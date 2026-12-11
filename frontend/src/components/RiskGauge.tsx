interface Props { score: number; urgency: string; }

const COLORS: Record<string, string> = {
  low: "#22c55e", moderate: "#eab308", high: "#f97316", critical: "#ef4444",
};

export function RiskGauge({ score, urgency }: Props) {
  const color = COLORS[urgency] ?? "#6b7280";
  const pct = Math.min(100, Math.max(0, score));
  return (
    <div className="flex flex-col items-center">
      <svg width="120" height="70" viewBox="0 0 120 70">
        <path d="M10,60 A50,50 0 0,1 110,60" fill="none" stroke="#374151" strokeWidth="12" />
        <path d="M10,60 A50,50 0 0,1 110,60" fill="none" stroke={color} strokeWidth="12"
          strokeDasharray={`${(pct / 100) * 157} 157`} />
        <text x="60" y="58" textAnchor="middle" fill="white" fontSize="18" fontWeight="bold">
          {Math.round(pct)}
        </text>
      </svg>
      <span className="text-sm font-semibold mt-1" style={{ color }}>
        {urgency.toUpperCase()}
      </span>
    </div>
  );
}
