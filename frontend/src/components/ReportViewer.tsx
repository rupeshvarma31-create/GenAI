import { Report, UserRole } from "@/types";

interface Props {
  report: Report;
  role: UserRole;
  overallConfidence: number;
  urgency: string;
}

const URGENCY_COLORS: Record<string, string> = {
  low: "text-green-400", moderate: "text-yellow-400",
  high: "text-orange-400", critical: "text-red-500",
};

export function ReportViewer({ report, role, overallConfidence, urgency }: Props) {
  const isPublic = role === "public";
  return (
    <div className="bg-gray-900 rounded-xl p-6 space-y-6 text-gray-100">
      <div>
        <h2 className="text-lg font-semibold text-gray-300 mb-1">Summary</h2>
        <p className="text-gray-100">{report.summary}</p>
      </div>

      {!isPublic && (
        <div>
          <h2 className="text-lg font-semibold text-gray-300 mb-2">Findings</h2>
          <ul className="space-y-2">
            {report.findings.map((f, i) => (
              <li key={i} className="bg-gray-800 rounded p-3">
                <span className="font-medium">{f.observation}</span>
                <span className="text-gray-400 text-sm ml-2">({f.location})</span>
                <span className="text-blue-400 text-sm ml-2">{(f.confidence * 100).toFixed(0)}% confidence</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div>
        <h2 className="text-lg font-semibold text-gray-300 mb-1">Differential Diagnosis</h2>
        <ul className="list-disc list-inside text-gray-200 space-y-1">
          {(isPublic ? report.differential_diagnosis.slice(0, 2) : report.differential_diagnosis)
            .map((d, i) => <li key={i}>{d}</li>)}
        </ul>
      </div>

      <div>
        <h2 className="text-lg font-semibold text-gray-300 mb-1">Risk Assessment</h2>
        <p className={`font-semibold ${URGENCY_COLORS[urgency] ?? "text-gray-100"}`}>
          Urgency: {urgency.toUpperCase()}
        </p>
        <p className="text-gray-200 mt-1">{report.risk_assessment}</p>
      </div>

      {!isPublic && (
        <div>
          <h2 className="text-lg font-semibold text-gray-300 mb-1">Confidence</h2>
          <p className="text-gray-200">{report.confidence_statement}</p>
          <p className="text-gray-400 text-sm mt-1">Overall: {(overallConfidence * 100).toFixed(1)}%</p>
        </div>
      )}

      <div>
        <h2 className="text-lg font-semibold text-gray-300 mb-1">Recommended Next Steps</h2>
        <ol className="list-decimal list-inside space-y-1 text-gray-200">
          {report.recommended_next_steps.map((s, i) => <li key={i}>{s}</li>)}
        </ol>
      </div>

      {report.radiologist_flags.length > 0 && (
        <div className="bg-red-900/40 border border-red-700 rounded p-3">
          <h2 className="font-semibold text-red-300 mb-1">⚠ Radiologist Flags</h2>
          <ul className="list-disc list-inside text-red-200 text-sm space-y-1">
            {report.radiologist_flags.map((f, i) => <li key={i}>{f}</li>)}
          </ul>
        </div>
      )}

      <div className="border-t border-gray-700 pt-4">
        <p className="text-xs text-gray-500 italic">{report.disclaimer}</p>
      </div>
    </div>
  );
}
