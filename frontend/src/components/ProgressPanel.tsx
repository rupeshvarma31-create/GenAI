import { AgentProgress } from "@/types";

interface Props { agents: AgentProgress[]; }

const STATUS_ICONS: Record<string, string> = {
  pending: "○", running: "⠿", complete: "✓", failed: "✗",
};

export function ProgressPanel({ agents }: Props) {
  return (
    <div className="bg-gray-900 rounded-xl p-4 space-y-3">
      <h2 className="text-sm font-semibold text-gray-400 uppercase tracking-wide">Analysis Progress</h2>
      {agents.map(a => (
        <div key={a.agent} className="flex items-center gap-3">
          <span className="text-lg font-mono w-6 text-center
            text-gray-400 data-[status=complete]:text-green-400
            data-[status=running]:text-blue-400
            data-[status=failed]:text-red-400"
            data-status={a.status}>
            {STATUS_ICONS[a.status]}
          </span>
          <div className="flex-1">
            <div className="flex justify-between text-sm">
              <span className="text-gray-300 capitalize">{a.agent} Agent</span>
              <span className="text-gray-500">{a.progress}%</span>
            </div>
            <div className="mt-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
              <div className="h-full bg-blue-500 transition-all duration-300"
                style={{ width: `${a.progress}%` }} />
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
