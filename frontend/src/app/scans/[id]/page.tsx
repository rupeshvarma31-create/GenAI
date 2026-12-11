"use client";
import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import { useScanProgress } from "@/lib/websocket";
import { apiClient } from "@/lib/api";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { ReportViewer } from "@/components/ReportViewer";
import { ProgressPanel } from "@/components/ProgressPanel";
import { RiskGauge } from "@/components/RiskGauge";
import { ScanReport, UserRole, AgentProgress, AgentName } from "@/types";

const INITIAL_AGENTS: AgentProgress[] = [
  { agent: "detection", status: "pending", progress: 0 },
  { agent: "segmentation", status: "pending", progress: 0 },
  { agent: "classification", status: "pending", progress: 0 },
  { agent: "risk", status: "pending", progress: 0 },
];

export default function ScanResultPage() {
  const { id } = useParams<{ id: string }>();
  const ws = useScanProgress(id);
  const [agents, setAgents] = useState<AgentProgress[]>(INITIAL_AGENTS);
  const [done, setDone] = useState(false);
  const [report, setReport] = useState<ScanReport | null>(null);
  const [role] = useState<UserRole>("public"); // In production: read from auth context

  useEffect(() => {
    const socket = ws.current;
    if (!socket) return;
    socket.onmessage = (e: MessageEvent) => {
      const msg: AgentProgress & { all_complete?: boolean } = JSON.parse(e.data);
      if (msg.all_complete) { setDone(true); return; }
      setAgents(prev => prev.map(a => a.agent === msg.agent ? { ...a, ...msg } : a));
    };
  }, [ws]);

  useEffect(() => {
    if (!done) return;
    apiClient.get<ScanReport>(`/scans/${id}/report`)
      .then(setReport)
      .catch(console.error);
  }, [done, id]);

  return (
    <main className="min-h-screen bg-gray-950 p-6">
      <DisclaimerBanner role={role} />
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mt-4">
        <div className="bg-gray-900 rounded-xl p-4 min-h-96 flex items-center justify-center">
          <p className="text-gray-500">DICOM viewer — scan {id}</p>
        </div>
        <div className="space-y-4">
          {!done && <ProgressPanel agents={agents} />}
          {done && report && (
            <>
              <div className="flex justify-center">
                <RiskGauge score={0} urgency={report.urgency} />
              </div>
              <ReportViewer
                report={report.report_json}
                role={role}
                overallConfidence={report.overall_confidence}
                urgency={report.urgency}
              />
            </>
          )}
          {done && !report && (
            <p className="text-gray-400 text-center">Loading report…</p>
          )}
        </div>
      </div>
    </main>
  );
}
