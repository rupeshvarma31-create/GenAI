"use client";
import { useEffect, useRef, useState } from "react";
import { AgentProgress } from "@/types";

const WS_BASE = process.env.NEXT_PUBLIC_WS_URL ?? "ws://localhost:8000";

const INITIAL_AGENTS: AgentProgress[] = [
  { agent: "detection", status: "pending", progress: 0 },
  { agent: "segmentation", status: "pending", progress: 0 },
  { agent: "classification", status: "pending", progress: 0 },
  { agent: "risk", status: "pending", progress: 0 },
];

export function useScanProgress(scanId: string) {
  const [agents, setAgents] = useState<AgentProgress[]>(INITIAL_AGENTS);
  const [done, setDone] = useState(false);
  const ws = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!scanId) return;
    ws.current = new WebSocket(`${WS_BASE}/scans/ws/${scanId}`);
    ws.current.onmessage = (e) => {
      const msg: AgentProgress & { all_complete?: boolean } = JSON.parse(e.data);
      if (msg.all_complete) { setDone(true); return; }
      setAgents(prev => prev.map(a => a.agent === msg.agent ? { ...a, ...msg } : a));
    };
    return () => ws.current?.close();
  }, [scanId]);

  return { agents, done };
}
