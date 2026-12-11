import { useRef, useEffect } from "react";

const WS_BASE =
  process.env.NEXT_PUBLIC_WS_BASE ?? "ws://localhost:8000";

export function useScanProgress(scanId: string | null) {
  const ws = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!scanId) return;

    ws.current = new WebSocket(`${WS_BASE}/scans/ws/${scanId}`);

    ws.current.onopen = () => {
      console.debug(`[WS] connected for scan ${scanId}`);
    };

    ws.current.onclose = () => {
      console.debug(`[WS] closed for scan ${scanId}`);
    };

    return () => {
      ws.current?.close();
    };
  }, [scanId]);

  return ws;
}
