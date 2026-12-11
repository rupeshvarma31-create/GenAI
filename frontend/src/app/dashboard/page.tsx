"use client";
import { useEffect, useState } from "react";
import { apiClient } from "@/lib/api";
import Link from "next/link";

interface ScanSummary {
  id: string;
  status: string;
  created_at: string;
  urgency?: string;
}

const URGENCY_BADGE: Record<string, string> = {
  low: "bg-green-900 text-green-300",
  moderate: "bg-yellow-900 text-yellow-300",
  high: "bg-orange-900 text-orange-300",
  critical: "bg-red-900 text-red-300",
};

export default function DashboardPage() {
  const [scans, setScans] = useState<ScanSummary[]>([]);

  useEffect(() => {
    apiClient.get<ScanSummary[]>("/scans/").then(setScans).catch(console.error);
  }, []);

  return (
    <main className="min-h-screen bg-gray-950 p-8">
      <div className="flex justify-between items-center mb-8">
        <h1 className="text-3xl font-bold text-white">My Scans</h1>
        <Link href="/scans/upload"
          className="bg-blue-600 hover:bg-blue-700 text-white px-4 py-2 rounded-lg font-semibold">
          + Upload New Scan
        </Link>
      </div>
      {scans.length === 0 ? (
        <div className="text-center py-24">
          <p className="text-5xl mb-4">🧠</p>
          <p className="text-gray-400 text-lg">No scans yet.</p>
          <Link href="/scans/upload" className="text-blue-400 hover:underline mt-2 inline-block">
            Upload your first scan →
          </Link>
        </div>
      ) : (
        <div className="space-y-3">
          {scans.map(scan => (
            <Link key={scan.id} href={`/scans/${scan.id}`}
              className="flex items-center justify-between bg-gray-900 rounded-xl px-6 py-4 hover:bg-gray-800 transition">
              <div>
                <p className="text-white font-mono text-sm">{scan.id}</p>
                <p className="text-gray-500 text-xs mt-0.5">{scan.created_at}</p>
              </div>
              <div className="flex items-center gap-3">
                {scan.urgency && (
                  <span className={`px-2 py-0.5 rounded text-xs font-semibold ${URGENCY_BADGE[scan.urgency] ?? "bg-gray-800 text-gray-400"}`}>
                    {scan.urgency.toUpperCase()}
                  </span>
                )}
                <span className={`px-2 py-0.5 rounded text-xs font-semibold
                  ${scan.status === "complete" ? "bg-green-900 text-green-300" :
                    scan.status === "failed" ? "bg-red-900 text-red-300" :
                    "bg-blue-900 text-blue-300"}`}>
                  {scan.status}
                </span>
              </div>
            </Link>
          ))}
        </div>
      )}
    </main>
  );
}
