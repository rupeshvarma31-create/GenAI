"use client";
import { useState, useCallback } from "react";
import { useRouter } from "next/navigation";
import { apiClient } from "@/lib/api";

export default function UploadPage() {
  const router = useRouter();
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");

  const handleFile = useCallback(async (file: File) => {
    setUploading(true);
    setError("");
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await apiClient.upload<{ scan_id: string }>("/scans/upload", form);
      router.push(`/scans/${res.scan_id}`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Upload failed");
      setUploading(false);
    }
  }, [router]);

  return (
    <main className="min-h-screen bg-gray-950 p-8">
      <h1 className="text-3xl font-bold text-white mb-8">Upload MRI Scan</h1>
      <div
        onDragOver={e => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={e => { e.preventDefault(); setDragging(false); const f = e.dataTransfer.files[0]; if (f) handleFile(f); }}
        className={`border-2 border-dashed rounded-xl p-16 text-center cursor-pointer transition-colors
          ${dragging ? "border-blue-400 bg-blue-900/20" : "border-gray-700 hover:border-gray-500"}`}
        onClick={() => document.getElementById("file-input")?.click()}
      >
        <input id="file-input" type="file" accept=".dcm" className="hidden"
          onChange={e => { const f = e.target.files?.[0]; if (f) handleFile(f); }} />
        <p className="text-5xl mb-4">🧠</p>
        <p className="text-gray-300 text-lg">Drag & drop a DICOM file here</p>
        <p className="text-gray-500 text-sm mt-2">or click to browse (.dcm files only)</p>
        {uploading && <p className="text-blue-400 mt-4 animate-pulse">Uploading and queuing analysis…</p>}
        {error && <p className="text-red-400 mt-4">{error}</p>}
      </div>
    </main>
  );
}
