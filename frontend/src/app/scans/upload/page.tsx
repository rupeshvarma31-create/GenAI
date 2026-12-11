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
    <main style={{ minHeight: "100vh", background: "#030712", padding: "2rem" }}>
      <h1 style={{ fontSize: "1.875rem", fontWeight: "bold", color: "white", marginBottom: "2rem" }}>
        Upload MRI Scan
      </h1>

      {/* label wraps the input — clicking anywhere in the zone opens the file dialog natively */}
      <label
        htmlFor="file-input"
        onDragOver={e => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={e => {
          e.preventDefault();
          setDragging(false);
          const f = e.dataTransfer.files[0];
          if (f) handleFile(f);
        }}
        style={{
          display: "block",
          border: `2px dashed ${dragging ? "#60a5fa" : "#374151"}`,
          borderRadius: "0.75rem",
          padding: "4rem",
          textAlign: "center",
          cursor: "pointer",
          background: dragging ? "rgba(37,99,235,0.1)" : "transparent",
        }}
      >
        <input
          id="file-input"
          type="file"
          style={{ display: "none" }}
          onChange={e => { const f = e.target.files?.[0]; if (f) handleFile(f); }}
        />
        <p style={{ fontSize: "3rem", marginBottom: "1rem" }}>🧠</p>
        <p style={{ color: "#d1d5db", fontSize: "1.125rem" }}>
          Drag &amp; drop a DICOM file here
        </p>
        <p style={{ color: "#6b7280", fontSize: "0.875rem", marginTop: "0.5rem" }}>
          or click to browse (.dcm files)
        </p>
        {uploading && (
          <p style={{ color: "#60a5fa", marginTop: "1rem" }}>Uploading and queuing analysis…</p>
        )}
        {error && (
          <p style={{ color: "#f87171", marginTop: "1rem" }}>{error}</p>
        )}
      </label>
    </main>
  );
}
