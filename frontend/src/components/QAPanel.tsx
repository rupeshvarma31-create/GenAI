// frontend/src/components/QAPanel.tsx
"use client";
import { useState } from "react";
import { apiClient } from "@/lib/api";
import { RagAnswer } from "@/types";

interface Props { scanId: string; }

export function QAPanel({ scanId }: Props) {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<RagAnswer | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function ask(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError("");
    setAnswer(null);
    try {
      const res = await apiClient.post<RagAnswer>("/rag/query", {
        question,
        scan_id: scanId,
      });
      setAnswer(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ marginTop: "1.5rem", background: "#111827", borderRadius: "0.75rem", padding: "1.25rem" }}>
      <h2 style={{ color: "#e5e7eb", fontSize: "1rem", fontWeight: 600, marginBottom: "0.75rem" }}>
        Ask about this scan
      </h2>
      <form onSubmit={ask} style={{ display: "flex", gap: "0.5rem" }}>
        <textarea
          value={question}
          onChange={e => setQuestion(e.target.value)}
          placeholder="e.g. What distinguishes a Grade III from Grade IV glioma on MRI?"
          rows={2}
          style={{ flex: 1, background: "#1f2937", color: "#f9fafb", borderRadius: "0.5rem",
                   padding: "0.5rem", border: "1px solid #374151", resize: "vertical" }}
        />
        <button type="submit" disabled={loading}
          style={{ background: "#2563eb", color: "white", border: "none", borderRadius: "0.5rem",
                   padding: "0 1rem", fontWeight: 600, cursor: "pointer" }}>
          {loading ? "…" : "Ask"}
        </button>
      </form>

      {error && <p style={{ color: "#f87171", marginTop: "0.75rem" }}>{error}</p>}

      {answer && (
        <div style={{ marginTop: "1rem" }}>
          <p style={{ color: answer.sufficient ? "#f3f4f6" : "#9ca3af",
                      whiteSpace: "pre-wrap", lineHeight: 1.6 }}>
            {answer.answer}
          </p>
          {answer.citations.length > 0 && (
            <div style={{ marginTop: "0.75rem", borderTop: "1px solid #374151", paddingTop: "0.75rem" }}>
              <p style={{ color: "#9ca3af", fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.4rem" }}>
                Sources
              </p>
              <ul style={{ color: "#9ca3af", fontSize: "0.8rem", listStyle: "disc", paddingLeft: "1.25rem" }}>
                {answer.citations.map((c, i) => (
                  <li key={c.doc_title + String(i)} style={{ marginBottom: "0.35rem" }}>
                    <strong>{c.doc_title}</strong> — {c.source}
                    {c.snippet && (
                      <span style={{ display: "block", color: "#6b7280", fontStyle: "italic", marginTop: "0.15rem" }}>
                        &ldquo;{c.snippet}&rdquo;
                      </span>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
