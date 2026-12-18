export type UserRole = "public" | "medical_professional" | "admin";

export interface User {
  id: string;
  email: string;
  role: UserRole;
}

export type AgentName = "detection" | "segmentation" | "classification" | "risk";
export type AgentStatus = "pending" | "running" | "complete" | "failed";

export interface AgentProgress {
  agent: AgentName;
  status: AgentStatus;
  progress: number;
  message?: string;
}

export interface Finding {
  observation: string;
  location: string;
  confidence: number;
}

export interface Report {
  summary: string;
  findings: Finding[];
  differential_diagnosis: string[];
  risk_assessment: string;
  recommended_next_steps: string[];
  confidence_statement: string;
  radiologist_flags: string[];
  disclaimer: string;
}

export interface ScanReport {
  scan_id: string;
  report_json: Report;
  overall_confidence: number;
  urgency: "low" | "moderate" | "high" | "critical";
  disclaimer_shown: true;
}

export interface RagCitation {
  doc_title: string;
  source: string;
  snippet: string;
}

export interface RagAnswer {
  answer: string;
  citations: RagCitation[];
  sufficient: boolean;
}
