import { render, screen } from "@testing-library/react";
import "@testing-library/jest-dom";
import { ReportViewer } from "@/components/ReportViewer";
import { Report } from "@/types";

const mockReport: Report = {
  summary: "Test summary finding.",
  findings: [{ observation: "Mass detected", location: "right temporal", confidence: 0.88 }],
  differential_diagnosis: ["Glioma", "Meningioma"],
  risk_assessment: "High risk.",
  recommended_next_steps: ["Follow-up MRI in 4 weeks"],
  confidence_statement: "88% confidence.",
  radiologist_flags: [],
  disclaimer: "These findings are preliminary and must be reviewed by a qualified medical professional before any clinical decisions are made.",
};

test("public user sees summary but not raw confidence", () => {
  render(<ReportViewer report={mockReport} role="public" overallConfidence={0.88} urgency="high" />);
  expect(screen.getByText(/Test summary/i)).toBeInTheDocument();
  expect(screen.queryByText(/88% confidence/i)).not.toBeInTheDocument();
});

test("medical professional sees full confidence details", () => {
  render(<ReportViewer report={mockReport} role="medical_professional" overallConfidence={0.88} urgency="high" />);
  expect(screen.getByText(/88% confidence/i)).toBeInTheDocument();
});

test("disclaimer is always shown", () => {
  render(<ReportViewer report={mockReport} role="public" overallConfidence={0.88} urgency="low" />);
  expect(screen.getByText(/preliminary/i)).toBeInTheDocument();
});
