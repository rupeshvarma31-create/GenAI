import { render, screen } from "@testing-library/react";
import "@testing-library/jest-dom";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";

test("shows warning for public user", () => {
  render(<DisclaimerBanner role="public" />);
  expect(screen.getByText(/not a medical diagnosis/i)).toBeInTheDocument();
});

test("shows find a specialist link for public user", () => {
  render(<DisclaimerBanner role="public" />);
  expect(screen.getByText(/find a specialist/i)).toBeInTheDocument();
});

test("shows lighter advisory for medical professional", () => {
  render(<DisclaimerBanner role="medical_professional" />);
  expect(screen.getByText(/AI-assisted/i)).toBeInTheDocument();
});
