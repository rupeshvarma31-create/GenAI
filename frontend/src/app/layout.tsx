import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Cancer Detection AI",
  description: "AI-assisted brain MRI analysis",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
