import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "NeuroSight-T2 | MRI Staging",
  description:
    "Research prototype that stages ADNI T2-weighted brain MRI as CN, MCI or AD with live Grad-CAM explainability. Not a medical device.",
  applicationName: "NeuroSight-T2",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#020617",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-slate-950 text-slate-100 antialiased">{children}</body>
    </html>
  );
}