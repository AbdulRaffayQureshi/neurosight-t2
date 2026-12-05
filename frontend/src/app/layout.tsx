import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "NeuroSight-T2 — ADNI T2 Alzheimer's AI",
  description: "CN / MCI / AD classification of ADNI T2-FLAIR MRI with Grad-CAM explainability.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="bg-slate-950 font-sans text-slate-200 antialiased">{children}</body>
    </html>
  );
}