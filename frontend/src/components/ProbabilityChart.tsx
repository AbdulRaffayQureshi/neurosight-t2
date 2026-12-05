"use client";

import { Activity, Timer } from "lucide-react";
import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { CLASS_LABELS } from "@/types/api";
import type { ClassLabel, PredictResponse } from "@/types/api";

const STAGE_COLOR: Record<ClassLabel, string> = {
  CN: "#34d399",
  MCI: "#fbbf24",
  AD: "#fb7185",
};

const STAGE_NAME: Record<ClassLabel, string> = {
  CN: "Cognitively Normal",
  MCI: "Mild Cognitive Impairment",
  AD: "Alzheimer's Disease",
};

const STAGE_BADGE: Record<ClassLabel, string> = {
  CN: "border-emerald-500/50 bg-emerald-500/15 text-emerald-300",
  MCI: "border-amber-500/50 bg-amber-500/15 text-amber-300",
  AD: "border-rose-500/50 bg-rose-500/15 text-rose-300",
};

interface ProbabilityChartProps {
  result: PredictResponse;
}

export default function ProbabilityChart({ result }: ProbabilityChartProps) {
  const data = CLASS_LABELS.map((label) => ({
    label,
    probability: result.probabilities[label],
  }));

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-cyan-300">
        <Activity className="h-4 w-4" /> Prediction
      </h2>

      <div className="flex flex-wrap items-center gap-3">
        <span className={`rounded-lg border px-4 py-1.5 font-mono text-2xl font-bold ${STAGE_BADGE[result.predicted_class]}`}>
          {result.predicted_class}
        </span>
        <div>
          <p className="text-sm text-slate-200">{STAGE_NAME[result.predicted_class]}</p>
          <p className="font-mono text-xs text-slate-400">
            confidence <span className="text-cyan-300">{(result.confidence * 100).toFixed(1)}%</span>
          </p>
        </div>
        <span className="ml-auto inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-950 px-3 py-1 font-mono text-xs text-slate-300">
          <Timer className="h-3.5 w-3.5 text-teal-400" />
          {result.inference_ms.toFixed(1)} ms
        </span>
      </div>

      <div className="mt-4 h-44 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 52, bottom: 4, left: 8 }}>
            <XAxis type="number" domain={[0, 1]} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} stroke="#64748b" fontSize={11} />
            <YAxis type="category" dataKey="label" stroke="#cbd5e1" fontSize={12} width={44} tickLine={false} />
            <Tooltip
              cursor={{ fill: "rgba(148,163,184,0.08)" }}
              contentStyle={{ background: "#020617", border: "1px solid #1e293b", borderRadius: 8, fontSize: 12 }}
              labelStyle={{ color: "#e2e8f0" }}
              formatter={(v) => [typeof v === "number" ? `${(v * 100).toFixed(2)}%` : String(v ?? ""), "Probability"]}
            />
            <Bar dataKey="probability" radius={[0, 4, 4, 0]} isAnimationActive>
              {data.map((d) => (
                <Cell key={d.label} fill={STAGE_COLOR[d.label]} fillOpacity={d.label === result.predicted_class ? 1 : 0.55} />
              ))}
              <LabelList
                dataKey="probability"
                position="right"
                formatter={(v: unknown) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "")}
                style={{ fill: "#e2e8f0", fontSize: 11, fontFamily: "ui-monospace, monospace" }}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <p className="mt-2 font-mono text-[11px] text-slate-500">
        model {result.model_version} · slice {result.slice_index_used}/{Math.max(result.total_slices - 1, 0)}
      </p>
    </section>
  );
}