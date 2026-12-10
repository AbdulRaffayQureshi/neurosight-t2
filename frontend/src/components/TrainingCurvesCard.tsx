"use client";

import { Info } from "lucide-react";
import type { ReactElement, ReactNode } from "react";
import { useMemo, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { cx } from "../lib/cx";
import type { MetricsResponse, TrainingHistoryPoint } from "../types/api";

type CurveMetric = "loss" | "f1";

interface Props {
  metrics: MetricsResponse;
  /** Currently selected model key in MetricsTab (e.g. "resnet50", "primary"). */
  activeKey: string | null;
  activeLabel: string;
  primaryLabel: string;
}

interface ChartRow {
  epoch: number;
  "Train loss": number | null;
  "Val loss": number | null;
  "Val macro F1": number | null;
}

const LOSS_DOMAIN: [number, "auto"] = [0, "auto"];
const F1_DOMAIN: [number, number] = [0, 1];

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const num = (v: unknown): number | undefined => (typeof v === "number" && Number.isFinite(v) ? v : undefined);
const fmt = (v: number | null | undefined, digits = 3): string =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—";

/** Defensive parse of `metrics.history` (typed `unknown` in api.ts). */
export function parseHistory(raw: unknown): TrainingHistoryPoint[] {
  if (!Array.isArray(raw)) return [];
  const points: TrainingHistoryPoint[] = [];
  for (const item of raw as unknown[]) {
    if (!isRecord(item)) continue;
    const epoch = num(item["epoch"]);
    if (epoch === undefined) continue;
    const point: TrainingHistoryPoint = { epoch };
    const stage = item["stage"];
    if (typeof stage === "string") point.stage = stage;
    const lr = num(item["lr"]);
    if (lr !== undefined) point.lr = lr;
    const trainLoss = num(item["train_loss"]);
    if (trainLoss !== undefined) point.train_loss = trainLoss;
    const valLoss = num(item["val_loss"]);
    if (valLoss !== undefined) point.val_loss = valLoss;
    const valF1 = num(item["val_macro_f1"]);
    if (valF1 !== undefined) point.val_macro_f1 = valF1;
    const valBal = num(item["val_balanced_accuracy"]);
    if (valBal !== undefined) point.val_balanced_accuracy = valBal;
    const seconds = num(item["seconds"]);
    if (seconds !== undefined) point.seconds = seconds;
    points.push(point);
  }
  return points.sort((a, b) => a.epoch - b.epoch);
}

export default function TrainingCurvesCard({ metrics, activeKey, activeLabel, primaryLabel }: Props) {
  const [curve, setCurve] = useState<CurveMetric>("loss");
  const points = useMemo(() => parseHistory(metrics.history), [metrics.history]);

  const data = useMemo<ChartRow[]>(
    () =>
      points.map((p) => ({
        epoch: p.epoch,
        "Train loss": p.train_loss ?? null,
        "Val loss": p.val_loss ?? null,
        "Val macro F1": p.val_macro_f1 ?? null,
      })),
    [points],
  );

  const hasEpoch = (epoch: number): boolean => points.some((p) => p.epoch === epoch);

  const transitionEpoch = useMemo<number | null>(() => {
    const first = points[0];
    const firstFine = points.find((p) => p.stage === "finetune");
    if (firstFine && first && firstFine.epoch !== first.epoch) return firstFine.epoch;
    const warmup = metrics.warmup_epochs;
    if (typeof warmup === "number" && warmup > 0) {
      const candidate = warmup + 1;
      return points.some((p) => p.epoch === candidate) ? candidate : null;
    }
    return null;
  }, [points, metrics.warmup_epochs]);

  const isPrimary = activeKey === null || activeKey === "primary" || activeKey === metrics.primary_model;
  const isEnsemble = activeKey !== null && activeKey.startsWith("ensemble");
  const bestEpoch = typeof metrics.best_epoch === "number" && hasEpoch(metrics.best_epoch) ? metrics.best_epoch : null;

  const title = `Training curves · ${isPrimary ? primaryLabel : activeLabel}`;

  const shell = (body: ReactNode, headerRight?: ReactNode): ReactElement => (
    <section className="min-w-0 rounded-xl border border-slate-800 bg-slate-900/60 p-3 sm:p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
        {headerRight}
      </div>
      {body}
    </section>
  );

  if (!isPrimary) {
    return shell(
      <div className="flex items-start gap-2 rounded-lg border border-dashed border-slate-700 bg-slate-950/40 px-3 py-3 text-sm text-slate-400">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" aria-hidden="true" />
        <p className="min-w-0">
          Per-epoch training curves are stored for the primary production model ({primaryLabel}) only. Select {primaryLabel} to view them.
          {isEnsemble && " The ensemble is a soft vote over already-trained members and requires zero retraining, so it has no training history of its own."}
        </p>
      </div>,
    );
  }

  if (points.length === 0) {
    return shell(
      <div className="flex items-start gap-2 rounded-lg border border-dashed border-slate-700 bg-slate-950/40 px-3 py-3 text-sm text-slate-400">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" aria-hidden="true" />
        <p className="min-w-0">No per-epoch history found in test_metrics.json for {primaryLabel}.</p>
      </div>,
    );
  }

  const toggle = (
    <div role="tablist" aria-label="Curve metric" className="flex rounded-lg border border-slate-800 bg-slate-950/70 p-0.5">
      {(
        [
          { id: "loss", label: "Loss" },
          { id: "f1", label: "Val Macro F1" },
        ] as const
      ).map((o) => (
        <button
          key={o.id}
          type="button"
          role="tab"
          aria-selected={curve === o.id}
          onClick={() => setCurve(o.id)}
          className={cx(
            "rounded-md px-3 py-1 text-xs font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400 motion-reduce:transition-none",
            curve === o.id ? "bg-cyan-400/15 text-cyan-200 ring-1 ring-inset ring-cyan-400/40" : "text-slate-400 hover:text-slate-200",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );

  const stats: ReadonlyArray<{ label: string; value: string }> = [
    { label: "Best epoch", value: typeof metrics.best_epoch === "number" ? String(metrics.best_epoch) : "—" },
    { label: "Best val Macro F1", value: fmt(metrics.best_val_macro_f1) },
    {
      label: "Epochs",
      value:
        typeof metrics.epochs_completed === "number" && typeof metrics.epochs === "number"
          ? `${metrics.epochs_completed} / ${metrics.epochs}`
          : String(points.length),
    },
    { label: "Warm-up", value: typeof metrics.warmup_epochs === "number" ? `${metrics.warmup_epochs} ep` : "—" },
  ];

  return shell(
    <>
      <dl className="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {stats.map((s) => (
          <div key={s.label} className="min-w-0 rounded-lg border border-slate-800 bg-slate-950/50 px-3 py-2">
            <dt className="truncate text-[11px] text-slate-400">{s.label}</dt>
            <dd className="mt-0.5 text-sm font-semibold tabular-nums text-cyan-300">{s.value}</dd>
          </div>
        ))}
      </dl>

      <div className="h-64 w-full min-w-0 sm:h-72">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="epoch" tick={{ fill: "#94a3b8", fontSize: 11 }} axisLine={{ stroke: "#334155" }} tickLine={false} />
            <YAxis
              domain={curve === "f1" ? F1_DOMAIN : LOSS_DOMAIN}
              width={40}
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              axisLine={{ stroke: "#334155" }}
              tickLine={false}
              tickFormatter={(v: number) => v.toFixed(2)}
            />
            <Tooltip
              contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: 8, fontSize: 12 }}
              labelStyle={{ color: "#e2e8f0" }}
              labelFormatter={(label) => `Epoch ${String(label)}`}
              formatter={(value) => (typeof value === "number" ? value.toFixed(4) : String(value ?? "—"))}
            />
            <Legend wrapperStyle={{ fontSize: 11, color: "#94a3b8" }} />
            {transitionEpoch !== null && (
              <ReferenceLine
                x={transitionEpoch}
                stroke="#64748b"
                strokeDasharray="2 4"
                label={{ value: "Fine-tune", position: "insideTopLeft", fill: "#94a3b8", fontSize: 10 }}
              />
            )}
            {bestEpoch !== null && (
              <ReferenceLine
                x={bestEpoch}
                stroke="#2dd4bf"
                strokeDasharray="4 3"
                label={{ value: "Best", position: "insideTopRight", fill: "#5eead4", fontSize: 10 }}
              />
            )}
            {curve === "loss" ? (
              <>
                <Line type="monotone" dataKey="Train loss" stroke="#22d3ee" strokeWidth={2} dot={{ r: 2 }} connectNulls isAnimationActive={false} />
                <Line type="monotone" dataKey="Val loss" stroke="#fbbf24" strokeWidth={2} dot={{ r: 2 }} connectNulls isAnimationActive={false} />
              </>
            ) : (
              <Line type="monotone" dataKey="Val macro F1" stroke="#2dd4bf" strokeWidth={2} dot={{ r: 2 }} connectNulls isAnimationActive={false} />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </>,
    toggle,
  );
}