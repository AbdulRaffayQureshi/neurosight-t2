"use client";

import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, BarChart3, Loader2, Inbox } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ApiRequestError, getMetrics, isAbortError } from "@/lib/api";
import { CLASS_LABELS } from "@/types/api";
import type { MetricsResponse, MetricValue, PerClassMetric } from "@/types/api";

type LoadState =
  | { kind: "loading" }
  | { kind: "empty" }
  | { kind: "error"; message: string }
  | { kind: "ready"; data: MetricsResponse };

function fmt(v: MetricValue | undefined, digits = 3): string {
  return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—";
}

function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function pick(row: Record<string, unknown>, keys: readonly string[]): number | null {
  for (const k of keys) {
    const v = num(row[k]);
    if (v !== null) return v;
  }
  return null;
}

interface PerClassRow {
  label: string;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  support: number | null;
}

function normalizePerClass(data: MetricsResponse): PerClassRow[] {
  const labels: readonly string[] = data.class_labels?.length ? data.class_labels : CLASS_LABELS;
  const byLabel = new Map<string, PerClassMetric>();
  const src = data.per_class_metrics;
  if (Array.isArray(src)) {
    src.forEach((row, i) => byLabel.set(String(row.label ?? row.class ?? labels[i] ?? i), row));
  } else if (src && typeof src === "object") {
    Object.entries(src).forEach(([k, v]) => byLabel.set(k, v));
  }
  return labels.map((label) => {
    const m = byLabel.get(label) ?? {};
    return {
      label,
      precision: pick(m, ["precision"]),
      recall: pick(m, ["recall", "sensitivity"]),
      f1: pick(m, ["f1", "f1_score", "f1-score"]),
      support: pick(m, ["support", "n"]),
    };
  });
}

interface AblationRow {
  model: string;
  macro_f1: number | null;
  balanced_accuracy: number | null;
  macro_roc_auc: number | null;
}

function normalizeAblation(data: MetricsResponse): AblationRow[] {
  const src = data.ablation_table;
  const entries: Array<[string | null, Record<string, unknown>]> = Array.isArray(src)
    ? src.map((r) => [null, r])
    : src && typeof src === "object"
      ? Object.entries(src).map(([k, v]) => [k, v])
      : [];
  return entries.map(([key, row], i) => ({
    model: String(row.model ?? row.model_backbone ?? row.backbone ?? row.name ?? key ?? `row ${i + 1}`),
    macro_f1: pick(row, ["macro_f1", "patient_macro_f1", "f1_macro", "test_macro_f1"]),
    balanced_accuracy: pick(row, ["balanced_accuracy", "patient_balanced_accuracy", "bal_acc"]),
    macro_roc_auc: pick(row, ["macro_roc_auc", "roc_auc_macro", "roc_auc", "auc"]),
  }));
}

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
      <p className="text-[11px] uppercase tracking-wider text-slate-400">{label}</p>
      <p className="mt-1 font-mono text-2xl font-semibold text-cyan-300">{value}</p>
      {sub && <p className="mt-0.5 font-mono text-[11px] text-slate-500">{sub}</p>}
    </div>
  );
}

function ConfusionMatrix({ labels, matrix }: { labels: readonly string[]; matrix: number[][] }) {
  return (
    <div className="overflow-x-auto">
      <div
        className="grid min-w-[340px] gap-1.5"
        style={{ gridTemplateColumns: `72px repeat(${labels.length}, minmax(64px, 1fr))` }}
      >
        <div />
        {labels.map((l) => (
          <div key={`p-${l}`} className="pb-1 text-center font-mono text-[11px] text-slate-400">
            pred {l}
          </div>
        ))}
        {labels.map((rowLabel, r) => {
          const row = matrix[r] ?? [];
          const rowSum = row.reduce((a, b) => a + (Number.isFinite(b) ? b : 0), 0);
          return (
            <div key={`row-${rowLabel}`} className="contents">
              <div className="flex items-center font-mono text-[11px] text-slate-400">true {rowLabel}</div>
              {labels.map((colLabel, c) => {
                const v = row[c] ?? 0;
                const frac = rowSum > 0 ? v / rowSum : 0;
                const alpha = 0.08 + frac * 0.8;
                const bg = r === c ? `rgba(34,211,238,${alpha})` : `rgba(251,113,133,${alpha})`;
                return (
                  <div
                    key={`${rowLabel}-${colLabel}`}
                    className="flex aspect-[4/3] flex-col items-center justify-center rounded-md border border-slate-800"
                    style={{ background: bg }}
                    title={`true ${rowLabel} → pred ${colLabel}: ${v} (${(frac * 100).toFixed(1)}% of row)`}
                  >
                    <span className="font-mono text-lg font-semibold text-slate-50">{v}</span>
                    <span className="font-mono text-[10px] text-slate-200/80">{(frac * 100).toFixed(0)}%</span>
                  </div>
                );
              })}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function MetricsTab() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });

  useEffect(() => {
    const ctrl = new AbortController();
    getMetrics(ctrl.signal)
      .then((data) => setState({ kind: "ready", data }))
      .catch((err: unknown) => {
        if (isAbortError(err)) return;
        if (err instanceof ApiRequestError && err.status === 404) {
          setState({ kind: "empty" });
          return;
        }
        setState({ kind: "error", message: err instanceof Error ? err.message : "Failed to load metrics." });
      });
    return () => ctrl.abort();
  }, []);

  const ready = state.kind === "ready" ? state.data : null;
  const perClass = useMemo(() => (ready ? normalizePerClass(ready) : []), [ready]);
  const ablation = useMemo(() => (ready ? normalizeAblation(ready) : []), [ready]);

  if (state.kind === "loading") {
    return (
      <div className="flex items-center justify-center gap-2 py-24 text-sm text-slate-400">
        <Loader2 className="h-5 w-5 animate-spin text-cyan-400" /> Loading evaluation metrics…
      </div>
    );
  }

  if (state.kind === "empty") {
    return (
      <div className="mx-auto max-w-lg rounded-xl border border-dashed border-slate-700 bg-slate-900/40 px-6 py-16 text-center">
        <Inbox className="mx-auto mb-3 h-9 w-9 text-slate-500" />
        <p className="text-sm font-medium text-slate-200">No evaluation metrics yet</p>
        <p className="mt-1 text-xs text-slate-400">
          <span className="font-mono">backend/artifacts/test_metrics.json</span> is written by{" "}
          <span className="font-mono">ml/train_resnet.py</span> after Kaggle training completes.
        </p>
      </div>
    );
  }

  if (state.kind === "error") {
    return (
      <div role="alert" className="mx-auto flex max-w-lg items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-4 text-sm text-rose-200">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
        <span>{state.message}</span>
      </div>
    );
  }

  const m = state.data;
  const labels: readonly string[] = m.class_labels?.length ? m.class_labels : CLASS_LABELS;
  const chartHasData = ablation.some((r) => r.macro_f1 !== null || r.balanced_accuracy !== null || r.macro_roc_auc !== null);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-slate-400">
        <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">model {m.model_version}</span>
        <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">{m.primary_model}</span>
        <span className="rounded-full border border-teal-500/40 bg-teal-500/10 px-3 py-1 text-teal-300">
          {m.evaluation_level}-level evaluation
        </span>
        <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">
          best epoch {m.best_epoch} · {m.epochs_completed}/{m.epochs} epochs
        </span>
      </div>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Kpi label="Patient Macro F1" value={fmt(m.macro_f1)} />
        <Kpi label="Balanced Accuracy" value={fmt(m.balanced_accuracy)} />
        <Kpi label="Macro ROC-AUC" value={fmt(m.macro_roc_auc)} sub={m.macro_roc_auc === null ? "undefined for test split" : undefined} />
        <Kpi label="Test Subjects / Scans" value={`${m.test_subjects} / ${m.test_scans}`} />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-cyan-300">
            <BarChart3 className="h-4 w-4" /> Confusion Matrix
          </h2>
          <ConfusionMatrix labels={labels} matrix={m.confusion_matrix} />
          <p className="mt-3 text-[11px] text-slate-500">Rows: true class · Columns: predicted · Cell shading: share of true-class row.</p>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="mb-4 text-sm font-semibold uppercase tracking-wider text-cyan-300">Per-Class Metrics</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-3 font-medium">Class</th>
                  <th className="py-2 pr-3 font-medium">Precision</th>
                  <th className="py-2 pr-3 font-medium">Recall</th>
                  <th className="py-2 pr-3 font-medium">F1</th>
                  <th className="py-2 font-medium">Support</th>
                </tr>
              </thead>
              <tbody className="font-mono text-slate-200">
                {perClass.map((r) => (
                  <tr key={r.label} className="border-b border-slate-800/60 last:border-0">
                    <td className="py-2 pr-3 font-semibold text-teal-300">{r.label}</td>
                    <td className="py-2 pr-3">{fmt(r.precision)}</td>
                    <td className="py-2 pr-3">{fmt(r.recall)}</td>
                    <td className="py-2 pr-3">{fmt(r.f1)}</td>
                    <td className="py-2">{r.support ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <h2 className="mb-4 text-sm font-semibold uppercase tracking-wider text-cyan-300">Ablation — ResNet-18 vs ResNet-50</h2>
        {ablation.length === 0 ? (
          <p className="text-xs text-slate-400">No ablation rows present in test_metrics.json.</p>
        ) : (
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                    <th className="py-2 pr-3 font-medium">Model</th>
                    <th className="py-2 pr-3 font-medium">Macro F1</th>
                    <th className="py-2 pr-3 font-medium">Bal. Acc.</th>
                    <th className="py-2 font-medium">Macro ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="font-mono text-slate-200">
                  {ablation.map((r) => (
                    <tr key={r.model} className="border-b border-slate-800/60 last:border-0">
                      <td className="py-2 pr-3 font-semibold text-teal-300">{r.model}</td>
                      <td className="py-2 pr-3">{fmt(r.macro_f1)}</td>
                      <td className="py-2 pr-3">{fmt(r.balanced_accuracy)}</td>
                      <td className="py-2">{fmt(r.macro_roc_auc)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {chartHasData && (
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={ablation} margin={{ top: 8, right: 8, bottom: 4, left: -16 }}>
                    <CartesianGrid stroke="#1e293b" vertical={false} />
                    <XAxis dataKey="model" stroke="#94a3b8" fontSize={11} />
                    <YAxis domain={[0, 1]} stroke="#64748b" fontSize={11} />
                    <Tooltip
                      cursor={{ fill: "rgba(148,163,184,0.08)" }}
                      contentStyle={{ background: "#020617", border: "1px solid #1e293b", borderRadius: 8, fontSize: 12 }}
                      formatter={(v) => (typeof v === "number" ? v.toFixed(3) : "—")}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="macro_f1" name="Macro F1" fill="#22d3ee" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="balanced_accuracy" name="Bal. Acc." fill="#2dd4bf" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="macro_roc_auc" name="Macro ROC-AUC" fill="#818cf8" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}