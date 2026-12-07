"use client";

import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, BarChart3, Loader2, Inbox } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ApiRequestError, getMetrics, isAbortError } from "@/lib/api";
import { CLASS_LABELS } from "@/types/api";
import type { MetricsResponse, PerClassMetric } from "@/types/api";

type LoadState =
  | { kind: "loading" }
  | { kind: "empty" }
  | { kind: "error"; message: string }
  | { kind: "ready"; data: MetricsResponse };

const ENSEMBLE_KEY = "ensemble_resnet50_densenet121";
const MODEL_ORDER: readonly string[] = ["resnet18", "resnet50", "densenet121", ENSEMBLE_KEY];
const MODEL_LABELS: Record<string, string> = {
  resnet18: "ResNet-18",
  resnet50: "ResNet-50",
  densenet121: "DenseNet-121",
  [ENSEMBLE_KEY]: "Ensemble (R50 + D121)",
};

function modelLabel(key: string): string {
  return MODEL_LABELS[key] ?? key;
}

function fmt(v: unknown, digits = 3): string {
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

function asRecord(v: unknown): Record<string, unknown> | null {
  return v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

function strOrNull(v: unknown): string | null {
  return typeof v === "string" && v.length > 0 ? v : null;
}

function strList(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
}

function parseMatrix(v: unknown): number[][] | null {
  if (!Array.isArray(v) || v.length === 0) return null;
  const rows: number[][] = [];
  for (const r of v) {
    if (!Array.isArray(r)) return null;
    rows.push(r.map((x) => (typeof x === "number" && Number.isFinite(x) ? x : 0)));
  }
  return rows;
}

interface PerClassRow {
  label: string;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  support: number | null;
}

function normalizePerClass(src: unknown, labels: readonly string[]): PerClassRow[] {
  const byLabel = new Map<string, PerClassMetric>();
  if (Array.isArray(src)) {
    (src as PerClassMetric[]).forEach((row, i) => byLabel.set(String(row.label ?? row.class ?? labels[i] ?? i), row));
  } else if (src && typeof src === "object") {
    Object.entries(src as Record<string, PerClassMetric>).forEach(([k, v]) => byLabel.set(k, v));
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

/** Legacy fallback: `ablation_table` rows (list or dict) from test_metrics.json files without a `models` map. */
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

interface ModelView {
  key: string;
  label: string;
  kind: "single" | "ensemble";
  members: string[];
  available: boolean;
  model_version: string | null;
  macro_f1: number | null;
  balanced_accuracy: number | null;
  macro_roc_auc: number | null;
  f1: Record<string, number | null>;
  confusion_matrix: number[][] | null;
  perClass: PerClassRow[];
  best_epoch: number | null;
  epochs_completed: number | null;
  epochs: number | null;
}

function isAvailable(v: Pick<ModelView, "macro_f1" | "balanced_accuracy" | "macro_roc_auc" | "confusion_matrix">): boolean {
  return v.macro_f1 !== null || v.balanced_accuracy !== null || v.macro_roc_auc !== null || v.confusion_matrix !== null;
}

function emptyView(key: string, labels: readonly string[]): ModelView {
  const isEnsemble = key.startsWith("ensemble_");
  return {
    key,
    label: modelLabel(key),
    kind: isEnsemble ? "ensemble" : "single",
    members: key === ENSEMBLE_KEY ? ["resnet50", "densenet121"] : [key],
    available: false,
    model_version: null,
    macro_f1: null,
    balanced_accuracy: null,
    macro_roc_auc: null,
    f1: Object.fromEntries(labels.map((l) => [l, null])),
    confusion_matrix: null,
    perClass: normalizePerClass(null, labels),
    best_epoch: null,
    epochs_completed: null,
    epochs: null,
  };
}

function viewFromEntry(key: string, entry: Record<string, unknown>, labels: readonly string[]): ModelView {
  const perClass = normalizePerClass(entry.per_class_metrics, labels);
  const f1Src = asRecord(entry.per_class_f1);
  const f1: Record<string, number | null> = {};
  for (const l of labels) {
    const direct = f1Src ? num(f1Src[l]) : null;
    f1[l] = direct ?? perClass.find((r) => r.label === l)?.f1 ?? null;
  }
  const kind = entry.kind === "ensemble" || key.startsWith("ensemble_") ? "ensemble" : "single";
  const members = strList(entry.members);
  const base = {
    macro_f1: num(entry.macro_f1),
    balanced_accuracy: num(entry.balanced_accuracy),
    macro_roc_auc: num(entry.macro_roc_auc),
    confusion_matrix: parseMatrix(entry.confusion_matrix),
  };
  return {
    key,
    label: modelLabel(key),
    kind,
    members: members.length > 0 ? members : [key],
    available: isAvailable(base),
    model_version: strOrNull(entry.model_version),
    ...base,
    f1,
    perClass,
    best_epoch: num(entry.best_epoch),
    epochs_completed: num(entry.epochs_completed),
    epochs: num(entry.epochs),
  };
}

/** Canonical order (R18, R50, D121, ensemble) with placeholders for models not yet evaluated, then any extra models. */
function buildViews(data: MetricsResponse, labels: readonly string[]): ModelView[] {
  const byKey = new Map<string, ModelView>();
  const modelsObj = asRecord((data as unknown as { models?: unknown }).models);
  if (modelsObj) {
    for (const [key, raw] of Object.entries(modelsObj)) {
      const entry = asRecord(raw);
      if (entry) byKey.set(key, viewFromEntry(key, entry, labels));
    }
  }
  if (byKey.size === 0) {
    // Pre-ensemble test_metrics.json: primary model from top-level keys, other models from ablation_table rows.
    const primaryKey = strOrNull(data.primary_model) ?? "model";
    byKey.set(
      primaryKey,
      viewFromEntry(
        primaryKey,
        {
          macro_f1: data.macro_f1,
          balanced_accuracy: data.balanced_accuracy,
          macro_roc_auc: data.macro_roc_auc,
          confusion_matrix: data.confusion_matrix,
          per_class_metrics: data.per_class_metrics,
          model_version: data.model_version,
          best_epoch: data.best_epoch,
          epochs_completed: data.epochs_completed,
          epochs: data.epochs,
        },
        labels,
      ),
    );
    for (const row of normalizeAblation(data)) {
      if (byKey.has(row.model)) continue;
      const base = {
        macro_f1: row.macro_f1,
        balanced_accuracy: row.balanced_accuracy,
        macro_roc_auc: row.macro_roc_auc,
        confusion_matrix: null,
      };
      byKey.set(row.model, { ...emptyView(row.model, labels), ...base, available: isAvailable(base) });
    }
  }
  const ordered: ModelView[] = MODEL_ORDER.map((k) => byKey.get(k) ?? emptyView(k, labels));
  byKey.forEach((v, k) => {
    if (!MODEL_ORDER.includes(k)) ordered.push(v);
  });
  return ordered;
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
  const [selected, setSelected] = useState<string | null>(null);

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
  const labels: readonly string[] = ready?.class_labels?.length ? ready.class_labels : CLASS_LABELS;
  const views = useMemo(() => (ready ? buildViews(ready, labels) : []), [ready, labels]);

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
          <span className="font-mono">ml/train_resnet.py</span> and{" "}
          <span className="font-mono">ml/eval_ensemble.py</span> after Kaggle training completes.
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
  const availableViews = views.filter((v) => v.available);
  const primaryKey = strOrNull(m.primary_model);
  const active: ModelView | undefined =
    views.find((v) => v.key === selected && v.available) ??
    views.find((v) => v.key === primaryKey && v.available) ??
    availableViews[0] ??
    views[0];
  const bestKey = availableViews.reduce<ModelView | null>(
    (best, v) => (v.macro_f1 !== null && (best === null || v.macro_f1 > (best.macro_f1 ?? -1)) ? v : best),
    null,
  )?.key;
  const chartData = availableViews.map((v) => ({
    model: v.label,
    macro_f1: v.macro_f1,
    balanced_accuracy: v.balanced_accuracy,
    macro_roc_auc: v.macro_roc_auc,
  }));
  const chartHasData = chartData.some((r) => r.macro_f1 !== null || r.balanced_accuracy !== null || r.macro_roc_auc !== null);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-slate-400">
        <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">
          model {active?.model_version ?? active?.key ?? m.model_version}
        </span>
        <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">{active?.label ?? m.primary_model}</span>
        {active?.kind === "ensemble" && (
          <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">
            soft vote · {active.members.map(modelLabel).join(" + ")}
          </span>
        )}
        <span className="rounded-full border border-teal-500/40 bg-teal-500/10 px-3 py-1 text-teal-300">
          {m.evaluation_level}-level evaluation
        </span>
        {active && active.best_epoch !== null && (
          <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">
            best epoch {active.best_epoch} · {active.epochs_completed ?? "?"}/{active.epochs ?? "?"} epochs
          </span>
        )}
      </div>

      <div role="group" aria-label="Select model" className="flex flex-wrap gap-2">
        {views.map((v) => {
          const isActive = active?.key === v.key;
          return (
            <button
              key={v.key}
              type="button"
              disabled={!v.available}
              aria-pressed={isActive}
              onClick={() => setSelected(v.key)}
              className={[
                "rounded-lg border px-3 py-1.5 font-mono text-xs transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400",
                isActive
                  ? "border-cyan-400/60 bg-cyan-400/10 text-cyan-200"
                  : "border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500",
                v.available ? "" : "cursor-not-allowed opacity-40",
              ].join(" ")}
              title={v.available ? `Show ${v.label} metrics` : `${v.label} not evaluated yet`}
            >
              {v.label}
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Kpi label="Patient Macro F1" value={fmt(active?.macro_f1)} />
        <Kpi label="Balanced Accuracy" value={fmt(active?.balanced_accuracy)} />
        <Kpi
          label="Macro ROC-AUC"
          value={fmt(active?.macro_roc_auc)}
          sub={active?.available && active.macro_roc_auc === null ? "undefined for test split" : undefined}
        />
        <Kpi label="Test Subjects / Scans" value={`${m.test_subjects} / ${m.test_scans}`} />
      </div>

      <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <h2 className="mb-4 text-sm font-semibold uppercase tracking-wider text-cyan-300">
          Model comparison — patient-level, identical leakage-free test split
        </h2>
        <div className="grid gap-6 xl:grid-cols-5">
          <div className="overflow-x-auto xl:col-span-3">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="py-2 pr-3 font-medium">Macro F1</th>
                  <th className="py-2 pr-3 font-medium">Bal. Acc.</th>
                  <th className="py-2 pr-3 font-medium">Macro ROC-AUC</th>
                  {labels.map((l) => (
                    <th key={`h-${l}`} className="py-2 pr-3 font-medium">
                      F1 {l}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="font-mono text-slate-200">
                {views.map((v) => (
                  <tr
                    key={v.key}
                    className={`border-b border-slate-800/60 last:border-0 ${active?.key === v.key ? "bg-cyan-400/5" : ""} ${v.available ? "" : "text-slate-500"}`}
                  >
                    <td className="py-2 pr-3 font-semibold text-teal-300">
                      {v.label}
                      {v.key === bestKey && (
                        <span className="ml-2 rounded border border-cyan-400/40 px-1.5 py-0.5 text-[10px] font-medium text-cyan-300">
                          best F1
                        </span>
                      )}
                      {!v.available && <span className="ml-2 text-[10px] font-normal text-slate-500">not evaluated</span>}
                    </td>
                    <td className="py-2 pr-3">{fmt(v.macro_f1)}</td>
                    <td className="py-2 pr-3">{fmt(v.balanced_accuracy)}</td>
                    <td className="py-2 pr-3">{fmt(v.macro_roc_auc)}</td>
                    {labels.map((l) => (
                      <td key={`${v.key}-${l}`} className="py-2 pr-3">
                        {fmt(v.f1[l])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {chartHasData ? (
            <div className="h-64 w-full xl:col-span-2">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 8, bottom: 4, left: -16 }}>
                  <CartesianGrid stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="model" stroke="#94a3b8" fontSize={10} interval={0} />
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
          ) : (
            <p className="text-xs text-slate-400 xl:col-span-2">No comparison rows present in test_metrics.json.</p>
          )}
        </div>
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-cyan-300">
            <BarChart3 className="h-4 w-4" /> Confusion Matrix · {active?.label}
          </h2>
          {active?.confusion_matrix ? (
            <ConfusionMatrix labels={labels} matrix={active.confusion_matrix} />
          ) : (
            <p className="text-xs text-slate-400">No confusion matrix recorded for this model.</p>
          )}
          <p className="mt-3 text-[11px] text-slate-500">Rows: true class · Columns: predicted · Cell shading: share of true-class row.</p>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="mb-4 text-sm font-semibold uppercase tracking-wider text-cyan-300">Per-Class Metrics · {active?.label}</h2>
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
                {(active?.perClass ?? []).map((r) => (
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
    </div>
  );
}