"use client";

import { Loader2 } from "lucide-react";
import type { ReactNode } from "react";
import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { cx } from "../lib/cx";
import { ApiRequestError, getMetrics } from "../lib/api";
import TrainingCurvesCard from "./TrainingCurvesCard";
import type { LevelMetrics, MetricsResponse, ModelMetrics } from "../types/api";

type LoadState = "loading" | "ready" | "empty" | "error";
type Level = "patient" | "scan";

interface ModelLabel {
  full: string;
  chart: string;
  short: string;
}

interface Column {
  key: string;
  label: string;
  read: (level: LevelMetrics | undefined) => number | null | undefined;
}

const CLASS_LABELS = ["CN", "MCI", "AD"] as const;
const MODEL_ORDER: readonly string[] = ["resnet18", "resnet50", "densenet121", "ensemble_resnet50_densenet121"];

const MODEL_LABELS: Record<string, ModelLabel> = {
  resnet18: { full: "ResNet-18", chart: "ResNet-18", short: "R18" },
  resnet50: { full: "ResNet-50", chart: "ResNet-50", short: "R50" },
  densenet121: { full: "DenseNet-121", chart: "DenseNet-121", short: "D121" },
  ensemble_resnet50_densenet121: { full: "Ensemble (R50 + D121)", chart: "Ensemble", short: "Ens" },
  primary: { full: "Model", chart: "Model", short: "Model" },
};

const labelFor = (key: string): ModelLabel =>
  MODEL_LABELS[key] ?? { full: key, chart: key, short: key.slice(0, 4).toUpperCase() };

const COLUMNS: ReadonlyArray<Column> = [
  { key: "macro_f1", label: "Macro F1", read: (l) => l?.macro_f1 },
  { key: "balanced_accuracy", label: "Bal. Acc", read: (l) => l?.balanced_accuracy },
  { key: "macro_roc_auc", label: "ROC-AUC", read: (l) => l?.macro_roc_auc },
  { key: "f1_cn", label: "CN F1", read: (l) => (l?.per_class ?? l?.per_class_metrics)?.["CN"]?.f1 },
  { key: "f1_mci", label: "MCI F1", read: (l) => (l?.per_class ?? l?.per_class_metrics)?.["MCI"]?.f1 },
  { key: "f1_ad", label: "AD F1", read: (l) => (l?.per_class ?? l?.per_class_metrics)?.["AD"]?.f1 },
];

const accuracyFromMatrix = (matrix: number[][] | undefined): number | undefined => {
  if (!matrix || matrix.length === 0) return undefined;
  let correct = 0;
  let total = 0;
  for (let i = 0; i < matrix.length; i += 1) {
    const row = matrix[i];
    if (!row) continue;
    for (let j = 0; j < row.length; j += 1) {
      const cell = row[j] ?? 0;
      total += cell;
      if (i === j) correct += cell;
    }
  }
  return total > 0 ? correct / total : undefined;
};

const fmt = (value: number | null | undefined, digits = 3): string =>
  typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";

function useIsNarrow(maxWidthPx: number): boolean {
  const [narrow, setNarrow] = useState<boolean>(false);
  useEffect(() => {
    const mq = window.matchMedia(`(max-width: ${maxWidthPx}px)`);
    const update = (): void => setNarrow(mq.matches);
    update();
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, [maxWidthPx]);
  return narrow;
}

function Card({ title, children, className }: { title: string; children: ReactNode; className?: string }) {
  return (
    <section className={cx("min-w-0 rounded-xl border border-slate-800 bg-slate-900/60 p-3 sm:p-4", className)}>
      <h3 className="mb-3 text-sm font-semibold text-slate-200">{title}</h3>
      {children}
    </section>
  );
}

function ConfusionMatrix({ matrix }: { matrix: number[][] | undefined }) {
  if (!matrix || matrix.length === 0) {
    return <p className="text-sm text-slate-500">Confusion matrix not available for this selection.</p>;
  }
  const cols = matrix[0]?.length ?? CLASS_LABELS.length;
  const max = Math.max(1, ...matrix.flat());
  const gridStyle = { gridTemplateColumns: `auto repeat(${cols}, minmax(0, 1fr))` };

  return (
    <div className="mx-auto w-full max-w-sm">
      <p className="mb-2 text-center text-[11px] uppercase tracking-wide text-slate-500">Rows: true · Columns: predicted</p>
      <div className="grid gap-1" style={gridStyle}>
        <span />
        {Array.from({ length: cols }, (_, j) => (
          <span key={`h-${j}`} className="pb-1 text-center text-[10px] font-medium text-slate-400 sm:text-xs">
            {CLASS_LABELS[j] ?? String(j)}
          </span>
        ))}
        {matrix.map((row, i) => (
          <div key={`r-${i}`} className="contents">
            <span className="flex items-center pr-1.5 text-[10px] font-medium text-slate-400 sm:text-xs">
              {CLASS_LABELS[i] ?? String(i)}
            </span>
            {row.map((value, j) => (
              <span
                key={`c-${i}-${j}`}
                style={{ backgroundColor: `rgba(34, 211, 238, ${0.08 + 0.62 * (value / max)})` }}
                className={cx(
                  "flex aspect-square items-center justify-center rounded-md text-sm font-semibold tabular-nums text-slate-50 sm:text-base",
                  i === j && "ring-1 ring-inset ring-teal-300/60",
                )}
              >
                {value}
              </span>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

export default function MetricsTab() {
  const [state, setState] = useState<LoadState>("loading");
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [level, setLevel] = useState<Level>("patient");
  const [selected, setSelected] = useState<string | null>(null);
  const narrow = useIsNarrow(640);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const data = await getMetrics();
        if (cancelled) return;
        if (!data) {
          setState("empty");
          return;
        }
        setMetrics(data);
        setState("ready");
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiRequestError && err.status === 404) {
          setState("empty");
          return;
        }
        setErrorMsg(
          err instanceof ApiRequestError
            ? `${err.status}: ${err.detail}`
            : err instanceof Error
              ? err.message
              : "Failed to load metrics.",
        );
        setState("error");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const entries = useMemo<Array<[string, ModelMetrics]>>(() => {
    if (!metrics) return [];
    const models = metrics.models;
    if (models && Object.keys(models).length > 0) {
      const known = MODEL_ORDER.filter((k) => k in models);
      const extra = Object.keys(models).filter((k) => !MODEL_ORDER.includes(k));
      return [...known, ...extra].map((k) => [k, models[k]] as [string, ModelMetrics]);
    }
    return [["primary", { scan_level: metrics.scan_level, patient_level: metrics.patient_level }]];
  }, [metrics]);

  const hasPatient = entries.some(([, m]) => m.patient_level !== undefined);
  const hasScan = entries.some(([, m]) => m.scan_level !== undefined);
  const activeLevel: Level =
    level === "patient" ? (hasPatient || !hasScan ? "patient" : "scan") : hasScan || !hasPatient ? "scan" : "patient";

  const defaultKey = entries.find(([k]) => k === "resnet50")?.[0] ?? entries.find(([k]) => k.startsWith("ensemble"))?.[0] ?? entries[entries.length - 1]?.[0] ?? null;
  const activeKey = selected !== null && entries.some(([k]) => k === selected) ? selected : defaultKey;

  const rows = useMemo(
    () =>
      entries.map(([key, m]) => ({
        key,
        level: activeLevel === "patient" ? m.patient_level : m.scan_level,
      })),
    [entries, activeLevel],
  );

  const bests = useMemo(
    () => COLUMNS.map((c) => Math.max(...rows.map((r) => c.read(r.level) ?? Number.NEGATIVE_INFINITY))),
    [rows],
  );

  const chartData = useMemo(
    () =>
      rows.map((r) => ({
        name: narrow ? labelFor(r.key).short : labelFor(r.key).chart,
        "Macro F1": r.level?.macro_f1 ?? null,
        "Balanced Acc": r.level?.balanced_accuracy ?? null,
        "ROC-AUC": r.level?.macro_roc_auc ?? null,
      })),
    [rows, narrow],
  );

  if (state === "loading") {
    return (
      <div className="flex items-center justify-center gap-2 py-16 text-sm text-slate-400" role="status">
        <Loader2 className="h-4 w-4 animate-spin motion-reduce:animate-none" aria-hidden="true" />
        Loading evaluation metrics…
      </div>
    );
  }

  if (state === "empty") {
    return (
      <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/40 px-4 py-12 text-center text-sm text-slate-400">
        No evaluation metrics yet. Train on Kaggle and place <code className="text-cyan-300">test_metrics.json</code> in the
        mounted artifacts directory.
      </div>
    );
  }

  if (state === "error" || !metrics) {
    return (
      <div role="alert" className="rounded-xl border border-rose-500/40 bg-rose-950/30 px-4 py-4 text-sm text-rose-200">
        Failed to load metrics{errorMsg ? `: ${errorMsg}` : "."}
      </div>
    );
  }

  const activeEntry = entries.find(([k]) => k === activeKey);
  const activeLevelMetrics = activeEntry
    ? activeLevel === "patient"
      ? activeEntry[1].patient_level
      : activeEntry[1].scan_level
    : undefined;

  const kpis: ReadonlyArray<{ label: string; value: number | null | undefined }> = [
    { label: "Macro F1", value: activeLevelMetrics?.macro_f1 },
    { label: "Balanced Accuracy", value: activeLevelMetrics?.balanced_accuracy },
    { label: "Macro ROC-AUC", value: activeLevelMetrics?.macro_roc_auc },
    { label: "Accuracy", value: activeLevelMetrics?.accuracy ?? accuracyFromMatrix(activeLevelMetrics?.confusion_matrix) },
  ];

  return (
    <div className="flex min-w-0 flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-semibold text-slate-100 sm:text-lg">Held-out test evaluation</h2>
        <div role="tablist" aria-label="Metric level" className="flex rounded-lg border border-slate-800 bg-slate-950/70 p-0.5">
          {(["patient", "scan"] as const).map((l) => {
            const available = l === "patient" ? hasPatient : hasScan;
            return (
              <button
                key={l}
                type="button"
                role="tab"
                aria-selected={activeLevel === l}
                disabled={!available}
                onClick={() => setLevel(l)}
                className={cx(
                  "rounded-md px-3 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 motion-reduce:transition-none",
                  activeLevel === l
                    ? "bg-cyan-400/15 text-cyan-200 ring-1 ring-inset ring-cyan-400/40"
                    : "text-slate-400 hover:text-slate-200",
                )}
              >
                {l === "patient" ? "Patient-level" : "Scan-level"}
              </button>
            );
          })}
        </div>
      </div>

      {entries.length > 1 && (
        <div className="-mx-3 flex gap-2 overflow-x-auto px-3 pb-1 sm:mx-0 sm:px-0" role="tablist" aria-label="Model">
          {entries.map(([key]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={activeKey === key}
              onClick={() => setSelected(key)}
              className={cx(
                "shrink-0 rounded-full border px-3 py-1 text-xs font-medium transition-colors motion-reduce:transition-none",
                activeKey === key
                  ? "border-teal-300/60 bg-teal-400/10 text-teal-200"
                  : "border-slate-700 text-slate-400 hover:border-slate-500 hover:text-slate-200",
              )}
            >
              {labelFor(key).full}
            </button>
          ))}
        </div>
      )}

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {kpis.map((k) => (
          <div key={k.label} className="min-w-0 rounded-xl border border-slate-800 bg-slate-900/60 p-3 sm:p-4">
            <p className="truncate text-[11px] uppercase tracking-wide text-slate-400">{k.label}</p>
            <p className="mt-1 text-xl font-semibold tabular-nums text-cyan-300 sm:text-2xl">{fmt(k.value)}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title={`Confusion matrix · ${activeKey ? labelFor(activeKey).full : "—"}`}>
          <ConfusionMatrix matrix={activeLevelMetrics?.confusion_matrix} />
        </Card>

        <Card title="Per-class metrics">
          <div className="overflow-x-auto overscroll-x-contain">
            <table className="w-full min-w-[22rem] text-left text-sm">
              <thead className="text-[11px] uppercase tracking-wide text-slate-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">Class</th>
                  <th className="px-3 py-2 font-medium">Precision</th>
                  <th className="px-3 py-2 font-medium">Recall</th>
                  <th className="px-3 py-2 font-medium">F1</th>
                  <th className="py-2 pl-3 font-medium">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 tabular-nums text-slate-200">
                {CLASS_LABELS.map((c) => {
                  const pc = (activeLevelMetrics?.per_class ?? activeLevelMetrics?.per_class_metrics)?.[c];
                  return (
                    <tr key={c}>
                      <td className="py-2 pr-3 font-medium text-teal-300">{c}</td>
                      <td className="px-3 py-2">{fmt(pc?.precision)}</td>
                      <td className="px-3 py-2">{fmt(pc?.recall)}</td>
                      <td className="px-3 py-2">{fmt(pc?.f1)}</td>
                      <td className="py-2 pl-3">{typeof pc?.support === "number" ? pc.support : "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      <TrainingCurvesCard
        metrics={metrics}
        activeKey={activeKey}
        activeLabel={activeKey ? labelFor(activeKey).full : "—"}
        primaryLabel={labelFor(metrics.primary_model).full}
      />

      <Card title={`Model comparison · ${activeLevel === "patient" ? "patient-level" : "scan-level"}`}>
        <div className="-mx-3 overflow-x-auto overscroll-x-contain scroll-smooth px-3 sm:mx-0 sm:px-0 [-webkit-overflow-scrolling:touch]">
          <table className="w-full min-w-[40rem] text-left text-sm">
            <thead className="text-[11px] uppercase tracking-wide text-slate-400">
              <tr>
                <th className="sticky left-0 z-10 bg-slate-900 py-2 pr-3 font-medium">Model</th>
                {COLUMNS.map((c) => (
                  <th key={c.key} className="whitespace-nowrap px-3 py-2 font-medium">
                    {c.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800 tabular-nums">
              {rows.map((r) => (
                <tr key={r.key} className={cx(r.key === activeKey && "bg-cyan-400/5")}>
                  <th
                    scope="row"
                    className="sticky left-0 z-10 whitespace-nowrap bg-slate-900 py-2 pr-3 text-left font-medium text-slate-200"
                  >
                    {labelFor(r.key).full}
                  </th>
                  {COLUMNS.map((c, idx) => {
                    const v = c.read(r.level);
                    const best = typeof v === "number" && v === bests[idx];
                    return (
                      <td key={c.key} className={cx("whitespace-nowrap px-3 py-2", best ? "font-semibold text-cyan-300" : "text-slate-300")}>
                        {fmt(v)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="Aggregate metric comparison">
        <div className="h-64 w-full min-w-0 sm:h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 8, right: narrow ? 4 : 12, left: narrow ? -18 : -8, bottom: 0 }} barCategoryGap="18%">
              <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="name" interval={0} tick={{ fill: "#94a3b8", fontSize: narrow ? 11 : 12 }} axisLine={{ stroke: "#334155" }} tickLine={false} />
              <YAxis domain={[0, 1]} tickCount={6} width={36} tick={{ fill: "#94a3b8", fontSize: 11 }} axisLine={{ stroke: "#334155" }} tickLine={false} tickFormatter={(v: number) => v.toFixed(1)} />
              <Tooltip
                cursor={{ fill: "rgba(148,163,184,0.08)" }}
                contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: 8, fontSize: 12 }}
                labelStyle={{ color: "#e2e8f0" }}
                formatter={(value) => (typeof value === "number" ? value.toFixed(3) : String(value ?? "—"))}
              />
              <Legend wrapperStyle={{ fontSize: 11, color: "#94a3b8" }} />
              <Bar dataKey="Macro F1" fill="#22d3ee" radius={[3, 3, 0, 0]} maxBarSize={28} />
              <Bar dataKey="Balanced Acc" fill="#2dd4bf" radius={[3, 3, 0, 0]} maxBarSize={28} />
              <Bar dataKey="ROC-AUC" fill="#cbd5e1" radius={[3, 3, 0, 0]} maxBarSize={28} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}