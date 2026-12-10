"use client";

import { AlertTriangle, Loader2, Printer, ScanLine, WifiOff } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import BrandLogo from "../components/BrandLogo";
import ClinicalInsightsCard from "../components/ClinicalInsightsCard";
import GradCamViewer from "../components/GradCamViewer";
import MetricsTab from "../components/MetricsTab";
import PrintableReport from "../components/PrintableReport";
import ProbabilityChart from "../components/ProbabilityChart";
import ScanHistoryDrawer, { MAX_HISTORY, clearStoredHistory, loadStoredHistory, persistHistory } from "../components/ScanHistoryDrawer";
import type { ScanHistoryEntry } from "../components/ScanHistoryDrawer";
import UploadZone from "../components/UploadZone";
import { ApiRequestError, getHealth, predictScan } from "../lib/api";
import { cx } from "../lib/cx";
import type { PredictResponse } from "../types/api";

type Tab = "scan" | "metrics";
type BackendState = "checking" | "online" | "offline";

interface ActiveMeta {
  id: string;
  name: string;
  size: number;
}

const HEALTH_POLL_MS = 15000;

const TABS: ReadonlyArray<{ id: Tab; label: string }> = [
  { id: "scan", label: "Live Scan" },
  { id: "metrics", label: "Metrics" },
];

const formatBytes = (bytes: number): string => {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

const scanFormat = (name: string): string => {
  const lower = name.toLowerCase();
  if (lower.endsWith(".nii.gz")) return "nii.gz";
  const dot = lower.lastIndexOf(".");
  return dot >= 0 ? lower.slice(dot + 1) : "unknown";
};

const makeScanId = (): string => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

const pad2 = (n: number): string => String(n).padStart(2, "0");

const fileStamp = (d: Date): string =>
  `${d.getFullYear()}${pad2(d.getMonth() + 1)}${pad2(d.getDate())}-${pad2(d.getHours())}${pad2(d.getMinutes())}`;

export default function Page() {
  const [tab, setTab] = useState<Tab>("scan");
  const [backend, setBackend] = useState<BackendState>("checking");
  const [modelLoaded, setModelLoaded] = useState<boolean | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [meta, setMeta] = useState<ActiveMeta | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [sliceLoading, setSliceLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [viewerKey, setViewerKey] = useState<number>(0);
  const [history, setHistory] = useState<ScanHistoryEntry[]>([]);
  const [reportDate, setReportDate] = useState<Date>(() => new Date());
  const requestSeq = useRef<number>(0);
  const filesRef = useRef<Map<string, File>>(new Map());
  const historyRef = useRef<ScanHistoryEntry[]>([]);

  const isAnalyzing = isLoading || sliceLoading;

  useEffect(() => {
    let cancelled = false;
    const poll = async (): Promise<void> => {
      try {
        const health = await getHealth();
        if (cancelled) return;
        setBackend("online");
        setModelLoaded(health.model_loaded);
      } catch {
        if (cancelled) return;
        setBackend("offline");
      }
    };
    void poll();
    const id = window.setInterval(() => void poll(), HEALTH_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, []);

  useEffect(() => {
    const stored = loadStoredHistory();
    historyRef.current = stored;
    setHistory(stored);
  }, []);

  useEffect(() => {
    let originalTitle = document.title;
    const onBeforePrint = (): void => {
      const now = new Date();
      flushSync(() => setReportDate(now));
      originalTitle = document.title;
      document.title = `NeuroSight-T2_Report_${fileStamp(now)}`;
    };
    const onAfterPrint = (): void => {
      document.title = originalTitle;
    };
    window.addEventListener("beforeprint", onBeforePrint);
    window.addEventListener("afterprint", onAfterPrint);
    return () => {
      window.removeEventListener("beforeprint", onBeforePrint);
      window.removeEventListener("afterprint", onAfterPrint);
    };
  }, []);

  const recordHistory = useCallback((id: string, scan: File, response: PredictResponse): void => {
    const entry: ScanHistoryEntry = { id, fileName: scan.name, fileSize: scan.size, timestamp: Date.now(), result: response };
    const candidate = [entry, ...historyRef.current.filter((e) => e.id !== id)].slice(0, MAX_HISTORY);
    const persisted = persistHistory(candidate);
    historyRef.current = persisted;
    setHistory(persisted);
    filesRef.current.set(id, scan);
    const keep = new Set(persisted.map((e) => e.id));
    for (const key of Array.from(filesRef.current.keys())) {
      if (!keep.has(key)) filesRef.current.delete(key);
    }
  }, []);

  const runPredict = useCallback(
    async (scan: File, sliceIndex: number | undefined, isSliceRequery: boolean, scanId: string): Promise<void> => {
      const seq = ++requestSeq.current;
      setError(null);
      if (isSliceRequery) setSliceLoading(true);
      else setIsLoading(true);
      try {
        const response = await predictScan(scan, sliceIndex);
        if (seq !== requestSeq.current) return;
        setResult(response);
        recordHistory(scanId, scan, response);
      } catch (err) {
        if (seq !== requestSeq.current) return;
        setError(
          err instanceof ApiRequestError
            ? `${err.status}: ${err.detail}`
            : err instanceof Error
              ? err.message
              : "Prediction failed.",
        );
      } finally {
        if (seq === requestSeq.current) {
          setIsLoading(false);
          setSliceLoading(false);
        }
      }
    },
    [recordHistory],
  );

  const handleFile = useCallback(
    (selected: File): void => {
      const id = makeScanId();
      setFile(selected);
      setMeta({ id, name: selected.name, size: selected.size });
      setResult(null);
      setViewerKey((k) => k + 1);
      void runPredict(selected, undefined, false, id);
    },
    [runPredict],
  );

  const handleClear = useCallback((): void => {
    requestSeq.current += 1;
    setFile(null);
    setMeta(null);
    setResult(null);
    setError(null);
    setIsLoading(false);
    setSliceLoading(false);
  }, []);

  const handleSliceCommit = useCallback(
    (index: number): void => {
      if (file && meta) void runPredict(file, index, true, meta.id);
    },
    [file, meta, runPredict],
  );

  const handleSelectHistory = useCallback((id: string): void => {
    const entry = historyRef.current.find((e) => e.id === id);
    if (!entry) return;
    requestSeq.current += 1;
    setIsLoading(false);
    setSliceLoading(false);
    setError(null);
    setFile(filesRef.current.get(id) ?? null);
    setMeta({ id: entry.id, name: entry.fileName, size: entry.fileSize });
    setResult(entry.result);
    setViewerKey((k) => k + 1);
  }, []);

  const handleClearHistory = useCallback((): void => {
    clearStoredHistory();
    historyRef.current = [];
    filesRef.current.clear();
    setHistory([]);
  }, []);

  const handlePrint = useCallback((): void => {
    window.print();
  }, []);

  const format = meta ? scanFormat(meta.name) : null;
  const isNifti = format === "nii" || format === "nii.gz";
  const canScrub = isNifti && file !== null;
  const viewOnlyNifti = result !== null && isNifti && file === null;

  const pill =
    backend === "offline"
      ? { short: "Offline", long: "API offline", dot: "bg-rose-400", tone: "border-rose-500/40 text-rose-200" }
      : backend === "checking"
        ? { short: "…", long: "Connecting", dot: "bg-slate-400", tone: "border-slate-700 text-slate-300" }
        : modelLoaded === false
          ? { short: "No model", long: "Model not loaded", dot: "bg-amber-400", tone: "border-amber-500/40 text-amber-200" }
          : { short: "Online", long: "API online", dot: "bg-teal-400", tone: "border-teal-500/40 text-teal-200" };

  const metadataRows: Array<[string, string]> =
    meta && result
      ? [
          ["File", meta.name],
          ["Size", formatBytes(meta.size)],
          ["Format", `.${format ?? "unknown"}`],
          ["Axial slice", `${result.slice_index_used} / ${Math.max(0, result.total_slices - 1)}`],
          ["Serving", result.serving_mode ?? "single"],
          ...(result.ensemble_members && result.ensemble_members.length > 0
            ? ([["Members", result.ensemble_members.join(", ")]] as Array<[string, string]>)
            : []),
          ["Heatmap", result.heatmap_source === "member_mean" ? "Ensemble member mean" : "Single model"],
        ]
      : [];

  return (
    <>
      <div className="flex min-h-screen flex-col print:hidden">
        <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-slate-950/85 backdrop-blur-md">
          <div className="mx-auto flex w-full max-w-[1600px] flex-wrap items-center gap-x-3 gap-y-2 px-3 py-2.5 sm:px-6 lg:px-8">
            <div className="flex min-w-0 flex-1 items-center gap-3 sm:flex-none">
              <BrandLogo isAnalyzing={isAnalyzing} />
              <div className="min-w-0">
                <h1 className="truncate text-base font-semibold leading-tight text-slate-100">NeuroSight-T2</h1>
                <p className="hidden text-xs text-slate-400 sm:block">T2-FLAIR MRI staging · CN / MCI / AD · Grad-CAM</p>
              </div>
            </div>

            <nav
              role="tablist"
              aria-label="Sections"
              className="order-last flex w-full rounded-lg border border-slate-800 bg-slate-900/70 p-0.5 sm:order-none sm:ml-4 sm:w-auto"
            >
              {TABS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={tab === t.id}
                  onClick={() => setTab(t.id)}
                  className={cx(
                    "flex-1 whitespace-nowrap rounded-md px-4 py-1.5 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400 motion-reduce:transition-none sm:flex-none",
                    tab === t.id ? "bg-cyan-400/15 text-cyan-200 ring-1 ring-inset ring-cyan-400/40" : "text-slate-400 hover:text-slate-200",
                  )}
                >
                  {t.label}
                </button>
              ))}
            </nav>

            <span
              role="status"
              className={cx("inline-flex shrink-0 items-center gap-2 rounded-full border bg-slate-900/70 px-2.5 py-1 text-xs font-medium sm:ml-auto", pill.tone)}
            >
              <span className={cx("h-2 w-2 rounded-full", pill.dot, backend === "checking" && "animate-pulse motion-reduce:animate-none")} aria-hidden="true" />
              <span className="sm:hidden">{pill.short}</span>
              <span className="hidden sm:inline">{pill.long}</span>
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1600px] flex-1 px-3 py-4 sm:px-6 sm:py-6 lg:px-8">
          {backend === "offline" && (
            <div role="alert" className="mb-4 flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-950/30 px-3 py-2.5 text-sm text-rose-200">
              <WifiOff className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              Backend unreachable. Check that the API is running and NEXT_PUBLIC_API_URL is correct.
            </div>
          )}
          {backend === "online" && modelLoaded === false && (
            <div role="status" className="mb-4 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-950/30 px-3 py-2.5 text-sm text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              Model weights not loaded. Predictions return 503 until a checkpoint is mounted.
            </div>
          )}

          {tab === "metrics" ? (
            <MetricsTab />
          ) : (
            <>
              {(history.length > 0 || result) && (
                <div className="mb-4 flex flex-wrap items-start gap-3">
                  <div className="min-w-0 flex-1">
                    <ScanHistoryDrawer
                      entries={history}
                      activeId={meta?.id ?? null}
                      onSelect={handleSelectHistory}
                      onClear={handleClearHistory}
                    />
                  </div>
                  {result && (
                    <button
                      type="button"
                      onClick={handlePrint}
                      className="ml-auto inline-flex shrink-0 items-center gap-2 rounded-lg border border-cyan-400/40 bg-cyan-400/10 px-3 py-2 text-sm font-medium text-cyan-200 transition-colors hover:bg-cyan-400/20 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400 motion-reduce:transition-none"
                    >
                      <Printer className="h-4 w-4" aria-hidden="true" />
                      Print / PDF Report
                    </button>
                  )}
                </div>
              )}

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 lg:grid-rows-[auto_auto_1fr] lg:gap-6">
                <div className="min-w-0 space-y-3 lg:col-span-4 lg:col-start-1 lg:row-start-1">
                  <UploadZone loading={isLoading} error={error} onAnalyze={handleFile} onClear={handleClear} />
                  {error && (
                    <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-950/30 px-3 py-2.5 text-sm text-rose-200">
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                      <span className="min-w-0 break-words">{error}</span>
                    </div>
                  )}
                </div>

                <div className="min-w-0 lg:col-span-8 lg:col-start-5 lg:row-span-3 lg:row-start-1">
                  {result && meta ? (
                    <>
                      {viewOnlyNifti && (
                        <p className="mb-2 text-xs text-slate-500">
                          Restored from history. Slice scrubbing requires re-uploading the .nii file.
                        </p>
                      )}
                      <GradCamViewer
                        key={viewerKey}
                        originalB64={result.original_slice_b64}
                        heatmapB64={result.heatmap_only_b64}
                        sliceIndex={result.slice_index_used}
                        totalSlices={result.total_slices}
                        classLabel={String(result.predicted_class)}
                        canScrub={canScrub}
                        isSliceLoading={sliceLoading}
                        onSliceCommit={handleSliceCommit}
                      />
                    </>
                  ) : (
                    <div className="flex min-h-[16rem] flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-6 text-center text-sm text-slate-400 lg:min-h-[28rem]">
                      {isLoading ? (
                        <>
                          <Loader2 className="h-6 w-6 animate-spin text-cyan-300 motion-reduce:animate-none" aria-hidden="true" />
                          Running inference…
                        </>
                      ) : (
                        <>
                          <ScanLine className="h-7 w-7 text-slate-600" aria-hidden="true" />
                          Upload a T2-FLAIR scan (.nii, .nii.gz, .png, .jpg) to view the slice and Grad-CAM.
                        </>
                      )}
                    </div>
                  )}
                </div>

                {result && (
                  <div className="min-w-0 space-y-4 lg:col-span-4 lg:col-start-1 lg:row-start-2">
                    <ProbabilityChart result={result} />
                    <ClinicalInsightsCard result={result} />
                  </div>
                )}

                {result && (
                  <section
                    aria-label="Scan metadata"
                    className="min-w-0 self-start rounded-xl border border-slate-800 bg-slate-900/60 p-3 sm:p-4 lg:col-span-4 lg:col-start-1 lg:row-start-3"
                  >
                    <h2 className="mb-3 text-sm font-semibold text-slate-200">Scan Metadata</h2>
                    <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-sm">
                      {metadataRows.map(([label, value]) => (
                        <div key={label} className="contents">
                          <dt className="text-slate-400">{label}</dt>
                          <dd className="break-words text-right text-slate-200">{value}</dd>
                        </div>
                      ))}
                    </dl>
                  </section>
                )}
              </div>
            </>
          )}
        </main>

        <footer className="border-t border-slate-800/80 px-3 py-4 text-center text-xs text-slate-500 sm:px-6">
          Research prototype for ADNI T2-FLAIR analysis. Not a medical device; outputs are not for clinical diagnosis.
        </footer>
      </div>

      {tab === "scan" && result && meta && (
        <PrintableReport
          result={result}
          fileName={meta.name}
          fileFormat={format ?? "unknown"}
          fileSizeLabel={formatBytes(meta.size)}
          generatedAt={reportDate}
        />
      )}
    </>
  );
}