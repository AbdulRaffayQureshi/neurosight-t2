"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, BrainCircuit, Info, LineChart, ScanSearch } from "lucide-react";
import GradCamViewer from "@/components/GradCamViewer";
import MetricsTab from "@/components/MetricsTab";
import ProbabilityChart from "@/components/ProbabilityChart";
import UploadZone from "@/components/UploadZone";
import { API_BASE_URL, describeError, getHealth, isAbortError, predictScan } from "@/lib/api";
import type { HealthResponse, PredictResponse } from "@/types/api";

type TabId = "live" | "metrics";
type HealthState = { kind: "checking" } | { kind: "offline" } | { kind: "online"; health: HealthResponse };

const HEALTH_POLL_MS = 15_000;

function isVolumeFile(name: string): boolean {
  const lower = name.toLowerCase();
  return lower.endsWith(".nii") || lower.endsWith(".nii.gz");
}

function HealthPill({ state }: { state: HealthState }) {
  let dot = "bg-slate-500";
  let text = "Checking backend…";
  if (state.kind === "offline") {
    dot = "bg-rose-500";
    text = "Backend offline";
  } else if (state.kind === "online") {
    if (state.health.model_loaded) {
      dot = "bg-emerald-400";
      text = `${state.health.backbone ?? "model"} · ${state.health.device}`;
    } else {
      dot = "bg-amber-400";
      text = "Online · weights pending";
    }
  }
  return (
    <span className="inline-flex items-center gap-2 rounded-full border border-slate-700 bg-slate-900 px-3 py-1 font-mono text-xs text-slate-300">
      <span className={`h-2 w-2 rounded-full ${dot} ${state.kind === "online" && state.health.model_loaded ? "animate-pulse" : ""}`} />
      {text}
    </span>
  );
}

export default function Page() {
  const [tab, setTab] = useState<TabId>("live");
  const [health, setHealth] = useState<HealthState>({ kind: "checking" });
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [activeFile, setActiveFile] = useState<File | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const predictAbort = useRef<AbortController | null>(null);

  useEffect(() => {
    let cancelled = false;
    let ctrl = new AbortController();
    const poll = () => {
      ctrl.abort();
      ctrl = new AbortController();
      getHealth(ctrl.signal)
        .then((h) => !cancelled && setHealth({ kind: "online", health: h }))
        .catch((err: unknown) => {
          if (!cancelled && !isAbortError(err)) setHealth({ kind: "offline" });
        });
    };
    poll();
    const id = window.setInterval(poll, HEALTH_POLL_MS);
    return () => {
      cancelled = true;
      ctrl.abort();
      window.clearInterval(id);
    };
  }, []);

  const runPredict = useCallback(async (file: File, sliceIndex: number | null) => {
    predictAbort.current?.abort();
    const ctrl = new AbortController();
    predictAbort.current = ctrl;
    setActiveFile(file);
    setLoading(true);
    setError(null);
    try {
      const r = await predictScan(file, sliceIndex, ctrl.signal);
      if (ctrl.signal.aborted) return;
      setResult(r);
    } catch (err) {
      if (isAbortError(err) || ctrl.signal.aborted) return;
      setError(describeError(err));
    } finally {
      if (predictAbort.current === ctrl) setLoading(false);
    }
  }, []);

  const handleClear = useCallback(() => {
    predictAbort.current?.abort();
    setActiveFile(null);
    setResult(null);
    setError(null);
    setLoading(false);
  }, []);

  const tabBtn = (id: TabId, label: string, icon: React.ReactNode) => (
    <button
      type="button"
      role="tab"
      aria-selected={tab === id}
      onClick={() => setTab(id)}
      className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition-colors ${
        tab === id ? "border-cyan-400 text-cyan-200" : "border-transparent text-slate-400 hover:text-slate-200"
      }`}
    >
      {icon}
      {label}
    </button>
  );

  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/85 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <BrainCircuit className="h-6 w-6 text-cyan-400" />
            <div>
              <h1 className="text-base font-semibold leading-tight text-slate-100">NeuroSight-T2</h1>
              <p className="text-[11px] leading-tight text-slate-500">ADNI T2-FLAIR · CN / MCI / AD · Grad-CAM</p>
            </div>
          </div>
          <HealthPill state={health} />
        </div>
        <nav className="mx-auto flex max-w-7xl gap-1 px-4" role="tablist" aria-label="Sections">
          {tabBtn("live", "Live Scan Analysis", <ScanSearch className="h-4 w-4" />)}
          {tabBtn("metrics", "Model Evaluation", <LineChart className="h-4 w-4" />)}
        </nav>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6">
        {health.kind === "online" && !health.health.model_loaded && (
          <div role="status" className="mb-5 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
            <Info className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              Model weights are not loaded. <span className="font-mono">resnet_t2_best.pt</span> is pending Kaggle GPU training; predictions return 503 until it is
              placed in <span className="font-mono">backend/artifacts/</span>.
            </span>
          </div>
        )}
        {health.kind === "offline" && (
          <div role="alert" className="mb-5 flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              Cannot reach FastAPI at <span className="font-mono">{API_BASE_URL}</span>. Start the backend and verify <span className="font-mono">CORS_ORIGINS</span>.
            </span>
          </div>
        )}

        {tab === "live" ? (
          <div className="grid gap-6 lg:grid-cols-[minmax(0,380px)_minmax(0,1fr)]">
            <div className="space-y-6">
              <UploadZone loading={loading} error={error} onAnalyze={(f) => void runPredict(f, null)} onClear={handleClear} />
            </div>
            <div className="space-y-6">
              {result && activeFile ? (
                <>
                  <ProbabilityChart result={result} />
                  <GradCamViewer
                    result={result}
                    isVolume={isVolumeFile(activeFile.name)}
                    loading={loading}
                    onSliceCommit={(i) => void runPredict(activeFile, i)}
                  />
                </>
              ) : (
                <div className="flex h-full min-h-[320px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/30 px-6 text-center">
                  <ScanSearch className="mb-3 h-10 w-10 text-slate-600" />
                  <p className="text-sm text-slate-300">No analysis yet</p>
                  <p className="mt-1 text-xs text-slate-500">Upload a T2 scan to see the predicted stage, class probabilities, and Grad-CAM attention map.</p>
                </div>
              )}
            </div>
          </div>
        ) : (
          <MetricsTab />
        )}
      </main>

      <footer className="border-t border-slate-800 bg-slate-950">
        <p className="mx-auto max-w-7xl px-4 py-4 text-center text-[11px] leading-relaxed text-slate-500">
          Research prototype only. Not a medical device; not validated for clinical use, diagnosis, or treatment decisions. Outputs must not replace evaluation by a
          qualified clinician. Trained on ADNI data; Grad-CAM highlights model attention, not causal pathology.
        </p>
      </footer>
    </div>
  );
}