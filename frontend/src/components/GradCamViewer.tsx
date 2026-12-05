"use client";

import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { Layers, Loader2 } from "lucide-react";
import { toDataUri } from "@/lib/api";
import type { PredictResponse } from "@/types/api";

type ViewMode = "overlay" | "side" | "heatmap";

const MODES: ReadonlyArray<{ id: ViewMode; label: string }> = [
  { id: "overlay", label: "Overlay" },
  { id: "side", label: "Side-by-Side" },
  { id: "heatmap", label: "Heatmap Only" },
];

interface GradCamViewerProps {
  result: PredictResponse;
  isVolume: boolean;
  loading: boolean;
  onSliceCommit: (sliceIndex: number) => void;
}

function Pane({ title, children }: { title: string; children: ReactNode }) {
  return (
    <figure className="min-w-0 flex-1">
      <figcaption className="mb-1.5 text-center font-mono text-[11px] uppercase tracking-wider text-slate-400">{title}</figcaption>
      <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-slate-800 bg-black">{children}</div>
    </figure>
  );
}

export default function GradCamViewer({ result, isVolume, loading, onSliceCommit }: GradCamViewerProps) {
  const [mode, setMode] = useState<ViewMode>("overlay");
  const [opacity, setOpacity] = useState<number>(60);
  const [sliceValue, setSliceValue] = useState<number>(result.slice_index_used);

  useEffect(() => {
    setSliceValue(result.slice_index_used);
  }, [result.slice_index_used]);

  const original = toDataUri(result.original_slice_b64);
  const heatmap = toDataUri(result.heatmap_only_b64);
  const sliceEnabled = isVolume && result.total_slices > 1 && !loading;

  const commitSlice = () => {
    if (sliceEnabled && sliceValue !== result.slice_index_used) onSliceCommit(sliceValue);
  };

  const originalImg = (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={original} alt="Original T2 slice" className="absolute inset-0 h-full w-full object-contain" draggable={false} />
  );

  const composite = (
    <>
      {originalImg}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={heatmap}
        alt="Grad-CAM heatmap"
        className="absolute inset-0 h-full w-full object-contain"
        style={{ opacity: opacity / 100 }}
        draggable={false}
      />
    </>
  );

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-cyan-300">
          <Layers className="h-4 w-4" /> Grad-CAM Explainability
        </h2>
        <div className="inline-flex rounded-lg border border-slate-800 bg-slate-950 p-0.5" role="tablist" aria-label="View mode">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              role="tab"
              aria-selected={mode === m.id}
              onClick={() => setMode(m.id)}
              className={`rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                mode === m.id ? "bg-cyan-500/20 text-cyan-200" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      <div className="relative">
        <div className={`flex gap-3 ${mode === "side" ? "" : "mx-auto max-w-md"}`}>
          {mode === "overlay" && <Pane title="Overlay">{composite}</Pane>}
          {mode === "side" && (
            <>
              <Pane title="Original T2">{originalImg}</Pane>
              <Pane title={`Grad-CAM @ ${opacity}%`}>{composite}</Pane>
            </>
          )}
          {mode === "heatmap" && (
            <Pane title="Heatmap Only">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={heatmap} alt="Grad-CAM heatmap only" className="absolute inset-0 h-full w-full object-contain" draggable={false} />
            </Pane>
          )}
        </div>
        {loading && (
          <div className="absolute inset-0 flex items-center justify-center rounded-lg bg-slate-950/60 backdrop-blur-[1px]">
            <Loader2 className="h-8 w-8 animate-spin text-cyan-400" />
          </div>
        )}
      </div>

      <div className="mt-5 grid gap-5 sm:grid-cols-2">
        <label className={`block ${mode === "heatmap" ? "opacity-40" : ""}`}>
          <span className="mb-1 flex items-center justify-between text-xs text-slate-400">
            <span>Heatmap opacity</span>
            <span className="font-mono text-cyan-300">{opacity}%</span>
          </span>
          <input
            type="range"
            min={0}
            max={100}
            step={1}
            value={opacity}
            disabled={mode === "heatmap"}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="h-2 w-full cursor-pointer accent-cyan-400"
          />
        </label>

        <label className={`block ${sliceEnabled ? "" : "opacity-40"}`}>
          <span className="mb-1 flex items-center justify-between text-xs text-slate-400">
            <span>Axial slice {isVolume ? "" : "(2D image — fixed)"}</span>
            <span className="font-mono text-cyan-300">
              {sliceValue} / {Math.max(result.total_slices - 1, 0)}
            </span>
          </span>
          <input
            type="range"
            min={0}
            max={Math.max(result.total_slices - 1, 0)}
            step={1}
            value={sliceValue}
            disabled={!sliceEnabled}
            onChange={(e) => setSliceValue(Number(e.target.value))}
            onPointerUp={commitSlice}
            onKeyUp={commitSlice}
            className="h-2 w-full cursor-pointer accent-teal-400 disabled:cursor-not-allowed"
          />
        </label>
      </div>
    </section>
  );
}