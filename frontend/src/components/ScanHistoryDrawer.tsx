"use client";

import { ChevronDown, History, Trash2 } from "lucide-react";
import { useId, useState } from "react";
import { cx } from "../lib/cx";
import { pct } from "../lib/uncertainty";
import { CLASS_LABELS } from "../types/api";
import type { ClassLabel, PredictResponse } from "../types/api";

export const MAX_HISTORY = 5;
const STORAGE_KEY = "neurosight-t2:scan-history:v1";

/** Newest first. `result` is the full POST /api/predict body (base64 fields included). */
export interface ScanHistoryEntry {
  id: string;
  fileName: string;
  fileSize: number;
  timestamp: number;
  result: PredictResponse;
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

const isClassLabel = (v: unknown): v is ClassLabel => typeof v === "string" && (CLASS_LABELS as readonly string[]).includes(v);

const isStoredResult = (v: unknown): v is PredictResponse =>
  isRecord(v) &&
  isClassLabel(v["predicted_class"]) &&
  typeof v["confidence"] === "number" &&
  isRecord(v["probabilities"]) &&
  typeof v["slice_index_used"] === "number" &&
  typeof v["total_slices"] === "number" &&
  typeof v["original_slice_b64"] === "string" &&
  typeof v["heatmap_only_b64"] === "string" &&
  typeof v["gradcam_overlay_b64"] === "string" &&
  typeof v["inference_ms"] === "number" &&
  typeof v["model_version"] === "string";

const isStoredEntry = (v: unknown): v is ScanHistoryEntry =>
  isRecord(v) &&
  typeof v["id"] === "string" &&
  typeof v["fileName"] === "string" &&
  typeof v["fileSize"] === "number" &&
  typeof v["timestamp"] === "number" &&
  isStoredResult(v["result"]);

const isQuotaError = (err: unknown): boolean =>
  err instanceof DOMException &&
  (err.name === "QuotaExceededError" || err.name === "NS_ERROR_DOM_QUOTA_REACHED" || err.code === 22 || err.code === 1014);

export function loadStoredHistory(): ScanHistoryEntry[] {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return (parsed as unknown[]).filter(isStoredEntry).slice(0, MAX_HISTORY);
  } catch {
    return [];
  }
}

export function clearStoredHistory(): void {
  try {
    window.sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    /* storage unavailable: nothing to clear */
  }
}

/**
 * Persists newest-first entries. On QuotaExceededError the oldest entry is evicted and the write retried.
 * Returns the list the caller should keep in memory: the persisted entries, or just the newest entry
 * (memory-only) when even a single entry does not fit or storage is unavailable.
 */
export function persistHistory(entries: ScanHistoryEntry[]): ScanHistoryEntry[] {
  let working = entries.slice(0, MAX_HISTORY);
  while (working.length > 0) {
    try {
      window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(working));
      return working;
    } catch (err) {
      if (!isQuotaError(err)) return working;
      if (working.length === 1) {
        clearStoredHistory();
        return working;
      }
      working = working.slice(0, -1);
    }
  }
  clearStoredHistory();
  return working;
}

const PILL: Record<ClassLabel, string> = {
  CN: "border-teal-500/40 bg-teal-950/40 text-teal-200",
  MCI: "border-amber-500/40 bg-amber-950/40 text-amber-200",
  AD: "border-rose-500/40 bg-rose-950/40 text-rose-200",
};

const formatStamp = (ts: number): string =>
  new Date(ts).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

interface Props {
  entries: ScanHistoryEntry[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onClear: () => void;
}

export default function ScanHistoryDrawer({ entries, activeId, onSelect, onClear }: Props) {
  const [open, setOpen] = useState<boolean>(false);
  const panelId = useId();

  if (entries.length === 0) return null;

  return (
    <section aria-label="Recent scans" className="min-w-0 rounded-xl border border-slate-800 bg-slate-900/60">
      <div className="flex items-center justify-between gap-2 px-3 py-2">
        <button
          type="button"
          aria-expanded={open}
          aria-controls={panelId}
          onClick={() => setOpen((v) => !v)}
          className="flex min-w-0 flex-1 items-center gap-2 rounded-md text-left text-sm font-medium text-slate-200 hover:text-white focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400"
        >
          <History className="h-4 w-4 shrink-0 text-cyan-300" aria-hidden="true" />
          <span>Recent scans</span>
          <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] tabular-nums text-slate-300">
            {entries.length}/{MAX_HISTORY}
          </span>
          <ChevronDown
            className={cx("ml-auto h-4 w-4 shrink-0 text-slate-400 transition-transform motion-reduce:transition-none", open && "rotate-180")}
            aria-hidden="true"
          />
        </button>
        <button
          type="button"
          onClick={onClear}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-slate-700 px-2.5 py-1 text-xs font-medium text-slate-300 hover:border-rose-500/50 hover:text-rose-200 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400"
        >
          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
          Clear history
        </button>
      </div>

      {open && (
        <ul id={panelId} className="flex gap-2 overflow-x-auto overscroll-x-contain border-t border-slate-800 p-3">
          {entries.map((e) => {
            const active = e.id === activeId;
            return (
              <li key={e.id} className="shrink-0">
                <button
                  type="button"
                  onClick={() => onSelect(e.id)}
                  aria-current={active ? "true" : undefined}
                  title={e.fileName}
                  className={cx(
                    "flex w-56 items-center gap-2.5 rounded-lg border p-2 text-left transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400 motion-reduce:transition-none",
                    active ? "border-cyan-400/60 bg-cyan-400/10" : "border-slate-800 bg-slate-950/50 hover:border-slate-600",
                  )}
                >
                  <div
                    role="img"
                    aria-label={`Thumbnail of ${e.fileName}`}
                    className="h-12 w-12 shrink-0 rounded-md bg-black bg-cover bg-center"
                    style={{ backgroundImage: `url(data:image/png;base64,${e.result.original_slice_b64})` }}
                  />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-medium text-slate-200">{e.fileName}</p>
                    <div className="mt-1 flex items-center gap-1.5">
                      <span className={cx("rounded-full border px-1.5 py-px text-[10px] font-semibold", PILL[e.result.predicted_class])}>
                        {e.result.predicted_class}
                      </span>
                      <span className="text-[11px] tabular-nums text-slate-300">{pct(e.result.confidence)}</span>
                      <span className="text-[11px] tabular-nums text-slate-500">z {e.result.slice_index_used}</span>
                    </div>
                    <p className="mt-0.5 truncate text-[10px] text-slate-500">{formatStamp(e.timestamp)}</p>
                  </div>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}