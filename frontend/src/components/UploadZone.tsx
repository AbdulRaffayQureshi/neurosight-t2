"use client";

import { useCallback, useRef, useState } from "react";
import type { DragEvent, KeyboardEvent } from "react";
import { AlertTriangle, FileUp, Loader2, ScanLine, X } from "lucide-react";

const MAX_BYTES = 100 * 1024 * 1024;
const ALLOWED_EXTENSIONS = [".nii.gz", ".nii", ".png", ".jpg", ".jpeg"] as const;

function hasAllowedExtension(name: string): boolean {
  const lower = name.toLowerCase();
  return ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function formatBytes(n: number): string {
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / 1024).toFixed(1)} KB`;
}

interface UploadZoneProps {
  loading: boolean;
  error: string | null;
  onAnalyze: (file: File) => void;
  onClear: () => void;
}

export default function UploadZone({ loading, error, onAnalyze, onClear }: UploadZoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState<boolean>(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  const accept = useCallback((candidate: File | undefined) => {
    if (!candidate) return;
    if (!hasAllowedExtension(candidate.name)) {
      setFile(null);
      setValidationError(`Unsupported format "${candidate.name}". Allowed: ${ALLOWED_EXTENSIONS.join(", ")}.`);
      return;
    }
    if (candidate.size === 0) {
      setFile(null);
      setValidationError("File is empty.");
      return;
    }
    if (candidate.size > MAX_BYTES) {
      setFile(null);
      setValidationError(`File is ${formatBytes(candidate.size)}; maximum is 100 MB.`);
      return;
    }
    setValidationError(null);
    setFile(candidate);
  }, []);

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    if (loading) return;
    accept(e.dataTransfer.files?.[0]);
  };

  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      inputRef.current?.click();
    }
  };

  const reset = () => {
    setFile(null);
    setValidationError(null);
    if (inputRef.current) inputRef.current.value = "";
    onClear();
  };

  const shownError = validationError ?? error;

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-cyan-300">
        <ScanLine className="h-4 w-4" /> T2 Scan Input
      </h2>

      <div
        role="button"
        tabIndex={0}
        aria-disabled={loading}
        onKeyDown={onKey}
        onClick={() => !loading && inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          if (!loading) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 py-10 text-center transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
          dragging
            ? "border-cyan-400 bg-cyan-500/10"
            : "border-slate-700 bg-slate-950/60 hover:border-teal-500/70"
        } ${loading ? "cursor-not-allowed opacity-60" : ""}`}
      >
        <FileUp className="mb-3 h-8 w-8 text-teal-400" />
        <p className="text-sm text-slate-200">Drag &amp; drop a scan, or click to browse</p>
        <p className="mt-1 font-mono text-xs text-slate-500">.nii · .nii.gz · .png · .jpg · .jpeg — max 100 MB</p>
        <input
          ref={inputRef}
          type="file"
          className="hidden"
          accept=".nii,.nii.gz,.png,.jpg,.jpeg"
          disabled={loading}
          onChange={(e) => accept(e.target.files?.[0])}
        />
      </div>

      {file && (
        <div className="mt-3 flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2">
          <div className="min-w-0">
            <p className="truncate font-mono text-xs text-slate-200">{file.name}</p>
            <p className="text-xs text-slate-500">{formatBytes(file.size)}</p>
          </div>
          <button
            type="button"
            onClick={reset}
            disabled={loading}
            aria-label="Clear selected file"
            className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200 disabled:opacity-40"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {shownError && (
        <div role="alert" className="mt-3 flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{shownError}</span>
        </div>
      )}

      <button
        type="button"
        disabled={!file || loading}
        onClick={() => file && onAnalyze(file)}
        className="mt-4 flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500"
      >
        {loading ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" /> Analyzing…
          </>
        ) : (
          "Run Analysis"
        )}
      </button>
    </section>
  );
}