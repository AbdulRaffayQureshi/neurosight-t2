"use client";
/* eslint-disable @next/next/no-img-element */

import {
  Contrast,
  Download,
  Eye,
  EyeOff,
  HelpCircle,
  Loader2,
  RotateCcw,
  Sun,
  ZoomIn,
} from "lucide-react";
import type {
  CSSProperties,
  KeyboardEvent as ReactKeyboardEvent,
  PointerEvent as ReactPointerEvent,
  ReactNode,
} from "react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { toDataUri } from "../lib/api";
import { cx } from "../lib/cx";

export interface GradCamViewerProps {
  /** Plain base64 PNG (no data-URI prefix). */
  originalB64: string;
  /** Plain base64 PNG (no data-URI prefix). */
  heatmapB64: string;
  sliceIndex: number;
  totalSlices: number;
  classLabel: string;
  /** True for .nii / .nii.gz uploads. */
  canScrub: boolean;
  isSliceLoading: boolean;
  onSliceCommit: (index: number) => void;
}

type ViewMode = "split" | "overlay" | "side" | "heatmap";
type DragKind = "pan" | "split";

interface Point {
  x: number;
  y: number;
}

interface DragState {
  kind: DragKind;
  pointerId: number;
  startX: number;
  startY: number;
  origin: Point;
  left: number;
  width: number;
  height: number;
}

const MODES: ReadonlyArray<{ id: ViewMode; short: string; long: string }> = [
  { id: "split", short: "Split", long: "Split Compare" },
  { id: "overlay", short: "Overlay", long: "Overlay" },
  { id: "side", short: "Side", long: "Side-by-Side" },
  { id: "heatmap", short: "Heat", long: "Heatmap Only" },
];

const SHORTCUTS: ReadonlyArray<{ keys: string; action: string }> = [
  { keys: "← / →", action: "Previous / next axial slice" },
  { keys: "Space", action: "Toggle heatmap" },
  { keys: "R", action: "Reset zoom, pan, window/level" },
  { keys: "?", action: "Show / hide this legend" },
];

const ZOOM_MIN = 1;
const ZOOM_MAX = 3;
const ZOOM_STEP = 0.25;
const LEVEL_MIN = 50;
const LEVEL_MAX = 175;
const WINDOW_MIN = 50;
const WINDOW_MAX = 200;
const SLICE_DEBOUNCE_MS = 250;
const EXPORT_TARGET_PX = 448;

const BTN =
  "inline-flex h-8 items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-2.5 text-xs font-medium text-slate-200 transition-colors hover:border-cyan-400/60 hover:text-cyan-200 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400 disabled:cursor-not-allowed disabled:opacity-50 motion-reduce:transition-none";

const clamp = (value: number, min: number, max: number): number => Math.min(max, Math.max(min, value));

const clampPan = (p: Point, zoom: number, width: number, height: number): Point => {
  const maxX = (width * (zoom - 1)) / 2;
  const maxY = (height * (zoom - 1)) / 2;
  return { x: clamp(p.x, -maxX, maxX), y: clamp(p.y, -maxY, maxY) };
};

const isTypingTarget = (target: EventTarget | null): boolean => {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  return (
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement
  );
};

const loadImage = (src: string): Promise<HTMLImageElement> =>
  new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Failed to decode slice image for export."));
    img.src = src;
  });

/** Mirrors CSS `brightness(b%) contrast(c%)` (sequential, clamped) on RGBA pixels. */
const applyWindowLevel = (pixels: Uint8ClampedArray, brightnessPct: number, contrastPct: number): void => {
  const b = brightnessPct / 100;
  const c = contrastPct / 100;
  const lut = new Uint8ClampedArray(256);
  for (let i = 0; i < 256; i += 1) {
    const afterBrightness = clamp((i / 255) * b, 0, 1);
    const afterContrast = clamp((afterBrightness - 0.5) * c + 0.5, 0, 1);
    lut[i] = Math.round(afterContrast * 255);
  }
  for (let i = 0; i < pixels.length; i += 4) {
    pixels[i] = lut[pixels[i]];
    pixels[i + 1] = lut[pixels[i + 1]];
    pixels[i + 2] = lut[pixels[i + 2]];
  }
};

interface ControlSliderProps {
  label: string;
  title?: string;
  icon?: ReactNode;
  min: number;
  max: number;
  step: number;
  value: number;
  display: string;
  disabled?: boolean;
  onChange: (value: number) => void;
}

function ControlSlider({ label, title, icon, min, max, step, value, display, disabled = false, onChange }: ControlSliderProps) {
  const id = useId();
  return (
    <div className={cx("min-w-0", disabled && "opacity-50")} title={title}>
      <label
        htmlFor={id}
        className="mb-1 flex items-center justify-between gap-2 text-[11px] font-medium uppercase tracking-wide text-slate-400"
      >
        <span className="inline-flex items-center gap-1.5">
          {icon}
          {label}
        </span>
        <span className="tabular-nums normal-case text-slate-200">{display}</span>
      </label>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        onPointerUp={(e) => e.currentTarget.blur()}
        className="h-4 w-full cursor-pointer accent-cyan-400 disabled:cursor-not-allowed"
      />
    </div>
  );
}

export default function GradCamViewer({
  originalB64,
  heatmapB64,
  sliceIndex,
  totalSlices,
  classLabel,
  canScrub,
  isSliceLoading,
  onSliceCommit,
}: GradCamViewerProps) {
  const [mode, setMode] = useState<ViewMode>("split");
  const [showHeatmap, setShowHeatmap] = useState<boolean>(true);
  const [opacity, setOpacity] = useState<number>(55);
  const [split, setSplit] = useState<number>(50);
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<Point>({ x: 0, y: 0 });
  const [brightness, setBrightness] = useState<number>(100);
  const [contrast, setContrast] = useState<number>(100);
  const [pendingSlice, setPendingSlice] = useState<number>(sliceIndex);
  const [helpOpen, setHelpOpen] = useState<boolean>(false);
  const [exporting, setExporting] = useState<boolean>(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const primaryPaneRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const pendingRef = useRef<number>(sliceIndex);
  const commitTimerRef = useRef<number | null>(null);
  const sliderBusyRef = useRef<boolean>(false);
  const commitRef = useRef<(value: number) => void>(() => undefined);
  const keyHandlerRef = useRef<(e: KeyboardEvent) => void>(() => undefined);

  const sliceInputId = useId();
  const maxSlice = Math.max(0, totalSlices - 1);

  const originalSrc = useMemo(() => toDataUri(originalB64), [originalB64]);
  const heatmapSrc = useMemo(() => toDataUri(heatmapB64), [heatmapB64]);

  const heatAlpha = !showHeatmap ? 0 : mode === "heatmap" ? 1 : opacity / 100;
  const mriVisible = !(mode === "heatmap" && showHeatmap);
  const wlFilter = `brightness(${brightness}%) contrast(${contrast}%)`;
  const contentStyle: CSSProperties = {
    transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
    transformOrigin: "center center",
    willChange: zoom > 1 ? "transform" : "auto",
  };

  // ── slice state sync / debounced commit ──────────────────────────────────
  useEffect(() => {
    commitRef.current = (value: number) => {
      const next = clamp(Math.round(value), 0, maxSlice);
      if (next !== sliceIndex) onSliceCommit(next);
    };
  });

  useEffect(() => {
    if (sliderBusyRef.current || commitTimerRef.current !== null) return;
    pendingRef.current = sliceIndex;
    setPendingSlice(sliceIndex);
  }, [sliceIndex, isSliceLoading]);

  useEffect(
    () => () => {
      if (commitTimerRef.current !== null) window.clearTimeout(commitTimerRef.current);
    },
    [],
  );

  const setPending = (value: number): void => {
    const next = clamp(Math.round(value), 0, maxSlice);
    pendingRef.current = next;
    setPendingSlice(next);
  };

  const stepSlice = (delta: number): void => {
    if (!canScrub) return;
    setPending(pendingRef.current + delta);
    if (commitTimerRef.current !== null) window.clearTimeout(commitTimerRef.current);
    commitTimerRef.current = window.setTimeout(() => {
      commitTimerRef.current = null;
      commitRef.current(pendingRef.current);
    }, SLICE_DEBOUNCE_MS);
  };

  const commitNow = (): void => {
    if (commitTimerRef.current !== null) {
      window.clearTimeout(commitTimerRef.current);
      commitTimerRef.current = null;
    }
    commitRef.current(pendingRef.current);
  };

  // ── view controls ────────────────────────────────────────────────────────
  const applyZoom = (next: number): void => {
    const z = clamp(next, ZOOM_MIN, ZOOM_MAX);
    const rect = primaryPaneRef.current?.getBoundingClientRect();
    setZoom(z);
    setPan((p) => (rect ? clampPan(p, z, rect.width, rect.height) : z === 1 ? { x: 0, y: 0 } : p));
  };

  const resetView = (): void => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setBrightness(100);
    setContrast(100);
  };

  const toggleHeatmap = (): void => setShowHeatmap((v) => !v);

  // ── keyboard shortcuts ───────────────────────────────────────────────────
  const handleKeyDown = (e: KeyboardEvent): void => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    if (isTypingTarget(e.target)) return;
    const target = e.target instanceof Element ? e.target : null;
    const onSplitHandle = target?.closest("[data-split-handle]") != null;

    switch (e.key) {
      case "ArrowLeft":
        if (canScrub && !onSplitHandle) {
          e.preventDefault();
          stepSlice(-1);
        }
        break;
      case "ArrowRight":
        if (canScrub && !onSplitHandle) {
          e.preventDefault();
          stepSlice(1);
        }
        break;
      case " ":
      case "Spacebar":
        if (target?.closest("button, a, [role='tab']")) return;
        e.preventDefault();
        toggleHeatmap();
        break;
      case "r":
      case "R":
        resetView();
        break;
      case "?":
        setHelpOpen((open) => !open);
        break;
      case "Escape":
        setHelpOpen(false);
        break;
      default:
        break;
    }
  };

  useEffect(() => {
    keyHandlerRef.current = handleKeyDown;
  });

  useEffect(() => {
    const listener = (e: KeyboardEvent): void => keyHandlerRef.current(e);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  // ── pointer: curtain drag + pan ──────────────────────────────────────────
  const handlePanePointerDown = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    const onHandle = e.target instanceof Element && e.target.closest("[data-split-handle]") !== null;
    let kind: DragKind | null = null;
    if (mode === "split" && (onHandle || zoom === 1)) kind = "split";
    else if (zoom > 1) kind = "pan";
    if (kind === null) return;

    const rect = e.currentTarget.getBoundingClientRect();
    dragRef.current = {
      kind,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      origin: pan,
      left: rect.left,
      width: rect.width,
      height: rect.height,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
    if (kind === "split") setSplit(clamp(((e.clientX - rect.left) / rect.width) * 100, 0, 100));
  };

  const handlePanePointerMove = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    if (drag.kind === "split") {
      setSplit(clamp(((e.clientX - drag.left) / drag.width) * 100, 0, 100));
    } else {
      setPan(
        clampPan(
          { x: drag.origin.x + e.clientX - drag.startX, y: drag.origin.y + e.clientY - drag.startY },
          zoom,
          drag.width,
          drag.height,
        ),
      );
    }
  };

  const endDrag = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const handleSplitKey = (e: ReactKeyboardEvent<HTMLDivElement>): void => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplit((s) => clamp(s - 2, 0, 100));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplit((s) => clamp(s + 2, 0, 100));
    }
  };

  const paneHandlers = {
    onPointerDown: handlePanePointerDown,
    onPointerMove: handlePanePointerMove,
    onPointerUp: endDrag,
    onPointerCancel: endDrag,
  };

  // ── export ───────────────────────────────────────────────────────────────
  const exportPng = async (): Promise<void> => {
    setExporting(true);
    setExportError(null);
    try {
      const [orig, heat] = await Promise.all([loadImage(originalSrc), loadImage(heatmapSrc)]);
      const scale = Math.max(1, Math.round(EXPORT_TARGET_PX / Math.max(1, orig.naturalWidth)));
      const w = orig.naturalWidth * scale;
      const h = orig.naturalHeight * scale;
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Canvas 2D context unavailable.");

      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, w, h);
      ctx.imageSmoothingQuality = "high";

      if (mriVisible) {
        ctx.drawImage(orig, 0, 0, w, h);
        const frame = ctx.getImageData(0, 0, w, h);
        applyWindowLevel(frame.data, brightness, contrast);
        ctx.putImageData(frame, 0, 0);
      }
      if (heatAlpha > 0) {
        ctx.globalAlpha = heatAlpha;
        ctx.drawImage(heat, 0, 0, w, h);
        ctx.globalAlpha = 1;
      }

      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
      if (!blob) throw new Error("PNG encoding failed.");
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `neurosight-${classLabel}-slice${sliceIndex}.png`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "PNG export failed.");
    } finally {
      setExporting(false);
    }
  };

  // ── render helpers (plain functions: no remounts on re-render) ───────────
  const renderContent = (withHeat: boolean, withMri: boolean): ReactNode => (
    <div className="absolute inset-0" style={contentStyle}>
      {withMri && (
        <img
          src={originalSrc}
          alt={`Axial T2 slice ${sliceIndex}`}
          draggable={false}
          style={{ filter: wlFilter }}
          className="absolute inset-0 h-full w-full select-none object-contain"
        />
      )}
      {withHeat && heatAlpha > 0 && (
        <img
          src={heatmapSrc}
          alt="Grad-CAM heatmap"
          draggable={false}
          style={{ opacity: heatAlpha }}
          className="absolute inset-0 h-full w-full select-none object-contain"
        />
      )}
    </div>
  );

  const renderCaption = (text: string, side: "left" | "right"): ReactNode => (
    <span
      className={cx(
        "pointer-events-none absolute bottom-2 z-[5] rounded bg-slate-950/70 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide text-slate-300 backdrop-blur-sm",
        side === "left" ? "left-2" : "right-2",
      )}
    >
      {text}
    </span>
  );

  const renderBadge = (): ReactNode =>
    isSliceLoading ? (
      <div
        role="status"
        aria-live="polite"
        className="pointer-events-none absolute right-2 top-2 z-20 inline-flex items-center gap-1.5 rounded-full border border-cyan-400/30 bg-slate-950/70 px-2.5 py-1 text-[11px] font-medium text-cyan-200 backdrop-blur-sm"
      >
        <Loader2 className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none" aria-hidden="true" />
        Loading slice {pendingSlice}
      </div>
    ) : null;

  const paneBase = "relative aspect-square w-full select-none overflow-hidden rounded-lg bg-black ring-1 ring-slate-800";
  const paneCursor =
    zoom > 1
      ? "cursor-grab touch-none active:cursor-grabbing"
      : mode === "split"
        ? "cursor-ew-resize touch-pan-y"
        : "touch-pan-y";

  const renderSinglePane = (): ReactNode => (
    <div className="mx-auto w-full max-w-[72vh]">
      <div ref={primaryPaneRef} className={cx(paneBase, paneCursor)} {...paneHandlers}>
        {mode === "split" && (
          <>
            {renderContent(false, true)}
            <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${split}%)` }}>
              {renderContent(true, true)}
            </div>
            <div
              data-split-handle
              role="slider"
              tabIndex={0}
              aria-label="Comparison curtain position"
              aria-orientation="horizontal"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(split)}
              onKeyDown={handleSplitKey}
              style={{ left: `${split}%` }}
              className="group absolute inset-y-0 z-10 -ml-4 flex w-8 cursor-ew-resize touch-none items-center justify-center outline-none"
            >
              <span className="absolute inset-y-0 left-1/2 w-px bg-cyan-300/90" aria-hidden="true" />
              <span
                aria-hidden="true"
                className="relative flex h-9 w-9 items-center justify-center rounded-full border border-cyan-300 bg-slate-950/80 text-xs font-semibold text-cyan-200 shadow-lg shadow-cyan-500/20 group-focus-visible:ring-2 group-focus-visible:ring-cyan-400"
              >
                ‹ ›
              </span>
            </div>
            {renderCaption("Original T2", "left")}
            {renderCaption("Grad-CAM overlay", "right")}
          </>
        )}
        {mode === "overlay" && (
          <>
            {renderContent(true, true)}
            {renderCaption("Overlay", "left")}
          </>
        )}
        {mode === "heatmap" && (
          <>
            {renderContent(true, mriVisible)}
            {renderCaption("Heatmap only", "left")}
          </>
        )}
        {renderBadge()}
      </div>
    </div>
  );

  const renderSidePanes = (): ReactNode => (
    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
      <div ref={primaryPaneRef} className={cx(paneBase, paneCursor)} {...paneHandlers}>
        {renderContent(false, true)}
        {renderCaption("Original T2", "left")}
      </div>
      <div className={cx(paneBase, paneCursor)} {...paneHandlers}>
        {renderContent(true, true)}
        {renderCaption("Grad-CAM overlay", "left")}
        {renderBadge()}
      </div>
    </div>
  );

  return (
    <section
      aria-label="MRI and Grad-CAM viewer"
      className="rounded-xl border border-slate-800 bg-slate-900/60 p-3 sm:p-4"
    >
      <div className="flex flex-col gap-3">
        {/* mode tabs + actions */}
        <div className="flex flex-wrap items-center gap-2">
          <div
            role="tablist"
            aria-label="View mode"
            className="flex w-full min-w-0 rounded-lg border border-slate-800 bg-slate-950/70 p-0.5 sm:w-auto"
          >
            {MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                role="tab"
                aria-selected={mode === m.id}
                onClick={() => setMode(m.id)}
                className={cx(
                  "flex-1 whitespace-nowrap rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400 motion-reduce:transition-none sm:flex-none sm:px-3",
                  mode === m.id
                    ? "bg-cyan-400/15 text-cyan-200 ring-1 ring-inset ring-cyan-400/40"
                    : "text-slate-400 hover:text-slate-200",
                )}
              >
                <span className="sm:hidden">{m.short}</span>
                <span className="hidden sm:inline">{m.long}</span>
              </button>
            ))}
          </div>

          <div className="ml-auto flex items-center gap-1.5">
            <button type="button" onClick={toggleHeatmap} aria-pressed={showHeatmap} className={BTN} title="Toggle heatmap (Space)">
              {showHeatmap ? <Eye className="h-3.5 w-3.5" aria-hidden="true" /> : <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />}
              <span className="hidden sm:inline">Heatmap</span>
            </button>
            <button type="button" onClick={resetView} className={BTN} title="Reset zoom, pan, window/level (R)">
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Reset View</span>
            </button>
            <button type="button" onClick={() => void exportPng()} disabled={exporting} className={BTN} title="Export composite as PNG">
              {exporting ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none" aria-hidden="true" />
              ) : (
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span className="hidden sm:inline">Export PNG</span>
            </button>
            <div className="relative">
              <button
                type="button"
                onClick={() => setHelpOpen((o) => !o)}
                aria-expanded={helpOpen}
                aria-label="Keyboard shortcuts"
                className={cx(BTN, "px-2")}
                title="Keyboard shortcuts (?)"
              >
                <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              {helpOpen && (
                <div
                  role="dialog"
                  aria-label="Keyboard shortcuts"
                  className="absolute right-0 top-full z-30 mt-2 w-64 rounded-lg border border-slate-700 bg-slate-900 p-3 text-xs shadow-xl shadow-black/40"
                >
                  <p className="mb-2 font-semibold text-slate-200">Keyboard shortcuts</p>
                  <ul className="space-y-1.5">
                    {SHORTCUTS.map((s) => (
                      <li key={s.keys} className="flex items-center justify-between gap-3 text-slate-400">
                        <span>{s.action}</span>
                        <kbd className="shrink-0 rounded border border-slate-600 bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] text-cyan-200">
                          {s.keys}
                        </kbd>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* view controls */}
        <div className="grid grid-cols-1 gap-x-4 gap-y-2.5 sm:grid-cols-2 xl:grid-cols-4">
          <ControlSlider
            label="Heatmap Opacity"
            min={0}
            max={100}
            step={5}
            value={opacity}
            display={`${opacity}%`}
            disabled={mode === "heatmap"}
            onChange={setOpacity}
          />
          <ControlSlider
            label="Zoom"
            icon={<ZoomIn className="h-3 w-3" aria-hidden="true" />}
            min={ZOOM_MIN}
            max={ZOOM_MAX}
            step={ZOOM_STEP}
            value={zoom}
            display={`${zoom}x`}
            onChange={applyZoom}
          />
          <ControlSlider
            label="Level"
            title="Level ≈ brightness"
            icon={<Sun className="h-3 w-3" aria-hidden="true" />}
            min={LEVEL_MIN}
            max={LEVEL_MAX}
            step={5}
            value={brightness}
            display={`${brightness}%`}
            onChange={setBrightness}
          />
          <ControlSlider
            label="Window"
            title="Window ≈ contrast"
            icon={<Contrast className="h-3 w-3" aria-hidden="true" />}
            min={WINDOW_MIN}
            max={WINDOW_MAX}
            step={5}
            value={contrast}
            display={`${contrast}%`}
            onChange={setContrast}
          />
        </div>

        {/* slice scrubber */}
        {canScrub ? (
          <div className="min-w-0">
            <label
              htmlFor={sliceInputId}
              className="mb-1 flex items-center justify-between gap-2 text-[11px] font-medium uppercase tracking-wide text-slate-400"
            >
              <span>Axial slice</span>
              <span className="tabular-nums normal-case text-slate-200">
                {pendingSlice} / {maxSlice}
              </span>
            </label>
            <input
              id={sliceInputId}
              type="range"
              min={0}
              max={maxSlice}
              step={1}
              value={pendingSlice}
              onChange={(e) => setPending(Number(e.target.value))}
              onPointerDown={() => {
                sliderBusyRef.current = true;
              }}
              onPointerUp={(e) => {
                sliderBusyRef.current = false;
                commitNow();
                e.currentTarget.blur();
              }}
              onPointerCancel={() => {
                sliderBusyRef.current = false;
                commitNow();
              }}
              onKeyUp={(e) => {
                if (e.key.startsWith("Arrow") || e.key === "Home" || e.key === "End" || e.key === "PageUp" || e.key === "PageDown") {
                  commitNow();
                }
              }}
              className="h-4 w-full cursor-pointer accent-cyan-400"
            />
          </div>
        ) : (
          <p className="text-[11px] text-slate-500">2D image upload: axial slice scrubbing is available for NIfTI (.nii / .nii.gz) only.</p>
        )}

        {exportError && (
          <p role="alert" className="text-xs text-rose-300">
            {exportError}
          </p>
        )}

        {/* canvas */}
        {mode === "side" ? renderSidePanes() : renderSinglePane()}

        <p className="text-[11px] leading-relaxed text-slate-500">
          {mode === "split" && zoom === 1 ? "Drag across the image to move the curtain. " : ""}
          {zoom > 1 ? "Drag to pan. " : ""}
          Press ? for shortcuts.
        </p>
      </div>
    </section>
  );
}