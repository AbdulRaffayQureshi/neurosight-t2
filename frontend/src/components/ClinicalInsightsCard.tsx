"use client";

import { AlertTriangle, Check, ChevronDown, Info, X } from "lucide-react";
import { useId, useMemo, useState } from "react";
import { cx } from "../lib/cx";
import { CONFIDENCE_THRESHOLD, MARGIN_THRESHOLD, assessUncertainty, classProb, pct, summarizeEnsemble } from "../lib/uncertainty";
import { CLASS_LABELS } from "../types/api";
import type { PredictResponse } from "../types/api";

interface Props {
  result: PredictResponse;
}

export default function ClinicalInsightsCard({ result }: Props) {
  const [open, setOpen] = useState<boolean>(false);
  const panelId = useId();

  const u = useMemo(() => assessUncertainty(result), [result]);
  const ensemble = useMemo(() => summarizeEnsemble(result), [result]);

  return (
    <section aria-label="Clinical insights" className="min-w-0 rounded-xl border border-slate-800 bg-slate-900/60 p-3 sm:p-4">
      <h2 className="mb-3 text-sm font-semibold text-slate-200">Clinical Insights</h2>

      <div
        role="status"
        className={cx(
          "flex items-start gap-2 rounded-lg border px-3 py-2.5 text-sm",
          u.borderline ? "border-amber-500/40 bg-amber-950/30 text-amber-200" : "border-teal-500/40 bg-teal-950/30 text-teal-200",
        )}
      >
        {u.borderline ? (
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
        ) : (
          <Check className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
        )}
        <div className="min-w-0">
          <p className="font-semibold">{u.borderline ? "Borderline — Review Recommended" : "High Separation"}</p>
          <p className="mt-0.5 break-words text-xs opacity-90">
            {u.top1} {pct(u.p1)} vs {u.top2} {pct(u.p2)} · margin {pct(u.margin)}
          </p>
          {u.borderline && (
            <p className="mt-1 text-xs opacity-80">
              {[
                u.lowConfidence ? `confidence ${pct(u.confidence)} < ${pct(CONFIDENCE_THRESHOLD, 0)}` : null,
                u.lowMargin ? `margin ${pct(u.margin)} < ${pct(MARGIN_THRESHOLD, 0)}` : null,
              ]
                .filter((x): x is string => x !== null)
                .join(" · ")}
            </p>
          )}
        </div>
      </div>

      <dl className="mt-3 grid grid-cols-3 gap-2 text-center">
        {[
          { label: "Confidence", value: pct(u.confidence) },
          { label: "Top-2 margin", value: pct(u.margin) },
          { label: "Runner-up", value: u.top2 },
        ].map((s) => (
          <div key={s.label} className="min-w-0 rounded-lg border border-slate-800 bg-slate-950/50 px-2 py-2">
            <dt className="truncate text-[11px] text-slate-400">{s.label}</dt>
            <dd className="mt-0.5 text-sm font-semibold tabular-nums text-cyan-300">{s.value}</dd>
          </div>
        ))}
      </dl>

      {ensemble && (
        <div className="mt-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold text-slate-300">Ensemble members</h3>
            <span
              className={cx(
                "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium",
                ensemble.agree ? "border-teal-500/40 text-teal-200" : "border-amber-500/40 text-amber-200",
              )}
            >
              {ensemble.agree ? <Check className="h-3 w-3" aria-hidden="true" /> : <X className="h-3 w-3" aria-hidden="true" />}
              {ensemble.agree ? `Members agree: ${ensemble.consensus ?? ""}` : "Members disagree"}
            </span>
          </div>
          <div className="overflow-x-auto overscroll-x-contain">
            <table className="w-full min-w-[17rem] text-left text-xs">
              <thead className="text-[11px] text-slate-400">
                <tr>
                  <th className="py-1.5 pr-2 font-medium">Member</th>
                  {CLASS_LABELS.map((c) => (
                    <th key={c} className="px-2 py-1.5 text-right font-medium">
                      {c}
                    </th>
                  ))}
                  <th className="py-1.5 pl-2 text-right font-medium">Top</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 tabular-nums text-slate-300">
                {ensemble.members.map((m) => (
                  <tr key={m.key}>
                    <th scope="row" className="whitespace-nowrap py-1.5 pr-2 text-left font-medium text-slate-200">
                      {m.label}
                    </th>
                    {CLASS_LABELS.map((c) => (
                      <td key={c} className={cx("px-2 py-1.5 text-right", c === m.top && "font-semibold text-cyan-300")}>
                        {pct(classProb(m.probs, c))}
                      </td>
                    ))}
                    <td className="py-1.5 pl-2 text-right">
                      <span
                        className={cx(
                          "inline-flex items-center gap-1 font-medium",
                          m.top === result.predicted_class ? "text-teal-300" : "text-amber-300",
                        )}
                      >
                        {m.top}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-1.5 text-[11px] text-slate-500">Ensemble output: {result.predicted_class} (soft vote).</p>
        </div>
      )}

      <div className="mt-4 border-t border-slate-800 pt-3">
        <button
          type="button"
          aria-expanded={open}
          aria-controls={panelId}
          onClick={() => setOpen((v) => !v)}
          className="flex w-full items-center justify-between gap-2 rounded-md text-left text-xs font-medium text-slate-300 hover:text-slate-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400"
        >
          <span className="inline-flex items-center gap-1.5">
            <Info className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
            How to Interpret This
          </span>
          <ChevronDown className={cx("h-4 w-4 transition-transform motion-reduce:transition-none", open && "rotate-180")} aria-hidden="true" />
        </button>
        {open && (
          <div id={panelId} className="mt-2 space-y-2 text-xs leading-relaxed text-slate-400">
            <p>
              <span className="font-medium text-slate-300">2.5D input.</span> The model sees three neighbouring axial slices
              [z−1, z, z+1] stacked as the three image channels, which gives local through-plane context without a full 3D
              network. Changing the slice re-runs inference on a different [z−1, z, z+1] triplet.
            </p>
            <p>
              <span className="font-medium text-slate-300">Grad-CAM.</span> The heatmap shows which regions of the slice most
              increased the score of the predicted class (warmer = stronger influence). It is an attention aid, not a
              segmentation or a lesion detector
              {result.heatmap_source === "member_mean" ? "; in ensemble mode it is the mean of the member heatmaps" : ""}.
            </p>
            <p>
              <span className="font-medium text-slate-300">Uncertainty flag.</span> A heuristic on softmax output: High Separation
              requires confidence ≥ {pct(CONFIDENCE_THRESHOLD, 0)} and a top-2 margin ≥ {pct(MARGIN_THRESHOLD, 0)}. These are
              fixed review thresholds, not a statistically calibrated confidence interval.
            </p>
          </div>
        )}
      </div>
    </section>
  );
}