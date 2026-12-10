import { CONFIDENCE_THRESHOLD, MARGIN_THRESHOLD, assessUncertainty, classProb, pct, summarizeEnsemble } from "../lib/uncertainty";
import { CLASS_LABELS } from "../types/api";
import type { PredictResponse } from "../types/api";

interface Props {
  result: PredictResponse;
  fileName: string;
  fileFormat: string;
  fileSizeLabel: string;
  generatedAt: Date;
}

const dataUrl = (b64: string): string => `data:image/png;base64,${b64}`;

const sectionTitle = "mb-2 border-b border-slate-300 pb-1 text-[10pt] font-semibold uppercase tracking-wide text-slate-700";

export default function PrintableReport({ result, fileName, fileFormat, fileSizeLabel, generatedAt }: Props) {
  const u = assessUncertainty(result);
  const ensemble = summarizeEnsemble(result);
  const lastSlice = Math.max(0, result.total_slices - 1);

  const metadata: Array<[string, string]> = [
    ["File name", fileName],
    ["Format", `.${fileFormat}`],
    ["File size", fileSizeLabel],
    ["Axial slice", `${result.slice_index_used} / ${lastSlice}`],
    ["Model version", result.model_version],
    ["Serving mode", result.serving_mode ?? "single"],
    ["Heatmap source", result.heatmap_source === "member_mean" ? "Ensemble member mean" : "Single model"],
    ["Inference latency", `${Math.round(result.inference_ms)} ms`],
  ];

  return (
    <article className="hidden bg-white text-[10pt] leading-snug text-slate-900 print:block">
      <header className="mb-4 flex items-end justify-between gap-4 border-b-2 border-slate-900 pb-2">
        <div>
          <h1 className="text-[18pt] font-bold tracking-tight">NeuroSight-T2</h1>
          <p className="text-[10pt] text-slate-600">T2-FLAIR MRI staging · CN / MCI / AD · Grad-CAM research report</p>
        </div>
        <p className="text-right text-[9pt] text-slate-600">
          Report generated
          <br />
          <span className="font-medium text-slate-900">{generatedAt.toLocaleString()}</span>
        </p>
      </header>

      <section className="mb-4 break-inside-avoid">
        <h2 className={sectionTitle}>Imaging</h2>
        <div className="grid grid-cols-2 gap-4">
          <figure className="min-w-0">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={dataUrl(result.original_slice_b64)} alt="Original T2-FLAIR axial slice" className="mx-auto aspect-square w-full max-w-[78mm] bg-black object-contain" />
            <figcaption className="mt-1 text-center text-[9pt] text-slate-600">Original T2 slice (z = {result.slice_index_used})</figcaption>
          </figure>
          <figure className="min-w-0">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={dataUrl(result.gradcam_overlay_b64)} alt="Grad-CAM overlay on axial slice" className="mx-auto aspect-square w-full max-w-[78mm] bg-black object-contain" />
            <figcaption className="mt-1 text-center text-[9pt] text-slate-600">Grad-CAM overlay (predicted class: {result.predicted_class})</figcaption>
          </figure>
        </div>
      </section>

      <section className="mb-4 break-inside-avoid">
        <h2 className={sectionTitle}>Prediction</h2>
        <div className="grid grid-cols-[auto_1fr] items-center gap-x-6 gap-y-1">
          <p className="row-span-2 text-[28pt] font-bold leading-none text-slate-900">{result.predicted_class}</p>
          <p className="text-[11pt]">
            Confidence <span className="font-semibold">{pct(u.confidence)}</span> · Top-2 margin{" "}
            <span className="font-semibold">{pct(u.margin)}</span> ({u.top1} {pct(u.p1)} vs {u.top2} {pct(u.p2)})
          </p>
          <p
            className={
              u.borderline
                ? "rounded border border-amber-600 bg-amber-50 px-2 py-1 text-[10pt] font-semibold text-amber-900"
                : "rounded border border-teal-700 bg-teal-50 px-2 py-1 text-[10pt] font-semibold text-teal-900"
            }
          >
            Uncertainty flag: {u.borderline ? "Borderline — Review Recommended" : "High Separation"}
            <span className="ml-2 font-normal">
              (criteria: confidence ≥ {pct(CONFIDENCE_THRESHOLD, 0)} and margin ≥ {pct(MARGIN_THRESHOLD, 0)})
            </span>
          </p>
        </div>
      </section>

      <section className="mb-4 break-inside-avoid">
        <h2 className={sectionTitle}>Class probabilities</h2>
        <table className="w-full border-collapse text-left text-[10pt]">
          <thead>
            <tr className="border-b border-slate-300 text-[9pt] text-slate-600">
              <th className="py-1 pr-3 font-medium">Class</th>
              <th className="px-3 py-1 text-right font-medium">Probability</th>
              <th className="py-1 pl-3 font-medium">Distribution</th>
            </tr>
          </thead>
          <tbody>
            {CLASS_LABELS.map((c) => {
              const p = classProb(result.probabilities, c);
              return (
                <tr key={c} className="border-b border-slate-200">
                  <th scope="row" className={c === result.predicted_class ? "py-1 pr-3 font-bold" : "py-1 pr-3 font-medium"}>
                    {c}
                  </th>
                  <td className={c === result.predicted_class ? "px-3 py-1 text-right font-bold tabular-nums" : "px-3 py-1 text-right tabular-nums"}>
                    {pct(p, 2)}
                  </td>
                  <td className="w-1/2 py-1 pl-3">
                    <div className="h-2 w-full rounded-sm bg-slate-200">
                      <div className="h-2 rounded-sm bg-slate-700" style={{ width: `${Math.max(0, Math.min(100, p * 100))}%` }} />
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>

      {ensemble && (
        <section className="mb-4 break-inside-avoid">
          <h2 className={sectionTitle}>Ensemble breakdown</h2>
          <table className="w-full border-collapse text-left text-[10pt]">
            <thead>
              <tr className="border-b border-slate-300 text-[9pt] text-slate-600">
                <th className="py-1 pr-3 font-medium">Member</th>
                {CLASS_LABELS.map((c) => (
                  <th key={c} className="px-3 py-1 text-right font-medium">
                    {c}
                  </th>
                ))}
                <th className="py-1 pl-3 text-right font-medium">Top class</th>
              </tr>
            </thead>
            <tbody>
              {ensemble.members.map((m) => (
                <tr key={m.key} className="border-b border-slate-200">
                  <th scope="row" className="py-1 pr-3 font-medium">
                    {m.label}
                  </th>
                  {CLASS_LABELS.map((c) => (
                    <td key={c} className={c === m.top ? "px-3 py-1 text-right font-bold tabular-nums" : "px-3 py-1 text-right tabular-nums"}>
                      {pct(classProb(m.probs, c))}
                    </td>
                  ))}
                  <td className="py-1 pl-3 text-right font-medium">{m.top}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-1 text-[9pt] text-slate-600">
            {ensemble.agree ? `All members agree on ${ensemble.consensus ?? ""}.` : "Members disagree on the top class."} Ensemble output:{" "}
            {result.predicted_class} (soft vote).
          </p>
        </section>
      )}

      <section className="mb-4 break-inside-avoid">
        <h2 className={sectionTitle}>Scan metadata</h2>
        <dl className="grid grid-cols-[auto_1fr_auto_1fr] gap-x-4 gap-y-1 text-[9.5pt]">
          {metadata.map(([label, value]) => (
            <div key={label} className="contents">
              <dt className="text-slate-600">{label}</dt>
              <dd className="min-w-0 break-words font-medium text-slate-900">{value}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-2 text-[9pt] text-slate-600">
          Method: 2.5D input from axial slices [z−1, z, z+1]; Grad-CAM highlights regions that most influenced the predicted class and is not a lesion
          segmentation.
        </p>
      </section>

      <section className="break-inside-avoid rounded border-2 border-slate-900 bg-slate-100 px-3 py-2">
        <p className="text-[10pt] font-bold uppercase tracking-wide">Research use only — not a diagnosis</p>
        <p className="mt-1 text-[9.5pt] text-slate-800">
          NeuroSight-T2 is a research prototype and is not a medical device. Outputs have not been clinically validated and must not be used for
          diagnosis, treatment decisions, or patient management. Any clinical question requires evaluation by a qualified clinician. Imaging
          derived from ADNI must be handled in accordance with the ADNI Data Use Agreement.
        </p>
      </section>
    </article>
  );
}