import { CLASS_LABELS } from "../types/api";
import type { ClassLabel, PredictResponse } from "../types/api";

export const CONFIDENCE_THRESHOLD = 0.6;
export const MARGIN_THRESHOLD = 0.15;
const EPS = 1e-9;

export interface Uncertainty {
  top1: ClassLabel;
  top2: ClassLabel;
  p1: number;
  p2: number;
  /** top1 - top2, in probability units (0..1). */
  margin: number;
  confidence: number;
  lowConfidence: boolean;
  lowMargin: boolean;
  borderline: boolean;
}

export interface MemberSummary {
  key: string;
  label: string;
  probs: Record<ClassLabel, number>;
  top: ClassLabel;
  topProb: number;
}

export interface EnsembleSummary {
  members: MemberSummary[];
  agree: boolean;
  consensus: ClassLabel | null;
}

const MEMBER_LABELS: Record<string, string> = {
  resnet18: "ResNet-18",
  resnet50: "ResNet-50",
  densenet121: "DenseNet-121",
};

export const memberLabel = (key: string): string => MEMBER_LABELS[key] ?? key;

export const pct = (value: number, digits = 1): string => `${(value * 100).toFixed(digits)}%`;

const prob = (p: Record<ClassLabel, number>, k: ClassLabel): number => {
  const v = p[k];
  return typeof v === "number" && Number.isFinite(v) ? v : 0;
};

export const rankClasses = (p: Record<ClassLabel, number>): ClassLabel[] =>
  [...CLASS_LABELS].sort((a, b) => prob(p, b) - prob(p, a));

export const classProb = prob;

export function assessUncertainty(result: Pick<PredictResponse, "probabilities" | "confidence">): Uncertainty {
  const ranked = rankClasses(result.probabilities);
  const top1: ClassLabel = ranked[0] ?? "CN";
  const top2: ClassLabel = ranked[1] ?? "MCI";
  const p1 = prob(result.probabilities, top1);
  const p2 = prob(result.probabilities, top2);
  const margin = p1 - p2;
  const confidence = Number.isFinite(result.confidence) ? result.confidence : p1;
  const lowConfidence = confidence + EPS < CONFIDENCE_THRESHOLD;
  const lowMargin = margin + EPS < MARGIN_THRESHOLD;
  return { top1, top2, p1, p2, margin, confidence, lowConfidence, lowMargin, borderline: lowConfidence || lowMargin };
}

export function summarizeEnsemble(
  result: Pick<PredictResponse, "serving_mode" | "member_probabilities" | "ensemble_members">,
): EnsembleSummary | null {
  const mp = result.member_probabilities;
  if (result.serving_mode !== "ensemble" || !mp) return null;
  const keys = Array.from(new Set([...(result.ensemble_members ?? []), ...Object.keys(mp)])).filter((k) => k in mp);
  const members: MemberSummary[] = [];
  for (const key of keys) {
    const probs = mp[key];
    if (!probs) continue;
    const top: ClassLabel = rankClasses(probs)[0] ?? "CN";
    members.push({ key, label: memberLabel(key), probs, top, topProb: prob(probs, top) });
  }
  const first = members[0];
  if (!first) return null;
  const agree = members.every((m) => m.top === first.top);
  return { members, agree, consensus: agree ? first.top : null };
}