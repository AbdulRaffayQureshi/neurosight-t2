export const CLASS_LABELS = ["CN", "MCI", "AD"] as const;
export type ClassLabel = (typeof CLASS_LABELS)[number];

/** GET /health */
export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  backbone: string | null;
  device: string;
}

/** POST /api/predict (200) — base64 fields are plain PNG base64, NO data-URI prefix. */
export interface PredictResponse {
  predicted_class: ClassLabel;
  confidence: number;
  probabilities: Record<ClassLabel, number>;
  slice_index_used: number;
  total_slices: number;
  original_slice_b64: string;
  heatmap_only_b64: string;
  gradcam_overlay_b64: string;
  inference_ms: number;
  model_version: string;
  serving_mode?: ServingMode;
  ensemble_members?: string[];
  member_probabilities?: Record<string, Record<ClassLabel, number>>;
  heatmap_source?: HeatmapSource;
}

export type MetricValue = number | null;

export interface PerClassMetric {
  precision?: MetricValue;
  recall?: MetricValue;
  f1?: MetricValue;
  f1_score?: MetricValue;
  support?: number | null;
  roc_auc?: MetricValue;
  [key: string]: unknown;
}

export type PerClassMetricsPayload =
  | Record<string, PerClassMetric>
  | Array<PerClassMetric & { label?: string; class?: string }>;

export type AblationPayload =
  | Array<Record<string, unknown>>
  | Record<string, Record<string, unknown>>;

/** GET /api/metrics — raw backend/artifacts/test_metrics.json (patient-level top-level keys). */
export interface MetricsResponse {
  primary_model: string;
  model_version: string;
  evaluation_level: string;
  test_subjects: number;
  test_scans: number;
  macro_f1: MetricValue;
  balanced_accuracy: MetricValue;
  macro_roc_auc: MetricValue;
  class_labels: ClassLabel[];
  confusion_matrix: number[][];
  per_class_metrics: PerClassMetricsPayload;
  ablation_table: AblationPayload;
  scan_level: Record<string, unknown>;
  patient_level: Record<string, unknown>;
  model_backbone: string;
  epochs: number;
  epochs_completed: number;
  best_epoch: number;
  best_val_macro_f1: MetricValue;
  warmup_epochs?: number;
  history: unknown;
  models?: Record<string, ModelMetrics>;
}

/** Wire shape of every backend error body. */
export interface ApiError {
  detail: string;
}

export type ServingMode = "single" | "ensemble";

export type HeatmapSource = "single_model" | "member_mean";

export interface LevelMetrics {
  accuracy?: number;
  macro_f1?: number;
  balanced_accuracy?: number;
  macro_roc_auc?: number;
  per_class?: Record<string, PerClassMetric>;
  per_class_metrics?: Record<string, PerClassMetric>;
  /** Rows = true [CN, MCI, AD], columns = predicted [CN, MCI, AD]. */
  confusion_matrix?: number[][];
}

export interface ModelMetrics {
  scan_level?: LevelMetrics;
  patient_level?: LevelMetrics;
}

export interface TrainingHistoryPoint {
  epoch: number;
  stage?: string;
  lr?: number;
  train_loss?: number;
  val_loss?: number;
  val_macro_f1?: number;
  val_balanced_accuracy?: number;
  seconds?: number;
}