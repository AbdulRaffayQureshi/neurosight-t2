import type { HealthResponse, MetricsResponse, PredictResponse } from "@/types/api";

export const API_BASE_URL: string = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

export class ApiRequestError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiRequestError";
    this.status = status;
    this.detail = detail;
  }
}

export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

export function toDataUri(b64: string): string {
  return `data:image/png;base64,${b64}`;
}

async function parseError(res: Response): Promise<ApiRequestError> {
  let detail = `HTTP ${res.status}`;
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body.detail === "string") {
      detail = body.detail;
    } else if (Array.isArray(body.detail)) {
      detail = body.detail
        .map((d) => (typeof d === "object" && d !== null && "msg" in d ? String((d as { msg: unknown }).msg) : String(d)))
        .join("; ");
    }
  } catch {
    /* non-JSON error body */
  }
  return new ApiRequestError(res.status, detail);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, { cache: "no-store", ...init });
  } catch (err) {
    if (isAbortError(err)) throw err;
    throw new ApiRequestError(0, `Backend unreachable at ${API_BASE_URL}. Check that FastAPI is running and CORS_ORIGINS includes this origin.`);
  }
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>("/health", { signal });
}

export function predictScan(
  file: File,
  sliceIndex: number | null = null,
  signal?: AbortSignal,
): Promise<PredictResponse> {
  const form = new FormData();
  form.append("file", file, file.name);
  if (sliceIndex !== null) form.append("slice_index", String(sliceIndex));
  return request<PredictResponse>("/api/predict", { method: "POST", body: form, signal });
}

export function getMetrics(signal?: AbortSignal): Promise<MetricsResponse> {
  return request<MetricsResponse>("/api/metrics", { signal });
}

export function describeError(err: unknown): string {
  if (err instanceof ApiRequestError) {
    switch (err.status) {
      case 400:
        return `Invalid slice index: ${err.detail}`;
      case 413:
        return `File too large (limit 100 MB): ${err.detail}`;
      case 415:
        return `Unsupported file format: ${err.detail}`;
      case 422:
        return `Corrupt or empty image: ${err.detail}`;
      case 503:
        return `Model weights not loaded yet (pending Kaggle training): ${err.detail}`;
      default:
        return err.detail;
    }
  }
  return err instanceof Error ? err.message : "Unknown error";
}