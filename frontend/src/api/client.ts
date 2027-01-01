/**
 * Thin API client for the Smart Commerce AI backend.
 *
 * Every backend error uses the envelope `{"error": {code, message, details}}`.
 * This module normalises failures into {@link ApiError} so UI code can render
 * `error.message` without parsing response bodies itself.
 */

import type {
  AnalyticsSummary,
  ErrorEnvelope,
  HealthResponse,
  MonitoringSummary,
  PriceRequest,
  PriceResponse,
  ProductPage,
  Product,
  RecommendationResponse,
  SearchResponse,
  VisualBenchmarkStatus,
} from "../types";

export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly details: unknown;

  constructor(message: string, code: string, status: number, details?: unknown) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

function isEnvelope(value: unknown): value is ErrorEnvelope {
  if (typeof value !== "object" || value === null) return false;
  const error = (value as { error?: unknown }).error;
  if (typeof error !== "object" || error === null) return false;
  return typeof (error as { message?: unknown }).message === "string";
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError("Network error: could not reach the server.", "network_error", 0);
  }

  if (response.ok) {
    return (await response.json()) as T;
  }

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    // Non-JSON error body: fall through to the generic message below.
  }

  if (isEnvelope(body)) {
    throw new ApiError(body.error.message, body.error.code, response.status, body.error.details);
  }
  throw new ApiError(
    `Request failed with status ${response.status}.`,
    "unknown_error",
    response.status,
  );
}

function jsonInit(method: string, body?: unknown): RequestInit {
  const init: RequestInit = { method };
  if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  return init;
}

export const api = {
  health: () => request<HealthResponse>("/api/health"),

  analytics: (topLimit = 5) =>
    request<AnalyticsSummary>(`/api/analytics/summary?top_limit=${topLimit}`),

  products: (params: Record<string, string | number> = {}) => {
    const query = new URLSearchParams(
      Object.entries(params).map(([key, value]) => [key, String(value)]),
    ).toString();
    return request<ProductPage>(`/api/products${query ? `?${query}` : ""}`);
  },

  product: (id: number | string) => request<Product>(`/api/products/${id}`),

  semanticSearch: (query: string, limit = 10) =>
    request<SearchResponse>("/api/search/semantic", jsonInit("POST", { query, limit })),

  visualSearch: (file: File, limit = 10) => {
    const form = new FormData();
    form.append("file", file);
    form.append("limit", String(limit));
    return request<SearchResponse>("/api/search/visual", { method: "POST", body: form });
  },

  recommendations: (limit = 6) =>
    request<RecommendationResponse>(`/api/recommendations?limit=${limit}`),

  predictPrice: (payload: PriceRequest) =>
    request<PriceResponse>("/api/price/predict", jsonInit("POST", payload)),

  /** Live status + verbatim report of the CIFAR-10 visual-search benchmark. */
  benchmarkStatus: () => request<VisualBenchmarkStatus>("/api/benchmark/visual-search"),

  /** Pipeline/model health used by the system-architecture panel. */
  monitoring: () => request<MonitoringSummary>("/api/monitoring/summary"),
};
