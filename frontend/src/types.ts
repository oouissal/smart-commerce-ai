/** Shared API types mirroring the backend response schemas. */

export interface Product {
  id: number;
  sku: string;
  name: string;
  description: string;
  category: string;
  brand: string;
  price: number;
  rating: number;
  num_reviews: number;
  weight_kg: number;
  warranty_months: number;
  image_path: string | null;
  created_at: string;
  updated_at: string;
}

export interface ProductPage {
  items: Product[];
  total: number;
  page: number;
  page_size: number;
  pages: number;
}

export interface ScoredProduct {
  product: Product;
  score: number;
}

export interface SearchResponse {
  query: string;
  results: ScoredProduct[];
  count: number;
  /** Backend that produced the ranking: 'tfidf' | 'sentence-transformers' (semantic), 'histogram' | 'clip' (visual). */
  engine: string;
}

export interface RecommendationResponse {
  user_id: number | null;
  strategy: string;
  results: ScoredProduct[];
  count: number;
}

export interface PriceRequest {
  category: string;
  brand?: string;
  rating?: number;
  num_reviews?: number;
  weight_kg?: number;
  warranty_months?: number;
}

export interface PriceResponse {
  predicted_price: number;
  currency: string;
  model_version: string;
  features?: Record<string, unknown>;
}

export interface CategoryBreakdownRow {
  category: string;
  count: number;
  average_price: number;
}

export interface TopProduct {
  id: number;
  name: string;
  rating: number;
  num_reviews: number;
  price: number;
}

export interface AnalyticsSummary {
  total_products: number;
  total_users: number;
  total_interactions: number;
  average_price: number;
  min_price: number;
  max_price: number;
  category_breakdown: CategoryBreakdownRow[];
  top_products: TopProduct[];
}

export interface HealthResponse {
  status: string;
  version: string;
}

/** Structured error envelope returned by every backend error response. */
export interface ErrorEnvelope {
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
}

// ---------------------------------------------------------------------------
// Monitoring (system architecture panel)
// ---------------------------------------------------------------------------
export interface PipelineStats {
  total_runs: number;
  successful_runs: number;
  failed_runs: number;
  last_run_status: string | null;
  last_run_finished_at: string | null;
}

export interface MonitoringSummary {
  pipeline: PipelineStats;
  price_predictions_total: number;
  pricing_simulations_total: number;
  models: Record<string, string>;
}

// ---------------------------------------------------------------------------
// Visual-search benchmark (Phase 2a) — served verbatim from
// artifacts/reports/visual-search-bench-v1_*.json by GET /api/benchmark.
// ---------------------------------------------------------------------------
export type BenchmarkRunStatus = "running" | "completed" | "failed" | "unavailable";

export interface BenchmarkMetricSet {
  queries: number;
  mean_latency_ms: number;
  p_at_k: Record<string, number>;
  r_at_k: Record<string, number>;
  ndcg_at_k: Record<string, number>;
  map: number;
}

export interface BenchmarkCombo {
  quality: BenchmarkMetricSet;
  index_build_seconds: number;
  structural_index_bytes: number;
  structural_index_mb: number;
}

export interface BenchmarkEncoderTiming {
  gallery_seconds: number;
  query_seconds: number;
  gallery_ms_per_image: number;
  query_ms_per_image: number;
  dim: number;
}

export interface BenchmarkScaleBackend {
  build_seconds: number;
  mean_search_ms: number;
  structural_index_mb: number;
}

export interface BenchmarkScaleEntry {
  n: number;
  dim: number;
  backends: Record<string, BenchmarkScaleBackend | { skipped: string }>;
}

export interface BenchmarkEnvironment {
  python: string;
  platform: string;
  processor: string;
  cpu_count: number;
  numpy: string;
  faiss_installed: boolean;
  clip_dependencies_installed: boolean;
  cuda_available: boolean;
  torch?: string | null;
  torch_cuda_available?: boolean;
  transformers?: string | null;
}

export interface BenchmarkReport {
  report: string;
  generated_at: string;
  environment: BenchmarkEnvironment;
  dataset: {
    name: string;
    gallery_size: number;
    query_size: number;
    classes: number;
    gallery_source: string;
    query_source: string;
    relevance: string;
    random_baseline_p_at_1: number;
    seed: number;
  };
  encoders: Record<string, BenchmarkEncoderTiming>;
  combos: Record<string, BenchmarkCombo>;
  scale_benchmark: Record<string, BenchmarkScaleEntry> | null;
  clip_skip_reason: string | null;
  memory: {
    peak_rss_mb_marks: Record<string, number | null>;
    final_peak_rss_mb: number;
  };
  wall_clock_seconds: number;
}

export interface VisualBenchmarkStatus {
  status: BenchmarkRunStatus;
  report: BenchmarkReport | null;
  detail: string | null;
  report_file: string | null;
  checked_at: string;
}
