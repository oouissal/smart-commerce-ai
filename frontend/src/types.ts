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
