/** Product detail page + cold-start recommendations. */

import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";
import { LoadingSpinner } from "../components/LoadingSpinner";
import { ScoredResults } from "../components/ScoredResults";
import type { Product, RecommendationResponse } from "../types";

function formatPrice(price: number): string {
  return new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(price);
}

export function ProductDetail() {
  const { productId } = useParams();
  const [product, setProduct] = useState<Product | null>(null);
  const [recommendations, setRecommendations] = useState<RecommendationResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    Promise.all([api.product(productId ?? ""), api.recommendations(6)])
      .then(([detail, recs]) => {
        if (!cancelled) {
          setProduct(detail);
          setRecommendations(recs);
        }
      })
      .catch((caught: unknown) => {
        if (!cancelled && caught instanceof ApiError) setError(caught);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [productId]);

  if (loading) return <LoadingSpinner label="Loading product…" />;

  if (error) {
    return (
      <section data-testid="product-error">
        <ErrorBanner error={error} />
        <a href="/products" className="secondary-link">
          ← Back to products
        </a>
      </section>
    );
  }

  if (!product) return null;

  return (
    <section data-testid="product-detail">
      <header className="page-header">
        <h1>{product.name}</h1>
        <span className="category-tag">{product.category}</span>
      </header>

      <dl className="product-facts">
        <div>
          <dt>SKU</dt>
          <dd data-testid="product-sku">{product.sku}</dd>
        </div>
        <div>
          <dt>Brand</dt>
          <dd>{product.brand}</dd>
        </div>
        <div>
          <dt>Price</dt>
          <dd data-testid="product-price">{formatPrice(product.price)}</dd>
        </div>
        <div>
          <dt>Rating</dt>
          <dd>
            ★ {product.rating.toFixed(1)} ({product.num_reviews} reviews)
          </dd>
        </div>
        <div>
          <dt>Weight</dt>
          <dd>{product.weight_kg} kg</dd>
        </div>
        <div>
          <dt>Warranty</dt>
          <dd>{product.warranty_months} months</dd>
        </div>
      </dl>

      <p className="product-description">{product.description}</p>

      <h2>Recommended for you</h2>
      {recommendations && (
        <div data-testid="recommendations">
          <p className="strategy-badge">Strategy: {recommendations.strategy}</p>
          <ScoredResults
            results={recommendations.results}
            emptyMessage="No recommendations available yet."
          />
        </div>
      )}
    </section>
  );
}
