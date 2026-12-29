/** Analytics: full category breakdown and price distribution. */

import { useEffect, useState } from "react";
import { ApiError, api } from "../api/client";
import { CategoryBreakdown } from "../components/CategoryBreakdown";
import { ErrorBanner } from "../components/ErrorBanner";
import { LoadingSpinner } from "../components/LoadingSpinner";
import { StatCard } from "../components/StatCard";
import type { AnalyticsSummary } from "../types";

export function Analytics() {
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    api
      .analytics(10)
      .then((data) => {
        if (!cancelled) setSummary(data);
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
  }, []);

  if (loading) return <LoadingSpinner label="Loading analytics…" />;
  if (error) return <ErrorBanner error={error} />;
  if (!summary) return null;

  const spread = summary.max_price - summary.min_price;

  return (
    <section data-testid="analytics">
      <header className="page-header">
        <h1>Analytics</h1>
      </header>

      <div className="stat-grid">
        <StatCard label="Products" value={summary.total_products} />
        <StatCard label="Categories" value={summary.category_breakdown.length} />
        <StatCard label="Price spread" value={`$${spread.toFixed(2)}`} />
        <StatCard label="Interactions" value={summary.total_interactions} />
      </div>

      <h2>Category breakdown</h2>
      <CategoryBreakdown rows={summary.category_breakdown} />

      <h2>Price statistics</h2>
      <table className="price-table" data-testid="price-table">
        <tbody>
          <tr>
            <th scope="row">Minimum</th>
            <td>${summary.min_price.toFixed(2)}</td>
          </tr>
          <tr>
            <th scope="row">Average</th>
            <td>${summary.average_price.toFixed(2)}</td>
          </tr>
          <tr>
            <th scope="row">Maximum</th>
            <td>${summary.max_price.toFixed(2)}</td>
          </tr>
        </tbody>
      </table>

      <h2>Top rated products</h2>
      <ol className="top-products" data-testid="analytics-top-products">
        {summary.top_products.map((product) => (
          <li key={product.id}>
            {product.name} — ★ {product.rating.toFixed(1)} ({product.num_reviews} reviews)
          </li>
        ))}
      </ol>
    </section>
  );
}
