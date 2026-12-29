/** Dashboard: KPI overview + top products. */

import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { CategoryBreakdown } from "../components/CategoryBreakdown";
import { ErrorBanner } from "../components/ErrorBanner";
import { LoadingSpinner } from "../components/LoadingSpinner";
import { StatCard } from "../components/StatCard";
import type { AnalyticsSummary } from "../types";

function formatMoney(value: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(value);
}

export function Dashboard() {
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .analytics(5)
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

  if (loading) return <LoadingSpinner label="Loading dashboard…" />;
  if (error) return <ErrorBanner error={error} />;
  if (!summary) return null;

  return (
    <section data-testid="dashboard">
      <header className="page-header">
        <h1>Dashboard</h1>
        <Link to="/analytics" className="secondary-link">
          Full analytics →
        </Link>
      </header>

      <div className="stat-grid">
        <StatCard label="Products" value={summary.total_products} />
        <StatCard label="Users" value={summary.total_users} />
        <StatCard label="Interactions" value={summary.total_interactions} />
        <StatCard
          label="Avg price"
          value={formatMoney(summary.average_price)}
          hint={`min ${formatMoney(summary.min_price)} · max ${formatMoney(summary.max_price)}`}
        />
      </div>

      <h2>Top categories</h2>
      <CategoryBreakdown rows={summary.category_breakdown.slice(0, 5)} />

      <h2>Top products</h2>
      <ul className="top-products" data-testid="top-products">
        {summary.top_products.map((product) => (
          <li key={product.id}>
            <Link to={`/products/${product.id}`}>{product.name}</Link>
            <span>
              ★ {product.rating.toFixed(1)} · {formatMoney(product.price)}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}
