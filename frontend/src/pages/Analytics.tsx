/** Analytics: full category breakdown and price distribution. */

import { CategoryBreakdown } from "../components/CategoryBreakdown";
import { ErrorBanner } from "../components/ErrorBanner";
import { LoadingSpinner } from "../components/LoadingSpinner";
import { StatCard } from "../components/StatCard";
import { useAnalyticsSummary } from "../hooks/useAnalyticsSummary";
import { formatMoney } from "../lib/format";

export function Analytics() {
  const { summary, error, loading } = useAnalyticsSummary(10);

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
        <StatCard label="Price spread" value={formatMoney(spread)} />
        <StatCard label="Interactions" value={summary.total_interactions} />
      </div>

      <h2>Category breakdown</h2>
      <CategoryBreakdown rows={summary.category_breakdown} />

      <h2>Price statistics</h2>
      <table className="price-table" data-testid="price-table">
        <tbody>
          <tr>
            <th scope="row">Minimum</th>
            <td>{formatMoney(summary.min_price)}</td>
          </tr>
          <tr>
            <th scope="row">Average</th>
            <td>{formatMoney(summary.average_price)}</td>
          </tr>
          <tr>
            <th scope="row">Maximum</th>
            <td>{formatMoney(summary.max_price)}</td>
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
