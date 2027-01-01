/** Dashboard: hero, KPI overview, benchmark, architecture, top products. */

import { Link } from "react-router-dom";
import { ArchitecturePanel } from "../components/ArchitecturePanel";
import { BenchmarkSection } from "../components/BenchmarkSection";
import { CategoryBreakdown } from "../components/CategoryBreakdown";
import { ErrorBanner } from "../components/ErrorBanner";
import { Hero } from "../components/Hero";
import { LoadingSpinner } from "../components/LoadingSpinner";
import { Reveal } from "../components/Reveal";
import { StatCard } from "../components/StatCard";
import { useAnalyticsSummary } from "../hooks/useAnalyticsSummary";
import { formatMoney } from "../lib/format";

export function Dashboard() {
  const { summary, error, loading } = useAnalyticsSummary(5);

  return (
    <section data-testid="dashboard">
      <Hero />

      {loading && <LoadingSpinner label="Loading dashboard…" />}
      <ErrorBanner error={error} />

      {summary && !loading && (
        <>
          <div className="stat-grid">
            <StatCard label="Products" value={summary.total_products} />
            <StatCard label="Users" value={summary.total_users} />
            <StatCard label="Interactions" value={summary.total_interactions} />
            <StatCard
              label="Avg price"
              value={formatMoney(summary.average_price, 0)}
              hint={`min ${formatMoney(summary.min_price, 0)} · max ${formatMoney(summary.max_price, 0)}`}
            />
          </div>

          <BenchmarkSection />

          <ArchitecturePanel />

          <div className="dashboard-columns">
            <Reveal className="panel dashboard-panel">
              <header className="panel-header">
                <h2>Top categories</h2>
                <Link to="/analytics" className="secondary-link">
                  Full analytics →
                </Link>
              </header>
              <CategoryBreakdown rows={summary.category_breakdown.slice(0, 5)} />
            </Reveal>

            <Reveal className="panel dashboard-panel" delay={90}>
              <header className="panel-header">
                <h2>Top products</h2>
              </header>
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
            </Reveal>
          </div>
        </>
      )}
    </section>
  );
}
