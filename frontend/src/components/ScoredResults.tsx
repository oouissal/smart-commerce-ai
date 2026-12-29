/** Scored search / recommendation results list. */

import { ProductCard } from "./ProductCard";
import type { ScoredProduct } from "../types";

interface ScoredResultsProps {
  results: ScoredProduct[];
  emptyMessage?: string;
}

export function ScoredResults({ results, emptyMessage = "No results found." }: ScoredResultsProps) {
  if (results.length === 0) {
    return (
      <p className="empty" data-testid="empty-results">
        {emptyMessage}
      </p>
    );
  }
  return (
    <div className="scored-results" data-testid="scored-results">
      {results.map((result) => (
        <ProductCard key={result.product.id} product={result.product} score={result.score} />
      ))}
    </div>
  );
}
