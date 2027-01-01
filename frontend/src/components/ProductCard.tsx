/** Product summary card used in listings, search and recommendation grids. */

import { Link } from "react-router-dom";
import { formatMoney } from "../lib/format";
import type { Product } from "../types";

interface ProductCardProps {
  product: Product;
  score?: number;
}

/**
 * Human-readable band for the cosine similarity the API returned.
 * Pure presentation: it buckets the real score, it never invents one.
 */
function scoreBand(score: number): string {
  if (score >= 0.9) return "Very close";
  if (score >= 0.75) return "Close";
  if (score >= 0.55) return "Related";
  if (score >= 0.35) return "Loose";
  return "Weak";
}

export function ProductCard({ product, score }: ProductCardProps) {
  return (
    <article className="product-card" data-testid="product-card">
      <Link to={`/products/${product.id}`} className="product-card-title">
        <h3>{product.name}</h3>
      </Link>
      <p className="product-meta">
        <span className="category-tag">{product.category}</span>
        <span className="brand">{product.brand}</span>
      </p>
      <p className="product-price">{formatMoney(product.price)}</p>
      <p className="product-rating" aria-label={`Rated ${product.rating} out of 5`}>
        ★ {product.rating.toFixed(1)}{" "}
        <span className="reviews">({product.num_reviews} reviews)</span>
      </p>
      {score !== undefined && (
        <p className="product-score" data-testid="product-score">
          <span className="score-head">
            <span>Match score: {score.toFixed(3)}</span>
            <span
              className="score-band"
              title={`Cosine similarity ${score.toFixed(4)}, banded for readability`}
            >
              {scoreBand(score)}
            </span>
          </span>
          <span className="score-track" title={`similarity ${score.toFixed(4)}`}>
            <span
              className="score-fill"
              style={{ width: `${Math.min(100, Math.max(0, score * 100)).toFixed(2)}%` }}
            />
          </span>
        </p>
      )}
    </article>
  );
}
