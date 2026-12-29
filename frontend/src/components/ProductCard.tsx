/** Product summary card used in listings, search and recommendation grids. */

import { Link } from "react-router-dom";
import type { Product } from "../types";

interface ProductCardProps {
  product: Product;
  score?: number;
}

function formatPrice(price: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
  }).format(price);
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
      <p className="product-price">{formatPrice(product.price)}</p>
      <p className="product-rating" aria-label={`Rated ${product.rating} out of 5`}>
        ★ {product.rating.toFixed(1)}{" "}
        <span className="reviews">({product.num_reviews} reviews)</span>
      </p>
      {score !== undefined && (
        <p className="product-score" data-testid="product-score">
          Match score: {score.toFixed(3)}
        </p>
      )}
    </article>
  );
}
