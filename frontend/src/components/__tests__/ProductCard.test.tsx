import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { ProductCard } from "../ProductCard";
import type { Product } from "../../types";

const PRODUCT: Product = {
  id: 7,
  sku: "SKU-7",
  name: "Wireless Headphones",
  description: "Great sound",
  category: "electronics",
  brand: "acme",
  price: 129.5,
  rating: 4.3,
  num_reviews: 42,
  weight_kg: 0.8,
  warranty_months: 12,
  image_path: null,
  created_at: "2026-01-01T00:00:00",
  updated_at: "2026-01-01T00:00:00",
};

function renderCard(score?: number) {
  return render(
    <MemoryRouter>
      <ProductCard product={PRODUCT} {...(score !== undefined ? { score } : {})} />
    </MemoryRouter>,
  );
}

describe("ProductCard", () => {
  it("renders name, category, brand and price", () => {
    renderCard();
    expect(screen.getByText("Wireless Headphones")).toBeInTheDocument();
    expect(screen.getByText("electronics")).toBeInTheDocument();
    expect(screen.getByText("acme")).toBeInTheDocument();
    expect(screen.getByText("$129.50")).toBeInTheDocument();
  });

  it("renders rating with review count", () => {
    renderCard();
    expect(screen.getByLabelText("Rated 4.3 out of 5")).toHaveTextContent("4.3");
    expect(screen.getByText("(42 reviews)")).toBeInTheDocument();
  });

  it("links to the product detail page", () => {
    renderCard();
    const link = screen.getByRole("link", { name: "Wireless Headphones" });
    expect(link).toHaveAttribute("href", "/products/7");
  });

  it("shows the match score only when provided", () => {
    const { rerender } = renderCard();
    expect(screen.queryByTestId("product-score")).not.toBeInTheDocument();

    rerender(
      <MemoryRouter>
        <ProductCard product={PRODUCT} score={0.875} />
      </MemoryRouter>,
    );
    expect(screen.getByTestId("product-score")).toHaveTextContent("0.875");
  });
});
