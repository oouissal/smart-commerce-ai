import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { Pagination } from "../Pagination";
import { ScoredResults } from "../ScoredResults";
import { ProductCard } from "../ProductCard";
import type { Product, ScoredProduct } from "../../types";

const PRODUCT: Product = {
  id: 1,
  sku: "SKU-1",
  name: "Yoga Mat",
  description: "Soft grip",
  category: "sports",
  brand: "terra",
  price: 29,
  rating: 4.5,
  num_reviews: 8,
  weight_kg: 1.2,
  warranty_months: 0,
  image_path: null,
  created_at: "2026-01-01T00:00:00",
  updated_at: "2026-01-01T00:00:00",
};

describe("Pagination", () => {
  it("renders nothing for a single page", () => {
    const { container } = render(<Pagination page={1} pages={1} onChange={vi.fn()} />);
    expect(container.firstChild).toBeNull();
  });

  it("disables prev on the first page and next on the last", () => {
    render(<Pagination page={1} pages={3} onChange={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Previous page" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Next page" })).toBeEnabled();
    expect(screen.getByTestId("page-indicator")).toHaveTextContent("Page 1 of 3");
  });

  it("emits the adjacent page number", async () => {
    const onChange = vi.fn();
    render(<Pagination page={2} pages={5} onChange={onChange} />);
    await userEvent.click(screen.getByRole("button", { name: "Next page" }));
    await userEvent.click(screen.getByRole("button", { name: "Previous page" }));
    expect(onChange).toHaveBeenCalledWith(3);
    expect(onChange).toHaveBeenCalledWith(1);
  });

  it("disables next on the last page", () => {
    render(<Pagination page={3} pages={3} onChange={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Next page" })).toBeDisabled();
  });
});

describe("ScoredResults", () => {
  const results: ScoredProduct[] = [
    { product: PRODUCT, score: 0.91 },
    { product: { ...PRODUCT, id: 2, name: "Running Shoes" }, score: 0.42 },
  ];

  it("renders a card per result with scores", () => {
    render(
      <MemoryRouter>
        <ScoredResults results={results} />
      </MemoryRouter>,
    );
    expect(screen.getAllByTestId("product-card")).toHaveLength(2);
    expect(screen.getAllByTestId("product-score")[0]).toHaveTextContent("0.910");
  });

  it("shows an empty state when there are no results", () => {
    render(<ScoredResults results={[]} emptyMessage="Nothing matched." />);
    expect(screen.getByTestId("empty-results")).toHaveTextContent("Nothing matched.");
    expect(screen.queryByTestId("product-card")).not.toBeInTheDocument();
  });

  it("uses the default empty message", () => {
    render(<ScoredResults results={[]} />);
    expect(screen.getByTestId("empty-results")).toHaveTextContent("No results found.");
  });
});

describe("ProductCard export sanity", () => {
  it("is a function component", () => {
    expect(typeof ProductCard).toBe("function");
  });
});
