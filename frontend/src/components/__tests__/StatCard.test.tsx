import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CategoryBreakdown } from "../CategoryBreakdown";
import { LoadingSpinner } from "../LoadingSpinner";
import { StatCard } from "../StatCard";
import type { CategoryBreakdownRow } from "../../types";

describe("StatCard", () => {
  it("renders label, value and hint", () => {
    render(<StatCard label="Products" value={60} hint="seeded" />);
    expect(screen.getByText("Products")).toBeInTheDocument();
    expect(screen.getByTestId("stat-products")).toHaveTextContent("60");
    expect(screen.getByText("seeded")).toBeInTheDocument();
  });

  it("omits the hint when not provided", () => {
    render(<StatCard label="Users" value={20} />);
    expect(screen.queryByText("seeded")).not.toBeInTheDocument();
  });
});

describe("CategoryBreakdown", () => {
  const rows: CategoryBreakdownRow[] = [
    { category: "books", count: 10, average_price: 12.5 },
    { category: "toys", count: 5, average_price: 30 },
  ];

  it("renders one row per category with counts", () => {
    render(<CategoryBreakdown rows={rows} />);
    const list = screen.getByTestId("category-breakdown");
    expect(list).toBeInTheDocument();
    expect(screen.getByText("books")).toBeInTheDocument();
    expect(screen.getByText("10 · $12.50")).toBeInTheDocument();
    expect(screen.getByText("5 · $30.00")).toBeInTheDocument();
  });

  it("scales bars relative to the largest category", () => {
    render(<CategoryBreakdown rows={rows} />);
    const fills = screen.getAllByTestId("breakdown-fill");
    expect(fills[0]).toHaveStyle({ width: "100%" });
    expect(fills[1]).toHaveStyle({ width: "50%" });
  });

  it("shows an empty state for no data", () => {
    render(<CategoryBreakdown rows={[]} />);
    expect(screen.getByText("No category data yet.")).toBeInTheDocument();
  });
});

describe("LoadingSpinner", () => {
  it("exposes an accessible status label", () => {
    render(<LoadingSpinner label="Loading products…" />);
    expect(screen.getByRole("status")).toHaveTextContent("Loading products…");
  });

  it("uses a default label", () => {
    render(<LoadingSpinner />);
    expect(screen.getByRole("status")).toHaveTextContent("Loading…");
  });
});
