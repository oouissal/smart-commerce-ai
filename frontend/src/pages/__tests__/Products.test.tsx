/** Products listing and ProductDetail page tests. */

import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ProductDetail } from "../ProductDetail";
import { Products } from "../Products";
import { errorEnvelope, stubFetch, stubFetchRoutes } from "../../test/mockFetch";
import { renderWithRouter } from "../../test/renderWithRouter";

const PRODUCT = {
  id: 1,
  sku: "SKU-1",
  name: "Wireless Headphones",
  description: "Great sound for long trips.",
  category: "electronics",
  brand: "acme",
  price: 129.0,
  rating: 4.4,
  num_reviews: 30,
  weight_kg: 1,
  warranty_months: 12,
  image_path: null,
  created_at: "2026-01-01T00:00:00",
  updated_at: "2026-01-01T00:00:00",
};

const PAGE = {
  items: [PRODUCT, { ...PRODUCT, id: 2, name: "Running Shoes", category: "fashion" }],
  total: 2,
  page: 1,
  page_size: 12,
  pages: 1,
};

const RECS = {
  user_id: null,
  strategy: "cold_start",
  count: 1,
  results: [{ score: 0.5, product: { ...PRODUCT, id: 9, name: "Yoga Mat" } }],
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Products page", () => {
  it("lists products with a result count", async () => {
    stubFetch({ body: PAGE });
    renderWithRouter(<Products />);

    await waitFor(() => expect(screen.getByTestId("result-count")).toBeInTheDocument());
    expect(screen.getByTestId("result-count")).toHaveTextContent("2 products found");
    expect(screen.getAllByTestId("product-card")).toHaveLength(2);
  });

  it("filters by text and resets to page one", async () => {
    const mock = stubFetch({ body: PAGE });
    renderWithRouter(<Products />);
    await waitFor(() => expect(screen.getByTestId("result-count")).toBeInTheDocument());

    await userEvent.type(screen.getByRole("searchbox"), "shoes{Enter}");

    await waitFor(() =>
      expect(mock).toHaveBeenCalledWith(expect.stringContaining("search=shoes"), undefined),
    );
    expect(mock).toHaveBeenCalledWith(expect.stringContaining("page=1"), undefined);
  });

  it("filters by category", async () => {
    const mock = stubFetch({ body: PAGE });
    renderWithRouter(<Products />);
    await waitFor(() => expect(screen.getByTestId("result-count")).toBeInTheDocument());

    await userEvent.selectOptions(screen.getByLabelText("Category"), "fashion");
    await waitFor(() =>
      expect(mock).toHaveBeenCalledWith(expect.stringContaining("category=fashion"), undefined),
    );
  });

  it("shows an empty state when nothing matches", async () => {
    stubFetch({ body: { ...PAGE, items: [], total: 0, pages: 0 } });
    renderWithRouter(<Products />);

    await waitFor(() => expect(screen.getByTestId("empty-products")).toBeInTheDocument());
    expect(screen.getByTestId("empty-products")).toHaveTextContent(
      "No products match your filters.",
    );
  });

  it("renders API failures", async () => {
    stubFetch(errorEnvelope("validation_error", "page must be >= 1", 422));
    renderWithRouter(<Products />);

    await waitFor(() => expect(screen.getByTestId("error-banner")).toBeInTheDocument());
    expect(screen.getByTestId("error-message")).toHaveTextContent("page must be >= 1");
  });

  it("paginates when the API returns multiple pages", async () => {
    // Echo the requested page so the indicator actually advances.
    const mock = vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), "http://localhost");
      const page = Number(url.searchParams.get("page") ?? "1");
      return {
        ok: true,
        status: 200,
        json: async () => ({ ...PAGE, total: 30, pages: 3, page }),
      };
    });
    vi.stubGlobal("fetch", mock);
    renderWithRouter(<Products />);
    await waitFor(() => expect(screen.getByTestId("page-indicator")).toBeInTheDocument());

    await userEvent.click(screen.getByRole("button", { name: "Next page" }));
    await waitFor(() =>
      expect(mock).toHaveBeenCalledWith(expect.stringContaining("page=2"), undefined),
    );
    expect(screen.getByTestId("page-indicator")).toHaveTextContent("Page 2 of 3");
  });
});

describe("ProductDetail page", () => {
  it("renders product facts and recommendations", async () => {
    // ProductDetail fires both requests concurrently: route by URL.
    stubFetchRoutes({ "/api/recommendations": RECS, "/api/products": PRODUCT });
    renderWithRouter(<ProductDetail />, { route: "/products/1" });

    await waitFor(() => expect(screen.getByTestId("product-detail")).toBeInTheDocument());
    expect(screen.getByText("Wireless Headphones")).toBeInTheDocument();
    expect(screen.getByTestId("product-sku")).toHaveTextContent("SKU-1");
    expect(screen.getByTestId("product-price")).toHaveTextContent("$129.00");
    expect(screen.getByText("Great sound for long trips.")).toBeInTheDocument();

    const recommendations = screen.getByTestId("recommendations");
    expect(within(recommendations).getByText("Strategy: cold_start")).toBeInTheDocument();
    expect(within(recommendations).getByText("Yoga Mat")).toBeInTheDocument();
  });

  it("shows a friendly error for an unknown product id", async () => {
    stubFetch(errorEnvelope("not_found", "Product 999999 not found", 404));
    renderWithRouter(<ProductDetail />, { route: "/products/999999" });

    await waitFor(() => expect(screen.getByTestId("product-error")).toBeInTheDocument());
    expect(screen.getByTestId("error-message")).toHaveTextContent("Product 999999 not found");
    expect(screen.getByRole("link", { name: "← Back to products" })).toHaveAttribute(
      "href",
      "/products",
    );
  });
});
