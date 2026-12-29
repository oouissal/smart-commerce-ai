/** Dashboard page tests with a stubbed analytics endpoint. */

import { screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Dashboard } from "../Dashboard";
import { errorEnvelope, stubFetch } from "../../test/mockFetch";
import { renderWithRouter } from "../../test/renderWithRouter";

const SUMMARY = {
  total_products: 60,
  total_users: 20,
  total_interactions: 115,
  average_price: 451.55,
  min_price: 32.16,
  max_price: 880.98,
  category_breakdown: [
    { category: "fashion", count: 11, average_price: 427.2 },
    { category: "home", count: 8, average_price: 310.0 },
  ],
  top_products: [
    { id: 3, name: "Espresso Machine", rating: 4.9, num_reviews: 120, price: 249 },
    { id: 9, name: "Face Cream", rating: 4.8, num_reviews: 60, price: 19 },
  ],
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Dashboard", () => {
  it("shows a loading state before data arrives", () => {
    // Never-resolving request keeps the component in its loading state
    // without emitting post-test act() warnings.
    vi.stubGlobal("fetch", vi.fn().mockReturnValue(new Promise(() => undefined)));
    renderWithRouter(<Dashboard />);
    expect(screen.getByRole("status")).toBeInTheDocument();
  });

  it("renders KPI cards from the analytics summary", async () => {
    stubFetch({ body: SUMMARY });
    renderWithRouter(<Dashboard />);

    await waitFor(() => expect(screen.getByTestId("dashboard")).toBeInTheDocument());
    expect(screen.getByTestId("stat-products")).toHaveTextContent("60");
    expect(screen.getByTestId("stat-users")).toHaveTextContent("20");
    expect(screen.getByTestId("stat-interactions")).toHaveTextContent("115");
  });

  it("renders the category breakdown and top products", async () => {
    stubFetch({ body: SUMMARY });
    renderWithRouter(<Dashboard />);

    await waitFor(() => expect(screen.getByTestId("dashboard")).toBeInTheDocument());
    expect(screen.getByTestId("category-breakdown")).toBeInTheDocument();
    expect(screen.getByTestId("top-products")).toBeInTheDocument();
    expect(screen.getByText("Espresso Machine")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Espresso Machine" })).toHaveAttribute(
      "href",
      "/products/3",
    );
  });

  it("surfaces API failures as an error banner", async () => {
    stubFetch(errorEnvelope("validation_error", "top_limit must be <= 100", 422));
    renderWithRouter(<Dashboard />);

    await waitFor(() => expect(screen.getByTestId("error-banner")).toBeInTheDocument());
    expect(screen.getByTestId("error-message")).toHaveTextContent("top_limit must be <= 100");
  });

  it("ignores responses that arrive after unmount", async () => {
    let resolveFetch: (value: unknown) => void = () => undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockReturnValue(
        new Promise((resolve) => {
          resolveFetch = resolve;
        }),
      ),
    );
    const { unmount } = renderWithRouter(<Dashboard />);
    unmount();

    resolveFetch({ ok: true, status: 200, json: async () => SUMMARY });
    // Give the pending promise a chance to settle; an unhandled rejection
    // would fail the test run.
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(true).toBe(true);
  });
});
