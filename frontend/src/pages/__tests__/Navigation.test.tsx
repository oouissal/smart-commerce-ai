/** Analytics page, Price page, NotFound and App-level navigation tests. */

import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../../App";
import { Analytics } from "../Analytics";
import { NotFound } from "../NotFound";
import { Price } from "../Price";
import { errorEnvelope, stubFetch, stubFetchRoutes } from "../../test/mockFetch";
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
    { category: "books", count: 6, average_price: 21.4 },
  ],
  top_products: [{ id: 3, name: "Espresso Machine", rating: 4.9, num_reviews: 120, price: 249 }],
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Analytics page", () => {
  it("renders the breakdown, price table and top products", async () => {
    stubFetch({ body: SUMMARY });
    renderWithRouter(<Analytics />);

    await waitFor(() => expect(screen.getByTestId("analytics")).toBeInTheDocument());
    expect(screen.getByTestId("category-breakdown")).toBeInTheDocument();
    expect(screen.getByTestId("price-table")).toBeInTheDocument();
    expect(screen.getByText("$32.16")).toBeInTheDocument();
    expect(screen.getByText("$451.55")).toBeInTheDocument();
    expect(screen.getByText("$880.98")).toBeInTheDocument();
    expect(screen.getByTestId("analytics-top-products")).toBeInTheDocument();
    expect(screen.getByText("Espresso Machine — ★ 4.9 (120 reviews)")).toBeInTheDocument();
  });

  it("shows the category count KPI", async () => {
    stubFetch({ body: SUMMARY });
    renderWithRouter(<Analytics />);
    await waitFor(() => expect(screen.getByTestId("analytics")).toBeInTheDocument());
    expect(screen.getByTestId("stat-categories")).toHaveTextContent("2");
  });

  it("renders API failures", async () => {
    stubFetch(errorEnvelope("validation_error", "bad top_limit", 422));
    renderWithRouter(<Analytics />);
    await waitFor(() => expect(screen.getByTestId("error-banner")).toBeInTheDocument());
  });
});

describe("Price page", () => {
  it("renders the form and submits a prediction", async () => {
    stubFetch({
      body: { predicted_price: 210.55, currency: "USD", model_version: "price-gbr-v1" },
    });
    renderWithRouter(<Price />);

    expect(screen.getByTestId("price-page")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));

    await waitFor(() => expect(screen.getByTestId("price-result")).toBeInTheDocument());
    expect(screen.getByTestId("price-result")).toHaveTextContent("USD 210.55");
  });
});

describe("NotFound page", () => {
  it("renders a helpful message and a link home", () => {
    renderWithRouter(<NotFound />);
    expect(screen.getByTestId("not-found")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "← Back to dashboard" })).toHaveAttribute("href", "/");
  });
});

describe("App navigation", () => {
  it("renders the dashboard for the root route", async () => {
    stubFetch({ body: SUMMARY });
    renderWithRouter(<App />, { route: "/" });
    await waitFor(() => expect(screen.getByTestId("dashboard")).toBeInTheDocument());
    expect(screen.getByText("Smart Commerce AI")).toBeInTheDocument();
  });

  it("navigates between routes via the nav bar", async () => {
    stubFetchRoutes({
      "/api/analytics": SUMMARY,
      "/api/products": { items: [], total: 0, page: 1, page_size: 12, pages: 0 },
    });
    renderWithRouter(<App />, { route: "/" });
    await waitFor(() => expect(screen.getByTestId("dashboard")).toBeInTheDocument());

    await userEvent.click(screen.getByRole("link", { name: "Products" }));
    await waitFor(() => expect(screen.getByTestId("products-page")).toBeInTheDocument());

    await userEvent.click(screen.getByRole("link", { name: "Text search" }));
    expect(screen.getByTestId("search-page")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("link", { name: "Visual search" }));
    expect(screen.getByTestId("image-search-page")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("link", { name: "Price estimate" }));
    expect(screen.getByTestId("price-page")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("link", { name: "Analytics" }));
    await waitFor(() => expect(screen.getByTestId("analytics")).toBeInTheDocument());
  });

  it("shows the NotFound page for unknown routes", async () => {
    renderWithRouter(<App />, { route: "/definitely-not-a-route" });
    expect(screen.getByTestId("not-found")).toBeInTheDocument();
  });
});
