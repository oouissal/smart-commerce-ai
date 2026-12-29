/** Search and ImageSearch page tests with stubbed endpoints. */

import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ImageSearch } from "../ImageSearch";
import { Search } from "../Search";
import { errorEnvelope, stubFetch } from "../../test/mockFetch";
import { renderWithRouter } from "../../test/renderWithRouter";

const SEARCH_RESPONSE = {
  query: "wireless",
  count: 2,
  results: [
    {
      score: 0.91,
      product: {
        id: 1,
        sku: "S-1",
        name: "Wireless Headphones",
        description: "",
        category: "electronics",
        brand: "acme",
        price: 129,
        rating: 4.4,
        num_reviews: 30,
        weight_kg: 1,
        warranty_months: 12,
        image_path: null,
        created_at: "2026-01-01T00:00:00",
        updated_at: "2026-01-01T00:00:00",
      },
    },
    {
      score: 0.44,
      product: {
        id: 2,
        sku: "S-2",
        name: "Wireless Mouse",
        description: "",
        category: "electronics",
        brand: "voltix",
        price: 39,
        rating: 4.1,
        num_reviews: 12,
        weight_kg: 0.2,
        warranty_months: 6,
        image_path: null,
        created_at: "2026-01-01T00:00:00",
        updated_at: "2026-01-01T00:00:00",
      },
    },
  ],
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Search page", () => {
  it("performs a semantic search and renders scored results", async () => {
    const mock = stubFetch({ body: SEARCH_RESPONSE });
    renderWithRouter(<Search />);

    const input = screen.getByRole("searchbox", { name: "Search query" });
    await userEvent.type(input, "wireless");
    await userEvent.click(screen.getByRole("button", { name: "Search" }));

    await waitFor(() => expect(screen.getByTestId("search-count")).toBeInTheDocument());
    expect(screen.getByTestId("search-count")).toHaveTextContent("2 results for “wireless”");
    expect(screen.getAllByTestId("product-card")).toHaveLength(2);
    expect(mock).toHaveBeenCalledWith(
      "/api/search/semantic",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("renders the backend error when the query is rejected", async () => {
    stubFetch(errorEnvelope("validation_error", "query must be at most 500 chars", 422));
    renderWithRouter(<Search />);

    await userEvent.type(screen.getByRole("searchbox"), "x");
    await userEvent.click(screen.getByRole("button", { name: "Search" }));

    await waitFor(() => expect(screen.getByTestId("error-banner")).toBeInTheDocument());
    expect(screen.getByTestId("error-message")).toHaveTextContent(
      "query must be at most 500 chars",
    );
    expect(screen.queryByTestId("search-count")).not.toBeInTheDocument();
  });

  it("does not submit an empty query", async () => {
    const mock = stubFetch({ body: SEARCH_RESPONSE });
    renderWithRouter(<Search />);
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(mock).not.toHaveBeenCalled();
  });

  it("clears a previous error when a new search succeeds", async () => {
    stubFetch(errorEnvelope("validation_error", "bad query", 422));
    renderWithRouter(<Search />);
    await userEvent.type(screen.getByRole("searchbox"), "a");
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    await waitFor(() => expect(screen.getByTestId("error-banner")).toBeInTheDocument());

    stubFetch({ body: SEARCH_RESPONSE });
    const input = screen.getByRole("searchbox");
    await userEvent.clear(input);
    await userEvent.type(input, "wireless");
    await userEvent.click(screen.getByRole("button", { name: "Search" }));

    await waitFor(() => expect(screen.getByTestId("search-count")).toBeInTheDocument());
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
  });
});

describe("ImageSearch page", () => {
  it("uploads an image and renders visual matches", async () => {
    stubFetch({ body: SEARCH_RESPONSE });
    renderWithRouter(<ImageSearch />);

    const file = new File(["png"], "chair.png", { type: "image/png" });
    await userEvent.upload(screen.getByLabelText("Upload image for visual search"), file);

    await waitFor(() => expect(screen.getByTestId("visual-count")).toBeInTheDocument());
    expect(screen.getByTestId("visual-count")).toHaveTextContent("2 similar products");
    expect(screen.getAllByTestId("product-card")).toHaveLength(2);
  });

  it("renders client-side upload validation errors", async () => {
    const mock = stubFetch({ body: SEARCH_RESPONSE });
    renderWithRouter(<ImageSearch />);

    const exe = new File(["MZ"], "evil.exe", { type: "application/x-msdownload" });
    await userEvent.upload(screen.getByLabelText("Upload image for visual search"), exe, {
      applyAccept: false,
    });

    expect(screen.getByTestId("upload-error")).toBeInTheDocument();
    expect(mock).not.toHaveBeenCalled();
  });

  it("surfaces backend failures for a rejected image", async () => {
    stubFetch(errorEnvelope("invalid_image", "File exceeds the 5 MB limit.", 413));
    renderWithRouter(<ImageSearch />);

    const file = new File(["png"], "big.png", { type: "image/png" });
    await userEvent.upload(screen.getByLabelText("Upload image for visual search"), file);

    await waitFor(() => expect(screen.getByTestId("error-banner")).toBeInTheDocument());
    expect(screen.getByTestId("error-message")).toHaveTextContent("File exceeds the 5 MB limit.");
    expect(screen.getByTestId("error-code")).toHaveTextContent("invalid_image (413)");
  });
});
