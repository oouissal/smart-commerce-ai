/** Unit tests for the API client: envelope parsing and error normalisation. */

import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api } from "./client";
import { errorEnvelope, stubFetch, stubNetworkFailure } from "../test/mockFetch";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("api client", () => {
  it("returns parsed JSON on success", async () => {
    stubFetch({ body: { status: "ok", version: "0.1.0" } });
    const health = await api.health();
    expect(health.status).toBe("ok");
    expect(fetch).toHaveBeenCalledWith("/api/health", undefined);
  });

  it("turns the error envelope into ApiError with code and status", async () => {
    stubFetch(errorEnvelope("not_found", "Product 42 not found", 404));
    const error = await api.product(42).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    const apiError = error as ApiError;
    expect(apiError.message).toBe("Product 42 not found");
    expect(apiError.code).toBe("not_found");
    expect(apiError.status).toBe(404);
  });

  it("falls back to a generic message for non-JSON error bodies", async () => {
    const mock = vi.fn().mockResolvedValue({
      ok: false,
      status: 502,
      json: async () => {
        throw new Error("not json");
      },
    });
    vi.stubGlobal("fetch", mock);

    const error = (await api.health().catch((e: unknown) => e)) as ApiError;
    expect(error).toBeInstanceOf(ApiError);
    expect(error.message).toContain("502");
    expect(error.code).toBe("unknown_error");
  });

  it("wraps network failures with a friendly message", async () => {
    stubNetworkFailure();
    const error = (await api.analytics().catch((e: unknown) => e)) as ApiError;
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(0);
    expect(error.code).toBe("network_error");
    expect(error.message).toContain("Network error");
  });

  it("sends JSON bodies for search with the right content type", async () => {
    stubFetch({ body: { query: "x", results: [], count: 0 } });
    await api.semanticSearch("wireless", 5);
    const [url, init] = (fetch as ReturnType<typeof vi.fn>).mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/search/semantic");
    expect(init.method).toBe("POST");
    expect(init.body).toBe(JSON.stringify({ query: "wireless", limit: 5 }));
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });

  it("sends FormData for visual search without a JSON content type", async () => {
    stubFetch({ body: { query: "", results: [], count: 0 } });
    const file = new File(["png"], "query.png", { type: "image/png" });
    await api.visualSearch(file, 3);
    const [, init] = (fetch as ReturnType<typeof vi.fn>).mock.calls[0] as [string, RequestInit];
    expect(init.body).toBeInstanceOf(FormData);
    expect(init.headers).toBeUndefined();
  });

  it("serialises query params for product listings", async () => {
    stubFetch({ body: { items: [], total: 0, page: 1, page_size: 12, pages: 0 } });
    await api.products({ page: 2, category: "home" });
    expect(fetch).toHaveBeenCalledWith("/api/products?page=2&category=home", undefined);
  });

  it("keeps error details when the envelope carries them", async () => {
    stubFetch({
      body: {
        error: {
          code: "validation_error",
          message: "Invalid input",
          details: { errors: [{ loc: ["query"] }] },
        },
      },
      ok: false,
      status: 422,
    });
    const error = (await api.semanticSearch("").catch((e: unknown) => e)) as ApiError;
    expect(error.details).toEqual({ errors: [{ loc: ["query"] }] });
  });
});
