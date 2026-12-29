/** Helpers for stubbing `fetch` in unit tests. */

import { vi } from "vitest";

export interface StubResponse {
  body?: unknown;
  ok?: boolean;
  status?: number;
}

/** Stub a single JSON response. */
export function stubFetch(response: StubResponse) {
  const mock = vi.fn().mockResolvedValue({
    ok: response.ok ?? true,
    status: response.status ?? 200,
    json: async () => response.body,
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

/** Stub a network-level failure (fetch rejects). */
export function stubNetworkFailure() {
  const mock = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
  vi.stubGlobal("fetch", mock);
  return mock;
}

/** Standard backend error envelope. */
export function errorEnvelope(code: string, message: string, status: number) {
  return { body: { error: { code, message } }, ok: false, status };
}

/**
 * Route stubs by URL substring so concurrent requests (e.g. Promise.all)
 * each receive the right body. Falls back to a 404 envelope for unknown URLs.
 */
export function stubFetchRoutes(routes: Record<string, unknown>) {
  const mock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const key = Object.keys(routes).find((match) => url.includes(match));
    if (key === undefined) {
      return {
        ok: false,
        status: 404,
        json: async () => ({
          error: { code: "not_found", message: `No stub registered for ${url}` },
        }),
      };
    }
    return { ok: true, status: 200, json: async () => routes[key] };
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}
