import { expect, test } from "@playwright/test";

/**
 * Scenario 7 — Invalid request: the standardised error envelope flows from
 * FastAPI through the Vite proxy into the React error banner.
 */
test("the API answers an unknown product with the error envelope", async ({ request }) => {
  const response = await request.get("/api/products/999999999");
  expect(response.status()).toBe(404);

  const body = (await response.json()) as {
    error?: { code?: string; message?: string };
  };
  expect(body.error?.code).toBe("not_found");
  expect(body.error?.message).toContain("999999999");
});

test("the UI renders the envelope as a recoverable error banner", async ({ page }) => {
  await page.goto("/products/999999999");

  const banner = page.getByTestId("error-banner");
  await expect(banner).toBeVisible();
  await expect(page.getByTestId("error-code")).toContainText("not_found (404)");
  await expect(page.getByTestId("error-message")).toContainText("999999999");

  // The detail view offers an explicit recovery path back to the listing.
  await page.getByRole("link", { name: "← Back to products" }).click();
  await expect(page.getByTestId("products-page")).toBeVisible();
  await expect(banner).toHaveCount(0);
});

test("a malformed search request is rejected with validation_error", async ({ request }) => {
  const response = await request.post("/api/search/semantic", {
    data: { query: "" },
  });
  expect(response.status()).toBe(422);

  const body = (await response.json()) as {
    error?: { code?: string; message?: string };
  };
  expect(body.error?.code).toBe("validation_error");
  expect(body.error?.message).toBeTruthy();
});
