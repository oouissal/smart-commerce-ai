import { expect, test } from "@playwright/test";

/**
 * Scenario 2 — Text search: semantic search against the real TF-IDF endpoint.
 */
test("text search returns relevant products for a real query", async ({ page }) => {
  await page.goto("/search");

  const input = page.getByRole("searchbox", { name: "Search query" });
  await input.fill("headphones");
  await page.getByRole("button", { name: "Search" }).click();

  // The seeded catalogue contains several "Headphones N" products.
  await expect(page.getByTestId("search-count")).toContainText("result");
  const cards = page.getByTestId("product-card");
  await expect(cards.first()).toBeVisible();
  expect(await cards.count()).toBeGreaterThan(0);

  // At least the top hit is genuinely about headphones, not noise.
  const firstCardName = await cards.first().locator("h3").textContent();
  expect(firstCardName?.toLowerCase()).toContain("headphones");
});

test("text search renders zero results without crashing for unmatched terms", async ({ page }) => {
  await page.goto("/search");
  await page.getByRole("searchbox", { name: "Search query" }).fill("zzqxterm");
  await page.getByRole("button", { name: "Search" }).click();

  await expect(page.getByTestId("search-count")).toContainText("0 results");
  await expect(page.getByTestId("empty-results")).toBeVisible();
});
