import { expect, test } from "@playwright/test";

/**
 * Scenario 6 — Analytics: full breakdown from the live summary endpoint.
 */
test("analytics page renders the category breakdown and price table", async ({ page, request }) => {
  const summary = await request.get("/api/analytics/summary?top_limit=10");
  expect(summary.ok()).toBeTruthy();
  const body = (await summary.json()) as {
    category_breakdown: Array<{ category: string }>;
    min_price: number;
    max_price: number;
  };

  await page.goto("/analytics");

  await expect(page.getByTestId("analytics")).toBeVisible();

  // Every category returned by the API appears in the chart.
  const rows = page.getByTestId("category-breakdown").locator("li");
  await expect(rows).toHaveCount(body.category_breakdown.length);
  for (const entry of body.category_breakdown) {
    await expect(page.getByTestId("category-breakdown")).toContainText(entry.category);
  }

  // Price statistics match the API values exactly.
  await expect(page.getByTestId("price-table")).toContainText(`$${body.min_price.toFixed(2)}`);
  await expect(page.getByTestId("price-table")).toContainText(`$${body.max_price.toFixed(2)}`);

  await expect(page.getByTestId("analytics-top-products")).toBeVisible();
});
