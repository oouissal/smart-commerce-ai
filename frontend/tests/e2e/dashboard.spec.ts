import { expect, test } from "@playwright/test";

/**
 * Scenario 1 — Dashboard: KPI overview driven by the real analytics endpoint.
 */
test("dashboard shows KPIs that match the live API", async ({ page, request }) => {
  const summary = await request.get("/api/analytics/summary?top_limit=5");
  expect(summary.ok()).toBeTruthy();
  const body = (await summary.json()) as { total_products: number };

  await page.goto("/");

  await expect(page.getByTestId("dashboard")).toBeVisible();
  await expect(page.getByTestId("stat-products")).toHaveText(String(body.total_products));
  await expect(page.getByTestId("stat-users")).toBeVisible();
  await expect(page.getByTestId("stat-interactions")).toBeVisible();

  // Category bars and top products come from the same live response.
  await expect(page.getByTestId("category-breakdown")).toBeVisible();
  await expect(page.getByTestId("top-products").locator("li").first()).toBeVisible();

  // The app shell renders the branded navigation.
  await expect(page.getByText("Smart Commerce AI").first()).toBeVisible();
});
