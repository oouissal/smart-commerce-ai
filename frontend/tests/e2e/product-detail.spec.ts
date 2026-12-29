import { expect, test } from "@playwright/test";

/**
 * Scenario 4 — Product detail: real product data + cold-start recommendations.
 */
test("product page shows facts and live recommendations", async ({ page }) => {
  await page.goto("/products");

  // Open the first product from the live listing.
  const firstCard = page.getByTestId("product-card").first();
  const name = await firstCard.locator("h3").textContent();
  await firstCard.locator("h3").click();

  await expect(page.getByTestId("product-detail")).toBeVisible();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(name ?? "");

  // Facts come straight from the database row.
  await expect(page.getByTestId("product-sku")).toHaveText(/^SKU-\d{4}$/);
  await expect(page.getByTestId("product-price")).toContainText("$");

  // Cold-start recommendations for an anonymous visitor.
  const recommendations = page.getByTestId("recommendations");
  await expect(recommendations).toBeVisible();
  await expect(recommendations).toContainText("Strategy: cold_start");
  await expect(recommendations.getByTestId("product-score").first()).toContainText("Match score:");
});

test("unknown product id renders the backend error envelope", async ({ page }) => {
  await page.goto("/products/999999999");

  await expect(page.getByTestId("product-error")).toBeVisible();
  await expect(page.getByTestId("error-code")).toContainText("not_found");
  await expect(page.getByTestId("error-message")).toContainText("not found");
});
