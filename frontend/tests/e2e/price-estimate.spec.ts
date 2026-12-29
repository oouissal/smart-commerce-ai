import { expect, test } from "@playwright/test";

/**
 * Scenario 5 — Price estimate: real gradient-boosting model behind the API.
 */
test("price form returns a prediction from the trained model", async ({ page }) => {
  await page.goto("/price");

  await expect(page.getByTestId("price-form")).toBeVisible();
  await page.getByRole("button", { name: "Estimate price" }).click();

  const result = page.getByTestId("price-result");
  await expect(result).toBeVisible();
  await expect(result).toContainText("USD");
  await expect(result).toContainText(/USD\s+\d+\.\d{2}/);
  // The response identifies the exact model version that produced the number.
  await expect(result).toContainText("model: price-gbr-v1");
});

test("price form blocks invalid input before hitting the API", async ({ page }) => {
  await page.goto("/price");

  await page.getByLabel("Rating (0–5)").fill("9");
  await page.getByRole("button", { name: "Estimate price" }).click();

  await expect(page.getByTestId("form-validation-error")).toContainText(
    "Rating must be between 0 and 5.",
  );
  await expect(page.getByTestId("price-result")).toHaveCount(0);
});
