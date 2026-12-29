import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const FIXTURE = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures", "query.png");

/**
 * Scenario 3 — Image upload: visual search with a real PNG through the
 * multipart endpoint (no mocking anywhere in E2E).
 */
test("uploading an image returns visually similar products", async ({ page }) => {
  await page.goto("/search/image");

  await page.getByLabel("Upload image for visual search").setInputFiles(FIXTURE);

  await expect(page.getByTestId("visual-count")).toContainText("similar product");
  const cards = page.getByTestId("product-card");
  await expect(cards.first()).toBeVisible();
  expect(await cards.count()).toBeGreaterThan(0);

  // Scores are real cosine similarities rendered from the API response.
  await expect(cards.first().getByTestId("product-score")).toContainText("Match score:");
});

test("uploading a non-image file is rejected client-side", async ({ page }) => {
  await page.goto("/search/image");

  await page.getByLabel("Upload image for visual search").setInputFiles({
    name: "malware.exe",
    mimeType: "application/x-msdownload",
    buffer: Buffer.from("MZ"),
  });

  await expect(page.getByTestId("upload-error")).toContainText(
    "Only PNG, JPEG or WebP images are allowed.",
  );
});
