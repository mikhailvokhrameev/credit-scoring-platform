import { test, expect } from "@playwright/test";

for (const width of [390, 768, 1440]) {
  test(`saved experiment stays readable at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    const model = { registered_name: "credit-risk-long-model-family-name", version: "version-2026-12345678901234567890" };
    const row = { model, probability: 0.2, risk_label: "Low", threshold: 0.4, snapshot_id: "snapshot-long-12345678901234567890", run_id: "run-long-12345678901234567890", feature_set_id: "features-1", overrides: { AMT_CREDIT: 250 }, explanation: null };
    await page.route("**/api/**", async (route) => {
      const path = new URL(route.request().url()).pathname;
      const json = path.endsWith("/models/") ? { default: model, models: [{ model, snapshot_id: row.snapshot_id }] } : path.endsWith("/experiments/") ? [{ id: 1, sk_id_curr: 41, experiment_type: "single", created_at: "2026-01-01", results: [row] }] : { presets: {}, clients: [] };
      await route.fulfill({ json });
    });
    await page.goto("/sandbox");
    await page.getByRole("button", { name: "Experiments Log" }).click();
    await page.getByRole("button", { name: "Open result" }).click();
    const dialog = page.getByRole("dialog", { name: "Assessment Result" });
    await expect(dialog).toContainText(row.snapshot_id);
    await expect(dialog).toContainText("AMT_CREDIT");
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await page.screenshot({ path: testInfo.outputPath(`history-${width}.png`) });
    if (width === 1440) {
      await page.evaluate(() => { document.body.style.zoom = "2"; });
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
      await page.screenshot({ path: testInfo.outputPath("history-zoom.png") });
    }
    await page.keyboard.press("Escape");
    await expect(page.getByRole("button", { name: "Open result" })).toBeFocused();
  });
}
