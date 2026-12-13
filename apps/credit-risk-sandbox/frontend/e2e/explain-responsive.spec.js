import { test, expect } from "@playwright/test";

for (const width of [390, 768, 1440]) {
  test(`Playground profile and run remain usable at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: width === 1280 ? 720 : 900 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    const model = { registered_name: "credit-risk-long-model-family-name", version: "version-2026-12345678901234567890" };
    await page.route("**/api/**", async (route) => {
      const url = new URL(route.request().url());
      let json;
      if (url.pathname.endsWith("/models/")) json = { default: model, models: [{ model, snapshot_id: "snapshot-long-12345678901234567890", algorithm: "LightGBM" }] };
      else if (url.pathname.includes("/clients/features/")) json = { model, snapshot_id: "snapshot-long-12345678901234567890", application: { AMT_CREDIT: 100, AMT_INCOME_TOTAL: null, FLAG_OWN_CAR: "Y" }, override_fields: ["AMT_CREDIT", "FLAG_OWN_CAR"], categorical_options: { FLAG_OWN_CAR: ["Y", "N"] } };
      else if (url.pathname.endsWith("/experiments/")) json = { id: 1, sk_id_curr: 41, experiment_type: "single", created_at: "2026-01-01", results: [{ model, probability: 0.2, threshold: 0.4, snapshot_id: "snapshot-long-12345678901234567890", run_id: "run-1", feature_set_id: "features-1", overrides: {}, explanation: { base_value: 0.3, output_space: "log_odds", feature_names: ["LONG_FEATURE_NAME_REQUIRING_FULL_DISPLAY", "OTHER_FEATURE"], values: [100, 1], contributions: [-0.123456, 0.023456] } }] };
      else json = { presets: {}, clients: [] };
      await route.fulfill({ json });
    });
    await page.goto("/sandbox");
    if (width < 1024) await page.getByRole("button", { name: /Applicant profile/ }).click();
    const input = page.getByRole("spinbutton", { name: "Client ID" });
    await input.fill("41");
    await expect(page.getByText("Manual Override")).toBeVisible();
    await expect(page.getByRole("spinbutton", { name: "Annual Income" })).toHaveAttribute("placeholder", "No data");
    if (width < 1024) {
      await page.screenshot({ path: `/tmp/issue18-profile-${width}.png` });
      await page.getByRole("button", { name: "Close profile" }).focus();
      await page.keyboard.press("Shift+Tab");
      await expect(page.getByRole("dialog", { name: "Applicant profile" })).toContainText("Client ID");
      expect(await page.evaluate(() => document.querySelector('[role="dialog"]').contains(document.activeElement))).toBe(true);
      await page.keyboard.press("Escape");
      await expect(page.getByRole("button", { name: /Applicant profile/ })).toBeFocused();
    }
    if (width < 768) {
      await page.getByRole("button", { name: "Choose run versions" }).click();
      await expect(page.getByRole("dialog", { name: "Versions in this run" })).toBeVisible();
      await page.screenshot({ path: `/tmp/issue18-versions-${width}.png` });
      await page.getByRole("spinbutton", { name: "Experimental threshold" }).fill("2");
      await page.keyboard.press("Escape");
      await expect(page.getByRole("button", { name: "Choose run versions" })).toBeFocused();
      await expect(page.getByRole("button", { name: "Get Assessment" })).toBeDisabled();
      await expect(page.getByRole("alert")).toContainText("between 0 and 1");
      await page.getByRole("button", { name: "Choose run versions" }).click();
      await page.getByRole("spinbutton", { name: "Experimental threshold" }).fill("");
      await page.keyboard.press("Escape");
    }
    await page.getByRole("button", { name: "Get Assessment" }).click();
    await expect(page.getByRole("dialog", { name: "Assessment Result" })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("region", { name: "Overview" })).toContainText("20.0%");
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await page.evaluate(() => window.scrollTo(0, 0));
    if (width === 1440) {
      await page.evaluate(() => { document.body.style.zoom = "2"; });
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
      await page.screenshot({ path: "/tmp/issue18-playground-zoom-200.png", fullPage: true });
      await page.evaluate(() => { document.body.style.zoom = ""; window.scrollTo(0, 0); });
    }
    await page.getByRole("button", { name: "Explain", exact: true }).focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("button", { name: "Explain", exact: true })).toBeFocused();
    await page.getByRole("region", { name: "Risk Lens" }).scrollIntoViewIfNeeded();
    await expect(page.getByRole("region", { name: "Risk Lens" })).toContainText("-0.123456");
    await page.screenshot({ path: `/tmp/issue18-${width}.png` });
    if (width === 1440) {
      await page.evaluate(() => { document.body.style.zoom = "2"; });
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
      await page.getByRole("region", { name: "Risk Lens" }).screenshot({ path: "/tmp/issue18-explain-zoom.png" });
    }
  });
}
