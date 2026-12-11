import { test, expect } from "@playwright/test";
test("guest → client → what-if → prediction → comparison → shared history", async ({
  page,
}, testInfo) => {
  let submitted = [];
  const a = { registered_name: "credit-lgbm", version: "17" },
    b = { registered_name: "credit-logreg", version: "3" };
  const catalog = {
    release_id: "release-1",
    default: a,
    models: [a, b].map((model) => ({
      model,
      algorithm: "LightGBM",
      status_at_release: "included",
      trained_at: null,
      snapshot_id: "snapshot-1",
      feature_set_id: "features-1",
      metrics: { final_oof_roc_auc: 0.78, holdout_roc_auc: 0.76 },
    })),
  };
  const experiments = [];
  const app = {
    AMT_CREDIT: 100,
    AMT_INCOME_TOTAL: 200,
    AMT_ANNUITY: 10,
    AMT_GOODS_PRICE: 90,
    DAYS_BIRTH: -14600,
    DAYS_EMPLOYED: -3650,
    CNT_FAM_MEMBERS: 2,
    EXT_SOURCE_1: 0.5,
    EXT_SOURCE_2: 0.4,
    EXT_SOURCE_3: 0.6,
    FLAG_OWN_CAR: "Y",
    FLAG_OWN_REALTY: "N",
    NAME_FAMILY_STATUS: "Married",
    NAME_EDUCATION_TYPE: "Higher education",
    NAME_INCOME_TYPE: "Working",
  };
  const response = (model, payload) => ({
    model,
    probability: 0.2,
    threshold: 0.4,
    risk_label: "Low",
    snapshot_id: payload.snapshot_id,
    run_id: "saved-run",
    feature_set_id: "features-1",
    preprocessing_id: "prep-1",
    latency_ms: 3,
    overrides: payload.overrides,
    explanation: {
      base_value: 0.3,
      output_space: "probability",
      feature_names: ["AMT_CREDIT"],
      values: [100],
      contributions: [-0.1],
    },
  });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    let body;
    let status = 200;
    if (path.endsWith("/models/")) body = catalog;
    else if (path.includes("/clients/features/"))
      body = {
        client_id: 41,
        model: {
          registered_name: new URL(route.request().url()).searchParams.get(
            "registered_name",
          ),
          version: new URL(route.request().url()).searchParams.get("version"),
        },
        snapshot_id: "snapshot-1",
        application: app,
        override_fields: Object.keys(app),
        categorical_options: {
          FLAG_OWN_CAR: ["Y", "N"],
          FLAG_OWN_REALTY: ["Y", "N"],
          NAME_FAMILY_STATUS: ["Married", "Single / not married"],
          NAME_EDUCATION_TYPE: ["Higher education"],
          NAME_INCOME_TYPE: ["Working"],
        },
      };
    else if (path.endsWith("/clients/presets/"))
      body = { snapshot_id: "snapshot-1", presets: { first: 41 } };
    else if (path.endsWith("/clients/search/"))
      body = { snapshot_id: "snapshot-1", clients: [{ client_id: 41 }] };
    else if (route.request().method() === "POST") {
      const payload = route.request().postDataJSON();
      submitted.push(payload);
      body = {
        id: experiments.length + 1,
        sk_id_curr: 41,
        created_at: "2026-01-01",
        experiment_type: path.endsWith("/compare/") ? "compare" : "single",
        results: payload.model_a
          ? [
              response(payload.model_a, payload),
              response(payload.model_b, payload),
            ]
          : [response(payload.model, payload)],
      };
      experiments.unshift(body);
    } else if (route.request().method() === "DELETE") {
      const id = Number(path.split("/").filter(Boolean).at(-1));
      const index = experiments.findIndex((experiment) => experiment.id === id);
      if (index >= 0) experiments.splice(index, 1);
      body = {};
    } else if (path.endsWith("/experiments/")) body = experiments;
    else throw new Error("Unexpected request " + path);
    await route.fulfill({ status, json: body });
  });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await page.getByRole("link", { name: "Open sandbox" }).first().click();
  await expect(page).toHaveURL(/\/sandbox$/);
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await expect(page.getByRole("note")).toContainText("historical Home Credit");
  await page.getByRole("button", { name: "Select Client" }).click();
  await page.getByRole("button", { name: /first/ }).click();
  await page.getByRole("button", { name: "Manual Override" }).click();
  await expect(page.getByRole("spinbutton")).toHaveCount(12);
  await page.getByRole("spinbutton", { name: "Loan Amount" }).fill("250");
  await page.getByRole("spinbutton", { name: "Age (years)" }).fill("41");
  await page.getByRole("combobox", { name: "Owns a Car" }).selectOption("N");
  await page.getByRole("link", { name: "Models", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Model Registry" })).toBeVisible();
  await page.getByRole("link", { name: "Experiments", exact: true }).click();
  await expect(page.getByRole("spinbutton", { name: "Loan Amount" })).toHaveValue("250");
  await expect(page.getByRole("combobox", { name: "Owns a Car" })).toHaveValue("N");
  await page.getByRole("button", { name: "Get Assessment" }).click();
  await expect(
    page.getByRole("heading", { name: "Assessment Result" }),
  ).toBeVisible();
  await expect(page.getByRole("dialog", { name: "Assessment Result" }).getByText(/probability units/)).toBeVisible();
  expect(submitted[0]).toEqual({
    sk_id_curr: 41,
    snapshot_id: "snapshot-1",
    model: a,
    explain: true,
    overrides: { AMT_CREDIT: 250, DAYS_BIRTH: -14965, FLAG_OWN_CAR: "N" },
  });
  const resultDialog = page.getByRole("dialog", { name: "Assessment Result" });
  await expect(resultDialog).toBeVisible();
  await expect(resultDialog.getByRole("button", { name: "Open as new draft" })).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await expect(resultDialog.getByRole("button", { name: "Close", exact: true })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(resultDialog.getByRole("button", { name: "Open as new draft" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(resultDialog).toBeHidden();
  await expect(page.getByRole("button", { name: "Get Assessment" })).toBeFocused();
  await page.getByPlaceholder("e.g. 100042").fill("41");
  await page.getByRole("button", { name: "Manual Override" }).waitFor();
  await page.getByRole("checkbox").check();
  await page.getByRole("button", { name: "Compare Models" }).click();
  await expect(
    page.getByRole("heading", { name: "Model Comparison" }),
  ).toBeVisible();
  expect(submitted[1]).toEqual({
    sk_id_curr: 41,
    snapshot_id: "snapshot-1",
    model_a: a,
    model_b: b,
    explain: true,
    overrides: { AMT_CREDIT: 250, DAYS_BIRTH: -14965, FLAG_OWN_CAR: "N" },
  });
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await expect(page.getByRole("region", { name: "Overview" })).toContainText("PD difference: 0.00 percentage points");
  await expect(page.getByRole("region", { name: "Overview" }).locator("meter")).toHaveCount(2);
  await page.getByRole("button", { name: "Explain", exact: true }).click();
  await page.getByLabel("Explanation focus").selectOption(JSON.stringify(b));
  await page.getByRole("button", { name: "Overview", exact: true }).click();
  await expect(page.getByRole("spinbutton", { name: "Loan Amount" })).toHaveValue("250");
  for (const width of [1280, 768, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    await expect(page.getByRole("region", { name: "Overview" })).toContainText("PD difference");
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await page.screenshot({ path: testInfo.outputPath(`comparison-${width}.png`), fullPage: true });
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.evaluate(() => { document.body.style.zoom = "2"; });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: testInfo.outputPath("comparison-zoom.png"), fullPage: true });
  await page.evaluate(() => { document.body.style.zoom = ""; });
  await page.getByRole("link", { name: "Models", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Model Registry" })).toBeVisible();
  await page.getByRole("link", { name: "Experiments", exact: true }).click();
  await page.getByRole("button", { name: "Explain", exact: true }).click();
  await expect(page.getByLabel("Explanation focus")).toHaveValue(JSON.stringify(b));
  await expect(page.getByRole("spinbutton", { name: "Loan Amount" })).toHaveValue("250");
  await expect(page.getByRole("combobox", { name: "Owns a Car" })).toHaveValue("N");
  await expect(page.getByRole("checkbox")).toBeChecked();
  await expect(page.getByRole("combobox", { name: "Scoring Model" })).toHaveValue(JSON.stringify(a));
  await expect(page.getByRole("combobox", { name: "Model B" })).toHaveValue(JSON.stringify(b));
  await page.reload();
  await page.getByRole("button", { name: "Experiments Log" }).click();
  await expect(page.getByText("credit-lgbm v17").first()).toBeVisible();
  await page.getByText("credit-lgbm v17").first().click();
  await expect(page.getByText(/saved-run/)).toBeVisible();
  await expect(page.locator(".recharts-rectangle").first()).toBeVisible();
  const contributionBar = await page
    .locator('path[fill="#287E83"]')
    .first()
    .boundingBox();
  expect(contributionBar.height).toBeGreaterThan(5);
  await page.getByRole("button", { name: "Open as new draft" }).click();
  await expect(page.getByRole("spinbutton", { name: "Client ID" })).toBeFocused();
  await page.getByRole("button", { name: "Experiments Log" }).click();
  const deleteButton = page.getByRole("button", { name: "delete", exact: true }).first();
  await deleteButton.click();
  const confirmation = page.getByRole("dialog", { name: "Are you sure?" });
  await expect(confirmation).toHaveAccessibleDescription("This experiment will be permanently removed.");
  await page.keyboard.press("Escape");
  await expect(confirmation).toBeHidden();
  await expect(deleteButton).toBeFocused();
  await page.keyboard.press("Enter");
  await confirmation.getByRole("button", { name: "Delete", exact: true }).click();
  await expect(confirmation).toBeHidden();
  await expect(page.getByRole("button", { name: "Experiments Log" })).toBeFocused();
  expect(errors).toEqual([]);
});
