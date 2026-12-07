import { test, expect } from "@playwright/test";
test("login → client → what-if → prediction → comparison → immutable history", async ({
  page,
}) => {
  let loggedIn = false;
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
    let body = {};
    let status = 200;
    if (path.endsWith("/auth/me/")) {
      if (loggedIn)
        body = { id: 1, email: "demo@example.com", first_name: "Demo" };
      else {
        status = 403;
        body = { detail: "Not logged in" };
      }
    } else if (path.endsWith("/auth/login/")) loggedIn = true;
    else if (path.endsWith("/models/")) body = catalog;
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
    } else if (path.endsWith("/experiments/")) body = experiments;
    else throw new Error("Unexpected request " + path);
    await route.fulfill({ status, json: body });
  });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const sessionRequest = page.waitForRequest(
    (request) => new URL(request.url()).pathname === "/api/auth/me/",
  );
  await page.goto("/login");
  expect(new URL((await sessionRequest).url()).origin).toBe(
    new URL(page.url()).origin,
  );
  await page.getByPlaceholder("you@example.com").fill("demo@example.com");
  await page.locator("input[type=password]").fill("example-secret");
  await page.getByRole("button", { name: "Sign In" }).click();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await expect(page.getByRole("note")).toContainText("historical Home Credit");
  await page.getByRole("button", { name: "Select Client" }).click();
  await page.getByRole("button", { name: /first/ }).click();
  await page.getByRole("button", { name: "Manual Override" }).click();
  await expect(page.getByRole("spinbutton")).toHaveCount(11);
  await page.getByRole("spinbutton", { name: "Loan Amount" }).fill("250");
  await page.getByRole("spinbutton", { name: "Age (years)" }).fill("41");
  await page.getByRole("combobox", { name: "Owns a Car" }).selectOption("N");
  await page.getByRole("button", { name: "Get Assessment" }).click();
  await expect(
    page.getByRole("heading", { name: "Assessment Result" }),
  ).toBeVisible();
  await expect(page.getByText(/probability units/)).toBeVisible();
  expect(submitted[0]).toEqual({
    sk_id_curr: 41,
    snapshot_id: "snapshot-1",
    model: a,
    explain: true,
    overrides: { AMT_CREDIT: 250, DAYS_BIRTH: -14965, FLAG_OWN_CAR: "N" },
  });
  await page.getByRole("button", { name: "Close", exact: true }).click();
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
    overrides: {},
  });
  await page.getByRole("button", { name: "Close", exact: true }).click();
  catalog.default = { ...a, version: "18" };
  await page.getByRole("button", { name: "Experiments Log" }).click();
  await expect(page.getByText("credit-lgbm v17").first()).toBeVisible();
  await page.getByText("credit-lgbm v17").first().click();
  await expect(page.getByText(/saved-run/)).toBeVisible();
  await expect(page.locator(".recharts-rectangle").first()).toBeVisible();
  const contributionBar = await page
    .locator('path[fill="#408efc"]')
    .first()
    .boundingBox();
  expect(contributionBar.height).toBeGreaterThan(5);
  await page.screenshot({
    path: "/private/tmp/task10-history.png",
    fullPage: true,
  });
  expect(errors).toEqual([]);
});
