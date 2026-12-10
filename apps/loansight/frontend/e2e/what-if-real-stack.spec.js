import { test, expect } from '@playwright/test';

test.skip(!process.env.E2E_BASE_URL, 'Requires the synthetic real stack');

test('repeat and restore what-if across exact model versions', async ({ page }) => {
  await page.goto('/sandbox');
  await page.getByRole('button', { name: 'Select Client' }).click();
  await page.getByRole('button', { name: /first/ }).click();
  await page.getByRole('button', { name: 'Manual Override' }).click();
  const amount = page.getByRole('spinbutton', { name: 'Loan Amount' });
  const original = Number(await amount.inputValue());
  const changed = original + 1000;
  await amount.fill(String(changed));
  await page.getByRole('spinbutton', { name: 'Experimental threshold' }).fill('0.37');
  const pending = page.waitForResponse(r => r.request().method() === 'POST' && r.url().includes('/experiments/'));
  await page.getByRole('button', { name: 'Get Assessment' }).click();
  const first = await pending;
  expect(first.ok()).toBeTruthy();
  const saved = await first.json();
  expect(saved.results[0].overrides.AMT_CREDIT).toBe(changed);
  expect(saved.results[0].baseline.overrides).toEqual({});
  expect(saved.results[0].experimental_threshold).toBe(0.37);
  expect(saved.results[0].threshold).toBe(0.37);
  expect(saved.results[0].risk_label).toBe(saved.results[0].probability < 0.37 ? 'Low' : 'High');
  await expect(page.getByText('Original prediction:', { exact: false })).toBeVisible();
  await expect(page.getByText('Changed prediction:', { exact: false })).toBeVisible();
  await expect(page.getByText(/probability units|log.odds/i).first()).toBeVisible();
  await page.getByRole('button', { name: 'Close', exact: true }).click();
  await expect(amount).toHaveValue(String(changed));
  const modelSelect = page.locator('select').filter({ has: page.locator('option[value*="registered_name"]') }).first();
  const options = await modelSelect.locator('option').evaluateAll(nodes => nodes.map(n => n.value));
  expect(options).toHaveLength(2);
  await modelSelect.selectOption(options.find(value => value !== JSON.stringify(saved.results[0].model)));
  await expect(amount).toHaveValue(String(changed));
  await expect(page.getByRole('spinbutton', { name: 'Experimental threshold' })).toHaveValue('0.37');
  const next = page.waitForResponse(r => r.request().method() === 'POST' && r.url().includes('/experiments/'));
  await page.getByRole('button', { name: 'Get Assessment' }).click();
  const rerun = await next;
  expect(rerun.ok()).toBeTruthy();
  const second = await rerun.json();
  expect(second.results[0].model).not.toEqual(saved.results[0].model);
  expect(second.results[0].overrides).toEqual(saved.results[0].overrides);
  await page.getByRole('button', { name: 'Close', exact: true }).click();
  await page.getByRole('checkbox').check();
  await page.locator('select').filter({ has: page.locator('option[value*="registered_name"]') }).nth(1).selectOption(JSON.stringify(saved.results[0].model));
  const comparisonResponse = page.waitForResponse(r => r.request().method() === 'POST' && r.url().includes('/compare/'));
  await page.getByRole('button', { name: 'Compare Models' }).click();
  const comparison = await comparisonResponse;
  expect(comparison.ok()).toBeTruthy();
  const compared = await comparison.json();
  expect(compared.results).toHaveLength(2);
  expect(compared.results.map(result => result.overrides)).toEqual([saved.results[0].overrides, saved.results[0].overrides]);
  expect(compared.results.map(result => result.snapshot_id)).toEqual([saved.results[0].snapshot_id, saved.results[0].snapshot_id]);
  expect(compared.results.map(result => result.experimental_threshold)).toEqual([0.37, 0.37]);
  await expect(page.getByText('Original prediction:', { exact: false })).toHaveCount(2);
  await page.getByRole('button', { name: 'Close', exact: true }).click();
  await amount.fill(String(changed + 1000));
  await page.getByRole('spinbutton', { name: 'Experimental threshold' }).fill('0.42');
  const repeatResponse = page.waitForResponse(r => r.request().method() === 'POST' && r.url().includes('/compare/'));
  await page.getByRole('button', { name: 'Compare Models' }).click();
  const repeat = await repeatResponse;
  expect(repeat.ok()).toBeTruthy();
  const repeated = await repeat.json();
  expect(repeated.results.map(result => result.model)).toEqual(compared.results.map(result => result.model));
  expect(repeated.results.map(result => result.snapshot_id)).toEqual(compared.results.map(result => result.snapshot_id));
  expect(repeated.results.map(result => result.overrides.AMT_CREDIT)).toEqual([changed + 1000, changed + 1000]);
  expect(repeated.results.map(result => result.experimental_threshold)).toEqual([0.42, 0.42]);
  await page.getByRole('button', { name: 'Close', exact: true }).click();
  await page.getByRole('button', { name: 'Experiments Log' }).click();
  const comparisons = page.locator('div.cursor-pointer').filter({ hasText: 'COMPARE' });
  await expect(comparisons.nth(1)).toBeVisible();
  for (const [index, threshold, credit] of [[0, 0.42, changed + 1000], [1, 0.37, changed]]) {
    await comparisons.nth(index).click();
    await expect(page.locator('p.break-all').filter({ hasText: `Threshold: ${threshold}` })).toBeVisible();
    await expect(page.getByText(`"AMT_CREDIT":${credit}`, { exact: false })).toBeVisible();
    await expect(page.locator('p.break-all').filter({ hasText: `Snapshot: ${compared.results[0].snapshot_id}` })).toBeVisible();
    for (const result of compared.results) {
      await expect(page.locator('p.break-all').filter({ hasText: `Run: ${result.run_id}` })).toBeVisible();
      await expect(page.getByText(`${result.model.registered_name} v${result.model.version}`, { exact: false }).last()).toBeVisible();
    }
    await page.getByRole('button', { name: 'Close', exact: true }).click();
  }
  await page.locator('div.cursor-pointer').filter({ hasText: 'SINGLE' }).filter({ hasText: `credit_scoring_lgbm v${saved.results[0].model.version}` }).first().click();
  await page.getByRole('button', { name: 'Open as new draft' }).click();
  await expect(modelSelect).toHaveValue(JSON.stringify(saved.results[0].model));
  await expect(amount).toHaveValue(String(changed));
  await expect(page.getByRole('spinbutton', { name: 'Experimental threshold' })).toHaveValue('0.37');
});

test('saved results remain readable when scoring service is unavailable', async ({ page }) => {
  test.skip(!process.env.E2E_OFFLINE_HISTORY, 'Requires serving to be stopped after scoring');
  await page.goto('/sandbox');
  await page.getByRole('button', { name: 'Experiments Log' }).click();
  await page.getByText(/credit_scoring_lgbm/).first().click();
  await expect(page.getByText('Original prediction:', { exact: false }).first()).toBeVisible();
  await expect(page.getByText('Changed prediction:', { exact: false }).first()).toBeVisible();
  await page.getByRole('button', { name: 'Open as new draft' }).click();
  await expect(page.getByText(/version is unavailable/i)).toBeVisible();
});
