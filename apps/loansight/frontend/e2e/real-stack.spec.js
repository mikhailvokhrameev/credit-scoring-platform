import { test, expect } from '@playwright/test';

test.skip(!process.env.E2E_BASE_URL, 'Requires the synthetic real stack');

test('synthetic release serves a real assessment', async ({ page }) => {
  await page.goto('/sandbox');
  await expect(page.getByRole('heading', { name: 'Dashboard' })).toBeVisible();
  await page.getByRole('button', { name: 'Select Client' }).click();
  await page.getByRole('button', { name: /first/ }).click();
  const response = page.waitForResponse((response) =>
    response.request().method() === 'POST' && response.url().includes('/experiments/')
  );
  await page.getByRole('button', { name: 'Get Assessment' }).click();
  const assessment = await response;
  expect(assessment.ok()).toBeTruthy();
  const result = await assessment.json();
  expect(result.results).toHaveLength(1);
  expect(result.results[0].model).toEqual({ registered_name: 'credit_scoring_lgbm', version: process.env.E2E_MODEL_VERSION });
  expect(result.results[0].run_id).toBeTruthy();
  expect(result.results[0].probability).toBeGreaterThanOrEqual(0);
  expect(result.results[0].probability).toBeLessThanOrEqual(1);
  await expect(page.getByRole('heading', { name: 'Assessment Result' })).toBeVisible();
});


test('history survives backend restart without an account', async ({ page }) => {
  await page.goto('/sandbox');
  await page.getByRole('button', { name: 'Experiments Log' }).click();
  await expect(page.getByText(/credit_scoring_lgbm/).first()).toBeVisible();
});
