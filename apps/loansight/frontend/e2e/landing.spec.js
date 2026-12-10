import { test, expect } from '@playwright/test';

test('the landing demo works offline and opens the sandbox', async ({ page }) => {
  const apiRequests = [];
  await page.route('**/api/**', (route) => {
    apiRequests.push(route.request().url());
    return route.abort();
  });

  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'Credit risk, made explainable.' })).toBeVisible();
  const preview = page.getByRole('region', { name: 'Demonstration comparison' });
  await expect(preview).toContainText('Demo · illustrative data');
  await expect(preview).toContainText('no personal data');
  await expect(preview).toContainText('Model A · v1');
  await expect(preview).toContainText('Model B · v2');
  await expect(preview).toContainText('8.4%');
  await expect(preview).toContainText('12.1%');
  await expect(preview).toContainText('3.7 pp');
  expect(apiRequests).toEqual([]);

  await page.getByRole('link', { name: 'Open sandbox' }).first().click();
  await expect(page).toHaveURL(/\/sandbox$/);
  await expect(page.getByRole('heading', { name: 'Dashboard' })).toBeVisible();

  await page.goto('/sandbox');
  await expect(page.getByRole('heading', { name: 'Dashboard' })).toBeVisible();
  await page.goto('/dashboard');
  await expect(page).toHaveURL(/\/sandbox$/);
  await expect(page.getByRole('heading', { name: 'Dashboard' })).toBeVisible();
});
