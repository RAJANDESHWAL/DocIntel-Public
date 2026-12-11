import { expect, test } from '@playwright/test'
import { randomUUID } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

const invoice = new URL('../../data/samples/invoice-0001.pdf', import.meta.url)
const receipt = new URL('../../data/samples/receipt-0002.pdf', import.meta.url)

test('register, upload, review, correct, approve and export', async ({ page }, testInfo) => {
  const email = 'browser-' + randomUUID() + '@example.org'
  const password = randomUUID() + '-local'
  await page.goto('/documents')
  await expect(page.getByRole('heading', { name: 'Sign in', exact: true })).toBeVisible()
  await page.getByRole('link', { name: 'Create an account' }).click()
  await page.getByLabel('Email address').fill(email)
  await page.getByLabel('Password', { exact: true }).fill(password)
  await page.getByRole('button', { name: 'Create account', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Documents', exact: true })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'No documents yet' })).toBeVisible()

  await page.getByRole('link', { name: 'Upload documents', exact: true }).click()
  await page.getByLabel('Choose documents').setInputFiles(fileURLToPath(invoice))
  const contents = [...await readFile(receipt)]
  const transfer = await page.evaluateHandle((bytes) => {
    const data = new DataTransfer()
    data.items.add(new File([new Uint8Array(bytes)], 'receipt-0002.pdf', { type: 'application/pdf' }))
    return data
  }, contents)
  await page.locator('.drop-zone').dispatchEvent('drop', { dataTransfer: transfer })
  await transfer.dispose()
  await expect(page.getByRole('list', { name: 'Selected files' }).getByRole('listitem')).toHaveCount(2)
  await page.getByRole('button', { name: 'Upload 2 files' }).click()
  await expect(page.getByText('2/2 finished')).toBeVisible({ timeout: 120_000 })

  const nav = page.getByRole('navigation', { name: 'Main navigation' })
  await nav.getByRole('link', { name: 'Documents' }).click()
  await page.getByLabel('Filter by type').selectOption('invoice')
  await expect(page.getByRole('link', { name: 'invoice-0001.pdf' })).toBeVisible()
  await expect(page.getByRole('link', { name: 'receipt-0002.pdf' })).toHaveCount(0)
  await page.getByRole('link', { name: 'invoice-0001.pdf' }).click()
  await expect(page.getByRole('img', { name: 'Rendered document page 1' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Locate Total field', exact: true })).toBeVisible()
  await page.getByLabel('Show boxes').uncheck()
  await expect(page.getByRole('button', { name: 'Locate Total field', exact: true })).toHaveCount(0)
  await page.getByLabel('Show boxes').check()
  await page.getByRole('button', { name: 'Line items' }).click()
  await expect(page.getByText('Desk organizer')).toBeVisible()
  await page.getByRole('button', { name: /Fields/ }).click()

  const total = page.getByLabel('Total', { exact: true })
  await expect(total).toHaveValue('8177.88')
  await total.fill('1.00')
  await expect(page.getByRole('button', { name: 'Approve document' })).toBeDisabled()
  await page.getByRole('button', { name: 'Save corrections' }).click()
  await expect(page.getByText('Corrections saved.')).toBeVisible()
  await page.getByRole('button', { name: /Validation/ }).click()
  await expect(page.getByText('Check whether subtotal plus tax equals the total.')).toBeVisible()
  await page.getByRole('button', { name: /Fields/ }).click()
  await page.getByLabel('Only flagged').check()
  await expect(total).toBeVisible()
  await total.fill('8177.88')
  await page.getByRole('button', { name: 'Save corrections' }).click()
  await expect(page.getByText('Corrections saved.')).toBeVisible()
  await page.getByLabel('Only flagged').uncheck()
  await page.screenshot({ path: testInfo.outputPath('review.png') })
  await page.getByRole('button', { name: 'Approve document' }).click()
  await page.getByRole('link', { name: 'Export document' }).click()
  await expect(page.getByText('1 selected')).toBeVisible()

  for (const [radio, extension] of [['Excel', 'xlsx'], ['CSV', 'csv'], ['JSON', 'json']]) {
    await page.getByRole('radio', { name: new RegExp(radio) }).check()
    const downloaded = page.waitForEvent('download')
    await page.getByRole('button', { name: 'Download ' + extension.toUpperCase() }).click()
    const download = await downloaded
    expect(download.suggestedFilename()).toBe('docintel.' + extension)
    if (extension === 'json') {
      const path = await download.path()
      const data = JSON.parse(await readFile(path, 'utf-8'))
      expect(data[0].original_filename).toBe('invoice-0001.pdf')
      expect(data[0].fields.find((field: { name: string }) => field.name === 'total').value).toBe('8177.88')
    }
  }

  await page.setViewportSize({ width: 390, height: 844 })
  await expect(nav.getByRole('link', { name: 'Export' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390)
  await page.getByRole('button', { name: 'Sign out' }).click()
  await page.getByLabel('Email address').fill(email)
  await page.getByLabel('Password', { exact: true }).fill(password)
  await page.getByRole('button', { name: 'Sign in', exact: true }).click()
  await expect(page.getByRole('heading', { level: 1, name: 'Export', exact: true })).toBeVisible()
})
