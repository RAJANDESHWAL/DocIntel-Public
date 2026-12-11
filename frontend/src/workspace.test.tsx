import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { describe, expect, it, vi } from 'vitest'
import type { DocumentDetail, DocumentSummary } from './api'
import App from './app'
import { AuthProvider } from './auth'

const doc: DocumentSummary = {
  id: '48f0a6d1-d3b5-4371-b1a5-33ede0312767',
  original_filename: 'gst-invoice.pdf',
  media_type: 'application/pdf',
  size_bytes: 123400,
  status: 'needs_review',
  document_type: 'invoice',
  classification_confidence: '0.96',
  duplicate_of_id: null,
  duplicate_score: null,
  duplicate_method: null,
  created_at: '2026-08-20T10:30:00Z',
}

function json(payload: unknown, status = 200) {
  return new Response(JSON.stringify(payload), { status, headers: { 'Content-Type': 'application/json' } })
}

function openWorkspace(path: string, signedIn = true) {
  if (signedIn) sessionStorage.setItem('docintel.session', JSON.stringify({
    token: 'browser-test-token', email: 'reviewer@example.org',
  }))
  return render(<MemoryRouter initialEntries={[path]}><AuthProvider><App /></AuthProvider></MemoryRouter>)
}

describe('DocIntel workspace', () => {
  it('redirects to sign-in and lists documents with the issued bearer token', async () => {
    const fetch = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === '/api/auth/token') return json({ access_token: 'issued-token' })
      expect(new Headers(init?.headers).get('Authorization')).toBe('Bearer issued-token')
      return json({ items: [doc], total: 1, limit: 15, offset: 0 })
    })
    vi.stubGlobal('fetch', fetch)

    openWorkspace('/documents', false)
    const user = userEvent.setup()
    await user.type(await screen.findByLabelText('Email address'), 'reviewer@example.org')
    await user.type(screen.getByLabelText('Password', { exact: true }), 'example-test-password')
    await user.click(screen.getByRole('button', { name: /^Sign in$/ }))
    expect(await screen.findByRole('link', { name: doc.original_filename })).toBeVisible()
  })

  it('sends filename, type and status filters to the API', async () => {
    const fetch = vi.fn(async (url: string) => {
      const query = new URL(url, 'http://localhost').searchParams
      return json({
        items: query.get('status') === 'approved' ? [] : [doc], total: query.get('status') === 'approved' ? 0 : 1,
        limit: 15, offset: 0,
      })
    })
    vi.stubGlobal('fetch', fetch)
    openWorkspace('/documents')
    const user = userEvent.setup()
    expect(await screen.findByText(doc.original_filename)).toBeVisible()
    await user.type(screen.getByRole('searchbox'), 'gst')
    await user.click(screen.getByRole('button', { name: 'Search' }))
    await user.selectOptions(screen.getByLabelText('Filter by type'), 'invoice')
    await user.selectOptions(screen.getByLabelText('Filter by status'), 'approved')
    expect(await screen.findByRole('heading', { name: 'No matching documents' })).toBeVisible()
    const url = new URL(fetch.mock.lastCall![0], 'http://localhost')
    expect(Object.fromEntries(url.searchParams)).toMatchObject({ q: 'gst', status: 'approved', document_type: 'invoice' })
  })

  it('shows field evidence and keeps edits pending until they are saved', async () => {
    const detail: DocumentDetail = {
      ...doc, pages: [{ number: 1, width_px: 100, height_px: 200, image_url: '/example-page' }],
      fields: [{ id: 'input-total', name: 'total', value: '103.25', confidence: '0.68',
        bbox: [0.15, 0.2, 0.42, 0.28], page: 1, status: 'needs_review' }],
      line_items: [], validation_results: [],
    }
    const fetch = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith('/example-page')) return new Response('fake-image')
      if (init?.method === 'PATCH') {
        detail.fields[0] = { ...detail.fields[0], value: JSON.parse(init.body as string).value, status: 'corrected' }
        return json(detail.fields[0])
      }
      return json(detail)
    })
    const objectUrls = { createObjectURL: () => 'blob:mock-page', revokeObjectURL: vi.fn() }
    vi.stubGlobal('URL', Object.assign(class extends URL {}, objectUrls))
    vi.stubGlobal('fetch', fetch)
    openWorkspace('/documents/' + doc.id)
    const preview = await screen.findByRole('region', { name: 'Document preview' })
    await within(preview).findByRole('button', { name: 'Locate Total field' })

    const total = screen.getByLabelText('Total', { exact: true })
    expect(total).toHaveValue('103.25')
    expect(screen.getByText('68%')).toBeVisible()
    fireEvent.change(total, { target: { value: '108.25' } })
    expect(screen.getByRole('button', { name: 'Approve document' })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: 'Save corrections' }))
    expect(await screen.findByText('Corrections saved.')).toBeVisible()
    await waitFor(() => expect(screen.getByRole('button', { name: 'Approve document' })).toBeEnabled())
    expect(screen.getByLabelText('Total', { exact: true })).toHaveValue('108.25')
    const patch = fetch.mock.calls.find(([, options]) => options?.method === 'PATCH')
    expect(patch?.[0]).toBe('/api/fields/input-total')
    expect(patch?.[1]?.body).toBe('{"value":"108.25"}')
  })

  it('clears expired sessions and shows the sign-in prompt', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json({ detail: 'Invalid or expired credentials' }, 401)))
    openWorkspace('/documents')
    expect(await screen.findByText('Your session expired. Sign in to continue.')).toBeVisible()
    expect(sessionStorage.getItem('docintel.session')).toBeNull()
  })
})
