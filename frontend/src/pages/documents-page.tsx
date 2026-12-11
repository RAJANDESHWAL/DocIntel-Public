import { Search, Upload } from 'lucide-react'
import { useCallback } from 'react'
import type { FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router'
import type { DocumentList, DocumentStatus, DocumentType } from '../api'
import { useApi } from '../auth'
import { DocumentsTable, EmptyState, ErrorNotice, Loading, PageHeader, Pagination } from '../components'
import { STATUS_LABELS } from '../format'
import { useResource } from '../use-resource'

const LIMIT = 15
const pollList = (data: DocumentList) => data.items.some((doc) =>
  doc.status === 'queued' || doc.status === 'processing',
)

export function DocumentsPage() {
  const [params, setParams] = useSearchParams()
  const api = useApi()
  const inputType = params.get('type')
  const type = inputType === 'invoice' || inputType === 'receipt' ? inputType : ''
  const inputStatus = params.get('status') ?? ''
  const status = Object.hasOwn(STATUS_LABELS, inputStatus) ? inputStatus as DocumentStatus : ''
  const q = params.get('q') ?? ''
  const requestedOffset = Number(params.get('offset'))
  const offset = Number.isSafeInteger(requestedOffset) && requestedOffset >= 0 ? requestedOffset : 0
  const load = useCallback((signal: AbortSignal) => api.documents(
    { status, type, q, limit: LIMIT, offset }, signal,
  ), [api, status, type, q, offset])
  const { data, loading, error, reload } = useResource(load, pollList)

  function changeFilters(values: { q?: string; status?: DocumentStatus | ''; type?: DocumentType | '' }) {
    const next = { q, status, type, ...values }
    setParams(Object.entries(next).filter(([, value]) => Boolean(value)))
  }

  function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const value = new FormData(event.currentTarget).get('q')
    changeFilters({ q: typeof value === 'string' ? value.trim() : '' })
  }

  function changePage(nextOffset: number) {
    const next = new URLSearchParams(params)
    if (nextOffset) next.set('offset', String(nextOffset))
    else next.delete('offset')
    setParams(next)
  }

  return <div className="page">
    <PageHeader title="Documents" description="Find and review your invoices and receipts."
      action={<Link to="/upload" className="button button-primary"><Upload size={18} /> Upload documents</Link>} />
    <section className="panel" aria-label="Document library">
      <div className="panel-heading">
        <h2>Document library</h2>
        {data && <span className="count">{data.total} {data.total === 1 ? 'document' : 'documents'}</span>}
      </div>
      <div className="list-toolbar">
        <form className="search-form" role="search" onSubmit={search} key={q}>
          <Search size={18} aria-hidden="true" />
          <input type="search" name="q" defaultValue={q} maxLength={255}
            aria-label="Search filenames" placeholder="Search filenames" />
          <button type="submit" className="button button-secondary button-small">Search</button>
        </form>
        <div className="filter-group">
          <select aria-label="Filter by status" value={status}
            onChange={(event) => changeFilters({ status: event.target.value as DocumentStatus | '' })}>
            <option value="">All statuses</option>
            {Object.entries(STATUS_LABELS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
          <select aria-label="Filter by type" value={type}
            onChange={(event) => changeFilters({ type: event.target.value as DocumentType | '' })}>
            <option value="">All types</option><option value="invoice">Invoices</option><option value="receipt">Receipts</option>
          </select>
        </div>
      </div>
      {error && <ErrorNotice message={error} retry={reload} />}
      {loading && !data && <Loading label="Loading documents…" />}
      {data && (data.items.length
        ? <DocumentsTable documents={data.items} />
        : q || status || type
          ? <EmptyState title="No matching documents" action={
            <button type="button" className="button button-secondary" onClick={() => setParams({})}>Clear filters</button>
          } />
          : <EmptyState title={offset ? 'No documents on this page' : 'No documents yet'}
            description={offset ? undefined : 'Upload an invoice or receipt to get started.'}
            action={offset ? undefined : <Link className="button button-secondary" to="/upload">Upload a document</Link>} />)}
      {data && (data.total > 0 || offset > 0) && <Pagination total={data.total} offset={offset} limit={LIMIT} onPage={changePage} />}
    </section>
  </div>
}
