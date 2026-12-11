import { Braces, Download, FileSpreadsheet, FileText, X } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router'
import type { DocumentSummary, ExportFormat } from '../api'
import { errorMessage } from '../api'
import { useApi } from '../auth'
import { DocumentsTable, EmptyState, ErrorNotice, Loading, PageHeader, Pagination } from '../components'
import { useResource } from '../use-resource'

const LIMIT = 12
const MAX_SELECTED = 100
const formats = [
  { id: 'xlsx', name: 'Excel', extension: '.xlsx', detail: 'Separate worksheets for documents, line items, and checks.', icon: FileSpreadsheet },
  { id: 'csv', name: 'CSV', extension: '.csv', detail: 'One row per document for spreadsheets or imports.', icon: FileText },
  { id: 'json', name: 'JSON', extension: '.json', detail: 'Structured results with field and page evidence.', icon: Braces },
] as const

export function ExportPage() {
  const api = useApi()
  const [params] = useSearchParams()
  const linkedDoc = params.get('document')
  const prefilled = useRef(new Set<string>())
  const [selected, setSelected] = useState<Record<string, string>>({})
  const [offset, setOffset] = useState(0)
  const [q, setQuery] = useState('')
  const [format, setFormat] = useState<ExportFormat>('xlsx')
  const [busy, setBusy] = useState(false)
  const [exportError, setExportError] = useState('')
  const [feedback, setFeedback] = useState('')
  const load = useCallback((signal: AbortSignal) => api.documents(
    { status: 'approved', limit: LIMIT, offset, q }, signal,
  ), [api, offset, q])
  const { data, error, loading, reload } = useResource(load)
  const entries = Object.entries(selected)

  useEffect(() => {
    if (!linkedDoc || prefilled.current.has(linkedDoc)) return
    const controller = new AbortController()
    api.document(linkedDoc, controller.signal).then((doc) => {
      if (controller.signal.aborted) return
      prefilled.current.add(linkedDoc)
      if (doc.status === 'approved') {
        setSelected((current) => Object.keys(current).length < MAX_SELECTED
          ? { ...current, [doc.id]: doc.original_filename } : current)
      } else {
        setExportError('Approve this document before exporting.')
      }
    }).catch((problem) => {
      if (!controller.signal.aborted) setExportError(errorMessage(problem))
    })
    return () => controller.abort()
  }, [api, linkedDoc])

  function select(doc: DocumentSummary) {
    setFeedback('')
    if (doc.id in selected) remove(doc.id)
    else if (entries.length >= MAX_SELECTED) setExportError('Select up to 100 documents per export.')
    else {
      setExportError('')
      setSelected((current) => ({ ...current, [doc.id]: doc.original_filename }))
    }
  }

  function remove(id: string) {
    setExportError('')
    setFeedback('')
    setSelected((current) => {
      const next = { ...current }
      delete next[id]
      return next
    })
  }

  function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const query = new FormData(event.currentTarget).get('q')
    setQuery(typeof query === 'string' ? query.trim() : '')
    setOffset(0)
  }

  async function download() {
    if (busy || !entries.length) return
    setBusy(true)
    setExportError('')
    setFeedback('')
    try {
      const blob = await api.exportDocuments(entries.map(([id]) => id), format)
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = 'docintel.' + format
      document.body.append(link)
      link.click()
      link.remove()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
      setFeedback('Download started.')
    } catch (problem) {
      setExportError(errorMessage(problem))
    } finally {
      setBusy(false)
    }
  }

  return <div className="page">
    <PageHeader title="Export" description="Download approved documents in the format you need." />
    <div className="export-layout">
      <section className="panel" aria-label="Approved documents">
        <div className="panel-heading"><h2>Approved documents</h2>
          {data && <span className="count">{data.total} available</span>}
        </div>
        <div className="list-toolbar">
          <form className="search-form" role="search" onSubmit={search}>
            <input type="search" name="q" aria-label="Search approved filenames" maxLength={255} placeholder="Search filenames" />
            <button type="submit" className="button button-small button-secondary">Search</button>
          </form>
        </div>
        {error && <ErrorNotice message={error} retry={reload} />}
        {loading && !data && <Loading label="Loading approved documents…" />}
        {data && (data.items.length
          ? <DocumentsTable documents={data.items} selection={selected} onSelect={select} />
          : <EmptyState title={q ? 'No matching approved documents' : 'No approved documents'}
            description={q ? 'Try searching for a different filename.' : 'Review and approve a document before exporting.'}
            action={!q ? <Link className="button button-secondary" to="/documents">Go to Documents</Link> : undefined} />)}
        {data && (data.total > 0 || offset > 0) &&
          <Pagination total={data.total} offset={offset} limit={LIMIT} onPage={setOffset} />}
      </section>
      <section className="panel export-options" aria-label="Export options">
        <div className="panel-heading"><h2>Export options</h2></div>
        <div className="export-details">
          <div className="selection-heading"><strong>{entries.length} selected</strong>
            {entries.length > 0 && <button className="text-link" type="button" onClick={() => {
              setSelected({})
              setFeedback('')
              setExportError('')
            }}>Clear selection</button>}
          </div>
          {entries.length > 0 && <ul className="selected-docs">{entries.map(([id, name]) => <li key={id}>
            <span title={name}>{name}</span>
            <button type="button" className="icon-button" aria-label={'Remove ' + name} onClick={() => remove(id)}>
              <X size={16} />
            </button>
          </li>)}</ul>}
          <fieldset className="format-options">
            <legend>File format</legend>
            {formats.map(({ id, name, extension, detail, icon: Icon }) => <label key={id}
              className={'format-option' + (id === format ? ' format-selected' : '')}>
              <input type="radio" name="format" value={id} checked={format === id} onChange={() => setFormat(id)} />
              <span className="file-icon"><Icon size={19} /></span>
              <span><strong>{name} <span>{extension}</span></strong><small>{detail}</small></span>
            </label>)}
          </fieldset>
          {exportError && <ErrorNotice message={exportError} />}
          {feedback && <div className="notice notice-success" role="status">{feedback}</div>}
          <button type="button" className="button button-primary download-button" disabled={busy || !entries.length} onClick={download}>
            <Download size={18} />{busy ? 'Preparing download…' : 'Download ' + format.toUpperCase()}
          </button>
        </div>
      </section>
    </div>
  </div>
}
