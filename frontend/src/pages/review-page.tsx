import { AlertTriangle, Check, CheckCircle2, Download, Save, XCircle } from 'lucide-react'
import { useCallback, useState } from 'react'
import { Link, useParams } from 'react-router'
import type { DocumentDetail, DocumentField, LineItem } from '../api'
import { errorMessage } from '../api'
import { useApi } from '../auth'
import { EmptyState, ErrorNotice, Loading, PageHeader, Status } from '../components'
import { fileSize, labelOf, percent } from '../format'
import { useResource } from '../use-resource'
import { Preview } from './preview'

const pollDocument = (doc: DocumentDetail) => doc.status === 'queued' || doc.status === 'processing'
const fieldOrder = [
  'invoice_number', 'receipt_number', 'invoice_date', 'receipt_date', 'vendor', 'vendor_gstin',
  'customer', 'customer_gstin', 'subtotal', 'cgst', 'cgst_rate', 'sgst', 'sgst_rate',
  'igst', 'igst_rate', 'utgst', 'utgst_rate', 'tax', 'tax_rate', 'total',
]
function sortField(field: DocumentField) {
  const rank = fieldOrder.indexOf(field.name)
  return rank < 0 ? fieldOrder.length : rank
}

type ReviewSection = 'fields' | 'validation' | 'items'

export function ReviewPage() {
  const { id } = useParams()
  return id ? <DocumentReview key={id} id={id} /> : <EmptyState title="Document not found" />
}

function DocumentReview({ id }: { id: string }) {
  const api = useApi()
  const load = useCallback((signal: AbortSignal) => api.document(id, signal), [api, id])
  const resource = useResource(load, pollDocument)
  const doc = resource.data
  const [selection, selectPage] = useState<number>()
  const [activeField, setActiveField] = useState<string | null>(null)
  const [activeRow, setActiveRow] = useState<LineItem>()
  const [section, setSection] = useState<ReviewSection>('fields')
  const [onlyFlagged, setOnlyFlagged] = useState(false)
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  const [busy, setBusy] = useState<'save' | 'approve' | null>(null)
  const [actionError, setActionError] = useState('')
  const [feedback, setFeedback] = useState('')

  if (!doc) return <div className="page">
    <Link className="breadcrumb" to="/documents">Documents</Link>
    <PageHeader title="Review document" />
    {resource.error ? <ErrorNotice message={resource.error} retry={resource.reload} /> : <Loading label="Loading document…" />}
  </div>

  const canReview = doc.status === 'needs_review' || doc.status === 'approved'
  const failures = doc.validation_results.filter((check) => !check.passed)
  const failedNames = new Set(failures.flatMap((check) => check.field_names ?? []))
  const flagged = new Set(doc.fields.filter((field) =>
    field.status === 'needs_review' || failedNames.has(field.name),
  ).map((field) => field.id))
  const fields = [...doc.fields].sort((a, b) => sortField(a) - sortField(b) || a.name.localeCompare(b.name))
  const shown = onlyFlagged ? fields.filter((field) => flagged.has(field.id)) : fields
  const changes = Object.entries(drafts)
  const currentPage = doc.pages.find((page) => page.number === selection) ?? doc.pages[0]

  function activateField(field: DocumentField, focus = false) {
    setActiveField(field.id)
    setActiveRow(undefined)
    if (field.page !== null) selectPage(field.page)
    if (focus) {
      setSection('fields')
      setOnlyFlagged(false)
      requestAnimationFrame(() => document.getElementById('field-' + field.id)?.focus())
    }
  }

  function edit(field: DocumentField, value: string) {
    setFeedback('')
    setDrafts((current) => {
      const next = { ...current }
      if (value === (field.value ?? '')) delete next[field.id]
      else next[field.id] = value
      return next
    })
  }

  async function save() {
    if (!changes.length || busy) return
    setBusy('save')
    setActionError('')
    setFeedback('')
    let saved = 0
    try {
      for (const [fieldId, value] of changes) {
        const updated = await api.correctField(fieldId, value.trim() || null)
        resource.update((current) => ({ ...current, status: 'needs_review',
          fields: current.fields.map((field) => field.id === fieldId ? updated : field) }))
        setDrafts((current) => {
          const next = { ...current }
          delete next[fieldId]
          return next
        })
        saved += 1
      }
      setFeedback('Corrections saved.')
    } catch (problem) {
      setActionError((saved ? saved + ' saved. ' : '') + errorMessage(problem))
    } finally {
      if (saved) resource.reload()
      setBusy(null)
    }
  }

  async function approve() {
    if (changes.length || busy) return
    setBusy('approve')
    setActionError('')
    setFeedback('')
    try {
      const approved = await api.approve(id)
      resource.update((current) => ({ ...current, ...approved,
        fields: current.fields.map((field) => field.status === 'corrected'
          ? field : { ...field, status: 'approved' }) }))
      setFeedback('Document approved. It is ready to export.')
      resource.reload()
    } catch (problem) {
      setActionError(errorMessage(problem))
    } finally {
      setBusy(null)
    }
  }

  return <div className="page review-page">
    <Link className="breadcrumb" to="/documents">Documents</Link>
    <PageHeader title={doc.original_filename}
      description={(doc.document_type ? labelOf(doc.document_type) + ' · ' : '') + fileSize(doc.size_bytes)}
      action={doc.status === 'approved'
        ? <Link className="button button-primary" to={'/export?document=' + doc.id}><Download size={18} /> Export document</Link>
        : canReview && <button className="button button-primary" type="button"
          disabled={Boolean(busy) || changes.length > 0} onClick={approve}>
          <Check size={19} />{busy === 'approve' ? 'Approving…' : 'Approve document'}
        </button>} />
    <div className="review-meta"><Status status={doc.status} />
      {doc.classification_confidence && <span>Type confidence {percent(doc.classification_confidence)}</span>}
      {canReview && failures.length > 0 && <span className="validation-summary">
        <AlertTriangle size={15} />{failures.length} {failures.length === 1 ? 'check needs attention' : 'checks need attention'}
      </span>}
    </div>
    {doc.duplicate_of_id && <div className="notice notice-warning">
      <AlertTriangle size={19} />
      <span>{doc.duplicate_method === 'exact' ? 'Exact duplicate match' : 'Possible duplicate'}
        {doc.duplicate_score ? ' · ' + percent(doc.duplicate_score) + ' similarity' : ''}</span>
      <Link to={'/documents/' + doc.duplicate_of_id}>View matching document</Link>
    </div>}
    {(resource.error || actionError) && <ErrorNotice message={actionError || resource.error} retry={resource.error ? resource.reload : undefined} />}
    {feedback && <div className="notice notice-success" role="status"><CheckCircle2 size={18} />{feedback}</div>}
    {!canReview ? <section className="panel">
      {doc.status === 'failed'
        ? <EmptyState title="Processing failed" description="Check the upload batch for details."
          action={<Link className="button button-secondary" to="/upload">Go to Upload</Link>} />
        : <Loading label={doc.status === 'queued' ? 'Waiting for processing…' : 'Processing document…'} />}
    </section> : <div className="review-grid">
      <Preview pages={doc.pages} page={currentPage} onPage={selectPage} fields={fields}
        activeField={activeField} activeRow={activeRow} flagged={flagged}
        onField={(field) => activateField(field, true)} />
      <section className="panel review-panel" aria-label="Review data">
        <div className="section-switch" role="group" aria-label="Review sections">
          <button type="button" aria-pressed={section === 'fields'} onClick={() => setSection('fields')}>Fields <span>{doc.fields.length}</span></button>
          <button type="button" aria-pressed={section === 'validation'} onClick={() => setSection('validation')}>
            Validation{failures.length > 0 && <span className="warning-count">{failures.length}</span>}
          </button>
          <button type="button" aria-pressed={section === 'items'} onClick={() => setSection('items')}>Line items <span>{doc.line_items.length}</span></button>
        </div>
        {section === 'fields' && <>
          <div className="review-subheading"><h2>Extracted fields</h2>
            <label><input type="checkbox" checked={onlyFlagged}
              onChange={(event) => setOnlyFlagged(event.target.checked)} /> Only flagged</label>
          </div>
          {shown.length ? <div className="field-list">{shown.map((field) => {
            const isFlagged = flagged.has(field.id)
            const isDirty = field.id in drafts
            return <div className={'field-row' + (isFlagged ? ' field-flagged' : '')
              + (field.id === activeField ? ' field-active' : '')} key={field.id}>
              <div className="field-label">
                <label htmlFor={'field-' + field.id}>{labelOf(field.name)}</label>
                {isDirty ? <span className="field-note">Edited</span>
                  : field.status === 'corrected' ? <span className="field-note">Corrected</span>
                  : <span className={'field-score' + (isFlagged ? ' score-warning' : '')}
                    title={isFlagged ? 'Flagged for review' : 'Extraction confidence'}>
                    {isFlagged && <AlertTriangle size={13} />}{percent(field.confidence)}
                  </span>}
              </div>
              <input id={'field-' + field.id} value={drafts[field.id] ?? field.value ?? ''}
                maxLength={4000} placeholder="Missing value" disabled={Boolean(busy)}
                onFocus={() => activateField(field)} onChange={(event) => edit(field, event.target.value)} />
            </div>
          })}</div> : <EmptyState title={onlyFlagged ? 'No flagged fields' : 'No fields extracted'} />}
        </>}
        {section === 'validation' && <div className="validation-list">
          {doc.validation_results.length ? [...doc.validation_results].sort((a, b) => Number(a.passed) - Number(b.passed))
            .map((check) => <article key={check.code} className={check.passed ? 'check-pass' : 'check-fail'}>
              {check.passed ? <CheckCircle2 size={19} /> : <XCircle size={19} />}
              <div><h3>{labelOf(check.code)}</h3><p>{check.message}</p></div>
              <span>{check.passed ? 'Pass' : 'Fail'}</span>
            </article>) : <EmptyState title="No validation results" />}
        </div>}
        {section === 'items' && (doc.line_items.length > 0 ? <div className="table-scroll"><table className="item-table">
          <thead><tr><th scope="col">Description</th><th scope="col">Qty</th><th scope="col">Unit price</th><th scope="col">Amount</th></tr></thead>
          <tbody>{doc.line_items.map((row) => <tr key={row.position}>
            <td><button className="text-link" type="button" onClick={() => {
              setActiveField(null)
              setActiveRow(row)
              if (row.page !== null) selectPage(row.page)
            }}>{row.description}</button>{row.hsn_sac && <div className="file-meta">HSN {row.hsn_sac}</div>}</td>
            <td>{row.quantity ?? '—'}</td><td>{row.unit_price ?? '—'}</td><td>{row.amount}</td>
          </tr>)}</tbody>
        </table></div> : <EmptyState title="No line items extracted" />)}
        <footer className="panel-footer review-footer">
          <span className="muted">{changes.length ? changes.length + (changes.length === 1 ? ' unsaved change' : ' unsaved changes')
            : flagged.size ? flagged.size + (flagged.size === 1 ? ' flagged field' : ' flagged fields') : 'No unsaved changes'}</span>
          <button className="button button-secondary" type="button" disabled={Boolean(busy) || changes.length === 0} onClick={save}>
            <Save size={17} />{busy === 'save' ? 'Saving…' : 'Save corrections'}
          </button>
        </footer>
      </section>
    </div>}
  </div>
}
