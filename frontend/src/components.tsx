import { AlertCircle, FileText, FolderOpen, LoaderCircle, RotateCw } from 'lucide-react'
import type { ReactNode } from 'react'
import { Link } from 'react-router'
import type { DocumentStatus, DocumentSummary } from './api'
import { STATUS_LABELS, displayDate, fileSize, labelOf } from './format'

export function PageHeader({ title, description, action }: {
  title: string
  description?: string
  action?: ReactNode
}) {
  return <header className="page-header">
    <div><h1>{title}</h1>{description && <p>{description}</p>}</div>
    {action}
  </header>
}

export function Status({ status }: { status: DocumentStatus }) {
  return <span className={'status status-' + status}><span aria-hidden="true" />{STATUS_LABELS[status]}</span>
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return <div className="state-box" role="status"><LoaderCircle size={22} className="spin" />{label}</div>
}

export function ErrorNotice({ message, retry }: { message: string; retry?: () => void }) {
  return <div className="notice notice-error" role="alert">
    <AlertCircle size={18} aria-hidden="true" />
    <span>{message}</span>
    {retry && <button className="button button-ghost button-small" type="button" onClick={retry}>
      <RotateCw size={14} /> Retry
    </button>}
  </div>
}

export function EmptyState({ title, description, action }: {
  title: string
  description?: string
  action?: ReactNode
}) {
  return <div className="empty-state">
    <div className="empty-icon"><FolderOpen size={27} aria-hidden="true" /></div>
    <h2>{title}</h2>
    {description && <p>{description}</p>}
    {action}
  </div>
}

export function DocumentName({ doc, link = true }: { doc: DocumentSummary; link?: boolean }) {
  const name = link
    ? <Link to={'/documents/' + doc.id} className="file-name">{doc.original_filename}</Link>
    : <span className="file-name">{doc.original_filename}</span>
  return <div className="file-name-cell">
    <span className="file-icon"><FileText size={19} aria-hidden="true" /></span>
    <div className="min-width-0">
      {name}
      <div className="file-meta">{fileSize(doc.size_bytes)}
        {doc.duplicate_of_id && <span className="duplicate-marker">Possible duplicate</span>}
      </div>
    </div>
  </div>
}

export function DocumentsTable({ documents, selection, onSelect }: {
  documents: DocumentSummary[]
  selection?: Record<string, string>
  onSelect?: (doc: DocumentSummary) => void
}) {
  return <div className="table-scroll"><table className="documents-table">
    <thead><tr>
      {onSelect && <th scope="col" className="check-col"><span className="sr-only">Select</span></th>}
      <th scope="col">Name</th>
      <th scope="col">Type</th>
      <th scope="col">Status</th>
      <th scope="col">Uploaded</th>
    </tr></thead>
    <tbody>{documents.map((doc) => <tr key={doc.id}>
      {onSelect && <td className="check-col">
        <input type="checkbox" aria-label={'Select ' + doc.original_filename}
          checked={Boolean(selection && doc.id in selection)} onChange={() => onSelect(doc)} />
      </td>}
      <td><DocumentName doc={doc} link={!onSelect} /></td>
      <td>{doc.document_type ? labelOf(doc.document_type) : '—'}</td>
      <td><Status status={doc.status} /></td>
      <td className="date-cell">{displayDate(doc.created_at)}</td>
    </tr>)}</tbody>
  </table></div>
}

export function Pagination({ total, offset, limit, onPage }: {
  total: number
  offset: number
  limit: number
  onPage: (offset: number) => void
}) {
  const start = offset < total ? offset + 1 : 0
  const end = start ? Math.min(total, offset + limit) : 0
  return <div className="pagination">
    <span>{start}–{end} of {total}</span>
    <div className="pagination-actions">
      <button type="button" className="button button-secondary button-small"
        disabled={!offset} onClick={() => onPage(Math.max(0, offset - limit))}>Previous</button>
      <button type="button" className="button button-secondary button-small"
        disabled={!start || end >= total} onClick={() => onPage(offset + limit)}>Next</button>
    </div>
  </div>
}
