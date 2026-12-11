import { CheckCircle2, CloudUpload, FileText, LoaderCircle, Upload, X } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import type { DragEvent } from 'react'
import { Link, useSearchParams } from 'react-router'
import type { Job } from '../api'
import { errorMessage } from '../api'
import { useApi } from '../auth'
import { ErrorNotice, Loading, PageHeader } from '../components'
import { fileSize, labelOf } from '../format'
import { useResource } from '../use-resource'

const supported = /\.(pdf|jpe?g|png)$/i
const pollJob = (job: Job | null) => job?.status === 'queued' || job?.status === 'running'
const stageLabels: Record<string, string> = {
  preprocess: 'Preparing pages', ocr: 'Reading text', classify: 'Identifying document type',
  extract: 'Extracting fields', validate: 'Validating data', dedupe: 'Checking for duplicates',
}

function fileKey(file: File) {
  return [file.name, file.size, file.lastModified].join(':')
}

export function UploadPage() {
  const api = useApi()
  const [params, setParams] = useSearchParams()
  const jobId = params.get('job')
  const input = useRef<HTMLInputElement>(null)
  const active = useRef<AbortController | null>(null)
  const [files, setFiles] = useState<File[]>([])
  const [names, setNames] = useState<Record<string, string>>({})
  const [dragging, setDragging] = useState(false)
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [uploadError, setUploadError] = useState('')
  const load = useCallback((signal: AbortSignal) => jobId ? api.job(jobId, signal) : Promise.resolve(null), [api, jobId])
  const { data: job, loading, error, reload } = useResource(load, pollJob)

  useEffect(() => () => active.current?.abort(), [])

  function add(filesToAdd: File[]) {
    if (active.current) return
    const supportedFiles = filesToAdd.filter((file) => supported.test(file.name) && file.size > 0)
    const rejected = filesToAdd.length - supportedFiles.length
    setUploadError(rejected ? 'Choose non-empty PDF, JPG, or PNG files.' : '')
    setFiles((current) => [...new Map([...current, ...supportedFiles].map((file) => [fileKey(file), file])).values()])
  }

  function drop(event: DragEvent<HTMLElement>) {
    event.preventDefault()
    setDragging(false)
    add(Array.from(event.dataTransfer.files))
  }

  async function upload() {
    if (!files.length || active.current) return
    const controller = new AbortController()
    active.current = controller
    setUploadError('')
    setUploadProgress(0)
    try {
      const accepted = await api.upload(files, setUploadProgress, controller.signal)
      if (controller.signal.aborted) return
      setNames(Object.fromEntries(accepted.document_ids.map((id, index) => [id, files[index].name])))
      setFiles([])
      setParams({ job: accepted.job_id })
    } catch (problem) {
      if (!controller.signal.aborted) setUploadError(errorMessage(problem))
    } finally {
      active.current = null
      if (!controller.signal.aborted) setUploadProgress(null)
    }
  }

  function cancelUpload() {
    active.current?.abort()
    setUploadProgress(null)
  }

  const sending = uploadProgress !== null
  const totalBytes = files.reduce((sum, file) => sum + file.size, 0)

  return <div className="page">
    <PageHeader title="Upload documents" description="Add invoices or receipts for processing." />
    <div className="upload-layout">
      <section className="panel upload-panel" aria-label="Select documents">
        <div className="panel-heading"><h2>Add files</h2></div>
        <div className={'drop-zone' + (dragging ? ' drop-active' : '')}
          onDragOver={(event) => {
            event.preventDefault()
            if (!sending) setDragging(true)
          }}
          onDragLeave={(event) => {
            if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) {
              setDragging(false)
            }
          }}
          onDrop={drop}>
          <span className="drop-icon"><CloudUpload size={33} aria-hidden="true" /></span>
          <h3>Drag and drop your files</h3>
          <p>PDF, JPG, or PNG</p>
          <input type="file" multiple hidden ref={input} aria-label="Choose documents"
            accept=".pdf,.jpg,.jpeg,.png,application/pdf,image/jpeg,image/png"
            onChange={(event) => {
              add(Array.from(event.target.files ?? []))
              event.target.value = ''
            }} />
          <button className="button button-secondary" type="button" disabled={sending}
            onClick={() => input.current?.click()}>Browse files</button>
        </div>
        {uploadError && <ErrorNotice message={uploadError} />}
        {files.length > 0 && <ul className="upload-files" aria-label="Selected files">
          {files.map((file) => <li key={fileKey(file)}>
            <span className="file-icon"><FileText size={19} aria-hidden="true" /></span>
            <div className="min-width-0"><div className="file-name">{file.name}</div>
              <div className="file-meta">{fileSize(file.size)}</div></div>
            <button className="icon-button remove-file" disabled={sending} type="button"
              aria-label={'Remove ' + file.name}
              onClick={() => setFiles((current) => current.filter((entry) => fileKey(entry) !== fileKey(file)))}>
              <X size={19} />
            </button>
          </li>)}
        </ul>}
        {sending && <div className="upload-progress" aria-live="polite">
          <div><span>{uploadProgress === 100 ? 'Validating uploaded files…' : 'Uploading files…'}</span>
            <strong>{uploadProgress}%</strong></div>
          <progress max={100} value={uploadProgress} aria-label="Upload progress" />
        </div>}
        <footer className="panel-footer">
          <span className="muted">{files.length ? files.length + (files.length === 1 ? ' file' : ' files') + ' · ' + fileSize(totalBytes) : 'No files selected'}</span>
          {sending
            ? <button type="button" className="button button-secondary" onClick={cancelUpload}>Cancel upload</button>
            : <button type="button" className="button button-primary" disabled={files.length === 0} onClick={upload}>
              <Upload size={18} /> Upload {files.length > 1 ? files.length + ' files' : 'file'}
            </button>}
        </footer>
      </section>
      <section className="panel activity-panel" aria-label="Batch activity">
        <div className="panel-heading"><h2>Batch activity</h2></div>
        {jobId && loading && !job && <Loading label="Loading batch…" />}
        {error && <ErrorNotice message={error} retry={reload} />}
        {!jobId && <div className="activity-empty">
          <span className="file-icon"><FileText size={22} aria-hidden="true" /></span>
          <p>Upload files to track their processing here.</p>
        </div>}
        {job && <div className="batch-content">
          <div className="batch-head">
            <strong>{labelOf(job.status === 'succeeded' ? 'complete' : job.status === 'running' ? 'processing' : job.status)}</strong>
            <span>{job.completed}/{job.total} finished</span>
          </div>
          <progress max={job.total || 1} value={job.completed} aria-label="Processing progress" />
          {job.failed > 0 && <p className="batch-failed">{job.failed} {job.failed === 1 ? 'file failed' : 'files failed'}</p>}
          <ul className="activity-list">
            {job.documents.map((item, index) => <li key={item.id}>
              <span className={'activity-icon activity-' + item.status}>
                {item.status === 'succeeded' ? <CheckCircle2 size={18} /> : item.status === 'running'
                  ? <LoaderCircle className="spin" size={18} /> : item.status === 'failed'
                    ? <X size={18} /> : <FileText size={18} />}
              </span>
              <div className="min-width-0">
                <div className="file-name">{names[item.document_id] ?? 'Document ' + (index + 1)}</div>
                <div className="file-meta">{item.error_message || (item.status === 'succeeded' ? 'Ready for review'
                  : (item.stage && stageLabels[item.stage]) || labelOf(item.status))}</div>
              </div>
              {item.status === 'succeeded' && <Link className="text-link" to={'/documents/' + item.document_id}>Review</Link>}
            </li>)}
          </ul>
        </div>}
      </section>
    </div>
  </div>
}
