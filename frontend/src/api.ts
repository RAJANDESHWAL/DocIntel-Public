/** DocIntel API contracts. Decimal fields are serialized as strings. */

export type DocumentStatus = 'queued' | 'processing' | 'needs_review' | 'approved' | 'failed'
export type DocumentType = 'invoice' | 'receipt'
export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed'
export type ExportFormat = 'xlsx' | 'csv' | 'json'
export type BBox = [number, number, number, number]

export interface DocumentSummary {
  id: string
  original_filename: string
  media_type: string
  size_bytes: number
  status: DocumentStatus
  document_type: DocumentType | null
  classification_confidence: string | null
  duplicate_of_id: string | null
  duplicate_score: string | null
  duplicate_method: 'exact' | 'image_text' | 'image' | 'text' | null
  created_at: string
}

export interface DocumentList {
  items: DocumentSummary[]
  total: number
  limit: number
  offset: number
}

export interface DocumentPage {
  number: number
  width_px: number
  height_px: number
  image_url: string
}

export interface Evidence {
  value: string | null
  confidence: string
  bbox: BBox | null
  page: number | null
}

export interface DocumentField extends Evidence {
  id: string
  name: string
  status: 'extracted' | 'needs_review' | 'corrected' | 'approved'
}

export interface LineItem {
  position: number
  description: string
  hsn_sac: string | null
  quantity: string | null
  unit_price: string | null
  amount: string
  tax_rate: string | null
  tax_amount: string | null
  confidence: string
  bbox: BBox | null
  page: number | null
  cell_evidence: Record<string, Evidence> | null
}

export interface ValidationCheck {
  code: string
  passed: boolean
  message: string
  field_names: string[] | null
}

export interface DocumentDetail extends DocumentSummary {
  pages: DocumentPage[]
  fields: DocumentField[]
  line_items: LineItem[]
  validation_results: ValidationCheck[]
}

export interface UploadAccepted {
  job_id: string
  document_ids: string[]
}

export interface DocumentJob {
  id: string
  document_id: string
  status: JobStatus
  stage: string | null
  error_message: string | null
}

export interface Job {
  id: string
  status: JobStatus
  total: number
  completed: number
  failed: number
  documents: DocumentJob[]
}

export interface ListOptions {
  status?: DocumentStatus | ''
  type?: DocumentType | ''
  q?: string
  limit: number
  offset: number
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message)
    this.name = 'ApiError'
  }
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '/api').replace(/\/$/, '')

function messageOf(payload: unknown, fallback: string): string {
  if (payload && typeof payload === 'object' && 'detail' in payload) {
    const { detail } = payload
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) {
      const messages = detail.flatMap((issue) =>
        issue && typeof issue.msg === 'string' ? [issue.msg] : [],
      )
      if (messages.length) return messages.join(' ')
    }
  }
  return fallback
}

async function checked(response: Response): Promise<Response> {
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null)
    throw new ApiError(response.status, messageOf(body, 'DocIntel could not complete the request.'))
  }
  return response
}

export async function authenticate(
  mode: 'token' | 'register', email: string, password: string,
): Promise<string> {
  const response = await checked(await fetch(API_BASE + '/auth/' + mode, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  }))
  const result: { access_token: string } = await response.json()
  return result.access_token
}

export function createApi(token: string, onUnauthorized: () => void) {
  async function request(path: string, init: RequestInit = {}) {
    const headers = new Headers(init.headers)
    headers.set('Authorization', 'Bearer ' + token)
    const response = await fetch(API_BASE + path, { ...init, headers })
    if (response.status === 401) onUnauthorized()
    return checked(response)
  }

  async function json<T>(path: string, init?: RequestInit): Promise<T> {
    return (await request(path, init)).json()
  }

  return {
    documents(options: ListOptions, signal?: AbortSignal) {
      const params = new URLSearchParams({ limit: String(options.limit), offset: String(options.offset) })
      if (options.status) params.set('status', options.status)
      if (options.type) params.set('document_type', options.type)
      if (options.q?.trim()) params.set('q', options.q.trim())
      return json<DocumentList>('/documents?' + params, { signal })
    },
    document(id: string, signal?: AbortSignal) {
      return json<DocumentDetail>('/documents/' + encodeURIComponent(id), { signal })
    },
    job(id: string, signal?: AbortSignal) {
      return json<Job>('/jobs/' + encodeURIComponent(id), { signal })
    },
    async pageImage(path: string, signal?: AbortSignal) {
      return (await request(path, { signal })).blob()
    },
    correctField(id: string, value: string | null) {
      return json<DocumentField>('/fields/' + encodeURIComponent(id), {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ value }),
      })
    },
    approve(id: string) {
      return json<DocumentSummary>('/documents/' + encodeURIComponent(id) + '/approve', { method: 'POST' })
    },
    async exportDocuments(ids: string[], format: ExportFormat) {
      return (await request('/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ document_ids: ids, format }),
      })).blob()
    },
    upload(files: File[], progress: (percent: number) => void, signal: AbortSignal) {
      return new Promise<UploadAccepted>((resolve, reject) => {
        if (signal.aborted) {
          reject(new DOMException('Upload cancelled', 'AbortError'))
          return
        }
        const xhr = new XMLHttpRequest()
        const body = new FormData()
        for (const file of files) body.append('files', file)
        const abort = () => xhr.abort()
        xhr.open('POST', API_BASE + '/documents')
        xhr.setRequestHeader('Authorization', 'Bearer ' + token)
        xhr.responseType = 'json'
        xhr.upload.onprogress = ({ lengthComputable, loaded, total }) => {
          if (lengthComputable && total > 0) progress(Math.round(loaded / total * 100))
        }
        xhr.onload = () => {
          if (xhr.status === 401) onUnauthorized()
          if (xhr.status === 202 && xhr.response?.job_id) resolve(xhr.response)
          else reject(new ApiError(xhr.status, messageOf(xhr.response, 'Upload failed. Try again.')))
        }
        xhr.onerror = () => reject(new Error('Could not connect to DocIntel. Try again.'))
        xhr.onabort = () => reject(new DOMException('Upload cancelled', 'AbortError'))
        xhr.onloadend = () => signal.removeEventListener('abort', abort)
        signal.addEventListener('abort', abort, { once: true })
        xhr.send(body)
      })
    },
  }
}

export type Api = ReturnType<typeof createApi>

export function errorMessage(error: unknown): string {
  if (error instanceof TypeError) return 'Could not connect to DocIntel. Try again.'
  return error instanceof Error ? error.message : 'Something went wrong. Try again.'
}
