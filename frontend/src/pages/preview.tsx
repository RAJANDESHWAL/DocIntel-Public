import { ImageOff, Minus, Plus, Scan } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import type { CSSProperties } from 'react'
import type { BBox, DocumentField, DocumentPage, LineItem } from '../api'
import { errorMessage } from '../api'
import { useApi } from '../auth'
import { ErrorNotice, Loading } from '../components'
import { labelOf } from '../format'

interface PreviewProps {
  pages: DocumentPage[]
  page: DocumentPage | undefined
  onPage: (number: number) => void
  fields: DocumentField[]
  activeField: string | null
  activeRow: LineItem | undefined
  flagged: Set<string>
  onField: (field: DocumentField) => void
}

function rectangle(box: BBox): CSSProperties | null {
  if (!box.every(Number.isFinite)) return null
  const [left, top, right, bottom] = box.map((value) => Math.min(1, Math.max(0, value)))
  if (right <= left || bottom <= top) return null
  return { left: left * 100 + '%', top: top * 100 + '%',
    width: (right - left) * 100 + '%', height: (bottom - top) * 100 + '%' }
}

export function Preview({ pages, page, onPage, fields, activeField, activeRow, flagged, onField }: PreviewProps) {
  const api = useApi()
  const [zoom, setZoom] = useState(100)
  const [overlays, setOverlays] = useState(true)
  const [attempt, setAttempt] = useState(0)
  const path = page?.image_url
  const [image, setImage] = useState<{ path: string; attempt: number; url: string; error: string } | null>(null)
  const retry = useCallback(() => setAttempt((value) => value + 1), [])

  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    let url: string | undefined
    api.pageImage(path, controller.signal).then((blob) => {
      if (controller.signal.aborted) return
      url = URL.createObjectURL(blob)
      setImage({ path, attempt, url, error: '' })
    }).catch((problem) => {
      if (!controller.signal.aborted) setImage({ path, attempt, url: '', error: errorMessage(problem) })
    })
    return () => {
      controller.abort()
      if (url) URL.revokeObjectURL(url)
    }
  }, [api, path, attempt])

  const current = image?.path === path && image?.attempt === attempt ? image : null
  const index = pages.findIndex((entry) => entry.number === page?.number)
  return <section className="panel preview-panel" aria-label="Document preview">
    <div className="panel-heading preview-heading">
      <h2>Document preview</h2>
      {page && <label className="overlay-toggle"><input type="checkbox" checked={overlays}
        onChange={(event) => setOverlays(event.target.checked)} /> Show boxes</label>}
    </div>
    {page && <div className="preview-tools">
      <div className="page-tools">
        <button type="button" className="button button-ghost button-small" disabled={index < 1}
          onClick={() => onPage(pages[index - 1].number)}>Previous</button>
        <span aria-live="polite">Page {index + 1} of {pages.length}</span>
        <button type="button" className="button button-ghost button-small" disabled={index >= pages.length - 1}
          onClick={() => onPage(pages[index + 1].number)}>Next</button>
      </div>
      <div className="zoom-tools">
        <button className="icon-button" type="button" aria-label="Zoom out" disabled={zoom <= 60}
          onClick={() => setZoom((value) => value - 20)}><Minus size={17} /></button>
        <span>{zoom}%</span>
        <button className="icon-button" type="button" aria-label="Zoom in" disabled={zoom >= 200}
          onClick={() => setZoom((value) => value + 20)}><Plus size={17} /></button>
        <button className="icon-button" type="button" aria-label="Fit page width"
          onClick={() => setZoom(100)}><Scan size={17} /></button>
      </div>
    </div>}
    <div className="preview-canvas">
      {!page
        ? <div className="state-box"><ImageOff size={23} />No rendered page is available.</div>
        : current?.error
          ? <ErrorNotice message={current.error} retry={retry} />
          : !current?.url
            ? <Loading label="Loading page…" />
            : <div className="preview-paper" style={{
              width: 'min(' + zoom + '%, ' + (720 * zoom / 100) + 'px)',
              aspectRatio: page.width_px + ' / ' + page.height_px,
            }}>
              <img src={current.url} alt={'Rendered document page ' + page.number}
                width={page.width_px} height={page.height_px}
                onError={() => setImage({ path: page.image_url, attempt, url: '', error: 'The page image could not be displayed.' })} />
              {overlays && fields.map((field) => {
                if (!field.bbox || field.page !== page.number) return null
                const style = rectangle(field.bbox)
                return style && <button key={field.id} type="button" tabIndex={-1}
                  className={'field-box' + (flagged.has(field.id) ? ' field-box-warning' : '')
                    + (field.id === activeField ? ' field-box-active' : '')}
                  aria-label={'Locate ' + labelOf(field.name) + ' field'} title={labelOf(field.name)}
                  style={style} onClick={() => onField(field)} />
              })}
              {overlays && activeRow?.bbox && activeRow.page === page.number &&
                <div className="field-box field-box-active row-box" style={rectangle(activeRow.bbox) ?? undefined} />}
            </div>}
    </div>
  </section>
}
