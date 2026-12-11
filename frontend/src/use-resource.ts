import { useEffect, useState } from 'react'
import { errorMessage } from './api'

type Loader<T> = (signal: AbortSignal) => Promise<T>
type Poll<T> = (data: T) => boolean

interface Result<T> {
  loader: Loader<T>
  data: T | null
  error: string
  loading: boolean
}

/** Load keyed results, abort stale requests, and poll while their work is active. */
export function useResource<T>(loader: Loader<T>, poll?: Poll<T>) {
  const [version, setVersion] = useState(0)
  const [result, setResult] = useState<Result<T> | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    let polling = false
    setResult((previous) => ({
      loader,
      data: previous?.loader === loader ? previous.data : null,
      error: '',
      loading: true,
    }))

    async function load() {
      try {
        const data = await loader(controller.signal)
        if (controller.signal.aborted) return
        setResult({ loader, data, error: '', loading: false })
        polling = poll?.(data) ?? false
      } catch (error) {
        if (controller.signal.aborted) return
        setResult((previous) => ({
          loader,
          data: previous?.loader === loader ? previous.data : null,
          error: errorMessage(error),
          loading: false,
        }))
      }
      if (polling && !controller.signal.aborted) timer = setTimeout(load, 2200)
    }

    void load()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [loader, poll, version])

  const current = result?.loader === loader ? result : null
  return {
    data: current?.data ?? null,
    error: current?.error ?? '',
    loading: current?.loading ?? true,
    reload: () => setVersion((value) => value + 1),
    update: (updater: (data: T) => T) => setResult((currentResult) => {
      if (currentResult?.loader !== loader || currentResult.data === null) return currentResult
      return { ...currentResult, data: updater(currentResult.data) }
    }),
  }
}
