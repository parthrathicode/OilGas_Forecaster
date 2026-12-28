import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { Status } from './types'

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message) }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api/${path}`, { ...init, headers: init?.body ? { 'Content-Type': 'application/json' } : undefined })
  } catch (error) {
    if ((error as Error).name === 'AbortError') throw error
    throw new ApiError('The GeoCognitive server is not answering. Check that its window is still open.', 0)
  }
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = body?.detail
    throw new ApiError(typeof detail === 'string' ? detail : Array.isArray(detail) ? `${detail[0]?.msg ?? 'That input is not valid'}.` : `The server answered with status ${response.status}.`, response.status)
  }
  return body as T
}

export const post = <T,>(path: string, body: unknown, signal?: AbortSignal) => request<T>(path, { method: 'POST', body: JSON.stringify(body), signal })

/* ---------------------------------------------------------------- status */
interface Platform {
  status: Status | null; unreachable: boolean; version: string; busy: string; notice: string
  setOffline: (offline: boolean) => Promise<void>; refresh: () => Promise<void>; dismiss: () => void
}
const PlatformContext = createContext<Platform | null>(null)

export function PlatformProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<Status | null>(null)
  const [unreachable, setUnreachable] = useState(false)
  const [busy, setBusy] = useState('')
  const [notice, setNotice] = useState('')
  const settled = Boolean(status?.ready && status.news_ready && !status.refreshing)

  useEffect(() => {
    let live = true
    let timer = 0
    const poll = async () => {
      try {
        const next = await request<Status>('status')
        if (live) { setStatus(next); setUnreachable(false) }
      } catch { if (live) setUnreachable(true) }
      if (live) timer = window.setTimeout(poll, settled ? 20000 : 700)
    }
    void poll()
    return () => { live = false; clearTimeout(timer) }
  }, [settled])

  const act = useCallback(async (label: string, path: string, body: unknown) => {
    setBusy(label)
    setNotice('')
    try { setStatus(await post<Status>(path, body)) } catch (error) { setNotice((error as Error).message) } finally { setBusy('') }
  }, [])

  const value = useMemo<Platform>(() => ({
    status, unreachable, busy, notice,
    version: `${status?.fetched_at ?? ''}|${status?.news_at ?? ''}|${status?.offline ?? ''}`,
    setOffline: (offline) => act(offline ? 'Switching to stored data' : 'Going live', 'mode', { offline }),
    refresh: () => act('Refreshing', 'refresh', {}),
    dismiss: () => setNotice(''),
  }), [status, unreachable, busy, notice, act])
  return <PlatformContext.Provider value={value}>{children}</PlatformContext.Provider>
}

export function usePlatform() {
  const value = useContext(PlatformContext)
  if (!value) throw new Error('usePlatform needs PlatformProvider')
  return value
}

/* ---------------------------------------------------------------- data */
const cache = new Map<string, { version: string; data: unknown }>()
const pending = new Map<string, Promise<unknown>>()

/** Loads an endpoint once the platform is ready, keeps it while pages change and renews it when the data does. */
export function useApi<T>(path: string | null, needs: 'ready' | 'news' = 'ready') {
  const { status, version } = usePlatform()
  const open = Boolean(needs === 'news' ? status?.news_ready : status?.ready)
  const [state, setState] = useState<{ path: string | null; data: T | null; error: string }>(() => ({ path, data: path ? ((cache.get(path)?.data as T) ?? null) : null, error: '' }))
  const [attempt, setAttempt] = useState(0)
  const latest = useRef(path)
  latest.current = path

  useEffect(() => {
    if (!path || !open) return
    const hit = cache.get(path)
    if (hit) setState({ path, data: hit.data as T, error: '' })
    if (hit?.version === version) return
    const key = `${path}@${version}`
    const load = pending.get(key) ?? request(path).finally(() => pending.delete(key))
    pending.set(key, load)
    load.then((data) => {
      cache.set(path, { version, data })
      if (latest.current === path) setState({ path, data: data as T, error: '' })
    }).catch((error: Error) => {
      if (latest.current === path) setState((s) => ({ path, data: s.path === path ? s.data : null, error: error.message }))
    })
  }, [path, open, version, attempt])

  return { data: state.data, error: state.data ? '' : state.error, stale: state.path !== path, retry: () => { setState((s) => ({ ...s, error: '' })); setAttempt((n) => n + 1) } }
}
