import { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { createApi } from './api'

interface Session {
  email: string
  token: string
}

interface Auth {
  session: Session | null
  setSession: (session: Session | null) => void
  expire: (token: string) => void
  expired: boolean
}

const SESSION_KEY = 'docintel.session'
const AuthContext = createContext<Auth | null>(null)

function readSession(): Session | null {
  try {
    const session = JSON.parse(sessionStorage.getItem(SESSION_KEY) ?? 'null')
    return typeof session?.token === 'string' && typeof session?.email === 'string' ? session : null
  } catch {
    return null
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, updateSession] = useState<Session | null>(readSession)
  const [expired, setExpired] = useState(false)
  const active = useRef(session)
  const saveSession = useCallback((value: Session | null, expiredSession = false) => {
    active.current = value
    try {
      if (value) sessionStorage.setItem(SESSION_KEY, JSON.stringify(value))
      else sessionStorage.removeItem(SESSION_KEY)
    } catch {
      // The active session still works if browser storage is unavailable.
    }
    updateSession(value)
    setExpired(expiredSession)
  }, [])
  const expire = useCallback((token: string) => {
    if (active.current?.token === token) saveSession(null, true)
  }, [saveSession])
  const auth = useMemo(() => ({
    session,
    setSession: saveSession,
    expire,
    expired,
  }), [session, saveSession, expire, expired])
  return <AuthContext.Provider value={auth}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const auth = useContext(AuthContext)
  if (!auth) throw new Error('AuthProvider is required')
  return auth
}

export function useApi() {
  const { session, expire } = useAuth()
  const token = session?.token ?? ''
  return useMemo(() => createApi(token, () => expire(token)), [token, expire])
}
