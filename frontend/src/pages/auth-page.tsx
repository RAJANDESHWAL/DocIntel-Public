import { Eye, EyeOff, ScanLine } from 'lucide-react'
import { useState } from 'react'
import type { FormEvent } from 'react'
import { Link, Navigate, useLocation, useNavigate } from 'react-router'
import { authenticate, errorMessage } from '../api'
import { useAuth } from '../auth'
import { ErrorNotice } from '../components'

export function AuthPage({ mode }: { mode: 'token' | 'register' }) {
  const { session, setSession, expired } = useAuth()
  const location = useLocation()
  const navigate = useNavigate()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [visible, setVisible] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const registering = mode === 'register'
  const from = location.state?.from
  const destination = typeof from === 'string' && /^\/(?!\/)/.test(from) ? from : '/documents'
  if (session) return <Navigate to={destination} replace />

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    setBusy(true)
    try {
      const token = await authenticate(mode, email.trim(), password)
      setSession({ email: email.trim(), token })
      navigate(destination, { replace: true })
    } catch (problem) {
      setError(errorMessage(problem))
    } finally {
      setBusy(false)
    }
  }

  return <main className="auth-layout">
    <section className="auth-brand" aria-label="DocIntel">
      <div className="brand">
        <span className="brand-mark"><ScanLine size={23} aria-hidden="true" /></span>
        <span>Doc<span className="brand-highlight">Intel</span></span>
      </div>
      <div className="auth-brand-content">
        <div className="paper-illustration" aria-hidden="true">
          <div className="paper-back" />
          <div className="paper-front">
            <ScanLine size={32} />
            <span /><span /><span /><span />
          </div>
          <div className="paper-selection" />
        </div>
        <p>Review invoices and receipts in your local workspace.</p>
      </div>
    </section>
    <section className="auth-form-area">
      <div className="auth-card">
        <header>
          <h1>{registering ? 'Create an account' : 'Sign in'}</h1>
          <p>{registering ? 'Set up your DocIntel account.' : 'Access your DocIntel workspace.'}</p>
        </header>
        {expired && !registering && <div className="notice" role="status">Your session expired. Sign in to continue.</div>}
        {error && <ErrorNotice message={error} />}
        <form onSubmit={submit} className="auth-form">
          <label>Email address
            <input type="email" autoComplete="email" required value={email}
              onChange={(event) => setEmail(event.target.value)} placeholder="you@example.com" />
          </label>
          <label htmlFor="password">Password</label>
          <div className="password-input">
            <input id="password" type={visible ? 'text' : 'password'} required maxLength={256}
              minLength={10} autoComplete={registering ? 'new-password' : 'current-password'}
              value={password} onChange={(event) => setPassword(event.target.value)}
              aria-describedby={registering ? 'password-hint' : undefined} />
            <button type="button" className="icon-button"
              aria-label={visible ? 'Hide password' : 'Show password'} onClick={() => setVisible(!visible)}>
              {visible ? <EyeOff size={18} /> : <Eye size={18} />}
            </button>
          </div>
          {registering && <span id="password-hint" className="hint">Use at least 10 characters.</span>}
          <button className="button button-primary" disabled={busy}>
            {busy ? 'Please wait…' : registering ? 'Create account' : 'Sign in'}
          </button>
        </form>
        <div className="auth-switch">{registering ? 'Already have an account?' : 'New to DocIntel?'}{' '}
          <Link to={registering ? '/login' : '/register'} state={location.state}>
            {registering ? 'Sign in' : 'Create an account'}
          </Link>
        </div>
      </div>
    </section>
  </main>
}
