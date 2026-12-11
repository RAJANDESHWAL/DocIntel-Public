import { Download, Files, LogOut, ScanLine, Upload } from 'lucide-react'
import { Link, NavLink, Navigate, Outlet, Route, Routes, useLocation } from 'react-router'
import { useAuth } from './auth'
import { AuthPage } from './pages/auth-page'
import { DocumentsPage } from './pages/documents-page'
import { ExportPage } from './pages/export-page'
import { ReviewPage } from './pages/review-page'
import { UploadPage } from './pages/upload-page'

function Workspace() {
  const { session, setSession } = useAuth()
  const location = useLocation()
  if (!session) return <Navigate to="/login" replace state={{ from: location.pathname + location.search }} />

  return <div className="workspace">
    <a className="skip-link" href="#workspace-content">Skip to content</a>
    <aside className="sidebar">
      <Link className="brand" to="/documents" aria-label="DocIntel home">
        <span className="brand-mark"><ScanLine size={22} aria-hidden="true" /></span>
        <span>Doc<span className="brand-highlight">Intel</span></span>
      </Link>
      <nav className="workspace-nav" aria-label="Main navigation">
        <NavLink to="/documents"><Files size={19} aria-hidden="true" />Documents</NavLink>
        <NavLink to="/upload"><Upload size={19} aria-hidden="true" />Upload</NavLink>
        <NavLink to="/export"><Download size={19} aria-hidden="true" />Export</NavLink>
      </nav>
      <div className="sidebar-account">
        <div className="account-avatar" aria-hidden="true">{session.email[0]?.toUpperCase()}</div>
        <span className="account-email" title={session.email}>{session.email}</span>
        <button className="icon-button" type="button" aria-label="Sign out" onClick={() => setSession(null)}>
          <LogOut size={19} />
        </button>
      </div>
    </aside>
    <main id="workspace-content" className="workspace-content"><Outlet /></main>
  </div>
}

export default function App() {
  return <Routes>
    <Route path="/login" element={<AuthPage key="login" mode="token" />} />
    <Route path="/register" element={<AuthPage key="register" mode="register" />} />
    <Route element={<Workspace />}>
      <Route index element={<Navigate to="/documents" replace />} />
      <Route path="/documents" element={<DocumentsPage />} />
      <Route path="/documents/:id" element={<ReviewPage />} />
      <Route path="/upload" element={<UploadPage />} />
      <Route path="/export" element={<ExportPage />} />
    </Route>
    <Route path="*" element={<Navigate to="/documents" replace />} />
  </Routes>
}
