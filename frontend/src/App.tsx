import { AnimatePresence, motion } from 'motion/react'
import { Component, lazy, Suspense, useEffect, type ReactNode } from 'react'
import { Link, Route, Routes, useLocation, useOutlet } from 'react-router-dom'
import { Boot } from './components/Boot'
import { Shell } from './components/Shell'
import { Failure, Skeleton } from './components/ui'
import { usePlatform } from './lib/api'
import Landing from './pages/Landing'

const load = {
  dashboard: () => import('./pages/Dashboard'), forecast: () => import('./pages/Forecast'), outlook: () => import('./pages/Outlook'), news: () => import('./pages/News'), map: () => import('./pages/WorldMap'),
  scenarios: () => import('./pages/Scenarios'), india: () => import('./pages/India'), lab: () => import('./pages/Lab'), accuracy: () => import('./pages/Accuracy'), analyst: () => import('./pages/Analyst'), present: () => import('./pages/Present'),
}
const Dashboard = lazy(load.dashboard), Forecast = lazy(load.forecast), Outlook = lazy(load.outlook), News = lazy(load.news), WorldMap = lazy(load.map)
const Scenarios = lazy(load.scenarios), India = lazy(load.india), Lab = lazy(load.lab), Accuracy = lazy(load.accuracy), Analyst = lazy(load.analyst), Present = lazy(load.present)

const TITLES: Record<string, string> = {
  '/': 'GeoCognitive', '/dashboard': 'Dashboard', '/forecast': '30-day forecast', '/outlook': '3-year outlook', '/news': 'News risk', '/map': 'World map', '/scenarios': 'Scenarios', '/india': 'India impact', '/lab': 'Model Lab', '/accuracy': 'Model accuracy', '/analyst': 'Analyst', '/present': 'Presentation',
}

class Boundary extends Component<{ children: ReactNode; resetKey: string }, { message: string }> {
  state = { message: '' }
  static getDerivedStateFromError(error: Error) { return { message: error.message || 'This page could not be drawn.' } }
  componentDidUpdate(previous: { resetKey: string }) { if (previous.resetKey !== this.props.resetKey && this.state.message) this.setState({ message: '' }) }
  render() { return this.state.message ? <div className="p-8"><Failure message={`This page could not be drawn. ${this.state.message}`} retry={() => this.setState({ message: '' })} /></div> : this.props.children }
}

const Waiting = () => <div className="mx-auto grid max-w-[1480px] gap-4 px-8 pt-8" role="status" aria-label="Loading page"><Skeleton className="h-9 w-72" /><Skeleton className="h-24" /><Skeleton className="h-96" /></div>

function Pages() {
  const { pathname } = useLocation()
  const page = useOutlet()
  const { status } = usePlatform()
  return (
    <Shell>
      {!status?.ready ? <Boot /> : (
        <AnimatePresence mode="wait" initial={false}>
          <motion.div key={pathname} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}>
            <Boundary resetKey={pathname}><Suspense fallback={<Waiting />}>{page}</Suspense></Boundary>
          </motion.div>
        </AnimatePresence>
      )}
    </Shell>
  )
}

export default function App() {
  const { pathname } = useLocation()
  const { status } = usePlatform()
  useEffect(() => { document.title = pathname === '/' ? 'GeoCognitive' : `${TITLES[pathname] ?? 'Page not found'} | GeoCognitive`; window.scrollTo(0, 0) }, [pathname])
  // Fetch the page code while the reader is still on the first screen, so later clicks open at once.
  useEffect(() => { if (!status?.ready) return; const t = setTimeout(() => Object.values(load).forEach((f) => void f()), 1500); return () => clearTimeout(t) }, [status?.ready])
  return (
    <Routes>
      <Route index element={<Landing />} />
      <Route path="present" element={<Boundary resetKey={pathname}><Suspense fallback={<Waiting />}>{status?.ready ? <Present /> : <div className="grid min-h-dvh place-items-center"><Boot /></div>}</Suspense></Boundary>} />
      <Route element={<Pages />}>
        <Route path="dashboard" element={<Dashboard />} /><Route path="forecast" element={<Forecast />} /><Route path="outlook" element={<Outlook />} /><Route path="news" element={<News />} /><Route path="map" element={<WorldMap />} />
        <Route path="scenarios" element={<Scenarios />} /><Route path="india" element={<India />} /><Route path="lab" element={<Lab />} /><Route path="accuracy" element={<Accuracy />} /><Route path="analyst" element={<Analyst />} />
        <Route path="*" element={<div className="px-8 py-20"><h1 className="text-3xl">Page not found</h1><p className="mt-2">This address does not match any page. <Link className="link" to="/dashboard">Open the dashboard</Link></p></div>} />
      </Route>
    </Routes>
  )
}
