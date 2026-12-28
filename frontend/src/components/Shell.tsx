import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useState, type ReactNode } from 'react'
import { Link, NavLink, useLocation } from 'react-router-dom'
import { usePlatform } from '../lib/api'
import { ago, day } from '../lib/format'
import { LIGHT, switchTheme } from '../lib/palette'
import { Icon, type IconName } from './Icons'
import { Logo } from './Logo'
import { cx, Switch } from './ui'

const NAV: { to: string; label: string; icon: IconName }[][] = [
  [{ to: '/dashboard', label: 'Dashboard', icon: 'dashboard' }, { to: '/forecast', label: '30-day forecast', icon: 'forecast' }, { to: '/outlook', label: '3-year outlook', icon: 'outlook' }],
  [{ to: '/news', label: 'News risk', icon: 'news' }, { to: '/map', label: 'World map', icon: 'map' }, { to: '/scenarios', label: 'Scenarios', icon: 'scenario' }, { to: '/india', label: 'India impact', icon: 'india' }],
  [{ to: '/accuracy', label: 'Model accuracy', icon: 'accuracy' }, { to: '/lab', label: 'Model Lab', icon: 'lab' }, { to: '/analyst', label: 'Analyst', icon: 'analyst' }, { to: '/present', label: 'Presentation', icon: 'present' }],
]

function Links({ compact, onPick }: { compact: boolean; onPick?: () => void }) {
  return (
    <nav aria-label="Pages" className="grid gap-4">
      {NAV.map((group, i) => (
        <ul key={i} className={cx('grid gap-0.5', i > 0 && 'border-t border-line pt-4')}>
          {group.map((item) => (
            <li key={item.to}>
              <NavLink to={item.to} onClick={onPick} title={compact ? item.label : undefined} aria-label={item.label} className={({ isActive }) => cx('relative flex h-10 items-center gap-3 rounded-lg px-3 text-[14.5px] font-medium transition-colors', isActive ? 'text-ink' : 'text-ink-3 hover:bg-raised hover:text-ink-2')}>
                {({ isActive }) => <>
                  {isActive && <motion.span layoutId={onPick ? 'nav-drawer' : 'nav'} className="absolute inset-0 rounded-lg bg-hover" transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }} />}
                  <Icon name={item.icon} className={cx('relative shrink-0', isActive && 'text-blue-ink')} />
                  <AnimatePresence initial={false}>{!compact && <motion.span className="relative whitespace-nowrap" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, transition: { duration: 0.08 } }}>{item.label}</motion.span>}</AnimatePresence>
                </>}
              </NavLink>
            </li>
          ))}
        </ul>
      ))}
    </nav>
  )
}

export function DataState({ brief = false }: { brief?: boolean }) {
  const { status, unreachable } = usePlatform()
  if (unreachable) return <span className="inline-flex items-center gap-2 text-[13.5px] text-down"><Icon name="alert" size={15} />Server not answering</span>
  if (!status?.ready) return <span className="text-[13.5px] text-ink-3">Loading</span>
  const live = status.live, partly = !live && status.any_live
  return (
    <span className="inline-flex items-center gap-2 whitespace-nowrap text-[13.5px]" title={status.fetched_at ? `Prices fetched ${ago(status.fetched_at)}` : undefined}>
      <span className={cx('h-2 w-2 rounded-full', live ? 'live-dot bg-up' : 'bg-amber')} />
      <span className="font-medium text-ink">{status.offline ? 'Offline demo' : live ? 'Live' : partly ? 'Partly live' : 'Stored data'}</span>
      {!brief && <span className="hidden text-ink-3 xs:inline">prices to {day(status.last_price_date)}</span>}
    </span>
  )
}

export function ThemeButton() {
  const name = LIGHT ? 'Switch to dark theme' : 'Switch to light theme'
  return <button type="button" className="icon-btn" title={name} aria-label={name} onClick={switchTheme}><Icon name={LIGHT ? 'moon' : 'sun'} /></button>
}

export function Shell({ children }: { children: ReactNode }) {
  const [compact, setCompact] = useState(() => localStorage.getItem('gc-sidebar') === 'compact')
  const [open, setOpen] = useState(false)
  const { status, busy, notice, setOffline, refresh, dismiss } = usePlatform()
  const { pathname } = useLocation()
  const ready = Boolean(status?.news_ready)
  useEffect(() => localStorage.setItem('gc-sidebar', compact ? 'compact' : 'full'), [compact])
  useEffect(() => {
    if (!open) return
    const close = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('keydown', close)
    return () => document.removeEventListener('keydown', close)
  }, [open])

  return (
    <div className="flex min-h-dvh">
      <a href="#content" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[90] focus:rounded-md focus:bg-raised focus:px-4 focus:py-2 focus:text-ink">Skip to content</a>
      <motion.aside initial={false} animate={{ width: compact ? 66 : 228 }} transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }} className="no-print sticky top-0 hidden h-dvh shrink-0 flex-col overflow-hidden border-r border-line bg-bg px-3 pb-3 lg:flex">
        <Link to="/" className="flex h-[60px] items-center pl-1.5" aria-label="GeoCognitive, start page"><Logo compact={compact} size={29} /></Link>
        <div className="no-scrollbar mt-2 flex-1 overflow-y-auto"><Links compact={compact} /></div>
        <button type="button" onClick={() => setCompact(!compact)} aria-label={compact ? 'Expand sidebar' : 'Collapse sidebar'} className="flex h-10 items-center gap-3 rounded-lg px-3 text-[14px] text-ink-3 hover:bg-raised hover:text-ink-2"><Icon name={compact ? 'expandSide' : 'collapse'} className="shrink-0" />{!compact && 'Collapse'}</button>
      </motion.aside>

      <AnimatePresence>
        {open && <>
          <motion.div className="fixed inset-0 z-50 bg-black/60 lg:hidden" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setOpen(false)} />
          <motion.div role="dialog" aria-label="Menu" aria-modal="true" className="fixed inset-y-0 left-0 z-50 w-[272px] overflow-y-auto border-r border-line-strong bg-panel p-4 lg:hidden" initial={{ x: -280 }} animate={{ x: 0 }} exit={{ x: -280 }} transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}>
            <div className="mb-5 flex items-center justify-between"><Link to="/" onClick={() => setOpen(false)}><Logo /></Link><button className="icon-btn" aria-label="Close menu" autoFocus onClick={() => setOpen(false)}><Icon name="close" /></button></div>
            <Links compact={false} onPick={() => setOpen(false)} />
          </motion.div>
        </>}
      </AnimatePresence>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="no-print sticky top-0 z-40 flex h-[60px] items-center gap-4 border-b border-line bg-bg/80 px-4 backdrop-blur-md sm:px-6 lg:px-8">
          <button className="icon-btn -ml-1 lg:hidden" aria-label="Open menu" onClick={() => setOpen(true)}><Icon name="menu" size={20} /></button>
          <Link to="/" className="hidden sm:block lg:hidden" aria-label="GeoCognitive, start page"><Logo compact size={28} /></Link>
          <DataState />
          {status?.live && <span className="-ml-2 hidden text-[13.5px] text-ink-3 xl:inline">from Yahoo Finance and Google News</span>}
          <div className="ml-auto flex items-center gap-3 sm:gap-4">
            {(busy || status?.refreshing) && <span role="status" className="hidden text-[13.5px] text-ink-3 md:inline">{busy || 'Fetching live prices'}</span>}
            <button className="icon-btn hidden sm:inline-grid" title="Refresh live data" aria-label="Refresh live data" disabled={!ready || Boolean(busy) || status?.offline} onClick={() => void refresh()}><Icon name="refresh" className={cx((busy || status?.refreshing) && 'animate-spin')} /></button>
            <ThemeButton />
            <Switch checked={Boolean(status?.offline)} disabled={!ready || Boolean(busy)} onChange={(v) => void setOffline(v)} label={<><span className="hidden xs:inline">Offline demo</span><span className="xs:hidden">Offline</span></>} />
          </div>
        </header>
        {notice && <div role="alert" className="flex items-center gap-3 border-b border-line-strong bg-raised px-6 py-2.5 text-[14px] text-ink"><Icon name="alert" size={16} className="text-amber-ink" /><span className="flex-1">{notice}</span><button className="icon-btn" aria-label="Dismiss" onClick={dismiss}><Icon name="close" size={16} /></button></div>}
        {status?.offline && status.ready && <p className="border-b border-line bg-amber-soft px-4 py-2 text-[13.5px] text-amber-ink sm:px-6 lg:px-8">Offline demo: every figure comes from real data stored on {day(status.snapshot_at)}. Nothing is being downloaded.</p>}
        <main id="content" tabIndex={-1} key={pathname === '/analyst' ? 'chat' : 'page'} className="min-w-0 flex-1">{children}</main>
      </div>
    </div>
  )
}
