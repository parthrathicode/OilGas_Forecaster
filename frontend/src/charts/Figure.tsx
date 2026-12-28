import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { useReducedMotion } from 'motion/react'
import { Icon, type IconName } from '../components/Icons'
import { cx } from '../components/ui'
import { C } from '../lib/palette'
import { echarts } from './engine'
import type { Option, Table } from './options'

type Chart = ReturnType<typeof echarts.init>

/** Chart canvas on its own: starts drawing when it is first seen and follows its container's size. */
export function Plot({ option, height, label, onClick, chartRef, replace }: { option: Option; height: number | string; label: string; onClick?: (p: Option) => void; chartRef?: (c: Chart | null) => void; replace?: boolean }) {
  const box = useRef<HTMLDivElement>(null)
  const chart = useRef<Chart | null>(null)
  const latest = useRef(option)
  const click = useRef(onClick)
  const still = useReducedMotion()
  latest.current = option
  click.current = onClick

  useEffect(() => {
    const node = box.current!
    let resize: ResizeObserver | undefined
    const start = () => {
      if (chart.current) return
      const c = echarts.init(node, 'gc', { renderer: 'canvas', ...(node.closest('[data-stage]') && { devicePixelRatio: Math.max(2, devicePixelRatio) }) })
      chart.current = c
      chartRef?.(c)
      c.setOption({ animationDuration: 1000, animationEasing: 'cubicOut', animationDurationUpdate: 420, ...latest.current, ...(still && { animation: false }) })
      c.on('click', (p) => click.current?.(p as Option))
      resize = new ResizeObserver(() => { if (node.clientWidth && node.clientHeight) c.resize() })
      resize.observe(node)
    }
    const seen = new IntersectionObserver((entries) => { if (entries.some((e) => e.isIntersecting) && node.clientWidth) { start(); seen.disconnect() } }, { rootMargin: '60px' })
    seen.observe(node)
    // Already on screen: do not wait for the observer, which stays silent while a tab is in the background.
    const now = setTimeout(() => { const r = node.getBoundingClientRect(); if (r.top < innerHeight && r.bottom > 0 && node.clientWidth) { start(); seen.disconnect() } }, 60)
    return () => { clearTimeout(now); seen.disconnect(); resize?.disconnect(); chart.current?.dispose(); chart.current = null; chartRef?.(null) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [still])

  useEffect(() => {
    chart.current?.setOption({ ...option, ...(still && { animation: false }) }, replace ? { notMerge: true } : { replaceMerge: ['series', 'graphic', 'visualMap'] })
  }, [option, replace, still])

  return <div ref={box} role="img" aria-label={label} style={{ height, width: '100%' }} className={onClick && '[&_canvas]:cursor-pointer'} />
}

const save = (url: string, name: string) => { const a = document.createElement('a'); a.href = url; a.download = name; a.click() }
const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
const csvCell = (v: unknown) => { const s = String(v ?? ''); const safe = /^[=+@\t]|^-(?![\d.])/.test(s) ? `'${s}` : s; return /[",\n]/.test(safe) ? `"${safe.replaceAll('"', '""')}"` : safe }

export interface FigureProps {
  title: string; note?: ReactNode; build: () => Option; deps: unknown[]; table?: () => Table; read?: ReactNode; height?: number; actions?: ReactNode; className?: string
  onClick?: (p: Option) => void; replace?: boolean; bare?: boolean; children?: ReactNode
}

/** Chart with a title, reading guide and the shared tools: data table, CSV, image and full screen. */
export function Figure({ title, note, build, deps, table, read, height = 320, actions, className, onClick, replace, bare, children }: FigureProps) {
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const option = useMemo(build, deps)
  const root = useRef<HTMLElement>(null)
  const chart = useRef<Chart | null>(null)
  const [full, setFull] = useState(false)
  const [asTable, setAsTable] = useState(false)

  useEffect(() => {
    const sync = () => setFull(document.fullscreenElement === root.current && root.current !== null)
    const escape = (e: KeyboardEvent) => { if (e.key === 'Escape') setFull(false) }
    document.addEventListener('fullscreenchange', sync)
    document.addEventListener('keydown', escape)
    return () => { document.removeEventListener('fullscreenchange', sync); document.removeEventListener('keydown', escape) }
  }, [])

  const toggleFull = async () => {
    if (full) { if (document.fullscreenElement === root.current) await document.exitFullscreen().catch(() => undefined); setFull(false); return }
    try { await root.current!.requestFullscreen() } catch { setFull(true) }
  }
  const downloadCsv = () => { const t = table!(); save(URL.createObjectURL(new Blob(['\ufeff' + [t.columns, ...t.rows].map((r) => r.map(csvCell).join(',')).join('\n')], { type: 'text/csv' })), `${slug(title)}.csv`) }
  const downloadImage = () => { if (chart.current) save(chart.current.getDataURL({ type: 'png', pixelRatio: 2, backgroundColor: C.surface }), `${slug(title)}.png`) }
  const tool = (icon: IconName, name: string, run: () => void, pressed?: boolean) => <button type="button" className="icon-btn" title={name} aria-label={`${name}: ${title}`} aria-pressed={pressed} onClick={run}><Icon name={icon} size={16} /></button>
  const data = asTable && table ? table() : null

  return (
    <figure ref={root as never} className={cx(bare ? 'relative' : 'panel p-4 sm:p-5', 'group flex min-w-0 flex-col', full && 'fixed inset-0 z-[80] overflow-auto !rounded-none !border-0 bg-panel !p-8', className)}>
      <div className="mb-3 flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
        <figcaption className="min-w-[min(100%,165px)] flex-1"><h3 className={full ? 'text-xl' : 'text-[15.5px] leading-snug'}>{title}</h3>{note && <p className="mt-0.5 text-[13px] leading-snug text-ink-3">{note}</p>}</figcaption>
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-x-3 gap-y-2">
          {actions}
          <div className="no-print -mr-1.5 flex">
            {table && tool('table', asTable ? 'Show chart' : 'Show data table', () => setAsTable(!asTable), asTable)}
            {table && tool('csv', 'Download CSV', downloadCsv)}
            {!asTable && tool('image', 'Download image', downloadImage)}
            {tool(full ? 'shrink' : 'fullscreen', full ? 'Exit full screen' : 'Full screen', () => void toggleFull())}
          </div>
        </div>
      </div>
      {data ? (
        <div className="overflow-auto" style={{ height: full ? 'calc(100vh - 190px)' : height }} tabIndex={0} aria-label={`${title}, data`}>
          <table className="table"><thead><tr>{data.columns.map((c, i) => <th key={c} className={cx('sticky top-0 bg-panel', typeof data.rows[0]?.[i] === 'number' && 'num')}>{c}</th>)}</tr></thead>
            <tbody>{data.rows.slice(-1500).map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className={typeof v === 'number' ? 'num' : ''}>{typeof v === 'number' ? Number(v.toFixed(4)) : v ?? 'n/a'}</td>)}</tr>)}</tbody></table>
        </div>
      ) : <Plot option={option} height={full ? 'calc(100vh - 210px)' : height} label={`${title}. ${table ? 'Use the data table button for the values.' : ''}`} onClick={onClick} chartRef={(c) => { chart.current = c }} replace={replace} />}
      {children}
      {read && <p className="mt-3 border-t border-line pt-3 text-[13.5px] leading-relaxed">{read}</p>}
    </figure>
  )
}
