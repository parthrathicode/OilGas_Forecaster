import { motion } from 'motion/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { month, usd } from '../lib/format'
import { C, pick } from '../lib/palette'
import type { LongForecast, Overview } from '../lib/types'

const TURNS = [{ date: '2022-03-08', text: 'Russia invades Ukraine' }, { date: '2026-04-07', text: 'Hormuz flows collapse' }]

/** Five years of observed WTI flowing into the three-year forecast range, on one true time scale. */
export function HeroChart({ overview, outlook }: { overview: Overview; outlook: LongForecast }) {
  const box = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [hover, setHover] = useState<number | null>(null)
  useEffect(() => { const o = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height })); o.observe(box.current!); return () => o.disconnect() }, [])

  const g = useMemo(() => {
    const { w, h } = size
    if (!w) return null
    const past = overview.history.date.map((d, i) => ({ t: Date.parse(d), v: overview.history.price[i], d }))
    const start = past[0].t, now = past.at(-1)!.t, end = Date.parse(outlook.date.at(-1)!)
    const right = w < 700 ? 8 : 120
    const top = Math.max(...past.map((p) => p.v), ...outlook.q90) * 1.02, floor = Math.min(...past.map((p) => p.v), ...outlook.q10) * 0.9
    const x = (t: number) => ((t - start) / (end - start)) * (w - right), y = (v: number) => h - 26 - ((v - floor) / (top - floor)) * (h - 40)
    const path = (points: [number, number][]) => points.map(([a, b], i) => `${i ? 'L' : 'M'}${a.toFixed(1)} ${b.toFixed(1)}`).join('')
    const future = outlook.date.map((d, i) => ({ t: Date.parse(d), d, i }))
    const origin: [number, number] = [x(now), y(outlook.spot)]
    const area = (lo: number[], hi: number[]) => `${path([origin, ...future.map((f) => [x(f.t), y(hi[f.i])] as [number, number])])}${future.slice().reverse().map((f) => `L${x(f.t).toFixed(1)} ${y(lo[f.i]).toFixed(1)}`).join('')}Z`
    return { x, y, past, future, origin, start, now, end, right, line: path(past.map((p) => [x(p.t), y(p.v)])), wide: area(outlook.q10, outlook.q90), inner: area(outlook.q25, outlook.q75), mid: path([origin, ...future.map((f) => [x(f.t), y(outlook.path[f.i])] as [number, number])]) }
  }, [size, overview, outlook])

  const point = g && hover !== null ? (() => {
    const t = g.start + (hover / (size.w - g.right)) * (g.end - g.start)
    if (t > g.end) return null
    if (t <= g.now) { const p = g.past.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a)); return { px: g.x(p.t), py: g.y(p.v), title: new Date(p.t).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }), value: usd(p.v), note: 'WTI close' } }
    const f = g.future.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a))
    return { px: g.x(f.t), py: g.y(outlook.path[f.i]), title: month(f.d), value: `${usd(outlook.q10[f.i], 0)} to ${usd(outlook.q90[f.i], 0)}`, note: `80% range, centre ${usd(outlook.price[f.i], 0)}. The line is one simulated route` }
  })() : null
  const last = outlook.q90.length - 1

  return (
    <div ref={box} className="absolute inset-0 touch-pan-y" onPointerMove={(e) => setHover(e.clientX - e.currentTarget.getBoundingClientRect().left)} onPointerLeave={() => setHover(null)}
      role="img" aria-label={`WTI crude since ${month(overview.history.date[0])}, now ${usd(overview.spot)}, with the forecast range for the next three years: ${usd(outlook.q10[last], 0)} to ${usd(outlook.q90[last], 0)} by ${month(outlook.date[last])}.`}>
      {g && (
        <svg width={size.w} height={size.h} className="block overflow-visible">
          <defs>
            <linearGradient id="hero-fade" x1="0" x2="1"><stop offset="0" stopColor={C.observed} stopOpacity="0.12" /><stop offset="0.32" stopColor={C.observed} /></linearGradient>
            <linearGradient id="hero-fan" x1="0" x2="1"><stop offset="0" stopColor={C.forecast} stopOpacity="0.55" /><stop offset="1" stopColor={C.forecast} stopOpacity="0.2" /></linearGradient>
          </defs>
          {[{ d: g.wide, delay: 1.75 }, { d: g.inner, delay: 1.95 }].map((a, i) => (
            <motion.path key={i} d={a.d} fill="url(#hero-fan)" style={{ transformOrigin: `${g.origin[0]}px ${g.origin[1]}px`, transformBox: 'view-box' }} initial={{ scaleX: 0, scaleY: 0.1, opacity: 0 }} animate={{ scaleX: 1, scaleY: 1, opacity: 1 }} transition={{ delay: a.delay, duration: 1.15, ease: [0.22, 1, 0.36, 1] }} />
          ))}
          <motion.path d={g.line} fill="none" stroke="url(#hero-fade)" strokeWidth="1.9" strokeLinejoin="round" initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ delay: 0.25, duration: 1.6, ease: [0.5, 0, 0.3, 1] }} />
          <motion.path d={g.mid} fill="none" stroke={pick('#a9c5ff', '#1f56c9')} strokeWidth="2" strokeLinejoin="round" initial={{ pathLength: 0, opacity: 0 }} animate={{ pathLength: 1, opacity: 1 }} transition={{ delay: 1.95, duration: 1 }} />
          <motion.circle cx={g.origin[0]} cy={g.origin[1]} r="4.5" fill={C.ink} initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ delay: 1.75, duration: 0.35 }} />
          {size.w > 760 && !point && TURNS.map((t, i) => { const p = g.past.find((q) => q.d >= t.date); return p && p !== g.past[0] ? (
            <motion.g key={t.date} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 2.3 + i * 0.15 }}><line x1={g.x(p.t)} x2={g.x(p.t)} y1={g.y(p.v) - 6} y2={g.y(p.v) - 24} stroke={C.ink3} /><text x={Math.max(g.x(p.t), 96)} y={g.y(p.v) - 31} textAnchor="middle" fill={C.ink2} fontSize="12.5">{t.text}</text></motion.g>) : null })}
          {size.w > 700 && <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 2.6 }} fontSize="13" fill={C.ink2}>
            <text x={g.x(g.end) + 10} y={g.y(outlook.q90[last]) + 4}>{usd(outlook.q90[last], 0)}</text><text x={g.x(g.end) + 10} y={g.y(outlook.price[last]) + 4} fill={C.ink} fontWeight="600">{usd(outlook.price[last], 0)} centre</text><text x={g.x(g.end) + 10} y={g.y(outlook.q10[last]) + 4}>{usd(outlook.q10[last], 0)}</text></motion.g>}
          <text x={g.origin[0]} y={size.h - 6} textAnchor="middle" fill={C.ink2} fontSize="12.5">Today</text><text x={g.x(g.end)} y={size.h - 6} textAnchor="end" fill={C.ink3} fontSize="12.5">{month(outlook.date[last])}</text>
          {point && <g pointerEvents="none"><line x1={point.px} x2={point.px} y1="0" y2={size.h - 22} stroke={C.muted} /><circle cx={point.px} cy={point.py} r="4.5" fill={C.surface} stroke={C.ink} strokeWidth="2" /></g>}
        </svg>
      )}
      {point && <div className="glass pointer-events-none absolute rounded-lg px-3 py-2" style={{ left: Math.min(Math.max(point.px + 14, 0), size.w - 190), top: Math.max(point.py - 90, 4) }}><div className="text-[12.5px] text-ink-3">{point.title}</div><div className="tnum text-[17px] font-semibold text-ink">{point.value}</div><div className="text-[12.5px]">{point.note}</div></div>}
    </div>
  )
}
