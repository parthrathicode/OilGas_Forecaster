import { animate, motion, useInView, useReducedMotion } from 'motion/react'
import { useEffect, useId, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { signed } from '../lib/format'
import { RISK_COLOURS } from '../lib/palette'
import type { Direction } from '../lib/types'
import { Icon, type IconName } from './Icons'

export const cx = (...parts: (string | false | null | undefined)[]) => parts.filter(Boolean).join(' ')
const EASE = [0.22, 1, 0.36, 1] as const

/** Fades content up once when it scrolls into view. */
export function Reveal({ children, delay = 0, className, y = 14 }: { children: ReactNode; delay?: number; className?: string; y?: number }) {
  return (
    <motion.div className={className} initial={{ opacity: 0, y }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: '0px 0px -40px 0px' }} transition={{ duration: 0.55, delay, ease: EASE }}>
      {children}
    </motion.div>
  )
}

/** Counts to its value when first seen and glides to new values afterwards. */
export function Counter({ value, format, className }: { value: number; format: (v: number) => string; className?: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const seen = useInView(ref, { once: true })
  const still = useReducedMotion()
  const from = useRef<number | null>(null)
  const show = useRef(format)
  show.current = format
  useEffect(() => {
    const node = ref.current
    if (!node || !seen) return
    if (still || document.hidden) { node.textContent = show.current(value); from.current = value; return }
    const controls = animate(from.current ?? value * 0.9, value, { duration: from.current === null ? 0.9 : 0.45, ease: 'easeOut', onUpdate: (v) => { node.textContent = show.current(v); from.current = v } })
    return () => { controls.stop(); node.textContent = show.current(value) }
  }, [value, seen, still])
  return <span ref={ref} className={cx('tnum', className)}>{format(value)}</span>
}

export function Page({ title, intro, actions, children }: { title: string; intro: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <div className="mx-auto w-full max-w-[1480px] px-4 pb-20 pt-6 sm:px-6 lg:px-8">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
        <div className="max-w-[68ch]">
          <h1 className="text-[27px] leading-tight sm:text-[30px]">{title}</h1>
          <p className="mt-1.5">{intro}</p>
        </div>
        {actions}
      </header>
      {children}
    </div>
  )
}

export function Section({ title, intro, children, className, actions }: { title: string; intro?: ReactNode; children: ReactNode; className?: string; actions?: ReactNode }) {
  return (
    <section className={cx('mt-12', className)}>
      <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-[72ch]">
          <h2 className="text-xl">{title}</h2>
          {intro && <p className="mt-1">{intro}</p>}
        </div>
        {actions}
      </div>
      {children}
    </section>
  )
}

export function Panel({ title, note, children, className, actions }: { title?: ReactNode; note?: ReactNode; children: ReactNode; className?: string; actions?: ReactNode }) {
  return (
    <section className={cx('panel p-5', className)}>
      {(title || actions) && (
        <div className="mb-3 flex items-start justify-between gap-3">
          <div>{title && <h3 className="text-[15.5px]">{title}</h3>}{note && <p className="mt-0.5 text-[13px] text-ink-3">{note}</p>}</div>
          {actions}
        </div>
      )}
      {children}
    </section>
  )
}

/** Figures in one frame, separated by hairlines rather than boxed one by one. */
export function StatRow({ items, className }: { items: { label: ReactNode; value: ReactNode; note?: ReactNode; colour?: string }[]; className?: string }) {
  return (
    <dl className={cx('panel grid grid-cols-2 gap-px overflow-hidden bg-line md:auto-cols-fr md:grid-flow-col md:grid-cols-none', className)} style={{ background: 'var(--color-line)' }}>
      {items.map((s, i) => (
        <div key={i} className={cx('bg-panel px-5 py-4', items.length % 2 === 1 && i === items.length - 1 && 'col-span-2 md:col-span-1')}>
          <dt className="flex items-center gap-2 text-[13px] text-ink-3">{s.colour && <span className="h-2 w-2 rounded-full" style={{ background: s.colour }} />}{s.label}</dt>
          <dd className="tnum mt-1 text-[23px] font-semibold leading-tight tracking-[-0.02em] text-ink">{s.value}</dd>
          {s.note && <dd className="mt-1 text-[13px]">{s.note}</dd>}
        </div>
      ))}
    </dl>
  )
}

export function Change({ value, digits = 2, unit = '%', className }: { value: number; digits?: number; unit?: string; className?: string }) {
  const flat = Math.abs(value) < 10 ** -digits / 2
  return (
    <span className={cx('tnum inline-flex items-center gap-0.5 whitespace-nowrap', flat ? 'text-ink-3' : value > 0 ? 'text-up' : 'text-down', className)}>
      <Icon name={flat ? 'flat' : value > 0 ? 'up' : 'downArrow'} size={13} strokeWidth={2.2} />{signed(value, digits, unit)}
    </span>
  )
}

const DIRECTION: Record<Direction, { icon: IconName; text: string }> = { Bullish: { icon: 'up', text: 'text-up' }, Bearish: { icon: 'downArrow', text: 'text-down' }, Neutral: { icon: 'flat', text: 'text-ink-2' } }
export function DirectionTag({ value }: { value: Direction }) {
  const d = DIRECTION[value]
  return <span className={cx('inline-flex items-center gap-1 whitespace-nowrap text-[13px] font-medium', d.text)}><Icon name={d.icon} size={13} strokeWidth={2.2} />{value}</span>
}

export function RiskTag({ level }: { level: string }) {
  return <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-[13px] font-medium text-ink"><span className="h-2 w-2 rounded-[2px]" style={{ background: RISK_COLOURS[level] ?? 'var(--color-ink-3)' }} />{level}</span>
}

export function Segmented<T extends string>({ value, options, onChange, label, className }: { value: T; options: { value: T; label: ReactNode }[]; onChange: (v: T) => void; label: string; className?: string }) {
  const id = useId()
  const row = useRef<HTMLDivElement>(null)
  useEffect(() => {      // on narrow screens the row scrolls, so keep the chosen option in view
    const on = row.current?.querySelector<HTMLElement>('[aria-checked=true]')
    if (row.current && on) row.current.scrollLeft = on.offsetLeft - (row.current.clientWidth - on.offsetWidth) / 2
  }, [value])
  return (
    <div ref={row} role="radiogroup" aria-label={label} className={cx('no-scrollbar relative inline-flex max-w-full overflow-x-auto rounded-lg border border-line bg-bg p-[3px]', className)}>
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={value === o.value} onClick={() => onChange(o.value)} className={cx('relative min-h-[30px] whitespace-nowrap rounded-md px-3 text-[13.5px] font-medium transition-colors', value === o.value ? 'text-ink' : 'text-ink-3 hover:text-ink-2')}>
          {value === o.value && <motion.span layoutId={id} className="absolute inset-0 rounded-md bg-hover" transition={{ duration: 0.28, ease: EASE }} />}
          <span className="relative">{o.label}</span>
        </button>
      ))}
    </div>
  )
}

export function Switch({ checked, onChange, label, disabled }: { checked: boolean; onChange: (v: boolean) => void; label: ReactNode; disabled?: boolean }) {
  return (
    <button type="button" role="switch" aria-checked={checked} disabled={disabled} onClick={() => onChange(!checked)} className="inline-flex min-h-8 items-center gap-2 whitespace-nowrap text-[13.5px] text-ink-2 hover:text-ink disabled:opacity-50">
      <span className={cx('flex h-[18px] w-8 items-center rounded-full p-0.5 transition-colors', checked ? 'justify-end bg-blue' : 'justify-start bg-line-strong')}><motion.span layout className="h-3.5 w-3.5 rounded-full bg-ink" transition={{ duration: 0.2 }} /></span>
      {label}
    </button>
  )
}

export function Slider({ label, value, min, max, step, onChange, format, help, colour }: { label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; format: (v: number) => string; help?: string; colour?: string }) {
  const id = useId()
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3"><label htmlFor={id} className="text-[13.5px] text-ink-2">{label}</label><output htmlFor={id} className="tnum text-[13.5px] font-medium text-ink">{format(value)}</output></div>
      <input id={id} type="range" min={min} max={max} step={step} value={value} aria-valuetext={format(value)} aria-describedby={help ? `${id}h` : undefined} onChange={(e) => onChange(Number(e.target.value))} style={{ '--fill': `${((value - min) / (max - min)) * 100}%`, ...(colour && { '--slider': colour }) } as CSSProperties} />
      {help && <p id={`${id}h`} className="-mt-0.5 text-[12.5px] leading-snug text-ink-3">{help}</p>}
    </div>
  )
}

export function Skeleton({ className, style }: { className?: string; style?: CSSProperties }) { return <div className={cx('skeleton', className)} style={style} aria-hidden="true" /> }

export function Failure({ message, retry }: { message: string; retry: () => void }) {
  return (
    <div role="alert" className="panel flex flex-wrap items-center gap-4 p-5">
      <Icon name="alert" className="text-amber-ink" /><p className="flex-1 text-ink">{message}</p><button className="btn" onClick={retry}><Icon name="refresh" size={16} />Try again</button>
    </div>
  )
}

/** Loading, failure and ready states for a page built on one endpoint. */
export function Load<T>({ from, children, height = 420 }: { from: { data: T | null; error: string; retry: () => void }; children: (data: T) => ReactNode; height?: number }) {
  if (from.data) return <>{children(from.data)}</>
  if (from.error) return <Failure message={from.error} retry={from.retry} />
  return <div role="status" aria-label="Loading" className="grid gap-4"><Skeleton className="h-24" /><Skeleton style={{ height }} /></div>
}

export function Go({ to, children, className }: { to: string; children: ReactNode; className?: string }) {
  return <Link to={to} className={cx('inline-flex items-center gap-1 text-[13.5px] font-medium text-blue-ink hover:underline', className)}>{children}<Icon name="right" size={14} strokeWidth={2} /></Link>
}

/** Half-circle gauge from 0 to 1. */
export function Gauge({ value, level, size = 210, label }: { value: number; level: string; size?: number; label: string }) {
  const R = 84, length = Math.PI * R
  const [turned, setTurned] = useState(false)
  useEffect(() => { const t = setTimeout(() => setTurned(true), 80); return () => clearTimeout(t) }, [])
  const bands: [number, number, string][] = [[0, 0.25, 'Minimal'], [0.25, 0.4, 'Low'], [0.4, 0.6, 'Moderate'], [0.6, 0.75, 'Elevated'], [0.75, 1, 'Critical']]
  return (
    <svg viewBox="0 0 200 122" width={size} className="mx-auto block max-w-full" role="img" aria-label={`${label}: ${value.toFixed(2)} out of 1, ${level}`}>
      {bands.map(([a, b, name]) => <path key={name} d="M16 106A84 84 0 0 1 184 106" fill="none" stroke={RISK_COLOURS[name]} strokeOpacity={name === level ? 1 : 0.28} strokeWidth="9" strokeDasharray={`${(b - a) * length - 2.5} ${length * 2}`} strokeDashoffset={-a * length} />)}
      <g style={{ transform: `rotate(${turned ? value * 180 : 0}deg)`, transformOrigin: '100px 106px', transition: 'transform 1.1s cubic-bezier(0.22, 1, 0.36, 1)' }}><path d="M40 106H27" stroke="var(--color-ink)" strokeWidth="3.4" strokeLinecap="round" /></g>
      <text x="100" y="98" textAnchor="middle" fill="var(--color-ink)" fontSize="36" fontWeight="600" letterSpacing="-1" className="tnum">{value.toFixed(2)}</text>
    </svg>
  )
}
