import { motion } from 'motion/react'
import { usePlatform } from '../lib/api'
import { Icon } from './Icons'
import { Mark } from './Logo'
import { cx } from './ui'

/** Start-up progress, stage by stage, as reported by the server. */
export function Stages({ row = false }: { row?: boolean }) {
  const { status, unreachable } = usePlatform()
  if (unreachable && !status) return <p role="alert" className="flex items-center gap-2 text-ink"><Icon name="alert" className="text-amber-ink" />The GeoCognitive server is not answering. Check that its window is still open.</p>
  const stages = status?.stages ?? []
  return (
    <ul className={cx(row ? 'flex flex-wrap gap-x-6 gap-y-2' : 'grid gap-2.5')} aria-live="polite">
      {stages.map((s) => (
        <li key={s.key} className={cx('flex items-center gap-2.5 text-[14px]', s.state === 'waiting' ? 'text-ink-3' : 'text-ink')}>
          <span className={cx('grid h-4 w-4 place-items-center rounded-full border', s.state === 'done' ? 'border-teal bg-teal text-bg' : s.state === 'failed' ? 'border-down text-down' : s.state === 'running' ? 'border-blue' : 'border-line-strong')}>
            {s.state === 'done' && <Icon name="check" size={11} strokeWidth={3} />}{s.state === 'running' && <span className="live-dot h-1.5 w-1.5 rounded-full bg-blue" />}{s.state === 'failed' && <Icon name="close" size={10} strokeWidth={3} />}
          </span>
          {s.label}{s.state === 'done' && s.seconds !== null && !row && <span className="tnum ml-auto text-[13px] text-ink-3">{s.seconds.toFixed(1)} s</span>}
        </li>
      ))}
    </ul>
  )
}

export function Boot() {
  const { status } = usePlatform()
  const stages = status?.stages ?? []
  const done = stages.filter((s) => s.state === 'done').length
  return (
    <div className="mx-auto grid w-full max-w-sm place-items-stretch gap-6 px-6 py-24">
      <Mark size={56} animate />
      <div><h1 className="text-xl">Loading the models</h1><p className="mt-1 text-[14px]">Prices and forecasts open first. The language model follows a few seconds later.</p></div>
      <div className="h-1 overflow-hidden rounded-full bg-line"><motion.div className="h-full bg-blue" animate={{ width: `${stages.length ? Math.max(6, (done / 5) * 100) : 4}%` }} transition={{ duration: 0.5 }} /></div>
      <Stages />
      {status?.error && !status.ready && <p role="alert" className="text-[14px] text-down">{status.error}</p>}
    </div>
  )
}
