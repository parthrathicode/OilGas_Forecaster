import { motion } from 'motion/react'

const OUTER = 'M9 24C19 24 23 11.5 32 11.5a12.5 12.5 0 0 1 0 25C23 36.5 19 24 9 24Z'
const INNER = 'M9 24C20 24 24.5 18.4 32 18.4a5.6 5.6 0 0 1 0 11.2C24.5 29.6 20 24 9 24Z'

/** An oil drop on its side: today's price on the left, the widening range of forecasts on the right. */
export function Mark({ size = 32, animate = false }: { size?: number; animate?: boolean }) {
  const open = { initial: animate ? { scaleX: 0, scaleY: 0.2, opacity: 0 } : false, animate: { scaleX: 1, scaleY: 1, opacity: 1 }, style: { transformOrigin: '9px 24px', transformBox: 'view-box' as const } }
  return (
    <svg viewBox="0 0 48 48" width={size} height={size} aria-hidden="true">
      <motion.path d="M1.5 24H10" stroke="var(--color-ink)" strokeWidth="2.6" strokeLinecap="round" fill="none" initial={animate ? { pathLength: 0 } : false} animate={{ pathLength: 1 }} transition={{ duration: 0.4, ease: 'easeOut' }} />
      <motion.path d={OUTER} fill="#3e7bfa" {...open} transition={{ delay: 0.3, duration: 0.7, ease: [0.22, 1, 0.36, 1] }} />
      <motion.path d={INNER} fill="#cfe0ff" {...open} transition={{ delay: 0.48, duration: 0.7, ease: [0.22, 1, 0.36, 1] }} />
    </svg>
  )
}

export function Logo({ compact = false, animate = false, size = 30 }: { compact?: boolean; animate?: boolean; size?: number }) {
  return (
    <span className="inline-flex items-center gap-2">
      <Mark size={size} animate={animate} />
      {!compact && <motion.span className="text-[17px] font-semibold tracking-[-0.025em] text-ink" initial={animate ? { opacity: 0, x: -6 } : false} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.65, duration: 0.5 }}>GeoCognitive</motion.span>}
    </span>
  )
}
