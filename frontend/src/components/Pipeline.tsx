import { AnimatePresence, motion, useInView, useReducedMotion } from 'motion/react'
import { useEffect, useRef, useState } from 'react'
import { useApi, usePlatform } from '../lib/api'
import { day, inr, num, usd } from '../lib/format'
import type { DataReport, Overview, ShortForecast } from '../lib/types'
import { Icon, type IconName } from './Icons'
import { cx } from './ui'

/** The eight stages of a forecast, each showing what it produced just now. */
export function Pipeline({ large = false }: { large?: boolean }) {
  const { status } = usePlatform()
  const o = useApi<Overview>('overview').data, s = useApi<ShortForecast>('forecast/short').data, d = useApi<DataReport>('lab/data').data
  const [active, setActive] = useState(0)
  const [held, setHeld] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const seen = useInView(box, { amount: 0.4 })
  const still = useReducedMotion()
  useEffect(() => { if (!seen || held || still) return; const t = setInterval(() => setActive((a) => (a + 1) % 8), 3200); return () => clearInterval(t) }, [seen, held, still])

  const steps: { icon: IconName; title: string; value: string; text: string }[] = [
    { icon: 'market', title: 'Market data', value: status?.series ? `${status.series.length} price series` : '...', text: `Daily prices for crude, products, gas, metals, currencies, equities and volatility, up to ${day(status?.last_price_date)}. Each download is checked for gaps, duplicates and impossible values.` },
    { icon: 'clean', title: 'Preprocessing', value: d ? `${d.features.length} features a day` : '...', text: 'Series are aligned so a day only sees what was published by its close. Late-settling markets are used one day later. Prices become returns, trends, volatility and spreads.' },
    { icon: 'news', title: 'News reading', value: o?.news ? `${o.news.count} headlines` : 'loading', text: 'FinBERT turns each headline into a numeric reading. A classifier trained on human-labelled headlines converts that into the likely effect on crude.' },
    { icon: 'risk', title: 'Risk', value: o?.news ? `news ${num(o.news.risk)}` : 'loading', text: `News risk is a recency-weighted average of headline scores. The options market gives a second opinion${s ? `, now at ${num(s.market_risk)} on a 0 to 1 scale` : ''}.` },
    { icon: 'brain', title: 'Models', value: s ? `${s.members.length} forecasters` : '...', text: 'Ridge regression, an LSTM with attention and a transformer each forecast the next 30 trading days. They were the most useful of 15 candidates.' },
    { icon: 'merge', title: 'Ensemble', value: s ? `${Math.round(s.stack_total * 100)}% on models` : '...', text: `Weights come from years the models had not seen. Those years supported leaving ${s ? Math.round((1 - s.stack_total) * 100) : 85}% on "no change", because oil is close to a random walk.` },
    { icon: 'forecast', title: 'Forecast', value: o ? `${usd(o.forecast.lo80, 0)} to ${usd(o.forecast.hi80, 0)}` : '...', text: 'A volatility model with option prices sets the width of the range. The figure is the 80% range for WTI in 30 trading days.' },
    { icon: 'india', title: 'India', value: o ? `petrol ${inr(o.linked.petrol, 0)}` : '...', text: 'Crude and the rupee are converted into a litre of petrol or diesel with the published excise, commission and VAT. The figure assumes full pass-through.' },
  ]
  return (
    <div ref={box} onPointerEnter={() => setHeld(true)} onPointerLeave={() => setHeld(false)}>
      <ol className="relative grid grid-cols-2 gap-y-6 sm:grid-cols-4 lg:grid-cols-8">
        <svg className="absolute left-[6.25%] top-[27px] hidden h-1 w-[87.5%] lg:block" aria-hidden="true"><line x1="0" x2="100%" y1="2" y2="2" stroke="var(--color-line-strong)" strokeWidth="1.5" /><line x1="0" x2="100%" y1="2" y2="2" stroke="#5b91ff" strokeWidth="1.8" className="flow-line" /></svg>
        {steps.map((step, i) => (
          <li key={step.title} className="relative text-center">
            <button type="button" aria-pressed={active === i} onClick={() => { setActive(i); setHeld(true) }} onFocus={() => setActive(i)} className="group w-full px-1">
              <motion.span className={cx('mx-auto grid place-items-center rounded-full border bg-panel transition-colors duration-300', large ? 'h-[60px] w-[60px]' : 'h-[54px] w-[54px]', active === i ? 'border-blue text-ink' : 'border-line-strong text-ink-3 group-hover:text-ink-2')} initial={{ opacity: 0, scale: 0.7 }} whileInView={{ opacity: 1, scale: 1 }} viewport={{ once: true }} transition={{ delay: i * 0.08, duration: 0.45 }}><Icon name={step.icon} size={22} /></motion.span>
              <span className="mt-3 block text-[14.5px] font-medium text-ink">{step.title}</span><span className="tnum block text-[13px] text-ink-3">{step.value}</span>
            </button>
          </li>
        ))}
      </ol>
      <div className="mx-auto mt-6 min-h-[76px] max-w-[70ch] text-center" aria-live={held ? 'polite' : 'off'}>
        <AnimatePresence mode="wait"><motion.p key={active} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.22 }} className={large ? 'text-[17px]' : ''}>{steps[active].text}</motion.p></AnimatePresence>
      </div>
    </div>
  )
}
