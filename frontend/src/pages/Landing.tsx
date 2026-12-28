import { motion } from 'motion/react'
import { Link } from 'react-router-dom'
import { Stages } from '../components/Boot'
import { Globe } from '../components/Globe'
import { HeroChart } from '../components/HeroChart'
import { Icon } from '../components/Icons'
import { Logo } from '../components/Logo'
import { Pipeline } from '../components/Pipeline'
import { DataState, ThemeButton } from '../components/Shell'
import { Spark } from '../components/Spark'
import { Change, Counter, Go, Reveal, RiskTag, Skeleton } from '../components/ui'
import { useApi, usePlatform } from '../lib/api'
import { day, inr, num, pct, signed, usd } from '../lib/format'
import { C } from '../lib/palette'
import type { IndiaData, LongForecast, NlpLab, Overview, ShortLab, WorldMap } from '../lib/types'

const rise = (delay: number) => ({ initial: { opacity: 0, y: 16 }, animate: { opacity: 1, y: 0 }, transition: { delay, duration: 0.65, ease: [0.22, 1, 0.36, 1] as const } })

export default function Landing() {
  const { status } = usePlatform()
  const overview = useApi<Overview>('overview').data, outlook = useApi<LongForecast>('forecast/long').data, map = useApi<WorldMap>('map').data
  const india = useApi<IndiaData>('india').data
  const lab = useApi<ShortLab>('lab/short').data, nlp = useApi<NlpLab>('lab/nlp').data
  return (
    <div className="overflow-x-clip">
      <section className="relative flex min-h-dvh flex-col">
        <header className="relative z-10 mx-auto flex h-[72px] w-full max-w-[1400px] items-center gap-6 px-5 sm:px-8">
          <Logo animate size={32} />
          <nav aria-label="Main" className="ml-auto hidden gap-7 text-[14.5px] md:flex">{[['/forecast', 'Forecast'], ['/map', 'World map'], ['/scenarios', 'Scenarios'], ['/lab', 'Model Lab'], ['/present', 'Presentation']].map(([to, label]) => <Link key={to} to={to} className="text-ink-2 transition-colors hover:text-ink">{label}</Link>)}</nav>
          <span className="ml-auto flex items-center gap-3 md:ml-0"><ThemeButton /><Link to="/dashboard" className="btn">Dashboard</Link></span>
        </header>
        <div className="relative z-10 mx-auto w-full max-w-[1400px] px-5 pt-[clamp(20px,5vh,64px)] sm:px-8 pointer-events-none">
          <motion.h1 {...rise(0.15)} className="max-w-[15ch] text-[clamp(38px,5.6vw,76px)] leading-[1.02] tracking-[-0.04em]">Oil has one price today and a range of futures.</motion.h1>
          <motion.p {...rise(0.32)} className="mt-5 max-w-[52ch] text-[clamp(16px,1.25vw,18.5px)] leading-relaxed">GeoCognitive reads markets and news, forecasts crude oil with ranges tested on years the models never saw, and works out what each price means at an Indian petrol pump.</motion.p>
          <motion.div {...rise(0.48)} className="pointer-events-auto mt-7 flex flex-wrap items-center gap-3">
            <Link to="/dashboard" className="btn btn-primary !min-h-11 !px-5">Open the dashboard<Icon name="right" size={16} strokeWidth={2} /></Link>
            <a href="#how" className="btn !min-h-11 !px-5">See how it works</a>
          </motion.div>
          {!status?.ready && <motion.div {...rise(0.7)} className="mt-8"><Stages row /></motion.div>}
        </div>
        <div className="relative mt-auto h-[clamp(300px,47vh,540px)] w-full md:-mt-[clamp(10px,5vh,60px)]">{overview && outlook && <HeroChart overview={overview} outlook={outlook} />}</div>
        <div className="relative z-10 border-y border-line bg-bg">
          <div className="no-scrollbar mx-auto flex max-w-[1400px] items-stretch gap-0 divide-x divide-line overflow-x-auto px-5 sm:px-8">
            {overview ? overview.quotes.map((q) => (
              <div key={q.key} className="flex min-w-[215px] flex-1 items-center justify-between gap-4 px-5 py-4 first:pl-0">
                <div><div className="text-[13px] text-ink-3">{q.label}</div><div className="mt-0.5 flex items-baseline gap-2.5"><Counter value={q.value} format={(v) => (q.unit.startsWith('$') ? usd(v) : q.unit === '₹' ? inr(v) : pct(v))} className="text-[19px] font-semibold text-ink" /><Change value={q.change} className="text-[13px]" /></div></div>
                <Spark values={q.spark} colour={C.ink3} width={64} height={28} />
              </div>
            )) : [0, 1, 2, 3].map((i) => <div key={i} className="min-w-[215px] flex-1 px-5 py-4 first:pl-0"><Skeleton className="h-11" /></div>)}
            <div className="flex min-w-[200px] flex-col justify-center px-5 py-4 pr-0"><DataState /><span className="mt-1 text-[13px] text-ink-3">Yahoo Finance, daily bars</span></div>
          </div>
        </div>
      </section>

      <section id="purpose" className="mx-auto max-w-[1400px] scroll-mt-8 px-5 pt-24 sm:px-8">
        <Reveal><h2 className="max-w-[24ch] text-[clamp(27px,3.1vw,40px)] leading-[1.1] tracking-[-0.03em]">What it helps you decide</h2><p className="mt-3 max-w-[62ch]">India imports most of its crude, so a jump in the oil price ends up in fuel bills here. GeoCognitive shows how far prices could move, what is pushing them and what that means in rupees.</p></Reveal>
        <div className="mt-10 grid gap-x-12 gap-y-10 md:grid-cols-3">
          {[
            { who: 'Drivers and transport firms', ask: 'What could petrol and diesel cost in six weeks?', answer: india && `Petrol ${inr(india.outlook.petrol.at(-1)![0], 0)} to ${inr(india.outlook.petrol.at(-1)![2], 0)} and diesel ${inr(india.outlook.diesel.at(-1)![0], 0)} to ${inr(india.outlook.diesel.at(-1)![2], 0)} a litre in Delhi if crude is fully passed on, 80% range.`, to: '/india', link: 'See the fuel forecast' },
            { who: 'Importers and refiners', ask: 'How big a price swing should we plan for?', answer: overview && `WTI at ${usd(overview.forecast.lo80, 0)} to ${usd(overview.forecast.hi80, 0)} a barrel in 30 trading days, 80% range.`, to: '/forecast', link: 'See the crude forecast' },
            { who: 'Planners and analysts', ask: 'What if a strait closes or the rupee slides?', answer: india && `Every $1 on crude adds about $${num(india.bill_per_usd.usd_billion)} billion a year to India's import bill. Test the shock before it happens.`, to: '/scenarios', link: 'Run a scenario' },
          ].map((r, i) => (
            <Reveal key={r.who} delay={i * 0.08}><div className="border-t border-line-strong pt-5"><p className="text-[14px] text-ink-3">{r.who}</p><h3 className="mt-1 text-[19px] leading-snug">{r.ask}</h3>{r.answer ? <p className="mt-2 max-w-[42ch]">{r.answer}</p> : <Skeleton className="mt-2 h-12" />}<Go to={r.to} className="mt-3">{r.link}</Go></div></Reveal>
          ))}
        </div>
      </section>

      <section id="how" className="mx-auto max-w-[1400px] scroll-mt-8 px-5 py-24 sm:px-8">
        <Reveal><h2 className="max-w-[24ch] text-[clamp(27px,3.1vw,40px)] leading-[1.1] tracking-[-0.03em]">From raw prices to a litre of petrol</h2><p className="mt-3 max-w-[62ch]">Eight steps run every time the data refreshes. The figures under each step are what it produced just now.</p></Reveal>
        <Reveal delay={0.1} className="mt-12"><Pipeline /></Reveal>
      </section>

      <section className="border-y border-line bg-panel">
        <div className="mx-auto grid max-w-[1400px] items-center gap-10 px-5 py-20 sm:px-8 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)]">
          <Reveal className="mx-auto w-full max-w-[600px]">{map ? <Globe map={map} /> : <Skeleton className="aspect-square !rounded-full" />}</Reveal>
          <Reveal delay={0.1}>
            <h2 className="max-w-[20ch] text-[clamp(27px,3.1vw,40px)] leading-[1.1] tracking-[-0.03em]">A few straits decide what India pays</h2>
            <p className="mt-3 max-w-[56ch]">India imports {map ? pct(map.imports.dependence_pct) : 'most'} of its crude. The 2026 conflict with Iran cut oil flows through the Strait of Hormuz to less than a quarter of their earlier level within two quarters.</p>
            {map && <table className="table mt-6 max-w-[520px]"><caption className="sr-only">Oil flow through chokepoints</caption><thead><tr><th>Oil flow, million barrels a day</th><th className="num">4Q25</th><th className="num">2Q26</th><th className="num">3Q26</th></tr></thead>
              <tbody>{map.chokepoints.items.slice(0, 4).map((c) => <tr key={c.name}><td className="strong">{c.name}</td><td className="num">{num(c.flow[2], 1)}</td><td className="num">{num(c.flow[4], 1)}</td><td className="num">{num(c.flow[5], 1)}</td></tr>)}</tbody></table>}
            <p className="mt-3 text-[13px] text-ink-3">Source: US Energy Information Administration, 8 December 2026.</p>
            <div className="mt-5 flex flex-wrap gap-x-6 gap-y-2"><Go to="/map">Explore the map</Go><Go to="/scenarios">Close the strait in a simulation</Go></div>
          </Reveal>
        </div>
      </section>

      <section className="mx-auto max-w-[1400px] px-5 py-24 sm:px-8">
        <Reveal><h2 className="max-w-[26ch] text-[clamp(27px,3.1vw,40px)] leading-[1.1] tracking-[-0.03em]">Results, including the ones that disappoint</h2></Reveal>
        <div className="mt-10 grid gap-x-12 gap-y-10 md:grid-cols-3">
          {[
            { value: lab?.intervals.v4_95.mean_coverage, format: (v: number) => pct(v, 1), title: 'of outcomes stayed inside the 95% range', text: lab ? `Measured on ${lab.protocol.n_test} trading days after ${day(lab.protocol.test_start)}. This is the part the platform does well.` : '', to: '/lab?tab=range', link: 'Check the ranges' },
            { value: lab?.metrics.ensemble['30'].skill_rmse, format: (v: number) => signed(v, 2), title: 'against "no change" at 30 days', text: lab ? `The centre line only ties a random walk. The previous version was ${num(Math.abs(lab.metrics.v3_lstm['30'].skill_rmse), 1)}% worse than one.` : '', to: '/lab?tab=accuracy', link: 'See every error' },
            { value: nlp?.independent.v4.accuracy, format: (v: number) => pct(v, 1), title: 'of labelled headlines read correctly', text: nlp ? `Up from ${pct(nlp.independent.v3.accuracy)} before, on ${nlp.independent.v4.n} oil headlines labelled by people. Three classes, so guessing gives about 33%.` : '', to: '/lab?tab=news', link: 'Read the mistakes' },
          ].map((r, i) => (
            <Reveal key={r.title} delay={i * 0.08}><div className="border-t border-line-strong pt-5">
              {r.value !== undefined ? <Counter value={r.value} format={r.format} className="text-[46px] font-semibold leading-none tracking-[-0.04em] text-ink" /> : <Skeleton className="h-11 w-40" />}
              <h3 className="mt-3 text-[17px]">{r.title}</h3><p className="mt-1.5 max-w-[42ch]">{r.text}</p><Go to={r.to} className="mt-3">{r.link}</Go></div></Reveal>
          ))}
        </div>
      </section>

      <section className="border-t border-line">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-end justify-between gap-8 px-5 py-20 sm:px-8">
          <Reveal><h2 className="max-w-[22ch] text-[clamp(27px,3.1vw,40px)] leading-[1.1] tracking-[-0.03em]">{overview ? `WTI is ${usd(overview.spot)}. See where it could go.` : 'See where crude could go.'}</h2>
            {overview?.news && <p className="mt-3 flex flex-wrap items-center gap-x-2">News risk now: <RiskTag level={overview.news.level} /> at {num(overview.news.risk)}</p>}</Reveal>
          <Reveal delay={0.08} className="flex flex-wrap gap-3"><Link to="/dashboard" className="btn btn-primary !min-h-11 !px-5">Open the dashboard</Link><Link to="/present" className="btn !min-h-11 !px-5"><Icon name="present" size={17} />Start the presentation</Link></Reveal>
        </div>
        <footer className="border-t border-line"><p className="mx-auto max-w-[1400px] px-5 py-6 text-[13px] text-ink-3 sm:px-8">An academic project. Forecasts and scenarios are for study and are not investment advice. Data: Yahoo Finance, EIA, PPAC, Caldara and Iacoviello GPR index, Google News.</p></footer>
      </section>
    </div>
  )
}
