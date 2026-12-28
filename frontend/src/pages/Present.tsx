import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Figure } from '../charts/Figure'
import { bars, lines } from '../charts/options'
import { Chat } from '../components/Chat'
import { HeroChart } from '../components/HeroChart'
import { Icon, type IconName } from '../components/Icons'
import { Mark } from '../components/Logo'
import { Pipeline } from '../components/Pipeline'
import { DataState } from '../components/Shell'
import { Change, Counter, cx, RiskTag, Segmented, Slider, Switch } from '../components/ui'
import { useApi, usePlatform } from '../lib/api'
import { day, inr, month, num, pct, signed, usd } from '../lib/format'
import { MODELS } from '../lib/models'
import { C } from '../lib/palette'
import type { DataReport, IndiaData, LongForecast, LongLab, MarketContext, NlpLab, Overview, ScenarioConfig, ShortForecast, ShortLab, WorldMap } from '../lib/types'
import { PriceChart } from './Dashboard'
import { fanTable, shortFan } from './Forecast'
import { waterfall } from './India'
import { Architecture, BeforeAfter, Calibration, Leaderboard } from './Lab'
import { Analyser } from './News'
import { longFan } from './Outlook'
import { Outcomes, scenarioFan, useScenario } from './Scenarios'

const up = (i: number) => ({ initial: { opacity: 0, y: 14 }, animate: { opacity: 1, y: 0 }, transition: { delay: 0.12 + i * 0.09, duration: 0.5, ease: [0.22, 1, 0.36, 1] as const } })
const TWO = 'grid gap-6 @4xl:grid-cols-2'

function Points({ items, large }: { items: [ReactNode, ReactNode][]; large?: boolean }) {
  return <dl className={cx('grid content-start', large ? 'gap-12 pt-4' : 'gap-9')}>{items.map(([a, b], i) => <motion.div key={i} {...up(i)} className="border-l-2 border-line-strong pl-6"><dt className={cx('font-medium leading-snug text-ink', large ? 'text-[27px] tracking-[-0.02em]' : 'text-[21px]')}>{a}</dt><dd className={cx('mt-1.5 leading-relaxed', large ? 'text-[20px]' : 'text-[17.5px]')}>{b}</dd></motion.div>)}</dl>
}
function Big({ items }: { items: { value: ReactNode; label: ReactNode }[] }) {
  return <dl className="grid content-start gap-10 pt-2">{items.map((s, i) => <motion.div key={i} {...up(i)}><dd className="tnum text-[54px] font-semibold leading-none tracking-[-0.04em] text-ink">{s.value}</dd><dt className="mt-2 max-w-[38ch] text-[17px]">{s.label}</dt></motion.div>)}</dl>
}

/* -------------------------------------------------------------- slides */
function Intro() {
  const o = useApi<Overview>('overview').data, l = useApi<LongForecast>('forecast/long').data
  return (
    <div className="relative flex h-full min-h-[560px] flex-col">
      <div className="relative z-10 pointer-events-none"><Mark size={74} animate /><motion.h2 {...up(1)} className="mt-6 text-[84px] leading-none tracking-[-0.05em]">GeoCognitive</motion.h2><motion.p {...up(2)} className="mt-4 text-[25px] text-ink">Energy Intelligence Platform</motion.p>
        <motion.p {...up(3)} className="mt-3 max-w-[50ch] text-[19px]">Forecasts crude oil from markets and news, says how sure it is, and shows what each price means for India.</motion.p></div>
      <div className="relative -mt-14 min-h-0 flex-1">{o && l && <HeroChart overview={o} outlook={l} />}</div>
    </div>
  )
}
function Problem() {
  const c = useApi<MarketContext>('context').data, s = useApi<ShortLab>('lab/short').data
  return (
    <div className={TWO}>
      <Points items={[['Prices jump without warning', s ? `Since August 2023, ${pct(s.big_move['30'].event_rate, 0)} of 30-day windows ended more than 10% away from where they began.` : '...'], ['A single predicted price hides the risk', 'A line on a chart looks certain. Whoever buys fuel needs the range of prices to prepare for, and the odds.'], ['The causes are scattered', 'Wars, OPEC meetings, exchange rates and demand arrive as headlines, not as columns in a table.'], ['Dollars a barrel are not rupees a litre', 'Taxes, margins and the rupee sit between the world price and the pump.']]} />
      {c && <Figure title="WTI crude" note="Dollars a barrel" height={450} deps={[c]} build={() => lines({ x: c.date, unit: '$', hideLegend: true, series: [{ name: 'WTI', values: c.price, colour: C.observed }], events: c.events })} table={() => ({ columns: ['Date', 'WTI'], rows: c.date.map((d, i) => [d, c.price[i]]) })} />}
    </div>
  )
}
function Motivation() {
  const d = useApi<IndiaData>('india').data, m = useApi<WorldMap>('map').data
  if (!d || !m) return null
  const names = ['Strait of Hormuz', 'Bab el-Mandeb'], pick = names.map((n) => m.chokepoints.items.find((c) => c.name.startsWith(n))).filter((c) => c !== undefined)
  return (
    <div className={TWO}>
      <Big items={[{ value: <Counter value={d.reference.imports.dependence_pct} format={(v) => pct(v)} />, label: `of the crude India uses is imported (${d.reference.imports.year})` }, { value: <Counter value={d.reference.imports.bill_usd_bn} format={(v) => `$${num(v, 1)} bn`} />, label: 'spent on crude imports that year' }, { value: <Counter value={d.bill_per_usd.inr_crore} format={(v) => `₹${num(v, 0)} crore`} />, label: 'added to a year of imports by every extra dollar a barrel' }]} />
      <Figure title="Oil through two straits, by quarter" note="Million barrels a day, EIA" height={410} deps={[m]} build={() => lines({ x: m.chokepoints.quarters, isDate: false, min: 0, digits: 1, series: pick.map((c, i) => ({ name: c.name, values: c.flow, colour: i ? C.india : C.scenario, width: 2.6 })) })} table={() => ({ columns: ['Quarter', ...pick.map((c) => c.name)], rows: m.chokepoints.quarters.map((q, i) => [q, ...pick.map((c) => c.flow[i])]) })} read="In 2026 the conflict with Iran cut the flow through Hormuz by about three quarters within two quarters. This is why a price model alone is not enough." />
    </div>
  )
}
function Objectives() {
  const s = useApi<ShortLab>('lab/short').data, n = useApi<NlpLab>('lab/nlp').data, d = useApi<DataReport>('lab/data').data
  if (!s || !n || !d) return null
  const rows = [
    ['Forecast crude for 30 days and 3 years', 'Compare with the previous version and with no change', `30-day error ${usd(s.metrics.ensemble['30'].rmse)}, was ${usd(s.metrics.v3_lstm['30'].rmse)}. No change: ${usd(s.metrics.random_walk['30'].rmse)}`],
    ['State honest odds', 'Count how often prices land inside the range', `95% range held ${pct(s.intervals.v4_95.mean_coverage)} of the time`],
    ['Read news for its effect on oil', 'Test on headlines labelled by people', `${pct(n.independent.v4.accuracy, 0)} correct, was ${pct(n.independent.v3.accuracy, 0)}`],
    ['Explain every model', 'Architecture, features, errors and failures in one place', `${MODELS.length} models documented`],
    ['Test what-if scenarios', 'Keep assumptions apart from trained models', 'Seven presets, 13 controls'],
    ['Translate it for India', 'Rebuild the published pump price', 'Petrol and diesel reproduced to the paisa'],
  ]
  return <table className="w-full border-collapse text-left text-[17.5px]"><thead><tr className="text-[15px] text-ink-3"><th className="pb-3 pr-6 font-medium">Objective</th><th className="pb-3 pr-6 font-medium">How it is checked</th><th className="pb-3 font-medium">Result</th></tr></thead><tbody>{rows.map((r, i) => <motion.tr key={r[0]} {...up(i)} className="border-t border-line"><td className="py-[18px] pr-6 text-[19px] font-medium text-ink">{r[0]}</td><td className="py-[18px] pr-6">{r[1]}</td><td className="py-[18px] text-ink">{r[2]}</td></motion.tr>)}</tbody></table>
}
function Sources() {
  const d = useApi<DataReport>('lab/data').data, n = useApi<NlpLab>('lab/nlp').data
  const m = useApi<WorldMap>('map').data?.chokepoints.items.length
  if (!d || !n) return null
  const rows = [['Daily market prices', `${d.series.length - 1} series: crude, products, gas, metals, currencies, equities, volatility`, 'Yahoo Finance', 'Live'], ['Geopolitical Risk index', 'Share of newspaper articles about conflict, daily', 'Caldara and Iacoviello', 'Live, used 7 days late'], ['Long price history', `WTI from ${d.long_first.slice(0, 4)}, adjusted for US inflation`, 'EIA and FRED mirrors', 'Stored'], ['Headlines', 'Four oil and energy searches', 'Google News RSS', 'Live'], ['Labelled headlines', `${num(n.counts.train_oil + n.counts.train_general, 0)} to learn from, ${n.counts.test} to test`, 'Hugging Face, project set of 60', 'Stored'], ['Flows and output', `Producers, importers and ${m} straits and canals`, 'EIA', 'Dated, 2025 to 3Q26'], ['Indian prices and taxes', 'Pump price, excise, VAT, import bill, suppliers', 'PPAC and press reports', 'Dated, December 2026']]
  return <table className="w-full border-collapse text-left text-[17px]"><thead><tr className="text-[15px] text-ink-3">{['Data', 'What it holds', 'Source', 'Freshness'].map((h) => <th key={h} className="pb-3 pr-6 font-medium">{h}</th>)}</tr></thead><tbody>{rows.map((r, i) => <motion.tr key={r[0]} {...up(i)} className="border-t border-line"><td className="py-4 pr-6 text-[18px] font-medium text-ink">{r[0]}</td><td className="py-4 pr-6">{r[1]}</td><td className="py-4 pr-6">{r[2]}</td><td className="whitespace-nowrap py-4"><span className={cx('mr-2.5 inline-block h-2 w-2 rounded-full', r[3].startsWith('Live') ? 'bg-up' : 'bg-ink-3')} />{r[3]}</td></motion.tr>)}</tbody></table>
}
function Preprocessing() {
  const d = useApi<DataReport>('lab/data').data, c = useApi<MarketContext>('context').data
  if (!d || !c) return null
  const x = c.date.slice(1), r = x.map((_, i) => (c.price[i + 1] / c.price[i] - 1) * 100), total = (k: string) => d.series.reduce((a, s) => a + (s.quality[k] ?? 0), 0), [p, q] = Object.values(d.stationarity)
  return (<>
    <ol className="grid gap-px overflow-hidden rounded-[10px] border border-line bg-line @4xl:grid-cols-4">{[['Check', `${total('duplicates')} duplicates, ${total('missing_close')} missing and ${total('implausible')} implausible closing price found and bridged.`], ['Align', 'Markets that settle after New York count one day later. Late publications wait for their release date.'], ['Transform', 'Prices become returns, divided by recent volatility so that calm and wild years compare.'], ['Split', 'Always by time. 30 days are left empty between learning and scoring.']].map(([t, b], i) => <motion.li key={t} {...up(i)} className="bg-panel p-5"><h3 className="text-[20px]">{t}</h3><p className="mt-1.5 text-[15.5px]">{b}</p></motion.li>)}</ol>
    <div className={cx(TWO, 'mt-6')}>
      <Figure title="Before: the price wanders" note={`Average drifts, so it is ${p.verdict} (ADF p = ${num(p.adf_p, 3)})`} height={270} deps={[c]} build={() => lines({ x: c.date, unit: '$', hideLegend: true, series: [{ name: 'WTI', values: c.price, colour: C.observed }] })} table={() => ({ columns: ['Date', 'WTI'], rows: c.date.map((v, i) => [v, c.price[i]]) })} />
      <Figure title="After: returns stay around zero" note={`Stable average, so it is ${q.verdict} (ADF p ${q.adf_p < 0.001 ? 'below 0.001' : `= ${num(q.adf_p, 3)}`})`} height={270} deps={[c]} build={() => lines({ x, unit: '%', hideLegend: true, series: [{ name: 'Daily return', values: r, colour: C.forecast, width: 1.2 }] })} table={() => ({ columns: ['Date', 'Return %'], rows: x.map((v, i) => [v, r[i]]) })} />
    </div>
  </>)
}
function Features() {
  const d = useApi<DataReport>('lab/data').data
  if (!d) return null
  const groups = [...new Set(d.features.map((f) => f.group))], says: Record<string, string> = { Momentum: 'Returns over 1 to 250 days', Technical: 'RSI, MACD, Bollinger position', Trend: 'Distance from averages and from the high', Volatility: 'Realised, implied and the gap between them', 'Oil market': 'Brent premium and refining margin', 'Cross-market': 'Dollar, gold, copper, gas, equities, rupee', Geopolitics: 'Risk index, level and shock', Calendar: 'Position in the year' }
  const top = [...d.signal].sort((a, b) => b.size ** 2 + b.direction ** 2 - a.size ** 2 - a.direction ** 2).slice(0, 9)
  return (
    <div className="grid gap-8 @4xl:grid-cols-[1fr_1.15fr]">
      <ul>{groups.map((g, i) => <motion.li key={g} {...up(i)} className="grid grid-cols-[44px_1fr] items-baseline border-t border-line py-[8px] first:border-0"><span className="tnum text-[26px] font-semibold text-ink">{d.features.filter((f) => f.group === g).length}</span><span><span className="text-[18px] font-medium text-ink">{g}</span><span className="block text-[15.5px]">{says[g]}</span></span></motion.li>)}</ul>
      <Figure title="Features say more about the size of a move than its direction" note="Rank correlation with the next 20 trading days, ignoring sign" height={470} deps={[d]} build={() => bars({ x: top.map((f) => f.feature.replaceAll('_', ' ')), series: [{ name: 'Size of move', values: top.map((f) => Math.abs(f.size)), colour: C.forecast }, { name: 'Direction', values: top.map((f) => Math.abs(f.direction)), colour: C.scenario }], horizontal: true, digits: 2, min: 0, foot: (i) => top[i].label })} table={() => ({ columns: ['Feature', 'Size', 'Direction'], rows: d.signal.map((f) => [f.feature, f.size, f.direction]) })} />
    </div>
  )
}
function SystemMap() {
  const parts: [IconName, string, string, string][] = [['market', 'Data layer', 'Parallel downloads, quality checks, stored snapshot for offline use', 'Python, pandas, Parquet'], ['brain', 'Model layer', 'Range model, three forecasters, 3-year trees, FinBERT with impact head', 'PyTorch, scikit-learn, Transformers'], ['merge', 'Service layer', 'Caches results, runs scenarios, answers questions', 'FastAPI on this computer only'], ['dashboard', 'Interface', 'Eleven pages, charts with data tables, this presentation', 'React, TypeScript, ECharts']]
  return (<><div className="pt-3"><Pipeline large /></div><ol className="mt-6 grid gap-px overflow-hidden rounded-[10px] border border-line bg-line @4xl:grid-cols-4">{parts.map(([icon, t, b, tech], i) => <motion.li key={t} {...up(i + 3)} className="bg-panel p-6"><Icon name={icon} size={24} className="text-blue-ink" /><h3 className="mt-3 text-[20px]">{t}</h3><p className="mt-1.5 text-[16px]">{b}</p><p className="mt-3 text-[14.5px] text-ink-3">{tech}</p></motion.li>)}</ol></>)
}
function ModelSlide() {
  const [key, setKey] = useState('attention_lstm')
  const live = useApi<ShortForecast>('forecast/short').data, s = useApi<ShortLab>('lab/short').data
  const card = MODELS.find((m) => m.key === key)!
  return (<>
    <Segmented label="Model" value={key} onChange={setKey} options={['attention_lstm', 'transformer', 'ridge', 'har_ovx', 'long_trees'].map((k) => ({ value: k, label: MODELS.find((m) => m.key === k)!.name }))} />
    <div className="mt-5 grid gap-8 @4xl:grid-cols-[1.25fr_1fr]">
      <div className="min-w-0"><p className="mb-5 min-h-[84px] text-[17.5px] leading-relaxed text-ink">{card.how}</p><Architecture key={key} card={{ ...card, layers: card.layers.length > 5 ? card.layers.filter((l) => l.title !== 'Weighted sum' && l.title !== 'Projection') : card.layers }} live={live} />
        <dl className="mt-5 grid grid-cols-2 gap-6 text-[15.5px]"><div><dt className="font-medium text-ink">Does well</dt><dd>{card.good}</dd></div><div><dt className="font-medium text-ink">Fails</dt><dd>{card.fails}</dd></div></dl></div>
      {s && <Leaderboard s={s} height={395} />}
    </div>
  </>)
}
function LiveMarket() {
  const o = useApi<Overview>('overview').data
  return (<>{o && <dl className="mb-5 grid grid-cols-2 gap-8 @4xl:grid-cols-4">{o.quotes.map((q, i) => <motion.div key={q.key} {...up(i)}><dt className="text-[15px] text-ink-3">{q.label}</dt><dd className="flex items-baseline gap-3"><span className="text-[31px] font-semibold tracking-[-0.03em] text-ink"><Counter value={q.value} format={(v) => (q.key === 'usdinr' ? inr(v) : q.key === 'ovx' ? pct(v) : usd(v))} /></span><Change value={q.change} /></dd></motion.div>)}</dl>}<PriceChart simple height={400} /></>)
}
function Short() {
  const f = useApi<ShortForecast>('forecast/short').data, [paths, setPaths] = useState(false), [members, setMembers] = useState(false)
  if (!f) return null
  const last = f.dates.length - 1
  return (
    <div className="grid gap-8 @4xl:grid-cols-[1fr_290px]">
      <Figure title="WTI, next 30 trading days" note="Dollars a barrel. Shading holds 80% and 95% of expected outcomes" height={470} replace deps={[f, paths, members]} build={() => shortFan(f, { members, paths })} table={() => fanTable(f)} actions={<><Switch checked={members} onChange={setMembers} label="Each model" /><Switch checked={paths} onChange={setPaths} label="More paths" /></>} read="Green on the left is what the model predicted a day earlier. The line ahead is one typical route to the forecast, simulated from real past moves. The forecast itself is where it ends and how wide the range is." />
      <Big items={[{ value: `${usd(f.quantiles[1][last], 0)}-${num(f.quantiles[5][last], 0)}`, label: '80% range on day 30' }, { value: pct(f.probability.up, 0), label: 'chance of ending above today' }, { value: pct(f.probability.up10 + f.probability.down10, 0), label: 'chance of moving more than 10% either way' }, { value: pct(f.volatility, 0), label: 'expected volatility, annualised' }]} />
    </div>
  )
}
function Long() {
  const o = useApi<LongForecast>('forecast/long').data, l = useApi<LongLab>('lab/long').data
  if (!o || !l) return null
  return (
    <div className="grid gap-8 @4xl:grid-cols-[1fr_290px]">
      <Figure title="WTI, next 36 months" note="Dollars a barrel, monthly" height={470} deps={[o]} build={() => longFan(o)} table={() => ({ columns: ['Month', 'Simulated path', 'Central', '80% low', '80% high'], rows: o.date.map((d, i) => [d, o.path[i], o.price[i], o.q10[i], o.q90[i]]) })} read="The line ahead is one typical route, simulated from past monthly moves. Extra Trees pull extremes back toward long-run real prices, at half strength. The range widens until it covers most of recent history." />
      <Big items={[12, 24, 36].map((m) => ({ value: usd(o.price[m - 1], 0), label: `${month(o.date[m - 1])}, 80% range ${usd(o.q10[m - 1], 0)} to ${usd(o.q90[m - 1], 0)}` })).concat([{ value: pct(l.metrics['12'].v4.mape, 0), label: 'average miss 12 months ahead since 2011. No change misses by about as much' }])} />
    </div>
  )
}
function Evaluation() {
  const s = useApi<ShortLab>('lab/short').data, n = useApi<NlpLab>('lab/nlp').data
  return s && n && <div className="grid items-start gap-6 @4xl:grid-cols-[1.45fr_1fr]"><div className="panel p-5"><h3 className="mb-2 text-[17px]">Same unseen data, same scoring code</h3><BeforeAfter s={s} n={n} /><p className="mt-3 text-[14.5px]">Direction rests on {s.direction_test.independent} independent 30-day periods, so treat it with care.</p></div><Calibration s={s} height={430} /></div>
}
function ScenarioSlide() {
  const c = useApi<ScenarioConfig>('scenario/config').data, [key, setKey] = useState('')
  const preset = c?.presets.find((p) => p.key === key) ?? c?.presets[0], { result: r } = useScenario(c && preset ? { ...c.default, ...preset.values } : null)
  if (!c || !preset) return null
  return (<><div className="flex flex-wrap gap-2">{c.presets.map((p) => <button key={p.key} aria-pressed={p === preset} onClick={() => setKey(p.key)} className={cx('btn !min-h-10', p === preset && '!border-amber !bg-amber-soft')}>{p.title}</button>)}</div><p className="mb-5 mt-3 flex flex-wrap items-center gap-x-5 text-[17px]"><span>{preset.text}</span>{r && <span>Price risk <RiskTag level={r.risk_level} /></span>}</p>{r && <><Outcomes r={r} /><Figure className="mt-5" title="WTI under this scenario" note="Blue is the trained forecast, amber the scenario. The size of the shock is an assumption" height={330} deps={[r]} build={() => scenarioFan(r)} table={() => ({ columns: ['Date', 'Baseline path (simulated)', 'Scenario path (simulated)', 'Baseline median', 'Scenario median'], rows: r.dates.map((d, i) => [d, r.baseline_projected[i], r.projected[i], r.baseline_path[i], r.median[i]]) })} /></>}</>)
}
function IndiaSlide() {
  const d = useApi<IndiaData>('india').data, [barrel, setBarrel] = useState<number | null>(null)
  if (!d) return null
  const basket = barrel ?? Math.round(d.base.basket), p = d.params.petrol, before = (basket * d.base.fx) / d.litres_per_barrel + p.processing + p.excise + p.dealer, petrol = before * (1 + p.vat_rate) + p.cess * (1 + p.vat_rate), bill = basket * d.reference.imports.mbd * 365 / 1000
  return (
    <div className="grid gap-8 @4xl:grid-cols-[1.35fr_1fr]">
      <Figure title="A litre of petrol in Delhi" note={`Published price, confirmed ${day(d.reference.pump.confirmed)}`} height={430} deps={[d]} build={() => waterfall(d.pump.petrol)} table={() => ({ columns: ['Part', 'Rupees'], rows: Object.entries(d.pump.petrol) })} read={`Taxes and commission stay fixed or follow slowly, so a $10 move in crude changes petrol by about ${inr(d.passthrough.petrol.per_usd * 10, 1)} when passed on in full.`} />
      <div className="panel p-6"><h3 className="text-[18px]">Move the barrel</h3><div className="mt-4"><Slider label="Indian crude basket" value={basket} min={40} max={160} step={1} onChange={setBarrel} format={(v) => `$${v}`} /></div>
        <dl className="mt-6 grid gap-6"><div><dt className="text-[16px]">Petrol with full pass-through</dt><dd className="text-[48px] font-semibold leading-tight tracking-[-0.035em] text-ink"><Counter value={petrol} format={inr} /></dd></div><div><dt className="text-[16px]">A year of crude imports</dt><dd className="text-[48px] font-semibold leading-tight tracking-[-0.035em] text-ink"><Counter value={bill} format={(v) => `$${num(v, 0)} bn`} /></dd></div></dl>
        <p className="mt-5 text-[15px]">At {inr(d.base.fx)} a dollar and {num(d.reference.imports.mbd)} million barrels a day. An estimate: companies often delay changes at the pump.</p></div>
    </div>
  )
}
function Limits() {
  const s = useApi<ShortLab>('lab/short').data, n = useApi<NlpLab>('lab/nlp').data, l = useApi<LongLab>('lab/long').data
  if (!s || !n || !l) return null
  const covid = s.crises.find((c) => c.key === 'covid')!, hormuz = s.crises.find((c) => c.key === 'hormuz_2026')!
  return <div className={cx(TWO, '!gap-x-14')}><Points large items={[['It does not beat "no change" on price', `Day-30 error is ${usd(s.metrics.ensemble['30'].rmse)} against ${usd(s.metrics.random_walk['30'].rmse)}. The value is in the range, not the centre line.`], ['It cannot see shocks coming', `${pct(covid.inside95, 0)} of days stayed in the 95% range after COVID struck, ${pct(hormuz.inside95, 0)} after the 2026 Hormuz crisis.`], ['One-day ranges are too narrow', `The 80% range held ${pct(s.intervals.v4_80.coverage[0], 0)} of the time one day ahead.`]]} /><Points large items={[['The news test is small', `${n.independent.v4.n} headlines, so true accuracy lies between ${num(n.independent.v4.accuracy_ci[0], 0)} and ${num(n.independent.v4.accuracy_ci[1], 0)}%.`], ['Three years ahead there is little evidence', `Only ${l.metrics['36'].independent} separate 36-month periods since 2011. No gain is statistically significant.`], ['Scenarios rest on assumptions', 'The price reaction uses a published elasticity, not something learned here. Inventories are missing because the source could not be reached.']]} /></div>
}
const Future = () => <div className={cx(TWO, '!gap-x-14')}><Points large items={[['Weekly inventories and tanker tracking', 'Physical signals of supply that move before headlines do.'], ['Let news change the range', 'Collect scored headlines daily until there is enough history to test whether they improve the forecast.'], ['A larger labelled set', 'Several hundred oil headlines, each read by at least two people.']]} /><Points large items={[['Futures curve and option surface', 'The market prices its own forecast and its own fear at every maturity.'], ['State prices beyond Delhi', 'VAT differs by state, so the same barrel costs different amounts.'], ['Scheduled retraining with drift alerts', 'Refit monthly and warn when coverage slips.']]} /></div>
function Conclusion() {
  const s = useApi<ShortLab>('lab/short').data, n = useApi<NlpLab>('lab/nlp').data
  if (!s || !n) return null
  return (<><div className="grid gap-10 pt-8 @4xl:grid-cols-3">{[[pct(s.intervals.v4_95.mean_coverage), 'of outcomes fell inside the 95% range on years the models never saw'], [pct(n.independent.v4.accuracy, 0), `of headlines read correctly, up from ${pct(n.independent.v3.accuracy, 0)}`], [signed((s.metrics.ensemble['30'].rmse / s.metrics.v3_lstm['30'].rmse - 1) * 100, 1), 'change in 30-day error against the previous version']].map(([v, t], i) => <motion.div key={t} {...up(i)}><p className="tnum text-[68px] font-semibold leading-none tracking-[-0.045em] text-ink">{v}</p><p className="mt-3 max-w-[30ch] text-[18px]">{t}</p></motion.div>)}</div>
    <motion.p {...up(4)} className="mt-16 max-w-[58ch] text-[24px] leading-relaxed text-ink">Nobody can name next month&apos;s oil price. What can be done, and tested, is to say how wide the range is, what is pushing it, and what it would cost an Indian household.</motion.p><motion.p {...up(5)} className="mt-12"><Link to="/dashboard" className="btn btn-primary !min-h-12 !px-6 !text-[16px]">Open the live platform<Icon name="right" size={16} /></Link></motion.p></>)
}

interface Slide { name: string; claim: string; body: () => ReactNode; note: string; seconds: number }
const SLIDES: Slide[] = [
  { name: 'Project Introduction', claim: '', body: Intro, seconds: 20, note: 'The white line is five years of real prices. The blue shape is the forecast, and it widens on purpose: that is the idea of the project.' },
  { name: 'Problem Statement', claim: 'Crude moves fast, and one predicted number hides that', body: Problem, seconds: 25, note: 'Point at the jump in spring 2026. Ask what a single predicted price would have been worth that week.' },
  { name: 'Motivation and Real-World Relevance', claim: 'India buys almost all of its crude abroad', body: Motivation, seconds: 25, note: 'Read the last figure slowly: one extra dollar a barrel, held for a year, costs the country that much.' },
  { name: 'Project Objectives', claim: 'Six objectives, each with a test', body: Objectives, seconds: 25, note: 'Read two rows only: honest odds and news reading. The rest will be shown.' },
  { name: 'Dataset and Data Sources', claim: 'Free, public and dated sources', body: Sources, seconds: 20, note: 'Green dots refresh by themselves. Grey ones carry their date. No paid keys are needed.' },
  { name: 'Data Preprocessing', claim: 'From wandering prices to something a model can learn', body: Preprocessing, seconds: 25, note: 'Left chart: no fixed average. Right chart: same data as returns. The gap in time prevents leakage.' },
  { name: 'Feature Engineering', claim: '38 signals in eight groups', body: Features, seconds: 25, note: 'Blue beats amber: features know more about how far the price will move than which way. That finding shaped the models.' },
  { name: 'System Architecture', claim: 'Eight stages from market to pump', body: SystemMap, seconds: 30, note: 'Click any circle to stop the animation and explain that stage.' },
  { name: 'Machine Learning Models', claim: 'Fifteen candidates, small differences', body: ModelSlide, seconds: 40, note: 'Switch between the models. Shorter bars are better, and the random walk is very hard to beat.' },
  { name: 'NLP and Geopolitical Intelligence', claim: 'Bad news is often good for the oil price', body: () => <Analyser large auto />, seconds: 45, note: 'The first example is already scored: negative tone, bullish for oil. Then press the ceasefire example and watch both change.' },
  { name: 'Live Market Dashboard', claim: 'Prices as they stand now', body: LiveMarket, seconds: 20, note: 'Mention the state at the top right: live, or stored real data when offline.' },
  { name: 'Short-Term Forecasting', claim: 'Thirty trading days, with the odds attached', body: Short, seconds: 45, note: 'Green on the left is yesterday\u2019s prediction for each day. The line ahead is one simulated route to our day-30 forecast. Turn on More paths to show others.' },
  { name: 'Long-Term Forecasting', claim: 'Three years ahead, the range is the message', body: Long, seconds: 25, note: 'Say plainly that nobody forecasts oil three years out with precision.' },
  { name: 'Model Evaluation and Comparison', claim: 'Better than before, level with a random walk', body: Evaluation, seconds: 45, note: 'Say first what did not work. Price accuracy is 98% at one day, and no change scores that too. Then show the calibration chart.' },
  { name: 'Interactive Scenario Simulation', claim: 'What if a strait closes?', body: ScenarioSlide, seconds: 45, note: 'Start with Hormuz, then OPEC+ cut, then the rupee. The rupee leaves crude alone and still raises petrol.' },
  { name: 'Impact on India', claim: 'From barrel to litre', body: IndiaSlide, seconds: 35, note: 'Drag the barrel to 120 dollars and let people read the import bill.' },
  { name: 'AI Analyst Demonstration', claim: 'Ask it something', body: () => <div className="-mt-3 rounded-[10px] border border-line bg-bg"><Chat height="630px" /></div>, seconds: 40, note: 'Good first question: Will oil hit 100 dollars? It runs without internet.' },
  { name: 'Limitations', claim: 'Where it falls short', body: Limits, seconds: 30, note: 'Naming the limits first makes the questions easier.' },
  { name: 'Future Scope', claim: 'What would help most', body: Future, seconds: 15, note: 'Inventories are the most useful missing input.' },
  { name: 'Conclusion', claim: 'A range you can check beats a number you cannot', body: Conclusion, seconds: 20, note: 'End on the last sentence and open the platform for questions.' },
]

/** Slides are laid out on a fixed 1440 by 760 stage and scaled to the screen. Small screens scroll instead. */
function useStage() {
  const box = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ scale: 1, flow: innerWidth < 900 })
  useEffect(() => { const o = new ResizeObserver(([e]) => { const { width, height } = e.contentRect; setSize({ flow: width < 900, scale: Math.min(width / 1440, height / 790) }) }); o.observe(box.current!); return () => o.disconnect() }, [])
  return { box, ...size }
}
const clock = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`

export default function Present() {
  const [params, setParams] = useSearchParams()
  const at = Math.min(SLIDES.length, Math.max(1, Number(params.get('slide')) || 1)) - 1
  const [back, setBack] = useState(false), [grid, setGrid] = useState(false), [notes, setNotes] = useState(false), [full, setFull] = useState(false), [elapsed, setElapsed] = useState(0), [running, setRunning] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  const { box, scale, flow } = useStage()
  const { status, setOffline, busy } = usePlatform()
  const still = useReducedMotion()
  const go = useCallback((i: number) => { const n = Math.min(SLIDES.length - 1, Math.max(0, i)); setBack(n < at); setGrid(false); setParams({ slide: String(n + 1) }, { replace: true }); if (n > 0) setRunning(true) }, [at, setParams])
  const toggleFull = useCallback(() => { if (document.fullscreenElement) void document.exitFullscreen(); else void root.current?.requestFullscreen().catch(() => undefined) }, [])
  useEffect(() => { const f = () => setFull(Boolean(document.fullscreenElement)); document.addEventListener('fullscreenchange', f); return () => document.removeEventListener('fullscreenchange', f) }, [])
  useEffect(() => { if (!running) return; const t = setInterval(() => setElapsed((e) => e + 1), 1000); return () => clearInterval(t) }, [running])
  useEffect(() => { box.current?.scrollTo(0, 0) }, [at, box])
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement
      if (e.ctrlKey || e.metaKey || e.altKey || el.matches?.('input, textarea, select')) return
      const next = ['ArrowRight', 'PageDown', ...(el.matches?.('button, a') ? [] : [' '])], actions: Record<string, () => void> = { ArrowLeft: () => go(at - 1), PageUp: () => go(at - 1), Home: () => go(0), End: () => go(SLIDES.length - 1), f: toggleFull, o: () => setGrid((g) => !g), n: () => setNotes((v) => !v), Escape: () => setGrid(false) }
      const run = next.includes(e.key) ? () => go(at + 1) : actions[e.key.length === 1 ? e.key.toLowerCase() : e.key]
      if (run) { if (e.key !== 'Escape') e.preventDefault(); run() }
    }
    document.addEventListener('keydown', key)
    return () => document.removeEventListener('keydown', key)
  }, [at, go, toggleFull])
  const slide = SLIDES[at], Body = slide.body, planned = SLIDES.slice(0, at + 1).reduce((a, s) => a + s.seconds, 0)

  return (
    <div ref={root} className="flex h-dvh flex-col bg-bg">
      <div ref={box} data-stage className={cx('relative min-h-0 flex-1', flow ? 'overflow-y-auto' : 'overflow-hidden')}>
        <AnimatePresence mode="wait" custom={back} initial={false}>
          <motion.section key={at} aria-label={`Slide ${at + 1} of ${SLIDES.length}: ${slide.name}`} initial={{ opacity: 0, x: still ? 0 : back ? -36 : 36 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, transition: { duration: 0.14 } }} transition={{ duration: 0.38, ease: [0.22, 1, 0.36, 1] }} className={flow ? 'px-4 py-5' : 'absolute inset-0'}>
            <div className={cx('@container', !flow && 'absolute left-1/2 top-1/2 flex flex-col px-14 pb-4 pt-9')} style={flow ? undefined : { width: 1440, height: 790, transform: `translate(-50%, -50%) scale(${scale})` }}>
              {slide.claim && <header className="mb-6 shrink-0"><p className="text-[16px] text-blue-ink">{slide.name}</p><h1 className="mt-0.5 text-[clamp(26px,3cqw,40px)] leading-tight tracking-[-0.03em]">{slide.claim}</h1></header>}
              <div className="min-h-0 flex-1"><Body /></div>
            </div>
          </motion.section>
        </AnimatePresence>
        <AnimatePresence>{grid && <motion.nav aria-label="All slides" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="absolute inset-0 z-20 overflow-y-auto bg-bg/95 p-6 sm:p-10"><ol className="mx-auto grid max-w-[1200px] gap-2 sm:grid-cols-2 lg:grid-cols-4">{SLIDES.map((s, i) => <li key={s.name}><button onClick={() => go(i)} aria-current={i === at ? 'step' : undefined} className={cx('h-full w-full rounded-lg border px-4 py-3.5 text-left transition-colors hover:bg-raised', i === at ? 'border-blue bg-raised' : 'border-line bg-panel')}><span className="tnum text-[13px] text-ink-3">{i + 1}</span><span className="block text-[15px] font-medium text-ink">{s.name}</span></button></li>)}</ol></motion.nav>}</AnimatePresence>
      </div>
      <AnimatePresence initial={false}>{notes && <motion.aside aria-label="Speaker notes" initial={{ height: 0 }} animate={{ height: 'auto' }} exit={{ height: 0 }} className="overflow-hidden border-t border-line bg-panel"><div className="flex items-start gap-8 px-6 py-3.5"><p className="flex-1 text-[15px] text-ink">{slide.note}</p><p className="tnum whitespace-nowrap text-[14px]">{clock(elapsed)} <span className="text-ink-3">of {clock(planned)} planned</span><button className="icon-btn ml-2 !h-6 !w-6 align-middle" aria-label={running ? 'Pause timer' : 'Start timer'} onClick={() => setRunning(!running)}><Icon name={running ? 'pause' : 'play'} size={13} /></button><button className="icon-btn !h-6 !w-6 align-middle" aria-label="Reset timer" onClick={() => { setElapsed(0); setRunning(false) }}><Icon name="reset" size={13} /></button></p></div></motion.aside>}</AnimatePresence>
      <footer className="shrink-0">
        <div className="flex gap-[3px] px-1" aria-hidden="true">{SLIDES.map((s, i) => <button key={s.name} tabIndex={-1} title={s.name} onClick={() => go(i)} className="group h-3 flex-1"><span className="block h-[3px] overflow-hidden rounded-full bg-line-strong transition-[height] group-hover:h-[5px]"><motion.span className="block h-full bg-blue" initial={false} animate={{ width: i <= at ? '100%' : '0%' }} transition={{ duration: 0.35 }} /></span></button>)}</div>
        <div className="flex items-center gap-1 px-3 pb-2 sm:gap-2 sm:px-5">
          <Link to="/dashboard" className="mr-2 flex items-center gap-2.5" aria-label="Leave the presentation"><Mark size={22} /></Link>
          <button className="icon-btn" aria-label="Previous slide" disabled={at === 0} onClick={() => go(at - 1)}><Icon name="left" /></button><span className="tnum min-w-[52px] text-center text-[14px] text-ink" aria-live="polite">{at + 1} / {SLIDES.length}</span><button className="icon-btn" aria-label="Next slide" disabled={at === SLIDES.length - 1} onClick={() => go(at + 1)}><Icon name="right" /></button>
          <span className="ml-auto hidden sm:block"><DataState /></span><span className="ml-auto sm:ml-4"><Switch checked={Boolean(status?.offline)} disabled={Boolean(busy) || !status?.news_ready} onChange={(v) => void setOffline(v)} label="Offline demo" /></span>
          <button className="icon-btn ml-2" title="All slides (O)" aria-label="All slides" aria-pressed={grid} onClick={() => setGrid(!grid)}><Icon name="dashboard" /></button><button className="icon-btn" title="Speaker notes (N)" aria-label="Speaker notes" aria-pressed={notes} onClick={() => setNotes(!notes)}><Icon name="analyst" /></button><button className="icon-btn" title="Full screen (F)" aria-label={full ? 'Exit full screen' : 'Full screen'} onClick={toggleFull}><Icon name={full ? 'shrink' : 'fullscreen'} /></button>
        </div>
      </footer>
    </div>
  )
}
