import { useState } from 'react'
import { Figure } from '../charts/Figure'
import { candles, fan, heat, lines, PREDICTED, tip, type Option } from '../charts/options'
import { Spark } from '../components/Spark'
import { Change, Counter, DirectionTag, Gauge, Go, Load, Page, Panel, Reveal, Section, Segmented, Skeleton, Switch } from '../components/ui'
import { useApi, usePlatform } from '../lib/api'
import { ago, day, inr, num, pct, signed, usd } from '../lib/format'
import { C } from '../lib/palette'
import type { AccuracyReport, Candles, IndiaData, MarketContext, Overview } from '../lib/types'

const RANGES = [{ value: '63', label: '3M' }, { value: '126', label: '6M' }, { value: '252', label: '1Y' }, { value: '756', label: '3Y' }, { value: '1260', label: '5Y' }, { value: 'all', label: 'All' }]
const REGIME = [C.down, C.muted, C.up, C.scenario]

export function PriceChart({ height = 560, simple = false }: { height?: number; simple?: boolean }) {
  const [symbol, setSymbol] = useState<'wti' | 'brent'>('wti')
  const [range, setRange] = useState('252')
  const [show, setShow] = useState({ ma: true, bands: false, rsi: !simple, macd: false, events: true })
  const source = useApi<Candles>(`candles/${symbol}`)
  const flip = (key: keyof typeof show) => () => setShow({ ...show, [key]: !show[key] })
  return (
    <Load from={source} height={height}>{(d) => (
      <Figure key={symbol} title={`${d.label}, daily`} note={`US dollars per barrel, ${day(d.date[0])} to ${day(d.date.at(-1))}. Hold Ctrl and scroll to zoom, drag to move.`} height={height} replace
        build={() => candles(d, show, range === 'all' ? 0 : Math.max(0, 100 - (Number(range) / d.date.length) * 100))} deps={[d, show, range]}
        table={() => ({ columns: ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'RSI', 'ATR'], rows: d.date.map((x, i) => [x, d.open[i], d.high[i], d.low[i], d.close[i], d.volume[i], d.rsi[i], d.atr[i]]) })}
        actions={<Segmented label="Benchmark" value={symbol} onChange={setSymbol} options={[{ value: 'wti', label: 'WTI' }, { value: 'brent', label: 'Brent' }]} />}
        read="A green candle closed above its open, a red one below. RSI above 70 is often read as stretched upward and below 30 as stretched downward. These are descriptions of the past, not signals the models trade on.">
        <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2"><Segmented label="Date range" value={range} onChange={setRange} options={RANGES} />
          <Switch checked={show.ma} onChange={flip('ma')} label="Averages" /><Switch checked={show.bands} onChange={flip('bands')} label="Bollinger bands" /><Switch checked={show.rsi} onChange={flip('rsi')} label="RSI" /><Switch checked={show.macd} onChange={flip('macd')} label="MACD" /><Switch checked={show.events} onChange={flip('events')} label="Events" /></div>
      </Figure>
    )}</Load>
  )
}

function Context({ c }: { c: MarketContext }) {
  const [span, setSpan] = useState<'5' | '10' | 'all'>('5')
  const [window, setWindow] = useState<'60' | '250' | '1250'>('250')
  const start = span === 'all' ? 0 : Math.max(0, 100 - ((Number(span) * 84) / c.date.length) * 100)
  const matrix = c.correlation[window]
  const latest = c.regime.length - 1
  let since = latest
  while (since > 0 && c.regime[since - 1] === c.regime[latest]) since--
  return (
    <Section title="Market conditions" intro="Volatility, trend and tension over time. These set how wide the forecast range should be." actions={<Segmented label="History" value={span} onChange={setSpan} options={[{ value: '5', label: '5 years' }, { value: '10', label: '10 years' }, { value: 'all', label: 'Since 2008' }]} />}>
      <div className="grid gap-4 xl:grid-cols-2">
        <Figure title="Volatility: what happened and what options expected" note="Annualised, percent" height={290} deps={[c, start]} replace
          build={() => lines({ x: c.date, unit: '%', digits: 1, start, min: 0, series: [{ name: 'Implied (OVX)', values: c.ovx, colour: C.scenario }, { name: 'Realised, 20 days', values: c.realised, colour: C.forecast }] })}
          table={() => ({ columns: ['Date', 'Implied (OVX)', 'Realised 20 days'], rows: c.date.map((d, i) => [d, c.ovx[i], c.realised[i]]) })}
          read={`Options now imply ${pct(c.ovx_now, 0)} and the last 20 days realised ${pct(c.realised_now, 0)}. When the amber line sits above the blue one, traders are paying extra for protection.`} />
        <Figure title="Market regime" note={`${c.regime_labels[c.regime[latest]]} since ${day(c.date[since])}`} height={290} deps={[c, start]} replace
          build={() => { const base = lines({ x: c.date, unit: '$', start, hideLegend: true, events: c.events, series: [{ name: 'WTI', values: c.price, colour: C.observed }] })
            const axis = { type: 'category', gridIndex: 1, axisLabel: { show: false }, axisLine: { show: false }, axisPointer: { label: { show: false } } }
            return { ...base, grid: [{ ...base.grid, top: 14, bottom: 26, left: 6 }, { left: 44, right: 14, height: 12, bottom: 4 }], xAxis: [base.xAxis, { ...axis, data: c.date }], yAxis: [base.yAxis, { ...axis, data: ['Regime'] }], dataZoom: [{ ...base.dataZoom[0], xAxisIndex: [0, 1] }],
              visualMap: { show: false, seriesIndex: 1, type: 'piecewise', dimension: 2, pieces: REGIME.map((color, value) => ({ value, color })) },
              tooltip: { ...base.tooltip, formatter: (p: Option[]) => tip(day(c.date[p[0].dataIndex]), [{ name: 'WTI', value: usd(c.price[p[0].dataIndex]), colour: C.observed }, { name: 'Regime', value: c.regime_labels[c.regime[p[0].dataIndex]], colour: REGIME[c.regime[p[0].dataIndex]] }]) },
              series: [...base.series, { id: 'regime', type: 'heatmap', xAxisIndex: 1, yAxisIndex: 1, data: c.regime.map((r, i) => [i, 0, r]), silent: true, animation: false }] } }}
          table={() => ({ columns: ['Date', 'WTI', 'Regime'], rows: c.date.map((d, i) => [d, c.price[i], c.regime_labels[c.regime[i]]]) })}
          read="High volatility: 20-day volatility in the top fifth of its past three years. Otherwise the trend is judged by the distance from the 200-day average, with 5% either way counted as range-bound.">
          <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-[13px]">{c.regime_labels.map((l, i) => <li key={l} className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-[2px]" style={{ background: REGIME[i] }} />{l}</li>)}</ul></Figure>
        <Figure title="Drawdown from the previous peak" note="WTI, percent below its highest price so far" height={250} deps={[c, start]} replace build={() => lines({ x: c.date, unit: '%', digits: 1, start, max: 0, series: [{ name: 'Drawdown', values: c.drawdown, colour: C.down, area: true }] })}
          table={() => ({ columns: ['Date', 'Drawdown %'], rows: c.date.map((d, i) => [d, c.drawdown[i]]) })} read="Every value is measured against the 2008 record of about $145, which crude has never regained." />
        <Figure title="Geopolitical Risk index" note="7-day average, 100 is the 1985 to 2019 mean. Caldara and Iacoviello" height={250} deps={[c, start]} replace build={() => lines({ x: c.gpr.date, digits: 0, start, min: 0, series: [{ name: 'GPR index', values: c.gpr.value, colour: C.legacy }], reference: { value: 100, label: 'Average' }, events: c.events })}
          table={() => ({ columns: ['Date', 'GPR index'], rows: c.gpr.date.map((d, i) => [d, c.gpr.value[i]]) })} read="Counts newspaper articles about war, terror and military threats. High readings do not always mean high oil prices." />
      </div>
      <Figure className="mt-4" title="How crude moves with other markets" note="Correlation of daily returns" height={430} deps={[matrix]} actions={<Segmented label="Window" value={window} onChange={setWindow} options={[{ value: '60', label: '3 months' }, { value: '250', label: '1 year' }, { value: '1250', label: '5 years' }]} />}
        build={() => heat({ x: matrix.labels, y: matrix.labels, values: matrix.matrix, kind: 'diverging', min: -1, max: 1, format: (v) => num(v, 2), rotate: 28 })} table={() => ({ columns: ['', ...matrix.labels], rows: matrix.labels.map((l, i) => [l, ...matrix.matrix[i]]) })}
        read="Amber pairs rise and fall together, blue pairs move in opposite directions, colourless pairs are unrelated. Correlation is not cause." />
    </Section>
  )
}

export default function Dashboard() {
  const overview = useApi<Overview>('overview'), context = useApi<MarketContext>('context')
  return (
    <Page title="Dashboard" intro="See where crude, petrol and diesel could go in the next 30 trading days, what is pushing them and how sure the forecast is.">
      <Load from={overview} height={560}>{(o) => (<>
        <Reveal><div className="grid grid-cols-1 gap-px overflow-hidden rounded-[10px] border border-line bg-line sm:grid-cols-2 xl:grid-cols-4">
          {o.quotes.map((q) => <div key={q.key} className="flex items-end justify-between gap-3 bg-panel px-5 py-4"><div><div className="text-[13px] text-ink-3">{q.label}{!q.live && ' (stored)'}</div><Counter value={q.value} format={(v) => (q.unit.startsWith('$') ? usd(v) : q.unit === '₹' ? inr(v) : pct(v))} className="mt-0.5 block text-[26px] font-semibold leading-tight tracking-[-0.025em] text-ink" /><Change value={q.change} className="text-[13.5px]" /></div><Spark values={q.spark} colour={C.ink3} /></div>)}
        </div></Reveal>
        <Sources o={o} />
        <div className="mt-4 grid gap-4 xl:grid-cols-[minmax(0,1fr)_360px]">
          <PriceChart height={745} />
          <div className="grid content-start gap-4 md:grid-cols-2 xl:grid-cols-1">
            <Panel title="Crude, next 30 trading days" actions={<Go to="/forecast">Details</Go>}>
              <p className="tnum text-[26px] font-semibold tracking-[-0.025em] text-ink">{usd(o.forecast.lo80, 1)} to {usd(o.forecast.hi80, 1)}</p>
              <p className="text-[13.5px]">80% range for WTI, median {usd(o.forecast.day30)} ({signed(o.forecast.change)})</p>
              <div className="mt-3"><MiniFan o={o} /></div>
              <ul className="mt-1.5 flex flex-wrap gap-x-4 text-[12.5px] text-ink-3">{([['Actual', C.observed], ['Predicted a day earlier', PREDICTED], ['Simulated path', C.forecast]] as const).map(([k, c]) => <li key={k} className="flex items-center gap-1.5"><span className="h-[3px] w-3 rounded" style={{ background: c }} />{k}</li>)}</ul>
              <p className="mt-2 text-[13.5px]">Expected volatility {pct(o.forecast.volatility, 0)} a year, higher than {pct(o.forecast.volatility_rank, 0)} of the past five years.</p>
            </Panel>
            <FuelPanel o={o} />
            <Panel title="News risk" actions={<Go to="/news">Headlines</Go>} className="md:col-span-2 xl:col-span-1">
              {o.news ? <><Gauge value={o.news.risk} level={o.news.level} label="News risk index" size={190} /><p className="mt-1 text-center text-[13.5px]"><b className="font-medium text-ink">{o.news.level}.</b> {o.news.description}</p>
                <div className="mt-3 flex justify-between border-t border-line pt-3 text-[13px]"><span className="text-up">{o.news.bullish} bullish</span><span>{o.news.neutral} neutral</span><span className="text-down">{o.news.bearish} bearish</span></div></> : <Skeleton className="h-52" />}
            </Panel>
          </div>
        </div>
        <ModelPanel />
        {o.news && <Panel title="Latest headlines" className="mt-4" actions={<Go to="/news">All {o.news.count}</Go>}>
          <ul className="grid gap-x-10 md:grid-cols-2">{o.news.top.map((h) => <li key={h.title} className="flex items-start justify-between gap-4 border-t border-line py-3"><div className="min-w-0"><a href={h.link || undefined} target="_blank" rel="noreferrer noopener" className="text-[14.5px] leading-snug text-ink hover:underline">{h.title}</a><p className="mt-0.5 text-[13px] text-ink-3">{h.source}, {ago(h.published)}</p></div><DirectionTag value={h.direction} /></li>)}</ul></Panel>}
      </>)}</Load>
      {context.data && <Context c={context.data} />}
    </Page>
  )
}

/** Which services the figures on this page came from, and when. */
function Sources({ o }: { o: Overview }) {
  const { status } = usePlatform()
  if (!status?.series) return null
  const live = status.series.filter((s) => s.live).length, all = status.series.length, off = status.offline
  const rows: [boolean, string, string, string][] = [
    [!off && live > 0, 'Yahoo Finance', `${off || !live ? 'Stored' : live === all ? 'Live' : `${live} of ${all} live`}${status.fetched_at && !off ? `, fetched ${ago(status.fetched_at)}` : ''}`, `Crude, rupee, gas and ${all - 3} other market series. Checked every hour`],
    [!off && Boolean(status.news_live), 'Google News', `${!off && status.news_live ? 'Live' : 'Stored'}${status.news_at ? `, newest ${ago(status.news_at)}` : ''}`, `${o.news?.count ?? 0} oil headlines read. Checked every 30 minutes`],
    [false, 'PPAC and EIA', 'Published figures, stored', 'Pump prices, taxes and oil flows. These do not update by themselves'],
  ]
  return <section aria-label="Data sources" className="panel mt-4 flex flex-wrap items-start gap-x-10 gap-y-3 px-5 py-3.5 text-[13.5px]">
    <div><h2 className="text-[14.5px]">Where the data comes from</h2><Go to="/lab?tab=data">Data checks</Go></div>
    {rows.map(([on, name, state, what]) => <div key={name} className="min-w-[230px] flex-1"><p className="flex flex-wrap items-center gap-x-2"><span className={`h-2 w-2 rounded-full ${on ? 'live-dot bg-up' : 'bg-ink-3'}`} /><b className="font-medium text-ink">{name}</b><span>{state}</span></p><p className="mt-0.5 text-[13px] text-ink-3">{what}</p></div>)}
  </section>
}

const SHOWN = ['ensemble', 'lstm', 'v3_hybrid', 'random_forest', 'xgboost', 'transformer', 'random_walk']
function ModelPanel() {
  const a = useApi<AccuracyReport>('lab/accuracy').data
  return <Panel title="Model accuracy" note="Price accuracy one day ahead: 100% minus the average error, on days the model never saw. No change is the simple benchmark" className="mt-4" actions={<Go to="/accuracy">{a ? `All ${a.models.length} models` : 'All models'}</Go>}>
    {a ? <dl className="grid grid-cols-2 gap-x-6 gap-y-4 sm:grid-cols-4 xl:grid-cols-7">{SHOWN.map((k) => a.models.find((m) => m.key === k)!).map((m) => <div key={m.key}><dt className="text-[13px] text-ink-3">{m.key === 'random_walk' ? 'No change' : m.model}</dt><dd className="tnum text-[22px] font-semibold text-ink">{pct(100 - m.scores['1'].mape)}</dd><dd className="text-[12.5px]">7 days: {pct(100 - m.scores['7'].mape)}</dd></div>)}</dl> : <Skeleton className="h-16" />}
  </Panel>
}

function FuelPanel({ o }: { o: Overview }) {
  const ahead = useApi<IndiaData>('india').data?.outlook
  const fuels = ['petrol', 'diesel'] as const
  return <Panel title="Petrol and diesel in Delhi" actions={<Go to="/india">Forecast</Go>}>
    <table className="table"><thead><tr><th>Rupees a litre</th><th className="num">Petrol</th><th className="num !pr-0">Diesel</th></tr></thead><tbody>
      <tr><td>Pump price today</td>{fuels.map((f) => <td key={f} className="num last:!pr-0">{inr(o.pump[f])}</td>)}</tr>
      <tr><td>Market-linked today</td>{fuels.map((f) => <td key={f} className="num last:!pr-0">{inr(o.linked[f])}</td>)}</tr>
      <tr><td className="strong">Forecast, day 30</td>{fuels.map((f) => <td key={f} className="num strong last:!pr-0">{ahead ? inr(ahead[f].at(-1)![1]) : '…'}</td>)}</tr>
      <tr><td>80% range</td>{fuels.map((f) => <td key={f} className="num last:!pr-0">{ahead ? `${num(ahead[f].at(-1)![0], 0)} to ${num(ahead[f].at(-1)![2], 0)}` : '…'}</td>)}</tr></tbody></table>
    <p className="mt-2 text-[13px] text-ink-3">The forecast follows crude. Oil companies decide when the pump price changes.</p>
  </Panel>
}

function MiniFan({ o }: { o: Overview }) {
  return <Figure bare title="WTI range" height={150} deps={[o]} className="[&>div:first-child]:hidden"
    build={() => { const base = fan({ history: { date: o.history.date.slice(-45), price: o.history.price.slice(-45), predicted: o.path.predicted }, dates: o.path.date, path: o.path.projected, median: o.path.median, lo80: o.path.lo80, hi80: o.path.hi80, lo95: o.path.lo95, hi95: o.path.hi95 }); return { ...base, legend: { show: false }, grid: { ...base.grid, top: 18, right: 6 }, yAxis: { ...base.yAxis, splitNumber: 3 } } }} />
}
