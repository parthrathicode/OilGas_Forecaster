import { useEffect, useRef, useState } from 'react'
import { Figure } from '../charts/Figure'
import { bars, fan, lines, withUnit } from '../charts/options'
import { Counter, Load, Page, Panel, Section, Segmented, Slider, StatRow, Switch } from '../components/ui'
import { useApi } from '../lib/api'
import { day, num, pct, signed, usd } from '../lib/format'
import { C, pick, SERIES } from '../lib/palette'
import type { ShortForecast, ShortLab } from '../lib/types'

export function shortFan(f: ShortForecast, show: { members: boolean; paths: boolean; median?: boolean }, history = 90, colour?: string) {
  return fan({ history: { date: f.history.date.slice(-history), price: f.history.price.slice(-history), predicted: f.history.predicted.slice(-history) }, dates: f.dates, path: f.projected, median: f.quantiles[3], showMedian: show.median, lo80: f.quantiles[1], hi80: f.quantiles[5], lo95: f.quantiles[0], hi95: f.quantiles[6], colour,
    lines: show.members ? f.members.map((m, i) => ({ name: m.label, values: m.projected, colour: SERIES[i + 1], dash: true })) : [], simulated: show.paths ? f.simulated : undefined })
}
export const fanTable = (f: ShortForecast) => ({ columns: ['Date', 'Simulated path', 'Median', '80% low', '80% high', '95% low', '95% high', ...f.members.map((m) => m.label)], rows: f.dates.map((d, i) => [d, f.projected[i], f.quantiles[3][i], f.quantiles[1][i], f.quantiles[5][i], f.quantiles[0][i], f.quantiles[6][i], ...f.members.map((m) => m.path[i])]) })

type H = '1' | '7' | '15' | '30'
export const HORIZONS: { value: H; label: string }[] = [{ value: '1', label: '1 day' }, { value: '7', label: '7 days' }, { value: '15', label: '15 days' }, { value: '30', label: '30 days' }]

/** Forecast against outcome on the untouched test period. */
export function TrackRecord({ lab, height = 380 }: { lab: ShortLab; height?: number }) {
  const [h, setH] = useState<H>('7')
  const [old, setOld] = useState(false)
  const s = lab.series[h], m = lab.metrics.ensemble[h], rw = lab.metrics.random_walk[h]
  return (
    <Figure title={`What was forecast ${h === '1' ? 'a day' : `${h} trading days`} earlier, and what happened`} note={`${m.n} forecasts from ${day(s.date[0])}, all on days the models never saw`} height={height} deps={[s, old]} replace
      actions={<><Switch checked={old} onChange={setOld} label="Previous version" /><Segmented label="Days ahead" value={h} onChange={setH} options={HORIZONS} /></>}
      build={() => {
        const o = lines({ x: s.date, unit: '$', slider: true, start: 45, series: [{ name: 'Observed', values: s.actual, colour: C.observed }, { name: 'Forecast', values: s.v4, colour: C.forecast }, ...(old ? [{ name: 'Previous version', values: s.v3, colour: C.legacy, dash: true }] : [])] })
        const band = (name: string, lo: number[], hi: number[], opacity: number) => [{ id: `${name}l`, name: `${name}l`, type: 'line', stack: name, data: lo, symbol: 'none', lineStyle: { opacity: 0 }, silent: true }, { id: name, name, type: 'line', stack: name, data: hi.map((v, i) => v - lo[i]), symbol: 'none', lineStyle: { opacity: 0 }, itemStyle: { color: C.forecast, opacity: opacity + 0.2 }, areaStyle: { color: C.forecast, opacity }, silent: true }]
        return { ...o, legend: { ...o.legend, data: [...o.legend.data, '80% range', '95% range'] }, series: [...band('95% range', s.lo95, s.hi95, 0.12), ...band('80% range', s.lo80, s.hi80, 0.2), ...o.series.map((x: object) => ({ ...x, z: 5 }))] }
      }}
      table={() => ({ columns: ['Date', 'Price when forecast', 'Observed', 'Forecast', 'Previous version', '80% low', '80% high'], rows: s.date.map((d, i) => [d, s.origin[i], s.actual[i], s.v4[i], s.v3[i], s.lo80[i], s.hi80[i]]) })}
      read={<>The average miss was <b className="font-medium text-ink">{usd(m.mae)} ({pct(m.mape)})</b>, against {pct(rw.mape)} for assuming no change. The forecast line trails the price because the best guess for oil is close to its last value. What matters is how often the observed line stays inside the shading.</>} />
  )
}

function Body({ base, lab }: { base: ShortForecast; lab: ShortLab }) {
  const [risk, setRisk] = useState<number | null>(null)
  const [asked, setAsked] = useState<number | null>(null)
  const timer = useRef(0)
  useEffect(() => { clearTimeout(timer.current); timer.current = window.setTimeout(() => setAsked(risk), 140); return () => clearTimeout(timer.current) }, [risk])
  const custom = useApi<ShortForecast>(asked === null ? null : `forecast/short?risk=${asked.toFixed(2)}`)
  const last = useRef(base)
  const f = asked === null ? base : custom.data && !custom.stale ? custom.data : last.current
  last.current = f
  const [members, setMembers] = useState(false)
  const [paths, setPaths] = useState(false)
  const [median, setMedian] = useState(false)
  const [span, setSpan] = useState<'45' | '90' | '250' | '500'>('90')
  const [density, setDensity] = useState<'7' | '15' | '30'>('30')
  const q = f.quantiles, colour = asked === null ? C.forecast : C.scenario, source = risk === null ? 'live' : 'custom'
  const d = f.density[density], at = Number(density) - 1

  return (<>
    <StatRow items={[
      { label: 'WTI now', value: <Counter value={f.spot} format={usd} />, note: day(f.origin) },
      { label: 'Tomorrow, 80% range', value: `${usd(q[1][0], 1)} to ${usd(q[5][0], 1)}`, note: `median ${usd(q[3][0])}` },
      { label: 'In 30 trading days, 80% range', value: `${usd(q[1][29], 1)} to ${usd(q[5][29], 1)}`, note: `median ${usd(q[3][29])}` },
      { label: 'Expected volatility', value: <Counter value={f.volatility} format={(v) => pct(v, 0)} />, note: 'a year, next 30 trading days' },
    ]} />
    <div className="mt-4 grid gap-4 xl:grid-cols-[minmax(0,1fr)_330px]">
      <Figure title="WTI, next 30 trading days" note={asked === null ? 'Range set by today\u2019s options market' : `Range at a risk level of ${asked.toFixed(2)}, chosen by you`} height={470} deps={[f, members, paths, median, span]} build={() => shortFan(f, { members, paths, median }, Number(span), colour)} table={() => fanTable(f)} replace
        actions={<Segmented label="History shown" value={span} onChange={setSpan} options={[{ value: '45', label: '2M' }, { value: '90', label: '4M' }, { value: '250', label: '1Y' }, { value: '500', label: '2Y' }]} />}
        read={`Left of the divider, ${pick('white', 'black')} is the actual price and green is what the model predicted a day earlier. Right of it, the line is one typical route to the model's forecast for day 30, simulated from real past price moves. Its daily ups and downs are an example, not a prediction. Four in five outcomes should land in the darker band and nineteen in twenty in the lighter one.`}>
        <div className="mt-3 flex flex-wrap gap-x-6 gap-y-2"><Switch checked={median} onChange={setMedian} label="Median line" /><Switch checked={paths} onChange={setPaths} label="More paths" /><Switch checked={members} onChange={setMembers} label="Each model on its own" /></div>
        {paths && <p className="mt-2 text-[13px] text-ink-3">Simulated paths replay real past market moves at today&apos;s volatility. They show how rough the road could be. None of them is a prediction.</p>}
      </Figure>
      <div className="grid content-start gap-4 sm:grid-cols-2 xl:grid-cols-1">
        <Panel title="Risk level">
          <Segmented label="Risk source" value={source} onChange={(v) => setRisk(v === 'live' ? null : f.market_risk)} options={[{ value: 'live', label: 'Live market' }, { value: 'custom', label: 'My own' }]} />
          <div className="mt-4"><Slider label="Percentile of implied volatility" value={risk ?? f.market_risk} min={0} max={1} step={0.01} onChange={setRisk} format={(v) => v.toFixed(2)} colour={risk === null ? C.forecast : C.scenario} help="0 is the calmest the options market has been, 1 the most fearful. It widens or narrows the range and leaves the centre alone." /></div>
          <dl className="mt-4 grid grid-cols-2 gap-3 border-t border-line pt-3 text-[13px]"><div><dt className="text-ink-3">Options market</dt><dd className="tnum text-[16px] font-medium text-ink">{num(f.market_risk)}</dd></div><div><dt className="text-ink-3">News index</dt><dd className="tnum text-[16px] font-medium text-ink">{f.news_risk === null ? 'loading' : num(f.news_risk)}</dd></div></dl>
          {f.news_risk !== null && <button className="btn mt-3 w-full" onClick={() => setRisk(f.news_risk)}>Use the news index</button>}
        </Panel>
        <Panel title="Chances" note="From the forecast distribution">
          <dl className="grid gap-2.5 text-[14px]">{([['up', 'Higher in 30 days'], ['up10', 'Up more than 10% in 30 days'], ['down10', 'Down more than 10% in 30 days'], ['up5_7d', 'Up more than 5% in 7 days'], ['down5_7d', 'Down more than 5% in 7 days']] as const).map(([k, label]) => (
            <div key={k}><div className="flex justify-between gap-3"><dt>{label}</dt><dd className="tnum font-medium text-ink">{pct(f.probability[k], 0)}</dd></div><div className="mt-1 h-1 rounded-full bg-line"><div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${f.probability[k]}%`, background: colour }} /></div></div>))}</dl>
        </Panel>
      </div>
    </div>

    <Section title="Inside the range" intro="Where the width comes from and how likely each price is.">
      <div className="grid gap-4 xl:grid-cols-2">
        <Figure title="How likely each price is" note={`WTI in ${density} trading days`} height={300} deps={[d, colour]} actions={<Segmented label="Days ahead" value={density} onChange={setDensity} options={[{ value: '7', label: '7 days' }, { value: '15', label: '15 days' }, { value: '30', label: '30 days' }]} />} replace
          build={() => { const o = lines({ x: d.price.map((p) => p.toFixed(1)), isDate: false, xName: 'WTI, dollars per barrel', series: [{ name: 'Likelihood', values: d.density, colour, area: true }] }); const mark = (v: number, label: string) => ({ xAxis: d.price.reduce((b, p, i) => (Math.abs(p - v) < Math.abs(d.price[b] - v) ? i : b), 0), label: { formatter: label, color: C.ink2, fontSize: 11.5 }, lineStyle: { color: C.ink3, type: [4, 4], width: 1 } })
            return { ...o, yAxis: { ...o.yAxis, axisLabel: { show: false }, splitLine: { show: false }, min: 0 }, xAxis: { ...o.xAxis, axisLabel: { interval: 9 } }, series: [{ ...o.series[0], markLine: { symbol: 'none', silent: true, data: [mark(f.spot, 'today'), mark(q[1][at], '10%'), mark(q[5][at], '90%')] } }], tooltip: { ...o.tooltip, formatter: (p: { dataIndex: number }[]) => `<b style="font-weight:550">${usd(d.price[p[0].dataIndex])}</b>` } } }}
          table={() => ({ columns: ['Price', 'Density'], rows: d.price.map((p, i) => [p, d.density[i]]) })} read="Taller means more likely. The curve leans because large falls and large rises have not been equally common for oil. Two dashed lines mark the ends of the 80% range." />
        <Figure title="What sets the width" note="Effect on the 30-day range compared with each input at its average since 2010" height={300} deps={[f]} build={() => bars({ x: f.drivers.map((x) => x.label.split(' (')[0].replace('Realised volatility over ', 'Realised, ')), series: [{ name: 'Effect on width', values: f.drivers.map((x) => x.effect) }], unit: '%', horizontal: true, diverging: true, labels: true })}
          table={() => ({ columns: ['Input', 'Effect %'], rows: f.drivers.map((x) => [x.label, x.effect]) })} read="Amber widens the range, blue narrows it. The model is linear, so these effects are exact rather than estimated afterwards." />
        <Figure title="Daily change along the simulated path" note="Percent, with the typical daily swing either way" height={280} deps={[f, colour]}
          build={() => { const o = lines({ x: f.dates, unit: '%', series: [{ name: 'Typical daily swing', values: f.daily_sigma, colour, dash: true }, { name: 'Simulated path', values: f.projected_change, colour: C.observed }, { name: 'Typical daily swing, down', values: f.daily_sigma.map((v) => -v), colour, dash: true }] }); return { ...o, legend: { ...o.legend, data: ['Simulated path', 'Typical daily swing'] } } }}
          table={() => ({ columns: ['Date', 'Simulated path %', 'Expected change %', 'Standard deviation %'], rows: f.dates.map((x, i) => [x, f.projected_change[i], f.daily_change[i], f.daily_sigma[i]]) })} read="About two days in three should stay between the dashed lines. The swings along the path are simulated: their size comes from the model, their timing does not." />
        <Figure title="How the range reacts to risk" note="80% range for day 30 at every risk level" height={280} deps={[f]} build={() => { const x = f.sensitivity.map((s) => s.risk.toFixed(2)); const o = lines({ x, isDate: false, unit: '$', xName: 'Risk level', series: [{ name: 'Upper end', values: f.sensitivity.map((s) => s.hi), colour: C.scenario }, { name: 'Lower end', values: f.sensitivity.map((s) => s.lo), colour: C.forecast }], reference: { value: f.spot, label: 'Today' } }); return o }}
          table={() => ({ columns: ['Risk', 'Low', 'High'], rows: f.sensitivity.map((s) => [s.risk, s.lo, s.hi]) })} read={`At the calmest level the range spans ${withUnit(f.sensitivity[0].hi - f.sensitivity[0].lo, '$', 0)}, at the most fearful ${withUnit(f.sensitivity.at(-1)!.hi - f.sensitivity.at(-1)!.lo, '$', 0)}.`} />
      </div>
    </Section>

    <Section title="Track record" intro="The same models scored on data kept aside until every choice was final.">
      <TrackRecord lab={lab} />
      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Figure title="Average miss by days ahead" note="Root mean squared error, dollars" height={290} deps={[lab]} build={() => lines({ x: Array.from({ length: 30 }, (_, i) => i + 1), xName: 'Trading days ahead', unit: '$', min: 0, series: [{ name: 'This model', values: lab.curves.ensemble.rmse, colour: C.forecast, width: 2.4 }, { name: 'No change', values: lab.curves.random_walk.rmse, colour: C.observed, dash: true }, { name: 'Previous version', values: lab.curves.v3_lstm.rmse, colour: C.legacy }] })}
          table={() => ({ columns: ['Day', 'This model', 'No change', 'Previous version'], rows: lab.curves.ensemble.rmse.map((v, i) => [i + 1, v, lab.curves.random_walk.rmse[i], lab.curves.v3_lstm.rmse[i]]) })} read="Errors grow with the horizon for everyone. This model follows the no-change line, which is as good as any candidate managed. The previous version drifted above it." />
        <Figure title="Typical miss over time" note={`${lab.rolling.window}-day rolling RMSE of 30-day forecasts, dollars`} height={290} deps={[lab]} build={() => lines({ x: lab.rolling.date, unit: '$', min: 0, series: [{ name: 'This model', values: lab.rolling.ensemble, colour: C.forecast, width: 2.4 }, { name: 'No change', values: lab.rolling.random_walk, colour: C.observed, dash: true }, { name: 'Previous version', values: lab.rolling.v3_lstm, colour: C.legacy }] })}
          table={() => ({ columns: ['Date', 'This model', 'No change', 'Previous version'], rows: lab.rolling.date.map((x, i) => [x, lab.rolling.ensemble[i], lab.rolling.random_walk[i], lab.rolling.v3_lstm[i]]) })} read="The jump in 2026 is the Hormuz crisis. No model based on past prices saw it coming." />
      </div>
      <p className="mt-4 text-[14px]">At 30 days the model called the direction correctly {pct(lab.direction_test.hit_rate)} of the time ({signed(lab.metrics.ensemble['30'].skill_rmse, 2)} error against no change). That covers only {lab.direction_test.independent} separate 30-day periods, so it could be luck.</p>
    </Section>
  </>)
}

export default function Forecast() {
  const f = useApi<ShortForecast>('forecast/short'), lab = useApi<ShortLab>('lab/short')
  return <Page title="30-day forecast" intro="Where WTI crude could trade over the next 30 trading days, and how far to trust it."><Load from={f} height={560}>{(d) => <Load from={lab}>{(l) => <Body base={d} lab={l} />}</Load>}</Load></Page>
}
