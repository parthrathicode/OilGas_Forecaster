import { useState } from 'react'
import { Figure } from '../charts/Figure'
import { bars, fan, lines } from '../charts/options'
import { Counter, Load, Page, Section, Segmented, StatRow } from '../components/ui'
import { useApi } from '../lib/api'
import { month, num, pct, signed, usd } from '../lib/format'
import { C, pick } from '../lib/palette'
import type { LongForecast, LongLab } from '../lib/types'

export const longFan = (o: LongForecast, years = 10) => fan({ history: { date: o.history.date.slice(-years * 12), price: o.history.price.slice(-years * 12), predicted: o.history.predicted.slice(-years * 12) }, dates: o.date, path: o.path, predictedName: 'Predicted 3 months earlier', median: o.price, lo80: o.q10, hi80: o.q90, lo95: o.q2_5, hi95: o.q97_5, medianName: 'Central path' })

function Body({ o, lab }: { o: LongForecast; lab: LongLab }) {
  const [years, setYears] = useState<'5' | '10' | '20' | '36'>('10')
  const [h, setH] = useState<'3' | '6' | '12' | '24' | '36'>('12')
  const [view, setView] = useState<'nominal' | 'real'>('nominal')
  const s = lab.series[h], horizons = lab.horizons.map(String)
  const at = (m: number) => ({ price: o.price[m - 1], lo: o.q10[m - 1], hi: o.q90[m - 1] })
  return (<>
    <StatRow items={[{ label: 'WTI now', value: <Counter value={o.spot} format={usd} />, note: 'dollars per barrel' }, ...[12, 24, 36].map((m) => ({ label: `In ${m} months`, value: <Counter value={at(m).price} format={(v) => usd(v, 1)} />, note: `80% range ${usd(at(m).lo, 0)} to ${usd(at(m).hi, 0)}` }))]} />
    <Figure className="mt-4" title="WTI, next 36 months" note="Monthly average, dollars per barrel" height={470} deps={[o, years]} replace build={() => longFan(o, Number(years))} table={() => ({ columns: ['Month', 'Simulated path', 'Central path', '80% low', '80% high', '95% low', '95% high'], rows: o.date.map((d, i) => [d, o.path[i], o.price[i], o.q10[i], o.q90[i], o.q2_5[i], o.q97_5[i]]) })}
      actions={<Segmented label="History shown" value={years} onChange={setYears} options={[{ value: '5', label: '5Y' }, { value: '10', label: '10Y' }, { value: '20', label: '20Y' }, { value: '36', label: 'Since 1990' }]} />}
      read={`Left of the divider, ${pick('white', 'black')} is the actual price and green is what the model predicted three months earlier. Right of it, the line is one typical route to the model's 36-month estimate, simulated from real past monthly moves. The timing of its peaks and dips is an example, not a prediction. The shading and the figures above are the forecast.`} />
    <div className="mt-4 grid gap-4 xl:grid-cols-2">
      <Figure title="Average by year" note="Central path with its 80% range" height={300} deps={[o]} build={() => { const b = bars({ x: o.yearly.map((y) => String(y.year)), unit: '$', series: [{ name: 'Average', values: o.yearly.map((y) => y.price), colour: C.forecast }], min: 0 })
        return { ...b, series: [...b.series, { id: 'range', name: '80% range', type: 'custom', data: o.yearly.map((y, i) => [i, y.lo, y.hi]), z: 5, tooltip: { show: false }, renderItem: (_p: unknown, api: { value: (i: number) => number; coord: (v: number[]) => number[] }) => { const [x, lo] = api.coord([api.value(0), api.value(1)]), [, hi] = api.coord([api.value(0), api.value(2)]); const stroke = { stroke: C.ink2, lineWidth: 1.5 }; return { type: 'group', children: [{ type: 'line', shape: { x1: x, x2: x, y1: lo, y2: hi }, style: stroke }, ...[lo, hi].map((y) => ({ type: 'line', shape: { x1: x - 6, x2: x + 6, y1: y, y2: y }, style: stroke }))] } } }], yAxis: { ...b.yAxis, interval: 40, max: Math.ceil(Math.max(...o.yearly.map((y) => y.hi)) / 40) * 40 } } }}
        table={() => ({ columns: ['Year', 'Average', '80% low', '80% high'], rows: o.yearly.map((y) => [y.year, y.price, y.lo, y.hi]) })} read="Whiskers show the average 80% range for each year. They widen because small uncertainties add up." />
      <Figure title="Prices since 1990" note={view === 'real' ? 'In today\u2019s dollars, adjusted with US consumer prices' : 'In the dollars of the day'} height={300} deps={[o, view]} replace build={() => lines({ x: o.history.date, unit: '$', digits: 1, hideLegend: true, series: [{ name: view === 'real' ? 'WTI, today\u2019s dollars' : 'WTI', values: view === 'real' ? o.history.real : o.history.price, colour: C.observed }] })} table={() => ({ columns: ['Month', 'Nominal', 'Real'], rows: o.history.date.map((d, i) => [d, o.history.price[i], o.history.real[i]]) })}
        actions={<Segmented label="Dollars" value={view} onChange={setView} options={[{ value: 'nominal', label: 'Nominal' }, { value: 'real', label: 'Real' }]} />} read="Adjusting for inflation shows that crude has no lasting upward trend, only long cycles. The model uses the real price to judge how stretched today is." />
    </div>
    <Section title="How far to trust it" intro={`Every month since 2011 was forecast using only what was known at the time, ${lab.metrics['12'].n} times for the 12-month horizon.`}>
      <Figure title={`What was forecast ${h} months earlier, and what happened`} note="Monthly, dollars per barrel" height={350} deps={[s]} replace actions={<Segmented label="Months ahead" value={h} onChange={setH} options={(['3', '6', '12', '24', '36'] as const).map((v) => ({ value: v, label: `${v}M` }))} />}
        build={() => lines({ x: s.date, unit: '$', series: [{ name: 'Observed', values: s.actual, colour: C.observed }, { name: 'Forecast', values: s.v4, colour: C.forecast }, { name: 'Previous version', values: s.v3, colour: C.legacy, dash: true }] })} table={() => ({ columns: ['Month', 'Observed', 'Forecast', 'Previous version'], rows: s.date.map((d, i) => [d, s.actual[i], s.v4[i], s.v3[i]]) })}
        read={`At ${h} months the average miss was ${pct(lab.metrics[h].v4.mape)}. Long forecasts follow the price with a delay because the price at the time is most of what can be known.`} />
      <div className="mt-4 grid gap-4 xl:grid-cols-3">
        <Figure title="Improvement over no change" note="Percent lower error on percentage moves, higher is better" height={270} deps={[lab]} build={() => bars({ x: horizons.map((x) => `${x}M`), unit: '%', series: [{ name: 'This model', values: horizons.map((x) => lab.metrics[x].v4.skill_log ?? null), colour: C.forecast }, { name: 'Previous version', values: horizons.map((x) => lab.metrics[x].v3.skill_log ?? null), colour: C.legacy }] })}
          table={() => ({ columns: ['Months', 'This model', 'Previous version', 'Independent periods'], rows: horizons.map((x) => [x, lab.metrics[x].v4.skill_log, lab.metrics[x].v3.skill_log, lab.metrics[x].independent]) })} read={`The best case is ${signed(lab.metrics['24'].v4.skill_log, 1)} at 24 months. With only ${lab.metrics['24'].independent} independent 24-month periods, none of these gains is statistically significant. Measured in dollars the model is level with or slightly behind no change.`} />
        <Figure title="Did the ranges hold?" note="Share of outcomes inside each range" height={270} deps={[lab]} build={() => lines({ x: horizons.map((x) => `${x}M`), isDate: false, unit: '%', digits: 0, min: 50, max: 100, series: [{ name: '95% range', values: horizons.map((x) => lab.coverage[x]['95'].coverage), colour: C.scenario }, { name: '80% range', values: horizons.map((x) => lab.coverage[x]['80'].coverage), colour: C.forecast }] })}
          table={() => ({ columns: ['Months', '80% range', '95% range'], rows: horizons.map((x) => [x, lab.coverage[x]['80'].coverage, lab.coverage[x]['95'].coverage]) })} read="A good 80% range holds about 80% of outcomes, a good 95% range about 95%." />
        <Figure title="What the model looks at" note="Share of the trees' decisions" height={270} deps={[o]} build={() => { const top = o.features.slice(0, 8); return bars({ x: top.map((f) => f.label), series: [{ name: 'Importance', values: top.map((f) => f.importance * 100), colour: C.forecast }], unit: '%', horizontal: true }) }}
          table={() => ({ columns: ['Input', 'Importance', 'Value now'], rows: o.features.map((f) => [f.label, f.importance, f.value]) })} read={`Mostly how far the price is from its long-run average. ${o.features[0].label} is ${num(o.features[0].value)} now.`} />
      </div>
      <p className="mt-4 text-[14px]">The model is an Extra Trees regressor on monthly data since 1988, trained to {month(o.trained_to)}. Only half of its signal is used, a share fixed with data from before 2011.</p>
    </Section>
  </>)
}

export default function Outlook() {
  const o = useApi<LongForecast>('forecast/long'), lab = useApi<LongLab>('lab/long')
  return <Page title="3-year outlook" intro="Where crude could settle over the next 36 months, judged from momentum, volatility and distance from long-run prices."><Load from={o} height={520}>{(d) => <Load from={lab}>{(l) => <Body o={d} lab={l} />}</Load>}</Load></Page>
}
